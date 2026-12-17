"""KoboldCPP backend — an OpenAI-compatible GGUF server this app manages like vLLM.

KoboldCPP (a llama.cpp server) serves ONE GGUF model at a time and has no runtime
load/unload API of its own, so — exactly like vllm_client — this app builds those on top:
a user-level systemd unit (~/.config/systemd/user/kobold.service) whose model path lives in
an EnvironmentFile (~/.config/koboldcpp/service.env) this module rewrites before restarting.

  "load"   = write the new GGUF path to service.env + `systemctl --user restart kobold` +
             poll /v1/models until it reports the model loaded
  "unload" = `systemctl --user stop kobold`
  "download" = fetch a GGUF from Hugging Face into the local cache and register it

The client talks DIRECTLY to KoboldCPP on 127.0.0.1:5001 (Caddy's :8446 proxy is only for
LAN tools like Continue/OpenCode). Model ids are shaped "koboldcpp/<gguf-basename>", the same
id KoboldCPP itself reports on /v1/models — so owns_model() can route by that prefix.

Never raises from list_models(): a stopped/unreachable kobold.service just means nothing shows
as loaded, the same fail-soft contract as the other optional backends.
"""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import threading
from pathlib import Path
from urllib.parse import urlsplit

import psutil
import requests
from hearth.backends import backend_broker_client, gguf_shards
from hearth.core import compute_placement
from hearth.integrations import hf_auth
from hearth.models import model_test_profiles
from hearth.storage import model_metadata_store

from hearth.storage import settings_store

SERVICE_NAME = "kobold.service"
_CONFIG_DIR = Path.home() / ".config" / "koboldcpp"
_SERVICE_ENV_FILE = _CONFIG_DIR / "service.env"
_LEGACY_REGISTRY_FILE = _CONFIG_DIR / "models.json"
_registry_migrated = False
_registry_migration_lock = threading.Lock()

_DEFAULT_BASE_URL = "http://127.0.0.1:5001"
_DEFAULT_CONTEXT = 8192
_ID_PREFIX = "koboldcpp/"


class KoboldError(Exception):
    pass


def _gguf_max_context(path: str | None) -> int | None:
    """Read the native context limit from a GGUF file's metadata header."""
    if not path:
        return None
    try:
        with open(path, "rb") as file:
            header = file.read(1024 * 1024)
    except OSError:
        return None
    if not header.startswith(b"GGUF"):
        return None
    for match in re.finditer(rb"[A-Za-z0-9_.-]+\.context_length", header):
        start, end = match.span()
        if start < 8 or end + 8 > len(header):
            continue
        if struct.unpack_from("<Q", header, start - 8)[0] != end - start:
            continue
        value_type = struct.unpack_from("<I", header, end)[0]
        if value_type not in (4, 5, 10, 11):
            continue
        if value_type in (10, 11) and end + 12 > len(header):
            continue
        fmt = "<Q" if value_type in (10, 11) else "<I"
        value = struct.unpack_from(fmt, header, end + 4)[0]
        if 512 <= value <= 2_000_000:
            return value
    return None


def base_url() -> str:
    """Settings-panel override wins over the default, read fresh each call (no import-time
    cache) so a UI change applies immediately — same pattern as the other clients."""
    return (settings_store.get("kobold_base_url") or _DEFAULT_BASE_URL).rstrip("/")


def api_key() -> str | None:
    # KoboldCPP is unauthenticated on localhost; Caddy enforces the bearer token for LAN.
    return settings_store.get("kobold_api_key") or None


def _auth_headers() -> dict:
    key = api_key()
    return {"Authorization": f"Bearer {key}"} if key else {}


def embed(texts: list[str]) -> list[list[float]]:
    """Create embeddings through KoboldCpp's OpenAI-compatible endpoint.

    KoboldCpp must be started with ``--embeddingsmodel`` configured. Its embedding
    model runs alongside the chat GGUF, so this does not replace the active chat model.
    """
    safe_texts = [str(text)[:1400] for text in texts]
    try:
        resp = requests.post(
            f"{base_url()}/v1/embeddings",
            json={"model": "koboldcpp", "input": safe_texts},
            headers=_auth_headers(), timeout=30,
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise KoboldError(f"KoboldCPP embedding request failed: {exc}") from exc
    try:
        data = sorted(resp.json()["data"], key=lambda item: item["index"])
        vectors = [item["embedding"] for item in data]
        if len(vectors) != len(safe_texts) or any(not vector for vector in vectors):
            raise ValueError("unexpected embedding count or empty vector")
        return vectors
    except (ValueError, KeyError, TypeError) as exc:
        raise KoboldError(f"KoboldCPP embedding response malformed: {exc}") from exc


# ---- model id <-> gguf path registry ----------------------------------------------
def _load_registry() -> dict:
    global _registry_migrated
    if not _registry_migrated:
        with _registry_migration_lock:
            if not _registry_migrated:
                model_metadata_store.migrate_registry_file("kobold", _LEGACY_REGISTRY_FILE)
                _registry_migrated = True
    return model_metadata_store.registry("kobold")


def initialize_registry() -> None:
    _load_registry()


def _save_registry(reg: dict) -> None:
    model_metadata_store.save_registry("kobold", reg)


def _id_for_path(gguf_path: str) -> str:
    base = gguf_shards.strip_shard_suffix(os.path.basename(gguf_path))
    return f"{_ID_PREFIX}{base}"


def _register(gguf_path: str) -> str:
    """Add a GGUF file (or multi-part shard set) to the registry as a single model id."""
    reg = _load_registry()
    model_id = _id_for_path(gguf_path)
    reg[model_id] = {"path": gguf_path, "size_gb": _file_size_gb(gguf_path)}
    _save_registry(reg)
    return model_id


def _file_size_gb(path: str) -> float | None:
    try:
        total = sum(p.stat().st_size for p in gguf_shards.local_shard_group(Path(path)) if p.is_file())
        if total:
            return round(total / 1e9, 2)
        return round(os.path.getsize(path) / 1e9, 2)
    except OSError:
        return None


# ---- service control ---------------------------------------------------------------
def _systemctl(*args: str, timeout: int = 120) -> str:
    try:
        # Docker Hearth has no systemd: route through the host backend broker.
        brokered = backend_broker_client.systemctl_via_broker(list(args), SERVICE_NAME, timeout=timeout)
        if brokered is not None:
            return brokered
        result = subprocess.run(
            ["systemctl", "--user", *args, SERVICE_NAME],
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise KoboldError(f"'systemctl --user {' '.join(args)} {SERVICE_NAME}' timed out") from exc
    except backend_broker_client.BackendBrokerError:
        raise
    except FileNotFoundError as exc:
        # The Docker app container has no systemd; the hearth host user's systemd units
        # are out of reach from here. Surface a clear error instead of a raw 500 page.
        raise KoboldError(
            "KoboldCPP's systemd service cannot be managed from this environment. "
            "The Docker app container has no systemd; start or stop the kobold service "
            "on the host, or use the host Hearth installation."
        ) from exc
    except OSError as exc:
        raise KoboldError(f"Could not run systemctl for {SERVICE_NAME}: {exc}") from exc
    if result.returncode != 0 and "is-active" not in args:
        raise KoboldError((result.stderr or result.stdout or "systemctl command failed").strip())
    return result.stdout


def _resolve_gguf_path(model_id_or_path: str) -> str | None:
    """A registered model id -> its GGUF path, or the value itself if it's already a path
    that exists on disk (same fallback load_model() already uses for the main model)."""
    meta = _load_registry().get(model_id_or_path)
    if meta:
        return meta.get("path")
    return model_id_or_path if os.path.exists(model_id_or_path) else None


def _write_service_env(
    gguf_path: str,
    model_name: str | None = None,
    context: int | None = None,
    *,
    gpu_layers_override: str | None = None,
) -> str:
    """Write KoboldCPP service.env with automatic GPU/CPU placement and optional draft model."""
    _CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    ctx = context or _DEFAULT_CONTEXT
    name = model_name or _id_for_path(gguf_path)[len(_ID_PREFIX):]
    lines = [f"KOBOLD_MODEL={gguf_path}", f"KOBOLD_MODELNAME={name}", f"KOBOLD_CONTEXT={ctx}"]

    if gpu_layers_override is not None:
        gpu_layers = gpu_layers_override.strip()
    else:
        saved = (settings_store.get("kobold_gpu_layers") or "").strip()
        if saved:
            gpu_layers = saved
        else:
            size_gb = _file_size_gb(gguf_path)
            gpu_layers = compute_placement.kobold_gpu_layers(size_gb)
    if gpu_layers:
        lines.append(f"KOBOLD_GPU_LAYERS={gpu_layers}")

    draft_setting = (settings_store.get("kobold_draft_model") or "").strip()
    if draft_setting:
        draft_path = _resolve_gguf_path(draft_setting)
        if draft_path:
            lines.append(f"KOBOLD_DRAFT_MODEL={draft_path}")
            draft_amount = (settings_store.get("kobold_draft_amount") or "").strip() or "16"
            lines.append(f"KOBOLD_DRAFT_AMOUNT={draft_amount}")

    _SERVICE_ENV_FILE.write_text("\n".join(lines) + "\n")
    return gpu_layers


# ---- live queries ------------------------------------------------------------------
def _served() -> dict | None:
    """The model KoboldCPP is actually serving right now (from /v1/models), or None if the
    service is down/unreachable."""
    try:
        resp = requests.get(f"{base_url()}/v1/models", headers=_auth_headers(), timeout=4)
        resp.raise_for_status()
        data = resp.json().get("data") or []
        return data[0] if data else None
    except (requests.RequestException, ValueError):
        return None


def current_served_model() -> str | None:
    entry = _served()
    return entry.get("id") if entry else None


def list_models() -> list[dict]:
    """Every GGUF registered for KoboldCPP, tagged 'loaded' for the one actually being
    served now — same shape as lemonade/vllm list_models() so the Models panel renders it
    identically. Fail-soft: a stopped service just yields nothing loaded."""
    reg = _load_registry()
    served_id = current_served_model()
    served_canonical = gguf_shards.strip_shard_suffix(served_id) if served_id else None
    # Make sure whatever's currently served is represented even if not yet registered
    # (e.g. the model the service booted with before this app ever wrote the registry) —
    # and PERSIST it, so a later load/delete can resolve its GGUF path.
    if served_canonical and served_canonical not in reg and served_id not in reg:
        env_path = _read_env_path()
        reg[served_canonical] = {"path": env_path, "size_gb": _file_size_gb(env_path) if env_path else None}
        if env_path:
            _save_registry(reg)
    models = []
    for model_id, meta in reg.items():
        path = meta.get("path")
        canonical_id = gguf_shards.strip_shard_suffix(model_id)
        is_loaded = bool(served_id and (model_id == served_id or canonical_id == served_canonical))
        saved = model_metadata_store.get_model_configured_context("kobold", canonical_id)
        active_context = (_read_env_context() if path and _read_env_path()
                          and os.path.realpath(path) == os.path.realpath(_read_env_path()) else None)
        group = gguf_shards.local_shard_group(Path(path)) if path else []
        part_count = max(len(group), gguf_shards.local_shard_count(Path(path))) if path else 1
        entry = {
            "id": canonical_id,
            "publisher": "koboldcpp",
            "type": "llm",
            "state": "loaded" if is_loaded else "not-loaded",
            "size_gb": _file_size_gb(path) if path and part_count > 1 else meta.get("size_gb"),
            "part_count": part_count,
            "configured_context_length": saved or active_context,
            "max_context_length": _gguf_max_context(path),
            # Real --contextsize of the running unit, only for the served model (koboldcpp
            # serves one at a time) — see _read_env_context.
            "loaded_context_length": _read_env_context() if is_loaded else None,
        }
        if part_count > 1:
            entry["part_files"] = [p.name for p in group]
        models.append(entry)
    return gguf_shards.collapse_split_model_entries(models)


def _read_env_path() -> str | None:
    try:
        for line in _SERVICE_ENV_FILE.read_text().splitlines():
            if line.startswith("KOBOLD_MODEL="):
                return line.split("=", 1)[1].strip()
    except OSError:
        pass
    return None


def _read_env_context() -> int | None:
    """KOBOLD_CONTEXT from the service env — the --contextsize the running unit was started
    with (see kobold.service's ExecStart). Surfaced on the served model so help_data's
    generated OpenCode config advertises the real context instead of a fixed guess. None if
    unset/unparsable, so the caller falls back to a backend default."""
    try:
        for line in _SERVICE_ENV_FILE.read_text().splitlines():
            if line.startswith("KOBOLD_CONTEXT="):
                value = line.split("=", 1)[1].strip()
                return int(value) if value.isdigit() else None
    except OSError:
        pass
    return None


def owns_model(model: str) -> bool:
    """Route chat here for any KoboldCPP-shaped id."""
    if not model:
        return False
    return model.startswith(_ID_PREFIX) or model in _load_registry()


# ---- chat --------------------------------------------------------------------------
def performance_snapshot(base=None):
    """Read KoboldCpp's last-request counters from this local single-model server.

    This endpoint is global, so callers must compare ``total_gens`` around one
    inference and use the result only when exactly one request completed.
    """
    base = (base or base_url()).rstrip("/")
    if urlsplit(base).hostname not in ("127.0.0.1", "localhost", "::1"):
        return None
    try:
        response = requests.get(f"{base}/api/extra/perf", timeout=(0.25, 1.0))
        response.raise_for_status()
        payload = response.json()
        return payload if isinstance(payload, dict) else None
    except (requests.RequestException, ValueError):
        return None


def merge_performance_usage(usage, before, after):
    """Supplement stream usage with one unambiguous Kobold performance sample."""
    usage = dict(usage or {})
    if not isinstance(before, dict) or not isinstance(after, dict):
        return usage
    try:
        generation_delta = int(after["total_gens"]) - int(before["total_gens"])
    except (KeyError, TypeError, ValueError):
        return usage
    # The endpoint is not request-scoped. Never attach ambiguous counters if
    # another client completed zero or multiple generations during this request.
    if generation_delta != 1:
        return usage
    prompt_tokens = after.get("last_input_count")
    completion_tokens = after.get("last_token_count")
    speed = after.get("last_eval_speed")
    # When the stream already returned exact request usage, require Kobold's
    # global last-request counters to agree before borrowing its speed reading.
    if (usage.get("prompt_tokens") is not None and prompt_tokens is not None
            and usage["prompt_tokens"] != prompt_tokens):
        return usage
    if (usage.get("completion_tokens") is not None and completion_tokens is not None
            and usage["completion_tokens"] != completion_tokens):
        return usage
    if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool):
        usage.setdefault("prompt_tokens", prompt_tokens)
    if isinstance(completion_tokens, int) and not isinstance(completion_tokens, bool):
        usage.setdefault("completion_tokens", completion_tokens)
    if usage.get("prompt_tokens") is not None and usage.get("completion_tokens") is not None:
        usage.setdefault("total_tokens", usage["prompt_tokens"] + usage["completion_tokens"])
    if isinstance(speed, (int, float)) and not isinstance(speed, bool) and speed > 0:
        usage["decoding_speed_tps"] = round(float(speed), 1)
    return usage


def chat_stream(messages, model, temperature=0.7, max_tokens=None, frequency_penalty=0.3,
                chat_template_kwargs=None, enable_thinking=None,
                tools=None, parallel_tool_calls=None):
    """Yield raw SSE 'data: ...' lines from KoboldCPP's OpenAI-compatible chat endpoint.
    Same shape/defaults as the other clients' chat_stream() so app.py's worker needs no
    changes. KoboldCPP serves one model, so `model` is informational — the loaded GGUF
    answers regardless.

    `chat_template_kwargs` / `enable_thinking`: same request-level thinking control
    Lemonade gets (Qwen3-style templates). Verified live that KoboldCPP (with --jinja)
    accepts both without error and forwards them to the model's chat template;
    templates that don't support the flag ignore it.

    `tools`: OpenAI-format tool definitions (see mcp_tools_client.py) - passed through
    verbatim. Relies on kobold.service's own --jinja --jinja_tools flags (see that unit's
    ExecStart) to actually honor them; without --jinja_tools specifically, KoboldCPP
    formats tool calls with a generic heuristic template instead of the model's own,
    which is what caused the malformed/empty-argument tool calls this app hit before
    that fix (see the OpenCode tool-calling investigation in this project's history)."""
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": True,
        # KoboldCPP only emits exact token counts in the final SSE event when
        # streaming usage is requested. Hearth consumes those counts for Metrics.
        "stream_options": {"include_usage": True},
    }
    if max_tokens:
        payload["max_tokens"] = max_tokens
    if frequency_penalty:
        payload["frequency_penalty"] = frequency_penalty
    if chat_template_kwargs:
        payload["chat_template_kwargs"] = chat_template_kwargs
    if enable_thinking is not None:
        payload["enable_thinking"] = enable_thinking
    if tools:
        payload["tools"] = tools
    if parallel_tool_calls is not None and tools:
        payload["parallel_tool_calls"] = parallel_tool_calls
    endpoint = f"{base_url()}/v1/chat/completions"
    req_headers = _auth_headers()
    if tools:
        from hearth.backends import kobold_tool_shim
        if kobold_tool_shim.should_use_shim(base_url()):
            endpoint = f"{kobold_tool_shim.start_server()}/v1/chat/completions"
            req_headers = {**req_headers, "X-Hearth-Caller-Logged": "1"}
    perf_before = performance_snapshot()
    try:
        with requests.post(
            endpoint,
            json=model_test_profiles.apply(payload, "kobold"), headers=req_headers, stream=True, timeout=(10, 900),
        ) as resp:
            from hearth.core import chat_jobs
            chat_jobs.register_active_response(resp)
            if resp.status_code >= 400:
                detail = ""
                try:
                    body = resp.json()
                    err = body.get("error")
                    detail = (err.get("message") if isinstance(err, dict) else str(err)) or ""
                except (ValueError, AttributeError):
                    detail = (resp.text or "").strip()
                raise KoboldError(f"KoboldCPP error {resp.status_code}: {detail or 'request failed'}")
            terminal_usage = None
            done_line = None
            for line in resp.iter_lines(chunk_size=1):
                if line:
                    text = line.decode("utf-8", errors="replace") if isinstance(line, bytes) else str(line)
                    if text.strip() == "data: [DONE]":
                        done_line = text
                        continue
                    if text.startswith("data:"):
                        try:
                            event = json.loads(text[5:].strip())
                        except (TypeError, ValueError):
                            event = None
                        if isinstance(event, dict) and isinstance(event.get("usage"), dict):
                            terminal_usage = event
                            continue
                    yield text
            perf_after = performance_snapshot()
            if terminal_usage is not None or (perf_before is not None and perf_after is not None):
                event = terminal_usage or {"choices": []}
                event["usage"] = merge_performance_usage(event.get("usage"), perf_before, perf_after)
                if event["usage"]:
                    yield "data: " + json.dumps(event, separators=(",", ":"))
            if done_line is not None:
                yield done_line
    except requests.RequestException as exc:
        raise KoboldError(f"Chat request failed: {exc}") from exc


# ---- load / unload -----------------------------------------------------------------
_SAFE_LOAD_RAM_FRACTION = 0.8


def check_safe_to_load(model_id: str) -> str | None:
    """Pre-flight sanity check, same reasoning and threshold as
    lemonade_client.check_safe_to_load() (see its docstring for the real incident that
    motivated it) - refuses when a model's file size vastly exceeds this machine's total
    RAM, instead of letting KoboldCPP crash on load. Simpler than Lemonade's version: every
    KoboldCPP model is a GGUF this app itself downloaded (or was told the local path of), so
    its real size is already sitting in the registry (`_file_size_gb`, straight from
    `os.path.getsize`) - no Hugging Face lookup, and no "size unknown" case to fail open on."""
    size_gb = (_load_registry().get(model_id) or {}).get("size_gb")
    if not size_gb:
        return None
    ram_gb = psutil.virtual_memory().total / 1e9
    if size_gb <= ram_gb * _SAFE_LOAD_RAM_FRACTION:
        return None
    return (
        f"Refusing to load '{model_id}': this model is {size_gb:.0f}GB, but this machine only "
        f"has {ram_gb:.1f}GB of RAM total. It cannot fit in memory - pick a smaller quantization "
        f"or a smaller model."
    )


def is_active() -> bool:
    return _systemctl("is-active", timeout=10).strip() == "active"


def load_model(model_id: str, context_length: int | None = None) -> None:
    """Swap the served GGUF: resolve the model id to its file path, rewrite service.env,
    restart the service, and wait until KoboldCPP reports it loaded."""
    import time
    reg = _load_registry()
    meta = reg.get(model_id)
    path = meta.get("path") if meta else (model_id if os.path.exists(model_id) else None)
    if not path or not os.path.exists(path):
        raise KoboldError(f"No GGUF on disk for '{model_id}'. Download it first.")
    fallback_ctx = None
    try:
        raw_fb = settings_store.get("opencode_context_fallback")
        parsed_fb = int(str(raw_fb).strip()) if raw_fb not in (None, "") else 0
        if parsed_fb >= 512:
            fallback_ctx = parsed_fb
    except Exception:
        fallback_ctx = None
    gguf_max = _gguf_max_context(path)
    configured = (
        context_length
        or model_metadata_store.get_model_configured_context("kobold", model_id)
        or fallback_ctx
        or gguf_max
        or _DEFAULT_CONTEXT
    )
    if isinstance(gguf_max, int) and gguf_max >= 512 and configured > gguf_max:
        configured = gguf_max
    mname = model_id[len(_ID_PREFIX):] if model_id.startswith(_ID_PREFIX) else None
    used_gpu_layers = _write_service_env(path, model_name=mname, context=configured)
    if model_id not in reg:
        _register(path)
    _systemctl("restart")
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if current_served_model():  # OpenAI API up => model finished loading
            return
        if used_gpu_layers:
            state = _systemctl("is-active", timeout=10).strip()
            if state in ("failed", "inactive"):
                break
        time.sleep(2)
    if used_gpu_layers:
        # GPU offload failed on this host/model; automatically recover on CPU.
        _write_service_env(path, model_name=mname, context=configured, gpu_layers_override="")
        _systemctl("restart")
        fallback_deadline = time.monotonic() + 300
        while time.monotonic() < fallback_deadline:
            if current_served_model():
                return
            time.sleep(2)
    raise KoboldError(f"KoboldCPP didn't become ready after loading '{model_id}' (timed out).")


def unload_model(model_id: str | None = None) -> None:
    """Stop the service (frees RAM). KoboldCPP has no partial-unload; stopping is unload."""
    _systemctl("stop")


# ---- download (Hugging Face GGUF) --------------------------------------------------
def download_model(query: str):
    """Download a GGUF from Hugging Face and register it, yielding structured progress dicts
    (same shape vLLM's download_model yields, so app.py's structured worker relays it).
    `query` is an HF repo id, optionally 'repo:quant' (e.g. 'bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M').
    Picks the smallest GGUF matching the quant hint, or the smallest overall."""
    from huggingface_hub import HfApi, hf_hub_download

    raw_query = (query or "").strip()
    if raw_query.startswith(("http://", "https://")):
        from urllib.parse import urlsplit
        parsed = urlsplit(raw_query)
        if parsed.netloc.lower() in ("huggingface.co", "www.huggingface.co", "hf.co"):
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2:
                raw_query = f"{parts[0]}/{parts[1]}"

    repo, _, quant = raw_query.partition(":")
    repo = repo.strip()
    quant = quant.strip().lower()
    if not repo:
        raise KoboldError("A Hugging Face GGUF repo id is required.")

    hf_token = hf_auth.get_token()
    api = HfApi(token=hf_token)
    try:
        all_gguf = [
            f for f in api.list_repo_files(repo, token=hf_token)
            if f.lower().endswith(".gguf") and "mmproj" not in f.lower()
        ]
    except Exception as exc:
        msg = str(exc)
        if "401" in msg or "403" in msg or "gated" in msg.lower():
            raise KoboldError(
                f"Hugging Face denied access to '{repo}'. Add or verify your Hugging Face token "
                "in Settings → Backends → Hugging Face and accept the model license on huggingface.co."
            ) from exc
        raise KoboldError(f"Couldn't list '{repo}': {exc}") from exc
    if not all_gguf:
        raise KoboldError(f"No .gguf files found in '{repo}'.")

    files = [f for f in all_gguf if not gguf_shards.is_secondary_shard(f)] or all_gguf
    candidates = [f for f in files if quant in f.lower()] if quant else files
    if not candidates:
        raise KoboldError(f"No GGUF matching quant '{quant}' in '{repo}'. Available: {', '.join(sorted(files))[:300]}")
    # Prefer a common balanced quant when no hint given; else the first match.
    if not quant:
        for pref in ("q4_k_m", "q4_k_s", "q5_k_m", "q4_0"):
            m = [f for f in candidates if pref in f.lower()]
            if m:
                candidates = m
                break
    target = sorted(candidates, key=len)[0]

    # If target is part of a split shard set, download every shard so KoboldCPP can load it.
    targets = gguf_shards.expand_shard_paths(target)
    model_name = gguf_shards.strip_shard_suffix(Path(target).name)
    part_names = [Path(f).name for f in targets]

    expected_sizes: dict[str, int] = {}
    if len(targets) > 1:
        tree_url = f"https://huggingface.co/api/models/{repo}/tree/main"
        try:
            tree_resp = requests.get(
                tree_url,
                params={"recursive": "true"},
                headers=hf_auth.auth_headers(url=tree_url),
                timeout=8,
            )
            tree_resp.raise_for_status()
            wanted = set(targets)
            for item in tree_resp.json():
                if item.get("type") == "file" and item.get("path") in wanted:
                    sz = int(item.get("size") or (item.get("lfs") or {}).get("size") or 0)
                    if sz > 0:
                        expected_sizes[item["path"]] = sz
        except (requests.RequestException, ValueError, TypeError):
            expected_sizes = {}

    from hearth.backends import llamacpp_client as _llamacpp
    target_dir = Path.home() / ".lmstudio" / "models" / repo
    total_files = len(targets)
    known_total_bytes = sum(expected_sizes.get(f, 0) for f in targets) if len(expected_sizes) == total_files else 0
    completed_bytes = 0
    local_path = None
    for idx, fname in enumerate(targets, start=1):
        url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
        dest = target_dir / fname
        last_ev = None
        try:
            for ev in _llamacpp._download_one(
                url, dest, Path(fname).name, file_index=idx, total_files=total_files
            ):
                last_ev = ev
                file_dl = int(ev.get("bytes_downloaded") or 0)
                file_tot = int(ev.get("bytes_total") or expected_sizes.get(fname, 0))
                agg_dl = completed_bytes + file_dl
                agg_tot = known_total_bytes if known_total_bytes > 0 else (
                    file_tot if total_files == 1 else 0
                )
                agg_pct = (
                    round(min(agg_dl, agg_tot) * 100.0 / agg_tot, 1)
                    if agg_tot > 0
                    else round(((idx - 1) + (float(ev.get("percent") or 0.0) / 100.0)) * 100.0 / total_files, 1)
                )
                yield {
                    "model_name": model_name,
                    "part_files": part_names,
                    "file": Path(fname).name,
                    "file_index": idx,
                    "total_files": total_files,
                    "file_percent": float(ev.get("percent") or 0.0),
                    "percent": agg_pct,
                    "bytes_downloaded": agg_dl,
                    "bytes_total": agg_tot,
                }
        except Exception as exc:
            raise KoboldError(f"Download of '{repo}/{fname}' failed: {exc}") from exc
        downloaded = str(dest)
        part_size = int((last_ev or {}).get("bytes_total") or 0) or (dest.stat().st_size if dest.is_file() else expected_sizes.get(fname, 0))
        completed_bytes += part_size
        if idx == 1:
            local_path = downloaded
        after_pct = (
            round(min(100.0, completed_bytes * 100.0 / max(known_total_bytes, completed_bytes)), 1)
            if known_total_bytes > 0
            else round(idx * 100.0 / total_files, 1)
        )
        yield {
            "model_name": model_name,
            "part_files": part_names,
            "file": Path(fname).name,
            "file_index": idx,
            "total_files": total_files,
            "file_percent": 100.0,
            "percent": after_pct,
            "bytes_downloaded": completed_bytes,
            "bytes_total": known_total_bytes or (completed_bytes if idx == total_files else 0),
        }
    _register(local_path)
    yield {
        "model_name": model_name,
        "part_files": part_names,
        "file": Path(target).name,
        "file_index": total_files,
        "total_files": total_files,
        "file_percent": 100.0,
        "percent": 100,
        "bytes_downloaded": completed_bytes,
        "bytes_total": completed_bytes,
        "path": local_path,
    }


def delete_model(model_id: str) -> None:
    """Remove a GGUF (and all split shard parts) from disk and the registry. If it's the
    currently-served model, stop the service first so we're not deleting a file out from
    under a running process."""
    reg = _load_registry()
    canonical_id = gguf_shards.strip_shard_suffix(model_id)
    key = model_id if model_id in reg else canonical_id
    meta = reg.get(key)
    path = meta.get("path") if meta else None
    served = current_served_model()
    if served and (served == model_id or gguf_shards.strip_shard_suffix(served) == canonical_id):
        try:
            _systemctl("stop")
        except KoboldError:
            pass
    if path and os.path.exists(path):
        try:
            for target in gguf_shards.local_shard_group(Path(path)):
                if target.exists():
                    target.unlink()
        except OSError as exc:
            raise KoboldError(f"Couldn't delete GGUF file: {exc}") from exc
    if key in reg:
        del reg[key]
        _save_registry(reg)


def check_servable(model_id: str) -> str | None:
    """No-op guard for interface parity with vllm.check_servable — KoboldCPP runs any GGUF."""
    return None
