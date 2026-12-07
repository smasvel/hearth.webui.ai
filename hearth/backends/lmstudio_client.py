"""Thin client around LM Studio's local REST API and the `lms` CLI.

Chat/model-listing goes through LM Studio's HTTP server (OpenAI-compatible
`/v1` routes plus the richer `/api/v0` routes). Loading/unloading models is
not exposed over HTTP, so we shell out to the `lms` CLI for that instead.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import requests
from hearth.models import model_test_profiles

from hearth.core import compute_placement
from hearth.storage import model_metadata_store
from hearth.integrations import hf_auth
from hearth.storage import settings_store

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]|\x1b\].*?(?:\x07|\x1b\\)")

# Context a hearth-controlled load uses when the admin saved no per-model value.
# Matches app.py's Load action and the advertised-context default in help_data
# (_CTX["lmstudio"]), so what a client is told always matches what gets loaded.
DEFAULT_LOAD_CONTEXT = 32768

# Predictions a hearth-controlled load runs at once. Agent turns are sequential, and
# each extra slot multiplies KV/compute memory: a live incident (2026-12-01) had two
# concurrent large prompts on a 4-slot load drive the host into swap thrash and stall
# the engine past the client's read budget. One slot serializes predictions instead of
# letting them fight over RAM. Admins with headroom can raise it via Settings
# ("lmstudio_load_parallel"); LM Studio's own saved per-model parallel is not inherited.
DEFAULT_LOAD_PARALLEL = 1

# Output cap applied when a client sends no max_tokens. Matches the output limit Hearth
# advertises for LM Studio (help_data._OUT). Without it, an agent turn that starts
# looping generates until the context fills, minutes past any client read budget.
DEFAULT_OUTPUT_TOKENS = 8192

_DEFAULT_BASE_URL = "http://localhost:1234"
LMS_CLI = shutil.which("lms") or os.path.expanduser("~/.lmstudio/bin/lms")
EMBEDDING_MODEL_ID = os.environ.get("LMSTUDIO_EMBEDDING_MODEL_ID", "text-embedding-nomic-embed-text-v1.5")
LMSTUDIO_MODELS_DIR = os.path.realpath(os.path.expanduser("~/.lmstudio/models"))
LMSTUDIO_MODEL_INDEX_CACHE = os.path.expanduser("~/.lmstudio/.internal/model-index-cache.json")


def base_url() -> str:
    """Read the database setting on every call
    (not cached at import time) so a change in the UI applies immediately, no restart."""
    return (settings_store.get("lmstudio_base_url") or _DEFAULT_BASE_URL).rstrip("/")


def api_key() -> str | None:
    return settings_store.get("lmstudio_api_key")


def _auth_headers() -> dict:
    key = api_key()
    return {"Authorization": f"Bearer {key}"} if key else {}


def load_context_for(model_id: str) -> int:
    """Context the next hearth-controlled load of this model will use: the admin's
    saved per-model value, else the Settings fallback (`opencode_context_fallback`),
    else DEFAULT_LOAD_CONTEXT. The shim's preload and the advertised-context
    resolution must agree on this, or clients get told a window the loaded model
    doesn't actually have."""
    try:
        saved = model_metadata_store.get_model_configured_context("lmstudio", model_id)
    except Exception:
        saved = None
    if isinstance(saved, int) and not isinstance(saved, bool) and saved > 0:
        return saved
    try:
        raw_fallback = settings_store.get("opencode_context_fallback")
        fallback = int(str(raw_fallback).strip()) if raw_fallback not in (None, "") else 0
    except Exception:
        fallback = 0
    if fallback >= 512:
        return fallback
    return DEFAULT_LOAD_CONTEXT


def load_parallel() -> int:
    """Parallel prediction slots a hearth-controlled load uses: the admin's Settings
    value ("lmstudio_load_parallel") when it is a positive integer, else
    DEFAULT_LOAD_PARALLEL. Read on every load so a Settings change applies without a
    restart, and fail-soft to the safe default if the store is unavailable."""
    try:
        raw = settings_store.get("lmstudio_load_parallel")
        value = int(str(raw).strip()) if raw not in (None, "") else 0
    except Exception:
        value = 0
    return value if value > 0 else DEFAULT_LOAD_PARALLEL


class LMStudioError(RuntimeError):
    pass


def _run_lms(args: list[str], timeout: int = 120) -> str:
    if not (os.path.isfile(LMS_CLI) and os.access(LMS_CLI, os.X_OK)):
        raise LMStudioError(
            "The 'lms' CLI was not found. Install LM Studio and make sure "
            "'lms' is on PATH (or reachable at ~/.lmstudio/bin/lms)."
        )
    try:
        result = subprocess.run(
            [LMS_CLI, *args], capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired as exc:
        raise LMStudioError(f"'lms {' '.join(args)}' timed out") from exc
    if result.returncode != 0:
        message = (result.stderr or result.stdout or "lms command failed").strip()
        if "exited before becoming healthy" in message or "llama-server" in message:
            message = (
                f"LM Studio's internal llama-server crashed while loading '{args[1] if len(args) > 1 else 'model'}'. "
                f"This usually means the model file is corrupted, incompatible, or there is "
                f"insufficient memory. Free up RAM or re-download the model. "
                f"Original error: {message[:300]}"
            )
        raise LMStudioError(message)
    return result.stdout


def list_models() -> list[dict]:
    """All models known to LM Studio (on disk), with load state."""
    try:
        resp = requests.get(
            f"{base_url()}/api/v0/models", headers=_auth_headers(), timeout=10
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise LMStudioError(
            f"Could not reach LM Studio server at {base_url()}: {exc}"
        ) from exc
    models = resp.json().get("data", [])
    for model in models:
        instances = model.get("loaded_instances") or []
        loaded_contexts = [
            config.get("context_length")
            for instance in instances
            if isinstance((config := instance.get("config")), dict)
            and isinstance(config.get("context_length"), int)
            and config["context_length"] > 0
        ]
        if loaded_contexts:
            model["loaded_context_length"] = max(loaded_contexts)
    return models


def owns_model(model_id: str) -> bool:
    """Check the installed catalog before restoring a saved default."""
    try:
        return any(m.get("id") == model_id for m in list_models())
    except LMStudioError:
        return False


def default_gpu_offload(model_key: str) -> str:
    """Automatically choose safe GPU/CPU offload based on host hardware and model size."""
    try:
        catalog = json.loads(_run_lms(["ls", "--json"], timeout=15))
        model = next((m for m in catalog if m.get("modelKey") == model_key), {})
        size_bytes = model.get("sizeBytes")
        size_gb = float(size_bytes) / 1e9 if isinstance(size_bytes, (int, float)) and size_bytes > 0 else None
        return compute_placement.lmstudio_gpu_offload(size_gb, vision=bool(model.get("vision")))
    except (OSError, ValueError, TypeError, LMStudioError):
        return compute_placement.lmstudio_gpu_offload(None)


def model_size_gb(model_key: str) -> float | None:
    """Best-effort installed weight size for deciding whether a second model can fit."""
    try:
        catalog = json.loads(_run_lms(['ls', '--json'], timeout=15))
    except (LMStudioError, OSError, ValueError, TypeError):
        return None
    model = next((entry for entry in catalog if entry.get('modelKey') == model_key), None)
    size = (model or {}).get('sizeBytes')
    return float(size) / 1e9 if isinstance(size, (int, float)) and size > 0 else None


def downloaded_model_keys() -> set[str] | None:
    """Model keys installed in LM Studio, or None when the catalog can't be read."""
    try:
        catalog = json.loads(_run_lms(["ls", "--json"], timeout=15))
    except (LMStudioError, OSError, ValueError, TypeError):
        return None
    if not isinstance(catalog, list):
        return None
    return {entry.get("modelKey") for entry in catalog if isinstance(entry, dict) and entry.get("modelKey")}


def load_model(
    model_key: str,
    identifier: str | None = None,
    context_length: int | None = None,
    ttl: int | None = None,
    gpu: str | None = None,
    parallel: int | None = None,
) -> None:
    installed = downloaded_model_keys()
    if installed is not None and model_key not in installed:
        raise LMStudioError(
            f"'{model_key}' isn't downloaded to LM Studio, so it can't be loaded. "
            "Download it from the Models page first, then load it."
        )
    args = ["load", model_key, "-y"]
    if identifier:
        args += ["--identifier", identifier]
    if context_length:
        args += ["-c", str(context_length)]
    if ttl:
        args += ["--ttl", str(ttl)]
    if isinstance(parallel, int) and parallel > 0:
        args += ["--parallel", str(parallel)]
    offload = gpu if gpu is not None else default_gpu_offload(model_key)
    load_args = list(args)
    if offload != "auto":
        load_args += ["--gpu", str(offload)]
    try:
        _run_lms(load_args, timeout=900)
    except LMStudioError as exc:
        if gpu is None and str(offload) != "off" and compute_placement.is_gpu_load_error(str(exc)):
            _run_lms(list(args) + ["--gpu", "off"], timeout=900)
            return
        raise


def unload_model(identifier: str) -> None:
    _run_lms(["unload", identifier], timeout=60)


def _resolve_model_file(identifier: str, entry: dict) -> str:
    """Resolve LM Studio's model key to an installed model file.

    Some LM Studio CLI versions return the hub key (for example ``qwen/qwen3.5-4b``)
    in ``path`` instead of the concrete GGUF path. Its local model index cache maps the
    selected hub variant to the actual installed file and containing directory.
    """
    relative_path = entry.get("path")
    if relative_path:
        direct = os.path.abspath(os.path.join(LMSTUDIO_MODELS_DIR, relative_path))
        if (_safe_model_entry_path(direct) and os.path.isfile(direct)):
            return direct

    try:
        with open(LMSTUDIO_MODEL_INDEX_CACHE, encoding="utf-8") as cache_file:
            index = json.load(cache_file)
        records = index.get("models", []) if isinstance(index, dict) else []
    except (OSError, ValueError, TypeError) as exc:
        raise LMStudioError(
            f"LM Studio's reported path for '{identifier}' is stale and its local model index could not be read."
        ) from exc

    hub_record = next((record for record in records
                       if record.get("defaultIdentifier") == identifier
                       or record.get("indexedModelIdentifier") == identifier), None)
    concrete_id = (hub_record or {}).get("indexedModelIdentifier")
    if hub_record and (hub_record.get("virtual") or {}).get("isAlt") is False:
        selected_variant = entry.get("selectedVariant")
        variants = (hub_record.get("virtual") or {}).get("alts", [])
        selected = [variant for variant in variants
                    if variant.get("virtualModelDefaultIdentifier") == selected_variant]
        if len(selected) == 1:
            concrete_id = selected[0].get("concreteModelIndexedModelIdentifier")
        elif len(variants) == 1:
            concrete_id = variants[0].get("concreteModelIndexedModelIdentifier")

    concrete = next((record for record in records
                     if record.get("indexedModelIdentifier") == concrete_id), None)
    directory = (concrete or {}).get("containingDirAbsolutePath")
    if not directory:
        raise LMStudioError(
            f"Could not resolve the concrete installed files for '{identifier}' from LM Studio's model index."
        )
    if concrete_id and "/" in concrete_id:
        rel_file = concrete_id.split("/", 2)
        if len(rel_file) == 3:
            candidate = os.path.abspath(os.path.join(LMSTUDIO_MODELS_DIR, *rel_file))
            indexed_directory = os.path.abspath(directory)
            if (_safe_model_entry_path(candidate)
                    and os.path.dirname(candidate) == indexed_directory
                    and os.path.isfile(candidate)):
                return candidate
    raise LMStudioError(
        f"Could not verify an installed model file for '{identifier}' under the LM Studio models directory."
    )


def _safe_model_entry_path(path: str) -> bool:
    """Require a file path under the LM Studio models root without following its file symlink."""
    if os.path.commonpath([path, LMSTUDIO_MODELS_DIR]) != LMSTUDIO_MODELS_DIR:
        return False
    current = LMSTUDIO_MODELS_DIR
    relative_parent = os.path.relpath(os.path.dirname(path), LMSTUDIO_MODELS_DIR)
    if relative_parent == os.curdir:
        return True
    for part in relative_parent.split(os.sep):
        current = os.path.join(current, part)
        if os.path.islink(current) or not os.path.isdir(current):
            return False
    return True


def delete_model(identifier: str) -> None:
    """Deletes a downloaded LM Studio model's actual files on disk.

    `lms` has no delete/rm/uninstall subcommand, and this used to refuse outright: `lms
    ls --json`'s reported `path` can be a hub key instead of a file path. When that
    happens, the selected variant is resolved through LM Studio's local model index
    cache. The resulting file must exist under LMSTUDIO_MODELS_DIR before deleting
    anything. A
    path that fails to resolve inside LMSTUDIO_MODELS_DIR, doesn't exist, or sits
    directly in the models root with no containing folder (would mean rmtree-ing the
    entire LM Studio library) raises instead of guessing further - same fail-closed
    posture as before, just narrower. Model files can themselves be symlinks into the
    Hugging Face cache, so containment is checked on the installed link path and the
    containing folder is removed without following that link.

    Deletes the model's whole containing folder, not just the single file the index names:
    confirmed live (2026-08-23, manually, before this function existed) that a real
    download's folder often holds companion files a single-file delete would silently
    orphan - `mmproj-*.gguf` for vision models, `config.json` - both present for the
    Cold-Fusion/Fable-Fusion models removed that day."""
    try:
        raw = _run_lms(["ls", "--json"], timeout=15)
        catalog = json.loads(raw)
    except (LMStudioError, json.JSONDecodeError) as exc:
        raise LMStudioError(f"Could not list LM Studio models to resolve a delete path: {exc}") from exc

    entry = next((m for m in catalog if m.get("modelKey") == identifier), None)
    if entry is None:
        raise LMStudioError(f"'{identifier}' is not a known LM Studio model.")

    resolved = _resolve_model_file(identifier, entry)
    folder = os.path.dirname(resolved)
    if not _safe_model_entry_path(resolved):
        raise LMStudioError(
            f"Resolved path for '{identifier}' ({resolved}) is outside the LM Studio "
            "models directory — refusing to delete."
        )
    if folder == LMSTUDIO_MODELS_DIR:
        raise LMStudioError(
            f"'{identifier}' resolved directly to the LM Studio models root with no "
            "containing folder — refusing to delete (would remove the entire library)."
        )
    if not os.path.isfile(resolved):
        raise LMStudioError(
            f"Could not verify '{identifier}' on disk (expected {resolved}, not found) — "
            "refusing to delete rather than guess. Delete it from the LM Studio app's "
            "My Models tab instead."
        )

    try:
        unload_model(identifier)
    except LMStudioError:
        pass  # not loaded, or already unloaded — deleting an unloaded model's files is fine either way

    shutil.rmtree(folder)


def search_and_download(query: str):
    """Search LM Studio's catalog for `query` and download the best match.

    `lms get` renders an animated terminal UI (spinners, carriage-return
    redraws), so we strip ANSI escapes and collapse consecutive duplicate
    lines into a readable progress log instead of trying to replicate the
    TUI. `-y` auto-approves any staff-pick / variant selection prompts so
    this never blocks waiting for interactive input.
    """
    if not (os.path.isfile(LMS_CLI) and os.access(LMS_CLI, os.X_OK)):
        raise LMStudioError(
            "The 'lms' CLI was not found. Install LM Studio and make sure "
            "'lms' is on PATH (or reachable at ~/.lmstudio/bin/lms)."
        )

    # Search cards carry exact Hugging Face repo ids (owner/repo). Passing those as a
    # plain name makes `lms get` run its fuzzy LM Studio catalog resolver, which can pick
    # a different result or remain in its animated selection UI indefinitely. LM Studio's
    # own CLI help explicitly requires a *full URL* for direct Hugging Face downloads.
    # Convert exact repo ids here; free-form names without a slash keep fuzzy resolution.
    target = query.strip()
    if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", target):
        target = f"https://huggingface.co/{target}"

    fmt_flag = "--mlx" if ("mlx-community/" in target.lower() or target.lower().endswith("-mlx")) else "--gguf"
    proc = subprocess.Popen(
        [LMS_CLI, "get", target, fmt_flag, "-y"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=hf_auth.subprocess_env(),
    )

    buffer = ""
    last_line = None
    try:
        while True:
            chunk = proc.stdout.read(256)
            if not chunk:
                break
            buffer += chunk
            *segments, buffer = re.split(r"[\r\n]+", buffer)
            for segment in segments:
                clean = _ANSI_RE.sub("", segment).strip()
                if clean and clean != last_line:
                    last_line = clean
                    yield clean
        clean = _ANSI_RE.sub("", buffer).strip()
        if clean and clean != last_line:
            yield clean
    finally:
        proc.wait()

    if proc.returncode != 0:
        raise LMStudioError(last_line or f"Download failed (exit code {proc.returncode})")


def embed(texts: list[str]) -> list[list[float]]:
    """Embeddings via LM Studio's OpenAI-compatible /v1/embeddings, for the cross-chat
    memory feature. Independent of whichever chat model is currently loaded — the
    embedding model is exempt from this app's usual "one model at a time" policy."""
    try:
        resp = requests.post(
            f"{base_url()}/v1/embeddings",
            json={"model": EMBEDDING_MODEL_ID, "input": texts},
            headers=_auth_headers(),
            timeout=30,
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise LMStudioError(f"Embedding request failed: {exc}") from exc
    data = sorted(resp.json()["data"], key=lambda d: d["index"])
    return [d["embedding"] for d in data]


def chat_stream(
    messages: list[dict],
    model: str,
    temperature: float = 0.7,
    max_tokens: int | None = None,
    frequency_penalty: float | None = 0.3,
    tools: list[dict] | None = None,
    parallel_tool_calls: bool | None = None,
):
    """Yield raw SSE 'data: ...' lines proxied from LM Studio's chat endpoint.

    frequency_penalty defaults on (mild, 0.3) — see lemonade_client.chat_stream()'s
    docstring for why (a real report of repetition-loop degeneration surfaced that
    neither backend was ever sent any repetition guard at all). Pass None to disable."""
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if max_tokens:
        payload["max_tokens"] = max_tokens
    if frequency_penalty:
        payload["frequency_penalty"] = frequency_penalty
    if tools:
        payload["tools"] = tools
        if parallel_tool_calls is not None:
            payload["parallel_tool_calls"] = parallel_tool_calls

    # Tool-enabled chat must pass through Hearth's compatibility shim so model-native
    # markup and named tool choices are normalized before the chat worker consumes them.
    url = ("http://127.0.0.1:13307/v1/chat/completions" if tools
           else f"{base_url()}/v1/chat/completions")
    req_headers = {**_auth_headers(), "X-Hearth-Caller-Logged": "1"} if tools else _auth_headers()

    try:
        with requests.post(
            url,
            json=model_test_profiles.apply(payload, "lmstudio"),
            headers=req_headers,
            stream=True,
            timeout=(10, 600),
        ) as resp:
            from hearth.core import chat_jobs
            chat_jobs.register_active_response(resp)
            resp.raise_for_status()
            # Requests defaults to 512-byte chunks. Tiny SSE token events then sit
            # buffered until enough bytes accumulate, making Hearth look frozen.
            for line in resp.iter_lines(chunk_size=1):
                if line:
                    yield line.decode("utf-8", errors="replace")
    except requests.RequestException as exc:
        raise LMStudioError(f"Chat request failed: {exc}") from exc
