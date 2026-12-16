"""Hearth integration for the custom standalone AMD XDNA2 (AIE2P) Hearth-NPU backend.

Hearth-NPU runs as a system systemd unit (`hearth-npu.service`, with raised memlock for
`/dev/accel/accel0`) on 127.0.0.1:52630 and exposes an OpenAI-compatible API
(`/v1/models`, `/v1/chat/completions`, `/v1/npu/status`, `/health`).

Model IDs inside Hearth are prefixed with `hearth-npu/` (e.g.
`hearth-npu/Qwen4-35B-A3B-NPU2`) so they never collide with FastFlowLM (`flm/`) or
llama.cpp (`llamacpp/`) entries; the prefix is stripped before forwarding to the server.

Never raises from list_models(): a stopped or unreachable server simply reports no models.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import requests

from hearth.backends import backend_broker_client
from hearth.storage import model_metadata_store, settings_store

SERVICE_NAME = "hearth-npu.service"
DEFAULT_PORT = 52630
_DEFAULT_BASE_URL = f"http://127.0.0.1:{DEFAULT_PORT}"
_ID_PREFIX = "hearth-npu/"
_DEFAULT_CONTEXT = 32768


class HearthNpuError(RuntimeError):
    pass


def base_url() -> str:
    return (settings_store.get("hearth_npu_base_url") or _DEFAULT_BASE_URL).rstrip("/")


def api_key() -> str | None:
    key = (settings_store.get("hearth_npu_api_key") or "").strip()
    return key or None


def _auth_headers() -> dict[str, str]:
    key = api_key()
    return {"Authorization": f"Bearer {key}"} if key else {}


def owns_model(model_id: str) -> bool:
    return isinstance(model_id, str) and model_id.startswith(_ID_PREFIX)


def resolve_model(model_id: str) -> str:
    if isinstance(model_id, str) and model_id.startswith(_ID_PREFIX):
        return model_id[len(_ID_PREFIX):]
    return str(model_id or "")


def _service_scope() -> str:
    """Return 'user' when hearth-npu.service is installed as a systemd --user unit, else 'system'."""
    override = (os.environ.get("HEARTH_NPU_SERVICE_SCOPE") or "").strip().lower()
    if override in ("user", "system"):
        return override
    user_unit = Path.home() / ".config" / "systemd" / "user" / SERVICE_NAME
    if user_unit.is_file():
        return "user"
    return "system"


def _systemctl(*args: str, timeout: int = 120) -> str:
    scope = _service_scope()
    try:
        brokered = backend_broker_client.systemctl_via_broker(
            list(args), SERVICE_NAME, scope=scope, timeout=timeout,
        )
        if brokered is not None:
            return brokered
        cmd = ["systemctl", "--user", *args, SERVICE_NAME] if scope == "user" else ["systemctl", *args, SERVICE_NAME]
        result = subprocess.run(
            cmd,
            capture_output=True, text=True, timeout=timeout,
        )
    except (subprocess.TimeoutExpired, OSError, backend_broker_client.BackendBrokerError) as exc:
        raise HearthNpuError(f"Could not control {SERVICE_NAME}: {exc}") from exc
    if result.returncode and "is-active" not in args:
        raise HearthNpuError((result.stderr or result.stdout or "systemctl failed").strip())
    return result.stdout


def npu_status(timeout: float = 4.0) -> dict | None:
    try:
        response = requests.get(f"{base_url()}/v1/npu/status", headers=_auth_headers(), timeout=timeout)
        response.raise_for_status()
        data = response.json()
        return data if isinstance(data, dict) else None
    except (requests.RequestException, ValueError, TypeError):
        return None


def _positive_int(value) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _saved_context(model_id: str) -> int | None:
    try:
        value = model_metadata_store.get_model_configured_context("hearth_npu", model_id)
    except Exception:
        return None
    return _positive_int(value)


def _settings_fallback_context() -> int | None:
    try:
        raw = settings_store.get("opencode_context_fallback")
        parsed = int(str(raw).strip()) if raw not in (None, "") else 0
    except Exception:
        return None
    return parsed if parsed >= 512 else None


def load_context_for(model_id: str, *, max_context: int | None = None, default: int | None = None) -> int:
    """Resolve the context window Hearth-NPU should load with: per-model saved context,
    else Settings fallback (`opencode_context_fallback`), else recommended/default."""
    full_id = model_id if owns_model(model_id) else f"{_ID_PREFIX}{resolve_model(model_id)}"
    ctx = _saved_context(full_id) or _settings_fallback_context() or _positive_int(default) or _DEFAULT_CONTEXT
    cap = _positive_int(max_context)
    if cap is not None and ctx > cap:
        ctx = cap
    return ctx


def _owned_models_dir() -> Path:
    env_dir = os.environ.get("HEARTH_NPU_MODELS_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".local/share/hearth-npu/models"


def _is_owned_model_dir(raw_id: str) -> bool:
    if not raw_id or "/" in raw_id or "\\" in raw_id or raw_id in (".", ".."):
        return False
    root = _owned_models_dir()
    candidate = root / raw_id
    try:
        resolved_root = root.resolve()
        resolved_candidate = candidate.resolve()
    except OSError:
        return False
    return resolved_candidate.parent == resolved_root and (resolved_candidate / "model.q4nx").is_file()


def _local_q4nx_entries() -> list[dict]:
    """Scan local Hearth-NPU home model folders so converted models are always visible."""
    dirs = []
    owned_root = _owned_models_dir()
    dirs.append(owned_root)
    for d in (Path.home() / ".local/share/hearth-npu/models", Path.home() / ".config/flm/models"):
        if d not in dirs:
            dirs.append(d)
    found: list[dict] = []
    seen: set[str] = set()
    for base in dirs:
        if not base.is_dir():
            continue
        for entry in sorted(base.iterdir()):
            if not entry.is_dir() or entry.name in seen:
                continue
            q4nx = entry / "model.q4nx"
            if not q4nx.is_file():
                continue
            seen.add(entry.name)
            cfg = {}
            cfg_path = entry / "config.json"
            if cfg_path.is_file():
                try:
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                except ValueError:
                    cfg = {}
            arch = str(cfg.get("model_type") or "").strip()
            if arch not in {"qwen4exp", "qwen35", "dense_transformer", "inkling2_loop"}:
                continue
            ple_path = entry / "ple_table.safetensors"
            size_bytes = q4nx.stat().st_size + (ple_path.stat().st_size if ple_path.is_file() else 0)
            found.append({
                "id": entry.name,
                "architecture": arch,
                "size_gb": round(size_bytes / (1024 ** 3), 2),
                "max_context_length": _positive_int(cfg.get("max_position_embeddings") or cfg.get("max_context_length")),
                "recommended_context_length": _positive_int(cfg.get("recommended_context_length")) or _DEFAULT_CONTEXT,
                "npu_target": cfg.get("npu_target") or "aie2p",
            })
    return found


def list_models() -> list[dict]:
    server_reachable = False
    entries: list[dict] = []
    try:
        response = requests.get(f"{base_url()}/v1/models", headers=_auth_headers(), timeout=4)
        response.raise_for_status()
        entries = response.json().get("data", [])
        server_reachable = True
    except (requests.RequestException, ValueError, TypeError):
        entries = []

    models: list[dict] = []
    seen_raw_ids: set[str] = set()
    for item in entries:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        raw_id = str(item["id"]).strip()
        meta = item.get("hearth_npu") if isinstance(item.get("hearth_npu"), dict) else {}
        arch = str(meta.get("architecture") or "").strip()
        if arch and arch not in {"qwen4exp", "qwen35", "dense_transformer", "inkling2_loop"}:
            continue
        seen_raw_ids.add(raw_id)
        full_id = f"{_ID_PREFIX}{raw_id}"
        size_gb = meta.get("size_gb")
        raw_state = str(item.get("state") or "not-loaded").strip().lower()
        state = "loaded" if raw_state == "loaded" else "not-loaded"
        max_ctx = _positive_int(item.get("max_context_length")) or _positive_int(meta.get("max_context_length"))
        rec_ctx = (
            _positive_int(item.get("recommended_context_length"))
            or _positive_int(meta.get("recommended_context_length"))
            or _DEFAULT_CONTEXT
        )
        loaded_ctx = (
            _positive_int(item.get("loaded_context_length"))
            or _positive_int(meta.get("loaded_context_length"))
            if state == "loaded" else None
        )
        configured_ctx = load_context_for(full_id, max_context=max_ctx, default=loaded_ctx or rec_ctx)
        model_format = str(meta.get("format") or "q4nx").strip().lower()
        models.append({
            "id": full_id,
            "name": raw_id,
            "type": "llm",
            "publisher": "hearth-npu",
            "state": state,
            "size_gb": round(float(size_gb), 2) if isinstance(size_gb, (int, float)) else None,
            "loaded_context_length": loaded_ctx,
            "configured_context_length": configured_ctx,
            "max_context_length": max_ctx,
            "context_editable": True,
            "compatibility_type": model_format if model_format in ("gguf", "q4nx") else "q4nx",
            "architecture": meta.get("architecture") or "qwen4exp",
            "npu_target": meta.get("npu_target") or "aie2p",
            "supports_tool_calling": True,
            "deletable": model_format != "gguf" and _is_owned_model_dir(raw_id),
            "lan_compatible": True,
        })

    # Surface newly converted on-disk models even before hearth-npu.service restarts.
    for local in _local_q4nx_entries():
        raw_id = local["id"]
        if raw_id in seen_raw_ids:
            continue
        full_id = f"{_ID_PREFIX}{raw_id}"
        max_ctx = local["max_context_length"]
        configured_ctx = load_context_for(full_id, max_context=max_ctx, default=local["recommended_context_length"])
        models.append({
            "id": full_id,
            "name": raw_id,
            "type": "llm",
            "publisher": "hearth-npu",
            "state": "not-loaded",
            "size_gb": local["size_gb"],
            "loaded_context_length": None,
            "configured_context_length": configured_ctx,
            "max_context_length": max_ctx,
            "context_editable": True,
            "compatibility_type": "q4nx",
            "architecture": local["architecture"],
            "npu_target": local["npu_target"],
            "supports_tool_calling": True,
            "deletable": _is_owned_model_dir(raw_id),
            "lan_compatible": True,
            "loadable": False,
            "load_error": (
                f"Restart hearth-npu.service ({'systemctl --user' if _service_scope() == 'user' else 'sudo systemctl'} restart hearth-npu.service) "
                "so the NPU runtime discovers models in ~/.local/share/hearth-npu/models."
                if server_reachable
                else "Start hearth-npu.service to load this Hearth-NPU model."
            ),
        })
    return models


def model_size_gb(model_id: str) -> float | None:
    for m in list_models():
        if m.get("id") == model_id:
            sz = m.get("size_gb")
            return float(sz) if isinstance(sz, (int, float)) and sz > 0 else None
    return None


def npu_tops_max() -> float:
    return 50.0


def load_model(model_id: str, context_length: int | None = None) -> None:
    """Load the model onto AMD XDNA2 NPU via Hearth-NPU's HTTP `/v1/load` API."""
    target = resolve_model(model_id)
    explicit_ctx = _positive_int(context_length)
    saved_or_settings = _saved_context(model_id) or _settings_fallback_context()
    ctx = explicit_ctx or saved_or_settings
    payload: dict[str, object] = {"model": target}
    if ctx is not None:
        payload["context_length"] = ctx
    try:
        resp = requests.post(
            f"{base_url()}/v1/load",
            headers=_auth_headers(),
            json=payload,
            timeout=(10, 180),
        )
    except requests.RequestException as exc:
        raise HearthNpuError(
            f"Could not reach Hearth-NPU at {base_url()} to load '{target}': {exc}"
        ) from exc
    if resp.status_code >= 400:
        detail = ""
        try:
            err = resp.json().get("error")
            detail = err.get("message") if isinstance(err, dict) else str(err or "")
        except ValueError:
            detail = (resp.text or "").strip()
        raise HearthNpuError(f"Hearth-NPU failed to load '{target}' (HTTP {resp.status_code}): {detail[:400]}")


def cancel_active(model_id: str | None = None, *, timeout: float = 4.0) -> bool:
    """Signal Hearth-NPU to cooperatively abort any active generation (fail-soft)."""
    payload = {"model": resolve_model(model_id)} if model_id else {}
    try:
        resp = requests.post(
            f"{base_url()}/v1/cancel",
            headers=_auth_headers(),
            json=payload,
            timeout=timeout,
        )
        return 200 <= resp.status_code < 300
    except requests.RequestException:
        return False


def unload_model(model_id: str | None = None, *, npu_lock_held: bool = False) -> None:
    """Release the loaded model and XDNA2 `/dev/accel/accel0` pool via HTTP `/v1/unload`."""
    cancel_active(model_id)
    payload = {"model": resolve_model(model_id)} if model_id else {}
    try:
        resp = requests.post(
            f"{base_url()}/v1/unload",
            headers=_auth_headers(),
            json=payload,
            timeout=(10, 60),
        )
    except requests.RequestException as exc:
        # If the server isn't running, nothing is holding the NPU anyway.
        if model_id is None:
            return
        raise HearthNpuError(
            f"Could not reach Hearth-NPU at {base_url()} to unload '{resolve_model(model_id)}': {exc}"
        ) from exc
    if resp.status_code >= 400:
        detail = (resp.text or "").strip()
        raise HearthNpuError(f"Hearth-NPU failed to unload (HTTP {resp.status_code}): {detail[:400]}")


def delete_model(model_id: str) -> None:
    """Delete a converted Hearth-NPU model stored under ~/.local/share/hearth-npu/models.

    Models stored in FastFlowLM's shared ~/.config/flm/models folder are protected from
    deletion through Hearth-NPU so FastFlowLM inventory is never unexpectedly removed.
    """
    raw_id = resolve_model(model_id).strip()
    if not raw_id or "/" in raw_id or "\\" in raw_id or raw_id in (".", ".."):
        raise HearthNpuError(f"Invalid Hearth-NPU model identifier: {model_id!r}")
    root = _owned_models_dir()
    target = root / raw_id
    try:
        resolved_root = root.resolve()
        resolved_target = target.resolve()
    except OSError as exc:
        raise HearthNpuError(f"Could not resolve model path for '{raw_id}': {exc}") from exc
    if resolved_target.parent != resolved_root or not resolved_target.is_dir():
        raise HearthNpuError(
            f"'{raw_id}' is not in Hearth-NPU's managed model folder ({root}); "
            "shared FastFlowLM models must be removed through FastFlowLM."
        )
    # Best-effort unload first so the running server releases mmap handles before unlink.
    try:
        unload_model(model_id)
    except HearthNpuError:
        pass
    try:
        shutil.rmtree(resolved_target)
    except OSError as exc:
        raise HearthNpuError(f"Could not delete '{raw_id}': {exc}") from exc


def chat_stream(messages, model, temperature=0.7, max_tokens=None, frequency_penalty=None,
                tools=None, **options):
    payload = {
        "model": resolve_model(model),
        "messages": messages,
        "temperature": temperature,
        "stream": True,
    }
    if max_tokens:
        payload["max_tokens"] = int(max_tokens)
    if tools:
        payload["tools"] = tools
    for key in ("enable_thinking", "top_p", "top_k", "seed", "tool_choice"):
        if options.get(key) is not None:
            payload[key] = options[key]
    try:
        with requests.post(
            f"{base_url()}/v1/chat/completions",
            headers=_auth_headers(),
            json=payload,
            stream=True,
            timeout=(10, 900),
        ) as response:
            from hearth.core import chat_jobs
            chat_jobs.register_active_response(response)
            if response.status_code >= 400:
                detail = (response.text or "").strip()
                raise HearthNpuError(f"Hearth-NPU returned HTTP {response.status_code}: {detail[:500]}")
            for line in response.iter_lines(chunk_size=1):
                if line:
                    yield line.decode("utf-8", errors="replace")
    except requests.RequestException as exc:
        raise HearthNpuError(f"Hearth-NPU chat request failed: {exc}") from exc
