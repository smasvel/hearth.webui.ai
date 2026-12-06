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

import subprocess
import time

import requests

from hearth.backends import backend_broker_client
from hearth.storage import settings_store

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


def _systemctl(*args: str, timeout: int = 120) -> str:
    try:
        brokered = backend_broker_client.systemctl_via_broker(
            list(args), SERVICE_NAME, scope="system", timeout=timeout,
        )
        if brokered is not None:
            return brokered
        result = subprocess.run(
            ["systemctl", *args, SERVICE_NAME],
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


def list_models() -> list[dict]:
    try:
        response = requests.get(f"{base_url()}/v1/models", headers=_auth_headers(), timeout=4)
        response.raise_for_status()
        entries = response.json().get("data", [])
    except (requests.RequestException, ValueError, TypeError):
        return []

    models: list[dict] = []
    for item in entries:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        raw_id = str(item["id"]).strip()
        meta = item.get("hearth_npu") if isinstance(item.get("hearth_npu"), dict) else {}
        arch = str(meta.get("architecture") or "").strip()
        if arch and arch != "qwen4exp":
            continue
        size_gb = meta.get("size_gb")
        models.append({
            "id": f"{_ID_PREFIX}{raw_id}",
            "name": raw_id,
            "type": "llm",
            "publisher": "hearth-npu",
            "state": "loaded",
            "size_gb": round(float(size_gb), 2) if isinstance(size_gb, (int, float)) else None,
            "loaded_context_length": _DEFAULT_CONTEXT,
            "configured_context_length": _DEFAULT_CONTEXT,
            "max_context_length": _DEFAULT_CONTEXT,
            "context_editable": False,
            "compatibility_type": "q4nx",
            "architecture": meta.get("architecture") or "qwen4exp",
            "npu_target": meta.get("npu_target") or "aie2p",
            "supports_tool_calling": False,
            "deletable": False,
            "lan_compatible": True,
        })
    return models


def load_model(model_id: str, context_length: int | None = None) -> None:
    """Ensure `hearth-npu.service` is running and serves the requested model."""
    target = resolve_model(model_id)
    if any(resolve_model(m.get("id", "")) == target for m in list_models()):
        return
    _systemctl("start", timeout=60)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if any(resolve_model(m.get("id", "")) == target for m in list_models()):
            return
        time.sleep(1)
    raise HearthNpuError(
        f"Hearth-NPU did not report '{target}' ready on {base_url()}; check hearth-npu.service logs."
    )


def unload_model(model_id: str | None = None, *, npu_lock_held: bool = False) -> None:
    """Stop `hearth-npu.service` when another NPU runtime needs exclusive access to `/dev/accel/accel0`."""
    try:
        state = _systemctl("is-active", timeout=10).strip()
    except HearthNpuError:
        return
    if state != "active":
        return
    _systemctl("stop", timeout=60)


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
    for key in ("enable_thinking", "top_p", "top_k", "seed"):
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
            if response.status_code >= 400:
                detail = (response.text or "").strip()
                raise HearthNpuError(f"Hearth-NPU returned HTTP {response.status_code}: {detail[:500]}")
            for line in response.iter_lines(chunk_size=1):
                if line:
                    yield line.decode("utf-8", errors="replace")
    except requests.RequestException as exc:
        raise HearthNpuError(f"Hearth-NPU chat request failed: {exc}") from exc
