"""Managed Apple Silicon local MLX / LookAtMyQuant runner for Hearth.

Allows Hearth to load, unload, and chat with locally downloaded MLX and
LookAtMyQuant repos under `~/.lmstudio/models/<owner>/<repo>` directly —
without requiring LM Studio to be installed or running.

The model runs in a dedicated child subprocess (`local_mlx_server.py`) so that
unloading terminates the worker and immediately returns 100% of Metal GPU and
unified RAM to macOS.
"""

from __future__ import annotations

import atexit
import importlib.util
import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import requests

from hearth.backends import local_mlx_server


DEFAULT_PORT = int(os.environ.get("HEARTH_LOCAL_MLX_PORT", "5017"))
_HOST = "127.0.0.1"
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_LOG_FILE = _PROJECT_ROOT / "data" / "local_mlx.log"


class LocalMlxError(RuntimeError):
    pass


_lock = threading.RLock()
_proc: subprocess.Popen | None = None
_active_info: dict[str, Any] | None = None


def base_url(port: int | None = None) -> str:
    p = port if port is not None else (_active_info.get("port") if _active_info else DEFAULT_PORT)
    return f"http://{_HOST}:{p}"


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


def runtime_available(kind: str) -> bool:
    """Check whether the Python package required for `kind` ('mlx' | 'lookatmyquant') is installed."""
    if not is_apple_silicon():
        return False
    module = "runtime_mlx" if kind == "lookatmyquant" else "mlx_lm"
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def inspect_local_repo(model_id: str, repo_dir: Path) -> dict[str, Any] | None:
    """Inspect a local `<owner>/<repo>` directory and return loadability + memory metadata."""
    if not repo_dir.is_dir():
        return None
    has_gguf = False
    has_weights = False
    has_part = False
    total_bytes = 0
    try:
        for path in repo_dir.rglob("*"):
            if not path.is_file():
                continue
            low = path.name.lower()
            if low.endswith(".part"):
                has_part = True
                continue
            try:
                total_bytes += path.stat().st_size
            except OSError:
                continue
            if low.endswith(".gguf"):
                has_gguf = True
            elif low.endswith((".safetensors", ".bin", ".npz", ".mlmodelc")):
                has_weights = True
    except OSError:
        return None

    # GGUF-only repos are managed by llama.cpp / Hearth-MLX.
    if has_gguf and not has_weights:
        return None
    if not has_weights and not has_part:
        return None

    disk_gb = round(total_bytes / 1e9, 2)
    kind = local_mlx_server.detect_model_kind(repo_dir)
    max_ctx = local_mlx_server.read_max_context_length(repo_dir)

    load_size_gb: float | None = disk_gb if disk_gb > 0 else None
    manifest_info: dict[str, Any] = {}
    manifest_path = repo_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest_info = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest_info = {}
    ram_weights = manifest_info.get("ram_weights_gb")
    if isinstance(ram_weights, (int, float)) and ram_weights > 0:
        # LookAtMyQuant split checkpoints keep hot layers in RAM and stream cold experts from SSD.
        # Add ~0.6 GB runtime + KV/LRU cache overhead so resource_guard reflects real peak RAM.
        load_size_gb = round(float(ram_weights) + 0.6, 2)

    has_config = (repo_dir / "config.json").is_file() or bool(manifest_info)
    download_incomplete = bool(has_part and not has_weights)

    if download_incomplete:
        loadable = False
        load_error = "Download incomplete. Resume or delete this model."
        badge = "download incomplete"
    elif not has_config:
        loadable = False
        load_error = "Missing config.json / manifest.json; cannot load locally."
        badge = "on disk · unsupported format"
    elif is_apple_silicon() and runtime_available(kind):
        loadable = True
        load_error = None
        badge = None
    elif is_apple_silicon():
        pkg = (
            "lookatmyquant (pip install git+https://github.com/ShinMegamiBoson/lookatmyquant.git)"
            if kind == "lookatmyquant"
            else "mlx-lm (pip install mlx-lm)"
        )
        loadable = False
        load_error = f"Install {pkg} in Hearth's Python environment, or start LM Studio to load this model."
        badge = "on disk · MLX runtime missing"
    else:
        loadable = False
        load_error = "LM Studio server is not running. Start LM Studio to load this model."
        badge = "on disk · LM Studio offline"

    quant_label = "LookAtMyQuant (MLX)" if kind == "lookatmyquant" else "MLX"
    return {
        "id": model_id,
        "kind": kind,
        "size_gb": disk_gb,
        "load_size_gb": load_size_gb,
        "max_context_length": max_ctx,
        "download_incomplete": download_incomplete,
        "loadable": loadable,
        "load_error": load_error,
        "unavailable_badge": badge,
        "quantization": quant_label,
        "compatibility_type": "mlx",
    }


def _probe_health(port: int = DEFAULT_PORT, timeout: float = 1.5) -> dict[str, Any] | None:
    try:
        resp = requests.get(f"http://{_HOST}:{port}/health", timeout=timeout)
        data = resp.json()
        if isinstance(data, dict) and data.get("model"):
            data["port"] = port
            return data
    except (requests.RequestException, ValueError):
        return None
    return None


def active_model_info() -> dict[str, Any] | None:
    """Return metadata for the currently loaded local MLX model, or None."""
    global _proc, _active_info
    with _lock:
        if _proc is not None and _proc.poll() is not None:
            _proc = None
            _active_info = None
        if _active_info is not None:
            health = _probe_health(int(_active_info.get("port") or DEFAULT_PORT), timeout=1.0)
            if health and health.get("status") == "ready":
                return health
            if _proc is None or _proc.poll() is not None:
                _active_info = None
                return None
            return None
        # Recover visibility of an already-running worker on the default port (e.g. after reload).
        health = _probe_health(DEFAULT_PORT, timeout=0.6)
        if health and health.get("status") == "ready":
            _active_info = health
            return health
        return None


def is_loaded(model_id: str | None = None) -> bool:
    info = active_model_info()
    if not info:
        return False
    if model_id is None:
        return True
    return info.get("model") == model_id


def _tail_log(max_chars: int = 800) -> str:
    try:
        if not _LOG_FILE.is_file():
            return ""
        text = _LOG_FILE.read_text(encoding="utf-8", errors="replace").strip()
        return text[-max_chars:] if len(text) > max_chars else text
    except OSError:
        return ""


def _stop_existing_locked() -> None:
    global _proc, _active_info
    port = int((_active_info or {}).get("port") or DEFAULT_PORT)
    try:
        requests.post(f"http://{_HOST}:{port}/v1/shutdown", timeout=2.0)
    except requests.RequestException:
        pass
    proc = _proc
    _proc = None
    _active_info = None
    if proc is not None:
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
    else:
        # Wait briefly for a previously detached worker on DEFAULT_PORT to release the port.
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            if _probe_health(port, timeout=0.3) is None:
                break
            time.sleep(0.15)


def unload_model(model_id: str | None = None) -> None:
    """Stop the managed local MLX server so all RAM / Metal GPU memory is released."""
    with _lock:
        if model_id is not None:
            info = active_model_info()
            if info and info.get("model") != model_id:
                return
        _stop_existing_locked()


def load_model(
    model_id: str,
    model_dir: Path,
    *,
    context_length: int | None = None,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Start the local MLX worker for `model_dir` and wait until it reports ready."""
    global _proc, _active_info
    if not is_apple_silicon():
        raise LocalMlxError("Hearth's built-in MLX loader requires an Apple Silicon Mac.")
    if not model_dir.is_dir():
        raise LocalMlxError(f"Model directory not found: {model_dir}")
    kind = local_mlx_server.detect_model_kind(model_dir)
    if not runtime_available(kind):
        pkg = "lookatmyquant" if kind == "lookatmyquant" else "mlx-lm"
        raise LocalMlxError(
            f"Cannot load '{model_id}': required package '{pkg}' is not installed in Hearth's Python environment."
        )

    with _lock:
        _stop_existing_locked()
        port = DEFAULT_PORT
        cmd = [
            sys.executable,
            "-m",
            "hearth.backends.local_mlx_server",
            "--model-id",
            model_id,
            "--model-dir",
            str(model_dir),
            "--host",
            _HOST,
            "--port",
            str(port),
        ]
        if isinstance(context_length, int) and not isinstance(context_length, bool) and context_length >= 512:
            cmd += ["--context-length", str(context_length)]

        _LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        log_fh = _LOG_FILE.open("wb")
        try:
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            proc = subprocess.Popen(
                cmd,
                cwd=str(_PROJECT_ROOT),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                env=env,
            )
        except OSError as exc:
            log_fh.close()
            raise LocalMlxError(f"Could not start Hearth local MLX server: {exc}") from exc
        finally:
            log_fh.close()

        _proc = proc
        deadline = time.monotonic() + timeout
        last_status = None
        while time.monotonic() < deadline:
            rc = proc.poll()
            if rc is not None:
                _proc = None
                _active_info = None
                detail = _tail_log()
                raise LocalMlxError(
                    f"Hearth local MLX server exited while loading '{model_id}' (code {rc})."
                    + (f" Log: {detail}" if detail else "")
                )
            health = _probe_health(port, timeout=1.5)
            if health:
                last_status = health.get("status")
                if last_status == "ready":
                    _active_info = health
                    return health
                if last_status == "error":
                    err = health.get("error") or _tail_log() or "unknown load error"
                    _stop_existing_locked()
                    raise LocalMlxError(f"Failed to load '{model_id}' in Hearth MLX runtime: {err}")
            time.sleep(0.5)

        _stop_existing_locked()
        raise LocalMlxError(
            f"Timed out after {int(timeout)}s waiting for Hearth MLX runtime to load '{model_id}' "
            f"(last status: {last_status or 'starting'})."
        )


def cancel_active(model_id: str | None = None) -> bool:
    info = active_model_info()
    if not info:
        return False
    if model_id and info.get("model") != model_id:
        return False
    try:
        resp = requests.post(f"{base_url(info.get('port'))}/v1/cancel", timeout=3.0)
        return resp.ok and bool(resp.json().get("cancelled"))
    except (requests.RequestException, ValueError):
        return False


def chat_stream(
    messages: list[dict[str, Any]],
    model: str,
    temperature: float = 0.7,
    max_tokens: int | None = None,
    frequency_penalty: float | None = 0.3,
    tools: list[dict[str, Any]] | None = None,
    parallel_tool_calls: bool | None = None,
    enable_thinking: bool | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
    **options: Any,
):
    """Yield raw OpenAI SSE lines from the active managed local MLX server."""
    info = active_model_info()
    if not info or info.get("model") != model:
        raise LocalMlxError(f"Model '{model}' is not currently loaded in Hearth's local MLX runtime.")

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if max_tokens:
        payload["max_tokens"] = max_tokens
    if frequency_penalty is not None:
        payload["frequency_penalty"] = frequency_penalty
    if enable_thinking is not None:
        payload["enable_thinking"] = enable_thinking
    if chat_template_kwargs is not None:
        payload["chat_template_kwargs"] = chat_template_kwargs
    for key in ("top_p", "top_k", "seed", "stop", "repetition_penalty", "repeat_penalty"):
        if options.get(key) is not None:
            payload[key] = options[key]

    try:
        with requests.post(
            f"{base_url(info.get('port'))}/v1/chat/completions",
            json=payload,
            stream=True,
            timeout=(10, 900),
        ) as resp:
            from hearth.core import chat_jobs
            chat_jobs.register_active_response(resp)
            if resp.status_code >= 400:
                detail = (resp.text or "").strip()
                raise LocalMlxError(f"Hearth MLX runtime returned HTTP {resp.status_code}: {detail[:500]}")
            for line in resp.iter_lines(chunk_size=1):
                if line:
                    yield line.decode("utf-8", errors="replace")
    except requests.RequestException as exc:
        raise LocalMlxError(f"Hearth MLX chat request failed: {exc}") from exc


atexit.register(unload_model)
