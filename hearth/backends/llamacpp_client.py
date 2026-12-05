"""Hearth integration for a locally managed llama.cpp `llama-server`.

The server serves ONE GGUF model at a time and has no runtime load API, so this module
builds load/unload on a user-level systemd unit (~/.config/systemd/user/llamacpp.service):

  "load"   = write the model path and context to ~/.config/llamacpp/service.env,
             `systemctl --user start llamacpp`, then poll /v1/models until it reports ready
  "unload" = `systemctl --user stop llamacpp`

Models are GGUF files found under the directories in the `llamacpp_model_dirs` setting
(default: the Hugging Face hub cache and the LM Studio models folder). Multimodal projector
files (mmproj-*.gguf) are skipped. Model ids are shaped "llamacpp/<file stem>".

Never raises from list_models(): a stopped server just means nothing shows as loaded.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import requests

from hearth.backends import backend_broker_client, gguf_header
from hearth.storage import model_metadata_store, settings_store

SERVICE_NAME = "llamacpp.service"
DEFAULT_PORT = 5016
_DEFAULT_BASE_URL = f"http://127.0.0.1:{DEFAULT_PORT}"
_ID_PREFIX = "llamacpp/"
_ENV_FILE = Path(os.environ.get("LLAMACPP_ENV_FILE", Path.home() / ".config/llamacpp/service.env"))
_DEFAULT_MODEL_DIRS = (
    Path.home() / ".cache/huggingface/hub",
    Path.home() / ".lmstudio/models",
)
_DEFAULT_CONTEXT = 8192


class LlamaCppError(RuntimeError):
    pass


def base_url() -> str:
    return (settings_store.get("llamacpp_base_url") or _DEFAULT_BASE_URL).rstrip("/")


def configured_context() -> int:
    try:
        value = int(settings_store.get("llamacpp_context") or _DEFAULT_CONTEXT)
    except ValueError:
        value = _DEFAULT_CONTEXT
    return max(512, value)


def binary_path() -> str:
    return settings_store.get("llamacpp_binary") or "llama-server"


def _model_dirs() -> list[Path]:
    raw = settings_store.get("llamacpp_model_dirs")
    if raw:
        return [Path(os.path.expanduser(part.strip())) for part in raw.split(os.pathsep) if part.strip()]
    return list(_DEFAULT_MODEL_DIRS)


import re as _re

_SHARD_RE = _re.compile(r"^(.*)-\d{5}-of-(\d{5})\.gguf$", _re.I)


def _is_secondary_shard(path: Path) -> bool:
    m = _SHARD_RE.match(path.name)
    return bool(m and not path.name.lower().endswith("-00001-of-" + m.group(2).lower() + ".gguf"))


def _gguf_files() -> list[Path]:
    found: dict[str, Path] = {}
    for root in _model_dirs():
        if not root.is_dir():
            continue
        for path in root.rglob("*.gguf"):
            if "/blobs/" in path.as_posix() or path.name.lower().startswith("mmproj"):
                continue
            if not path.is_file() or _is_secondary_shard(path):
                continue
            found.setdefault(_model_id(path), path)
    return [found[key] for key in sorted(found)]



def _shard_group(path: Path) -> list[Path]:
    m = _SHARD_RE.match(path.name)
    if not m:
        return [path]
    base, total = m.group(1), m.group(2)
    shards = sorted(path.parent.glob(f"{base}-*-of-{total}.gguf"))
    return shards or [path]


def _total_size(path: Path) -> int:
    m = _SHARD_RE.match(path.name)
    if not m:
        try:
            return path.stat().st_size
        except OSError:
            return 0
    base, total = m.group(1), m.group(2)
    size = 0
    for shard in sorted(path.parent.glob(f"{base}-*-of-{total}.gguf")):
        try:
            size += shard.stat().st_size
        except OSError:
            pass
    return size or path.stat().st_size


def _model_id(path: Path) -> str:
    name = path.stem
    m = _re.match(r"^(.*)-00001-of-\d{5}$", name, _re.I)
    if m:
        name = m.group(1)
    return _ID_PREFIX + name


def _path_for_id(model_id: str) -> Path | None:
    for path in _gguf_files():
        if _model_id(path) == model_id:
            return path
    return None


def _server_model() -> dict | None:
    try:
        response = requests.get(f"{base_url()}/v1/models", timeout=4)
        response.raise_for_status()
        entries = response.json().get("data", [])
        return entries[0] if entries and isinstance(entries[0], dict) else None
    except (requests.RequestException, ValueError, TypeError):
        return None


def _loaded_path() -> Path | None:
    if not _ENV_FILE.is_file():
        return None
    for line in _ENV_FILE.read_text().splitlines():
        if line.startswith("LLAMACPP_MODEL="):
            return Path(line.split("=", 1)[1].strip())
    return None


def request_model_id() -> str:
    path = _loaded_path()
    return _model_id(path) if path else _ID_PREFIX + "unknown"


def _saved_context(model_id: str) -> int | None:
    try:
        value = model_metadata_store.get_model_configured_context("llamacpp", model_id)
    except Exception:
        return None
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def search_catalog(query: str = "") -> list[dict]:
    """Curated GGUF models that fit this machine well."""
    entries = [
        {
            "id": "ggml-org/Qwen4-35B-A3B-GGUF::Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
            "name": "Qwen4-35B-A3B (Q4_K_M)",
            "checkpoint": "ggml-org/Qwen4-35B-A3B-GGUF::Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
            "filename": "Qwen4-35B-A3B-Q4_K_M (3 shards)",
            "repo_id": "ggml-org/Qwen4-35B-A3B-GGUF",
            "size_gb": 32.9,
            "labels": ["chat", "vision", "gguf", "q4_k_m", "moe"],
            "parameter_size": "35B-A3B",
            "max_context_length": 1048576,
            "supports_tool_calling": True,
            "format": "GGUF (Q4_K_M, 3 shards)",
            "description": "Qwen4 35B-A3B (3B active) MoE. Best balance for 32-48 GB RAM. Lazy-loads PLE n-gram table from disk.",
            "downloaded": _catalog_downloaded("ggml-org/Qwen4-35B-A3B-GGUF", "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"),
            "suggested": True,
            "source": "huggingface",
        },
    ]
    terms = _re.findall(r"[a-z0-9]+", (query or "").lower())
    if not terms:
        return entries
    out = []
    for entry in entries:
        hay = " ".join(str(entry.get(k, "")) for k in ("id", "checkpoint", "filename", "description", "format")).lower()
        if all(t in hay for t in terms):
            out.append(entry)
    return out


def _catalog_downloaded(repo: str, filename: str) -> bool:
    base = Path.home() / ".lmstudio" / "models" / repo / filename
    if base.is_file():
        m = _SHARD_RE.match(filename)
        if not m:
            return True
        group = _shard_group(base)
        return all(p.is_file() for p in group)
    return False


def list_models() -> list[dict]:
    served = _server_model()
    loaded = _loaded_path()
    loaded_context = (served or {}).get("meta", {}).get("n_ctx") if served else None
    models = []
    for path in _gguf_files():
        model_id = _model_id(path)
        is_loaded = bool(served) and loaded == path
        configured = _saved_context(model_id) or configured_context()
        maximum = gguf_header.trained_context_length(str(path))
        models.append({
            "id": model_id,
            "type": "llm",
            "publisher": path.parent.name,
            "state": "loaded" if is_loaded else "not-loaded",
            "size_gb": round(_total_size(path) / 1e9, 2),
            "loaded_context_length": loaded_context if is_loaded and isinstance(loaded_context, int) else None,
            "configured_context_length": configured,
            "max_context_length": maximum,
            "context_editable": True,
            "compatibility_type": "gguf",
            "deletable": True,
            "lan_compatible": False,
        })
    return models


def owns_model(model_id: str) -> bool:
    return isinstance(model_id, str) and model_id.startswith(_ID_PREFIX)


def _write_env(path: Path, context: int) -> None:
    _ENV_FILE.parent.mkdir(parents=True, exist_ok=True)
    _ENV_FILE.write_text(
        f"LLAMACPP_BIN={binary_path()}\n"
        f"LLAMACPP_MODEL={path}\n"
        f"LLAMACPP_CTX={context}\n"
        f"LLAMACPP_PORT={DEFAULT_PORT}\n"
        f"LLAMACPP_NGL={_gpu_layers()}\n"
        f"LD_LIBRARY_PATH={_library_dir()}\n"
    )


def _library_dir() -> str:
    """Release builds ship their shared libraries next to llama-server, so that folder
    must be on the loader path. Empty for system-installed binaries."""
    binary = Path(binary_path()).expanduser()
    if not binary.is_absolute():
        return ""
    return str(binary.resolve().parent)


def _gpu_layers() -> str:
    """Empty (default) lets llama.cpp fit layers to free memory itself. Forcing a count
    such as 99 aborts large models on shared-memory GPUs and can lose the Vulkan device."""
    return (settings_store.get("llamacpp_gpu_layers") or "").strip()


def _systemctl(*args: str, timeout: int = 120) -> str:
    try:
        brokered = backend_broker_client.systemctl_via_broker(
            list(args), SERVICE_NAME, timeout=timeout,
        )
        if brokered is not None:
            return brokered
        result = subprocess.run(
            ["systemctl", "--user", *args, SERVICE_NAME],
            capture_output=True, text=True, timeout=timeout,
        )
    except (subprocess.TimeoutExpired, OSError, backend_broker_client.BackendBrokerError) as exc:
        raise LlamaCppError(f"Could not control {SERVICE_NAME}: {exc}") from exc
    if result.returncode and "is-active" not in args:
        raise LlamaCppError((result.stderr or result.stdout or "systemctl failed").strip())
    return result.stdout


def load_model(model_id: str, context_length: int | None = None) -> None:
    path = _path_for_id(model_id) if owns_model(model_id) else None
    if path is None:
        raise LlamaCppError(f"Unknown llama.cpp model: {model_id}")
    _write_env(path, int(context_length or _saved_context(model_id) or configured_context()))
    _systemctl("restart", timeout=60)
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if _server_model():
            return
        time.sleep(2)
    raise LlamaCppError("llama.cpp did not become ready; inspect llamacpp.service logs.")


def unload_model(model_id: str | None = None) -> None:
    _systemctl("stop", timeout=60)
    if _server_model():
        raise LlamaCppError("llamacpp.service stopped, but the endpoint still serves a model.")


def chat_stream(messages, model, temperature=0.7, max_tokens=None, frequency_penalty=None,
                tools=None, **options):
    payload = {
        "model": request_model_id(),
        "messages": messages,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if max_tokens:
        payload["max_tokens"] = max_tokens
    if frequency_penalty is not None:
        payload["frequency_penalty"] = frequency_penalty
    if tools:
        payload["tools"] = tools
    for key in ("tool_choice", "parallel_tool_calls", "chat_template_kwargs", "enable_thinking",
                "stop", "top_p", "presence_penalty", "seed", "repeat_penalty"):
        if options.get(key) is not None:
            payload[key] = options[key]
    try:
        with requests.post(
            f"{base_url()}/v1/chat/completions", json=payload, stream=True, timeout=(10, 900),
        ) as response:
            if response.status_code >= 400:
                detail = (response.text or "").strip()
                raise LlamaCppError(f"llama.cpp returned HTTP {response.status_code}: {detail[:500]}")
            for line in response.iter_lines(chunk_size=1):
                if line:
                    yield line.decode("utf-8", errors="replace")
    except requests.RequestException as exc:
        raise LlamaCppError(f"llama.cpp chat request failed: {exc}") from exc


def _download_one(url: str, target: Path, filename: str, cancelled=None):
    if target.is_file():
        size = target.stat().st_size
        yield {"file": filename, "percent": 100, "bytes_downloaded": size, "bytes_total": size}
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    try:
        with requests.get(url, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            total = int(response.headers.get("Content-Length") or 0)
            downloaded = 0
            last_percent = -1.0
            with part.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    if cancelled and cancelled():
                        part.unlink(missing_ok=True)
                        return
                    if not chunk:
                        continue
                    output.write(chunk)
                    downloaded += len(chunk)
                    percent = round(downloaded * 100 / total, 1) if total else 0.0
                    if percent != last_percent:
                        last_percent = percent
                        yield {"file": filename, "percent": percent,
                               "bytes_downloaded": downloaded, "bytes_total": total}
        part.replace(target)
    except requests.RequestException as exc:
        part.unlink(missing_ok=True)
        raise LlamaCppError(f"Could not download {filename}: {exc}") from exc
    yield {"file": filename, "percent": 100, "bytes_downloaded": downloaded,
           "bytes_total": total or downloaded}


def download_model(model_id: str, cancelled=None):
    """Download a GGUF from Hugging Face into the LM Studio models folder
    (~/.lmstudio/models/<owner>/<repo>/<file>.gguf), which Hearth scans. `model_id` is
    "<owner>/<repo>::<file>.gguf". If the file is a shard (00001-of-0000N), all shards in
    the set are downloaded. Streams byte-level progress dicts."""
    model_id = (model_id or "").strip()
    # Allow catalog shorthand.
    if model_id == "ggml-org/Qwen4-35B-A3B-GGUF":
        model_id = "ggml-org/Qwen4-35B-A3B-GGUF::Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
    repo, _, filename = model_id.partition("::")
    if not repo or "/" not in repo or not filename.lower().endswith(".gguf") or "/" in filename:
        raise LlamaCppError("Hugging Face downloads need '<owner>/<repo>::<file>.gguf'.")
    base_dir = _model_dirs()[0] if _model_dirs() else (Path.home() / ".lmstudio" / "models")
    # If the default scan root is the HF hub cache, keep downloads in LM Studio layout.
    if base_dir.name == "hub" and base_dir.parent.name == "huggingface":
        base_dir = Path.home() / ".lmstudio" / "models"
    target_dir = base_dir / repo
    filenames = [filename]
    m = _SHARD_RE.match(filename)
    if m:
        base, total = m.group(1), int(m.group(2))
        filenames = [f"{base}-{i:05d}-of-{m.group(2)}.gguf" for i in range(1, total + 1)]
    for name in filenames:
        url = f"https://huggingface.co/{repo}/resolve/main/{name}"
        yield from _download_one(url, target_dir / name, name, cancelled=cancelled)
        if cancelled and cancelled():
            return


def delete_model(model_id: str) -> None:
    path = _path_for_id(model_id) if owns_model(model_id) else None
    if path is None:
        raise LlamaCppError(f"Unknown llama.cpp model: {model_id}")
    if _loaded_path() == path and _server_model():
        raise LlamaCppError("Unload this llama.cpp model before deleting it.")
    if not any(_is_within(path, root) for root in _model_dirs()):
        raise LlamaCppError("Refusing to delete a model outside the configured model folders.")
    for target in _shard_group(path):
        target.unlink()


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False
