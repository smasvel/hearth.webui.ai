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

from hearth.backends import backend_broker_client, gguf_header, gguf_management, gguf_shards
from hearth.core import compute_placement
from hearth.integrations import hf_auth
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
_DEFAULT_CONTEXT = 16384


class LlamaCppError(RuntimeError):
    pass


def base_url() -> str:
    return (settings_store.get("llamacpp_base_url") or _DEFAULT_BASE_URL).rstrip("/")


def configured_context() -> int:
    for key in ("llamacpp_context", "opencode_context_fallback"):
        try:
            raw = settings_store.get(key)
            if raw not in (None, ""):
                parsed = int(str(raw).strip())
                if parsed >= 512:
                    return parsed
        except (TypeError, ValueError):
            continue
    return _DEFAULT_CONTEXT


def load_context_for(model_id: str, *, max_context: int | None = None) -> int:
    ctx = _saved_context(model_id) or configured_context()
    if isinstance(max_context, int) and not isinstance(max_context, bool) and max_context >= 512:
        ctx = min(ctx, max_context)
    return max(512, ctx)


def binary_path() -> str:
    value = settings_store.get("llamacpp_binary") or "llama-server"
    if value == "hearth-mlx":
        return str(Path(__file__).resolve().parents[2] / "hearth-mlx" / "hearth-mlx")
    return value


def uses_mlx() -> bool:
    return Path(binary_path()).name in ("hearth-mlx", "hearth-mlx-api")


def external_mlx() -> bool:
    return binary_path() == "hearth-mlx-api"


def active_runtime() -> str:
    return "hearth-mlx" if uses_mlx() else "llama.cpp"


def set_runtime(runtime: str | None) -> None:
    choice = (runtime or "").strip().lower()
    if not choice:
        return
    if choice in ("hearth-mlx", "hearth_mlx", "mlx"):
        if uses_mlx():
            return
        try:
            res = requests.get(f"{base_url()}/v1/mlx/status", timeout=2)
            target = "hearth-mlx-api" if res.ok else "hearth-mlx"
        except requests.RequestException:
            target = "hearth-mlx"
        settings_store.set("llamacpp_binary", target)
    elif choice in ("llama.cpp", "llamacpp", "llama-server", "llama"):
        if not uses_mlx():
            return
        settings_store.set("llamacpp_binary", "llama-server")
    else:
        raise LlamaCppError(f"Unsupported GGUF runtime: {runtime}")


def _mlx_inventory() -> list[dict]:
    try:
        response = requests.get(f"{base_url()}/v1/models", timeout=4)
        response.raise_for_status()
        entries = response.json().get("data", [])
    except (requests.RequestException, ValueError):
        return []
    models = []
    key = gguf_management.deletion_key()
    for entry in entries:
        if entry.get("owned_by") != "hearth-mlx":
            continue
        mid = _ID_PREFIX + entry["id"]
        models.append({
            **entry, "id": mid, "short_name": entry["id"], "type": "llm", "publisher": "Hearth-MLX",
            "gguf_runtime": "hearth-mlx", "gguf_runtimes": ["hearth-mlx", "llama.cpp"],
            "configured_context_length": _saved_context(mid) or configured_context(),
            "context_editable": True, "compatibility_type": "gguf",
            "deletable": bool(key and entry.get("deletable") and entry.get("delete_challenge")), "lan_compatible": False,
        })
    return models


def _mlx_control(action: str, model_id: str | None, context: int | None = None) -> None:
    try:
        response = requests.post(f"{base_url()}/v1/{action}",
                                 json={"model": model_id, "context_length": context},
                                 timeout=(5, 300))
        if not response.ok:
            raise LlamaCppError(f"Hearth-MLX {action} failed: {response.text[:400]}")
    except requests.RequestException as exc:
        raise LlamaCppError(f"Hearth-MLX {action} failed: {exc}") from exc


def cancel_active(model_id: str | None = None) -> bool:
    if not uses_mlx():
        return False
    try:
        response = requests.post(f"{base_url()}/v1/cancel", json={"model": model_id}, timeout=4)
        return response.ok and bool(response.json().get("cancelled"))
    except (requests.RequestException, ValueError):
        return False


def _model_dirs() -> list[Path]:
    raw = settings_store.get("llamacpp_model_dirs")
    if raw:
        return [Path(os.path.expanduser(part.strip())) for part in raw.split(os.pathsep) if part.strip()]
    return list(_DEFAULT_MODEL_DIRS)


import re as _re

_SHARD_RE = gguf_shards.SHARD_RE


def _is_secondary_shard(path: Path) -> bool:
    return gguf_shards.is_secondary_shard(path.name)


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
    return gguf_shards.local_shard_group(path)


def _total_size(path: Path) -> int:
    size = 0
    for shard in _shard_group(path):
        try:
            size += shard.stat().st_size
        except OSError:
            pass
    if size:
        return size
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _model_id(path: Path) -> str:
    return _ID_PREFIX + gguf_shards.strip_shard_suffix(path.name)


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
    if external_mlx():
        return next((m["id"] for m in _mlx_inventory() if m["state"] == "loaded"), "")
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
            "display_name": "Qwen4-35B-A3B-Q4_K_M",
            "part_count": 3,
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
    if not base.is_file():
        return False
    expected = gguf_shards.local_shard_count(base)
    if expected <= 1:
        return True
    group = _shard_group(base)
    return len(group) == expected and all(p.is_file() for p in group)


def list_models() -> list[dict]:
    if external_mlx():
        return _mlx_inventory()
    served = _server_model()
    loaded = _loaded_path()
    loaded_context = (served or {}).get("meta", {}).get("n_ctx") if served else None
    models = []
    for path in _gguf_files():
        model_id = _model_id(path)
        is_loaded = bool(served) and loaded == path
        configured = _saved_context(model_id) or configured_context()
        maximum = gguf_header.trained_context_length(str(path))
        group = _shard_group(path)
        part_count = max(len(group), gguf_shards.local_shard_count(path))
        entry = {
            "id": model_id,
            "short_name": path.stem,
            "type": "llm",
            "publisher": "Hearth-MLX" if uses_mlx() else path.parent.name,
            "gguf_runtime": active_runtime(),
            "gguf_runtimes": ["hearth-mlx", "llama.cpp"],
            "state": "loaded" if is_loaded else "not-loaded",
            "size_gb": round(_total_size(path) / 1e9, 2),
            "part_count": part_count,
            "loaded_context_length": loaded_context if is_loaded and isinstance(loaded_context, int) else None,
            "configured_context_length": configured,
            "max_context_length": maximum,
            "context_editable": True,
            "compatibility_type": "gguf",
            "deletable": True,
            "lan_compatible": False,
        }
        if part_count > 1:
            entry["part_files"] = [p.name for p in group]
        models.append(entry)
    return models


def owns_model(model_id: str) -> bool:
    return isinstance(model_id, str) and model_id.startswith(_ID_PREFIX)


def _write_env(path: Path, context: int, *, gpu_layers: str | None = None) -> None:
    _ENV_FILE.parent.mkdir(parents=True, exist_ok=True)
    ngl = _gpu_layers(path) if gpu_layers is None else gpu_layers
    alias = gguf_shards.strip_shard_suffix(path.name)
    _ENV_FILE.write_text(
        f"LLAMACPP_BIN={binary_path()}\n"
        f"LLAMACPP_MODEL={path}\n"
        f"LLAMACPP_ALIAS={alias}\n"
        f"LLAMACPP_CTX={context}\n"
        f"LLAMACPP_PORT={DEFAULT_PORT}\n"
        f"LLAMACPP_NGL={ngl}\n"
        f"LD_LIBRARY_PATH={_library_dir()}\n"
    )


def _library_dir() -> str:
    """Release builds ship their shared libraries next to llama-server, so that folder
    must be on the loader path. Empty for system-installed binaries."""
    binary = Path(binary_path()).expanduser()
    if not binary.is_absolute():
        return ""
    return str(binary.resolve().parent)


def _gpu_layers(path: Path | None = None) -> str:
    """Automatically determine GPU layer offload from host hardware, binary capabilities,
    and model weight size (unless an explicit legacy override was saved)."""
    if uses_mlx():
        return "0"
    override = (settings_store.get("llamacpp_gpu_layers") or "").strip()
    if override:
        return override
    size_gb = round(_total_size(path) / 1e9, 2) if path is not None else None
    return compute_placement.llamacpp_gpu_layers(size_gb, binary_path=binary_path())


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


def load_model(model_id: str, context_length: int | None = None, *, runtime: str | None = None) -> None:
    if runtime:
        set_runtime(runtime)
    if external_mlx():
        return _mlx_control("load", model_id, context_length or load_context_for(model_id))
    path = _path_for_id(model_id) if owns_model(model_id) else None
    if path is None:
        raise LlamaCppError(f"Unknown llama.cpp model: {model_id}")
    maximum = gguf_header.trained_context_length(str(path))
    ctx = int(context_length) if isinstance(context_length, int) and not isinstance(context_length, bool) and context_length >= 512 else load_context_for(model_id, max_context=maximum)
    if isinstance(maximum, int) and maximum >= 512:
        ctx = min(ctx, maximum)
    ngl = _gpu_layers(path)
    _write_env(path, ctx, gpu_layers=ngl)
    _systemctl("restart", timeout=60)
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if _server_model():
            return
        if ngl != "0":
            state = _systemctl("is-active", timeout=10).strip()
            if state in ("failed", "inactive"):
                break
        time.sleep(2)
    if ngl != "0":
        # GPU offload failed or crashed; recover automatically on CPU without user action.
        _write_env(path, ctx, gpu_layers="0")
        _systemctl("restart", timeout=60)
        fallback_deadline = time.monotonic() + 300
        while time.monotonic() < fallback_deadline:
            if _server_model():
                return
            time.sleep(2)
    raise LlamaCppError("llama.cpp did not become ready; inspect llamacpp.service logs.")


def unload_model(model_id: str | None = None) -> None:
    if external_mlx():
        return _mlx_control("unload", model_id)
    _systemctl("stop", timeout=60)
    if _server_model():
        raise LlamaCppError("llamacpp.service stopped, but the endpoint still serves a model.")


def chat_stream(messages, model, temperature=0.7, max_tokens=None, frequency_penalty=None,
                tools=None, **options):
    payload = {
        "model": model if external_mlx() else request_model_id(),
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
    if uses_mlx():
        for key in ("top_k", "repetition_penalty", "ngram"):
            if options.get(key) is not None:
                payload[key] = options[key]
    for key in ("tool_choice", "parallel_tool_calls", "chat_template_kwargs", "enable_thinking",
                "stop", "top_p", "presence_penalty", "seed", "repeat_penalty"):
        if options.get(key) is not None:
            payload[key] = options[key]
    try:
        with requests.post(
            f"{base_url()}/v1/chat/completions", json=payload, stream=True, timeout=(10, 900),
        ) as response:
            from hearth.core import chat_jobs
            chat_jobs.register_active_response(response)
            if response.status_code >= 400:
                detail = (response.text or "").strip()
                raise LlamaCppError(f"llama.cpp returned HTTP {response.status_code}: {detail[:500]}")
            for line in response.iter_lines(chunk_size=1):
                if line:
                    yield line.decode("utf-8", errors="replace")
    except requests.RequestException as exc:
        raise LlamaCppError(f"llama.cpp chat request failed: {exc}") from exc


def _download_one(url: str, target: Path, filename: str, cancelled=None,
                  *, file_index: int = 1, total_files: int = 1):
    if target.is_file():
        size = target.stat().st_size
        yield {
            "file": filename, "file_index": file_index, "total_files": total_files,
            "percent": 100, "bytes_downloaded": size, "bytes_total": size,
        }
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    try:
        with requests.get(url, headers=hf_auth.auth_headers(url=url), stream=True, timeout=(15, 120)) as response:
            if response.status_code in (401, 403):
                part.unlink(missing_ok=True)
                raise LlamaCppError(
                    f"Hugging Face denied access to {filename} (HTTP {response.status_code}). "
                    "Add or verify your Hugging Face token in Settings → Backends → Hugging Face "
                    "and accept the model license on huggingface.co."
                )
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
                        yield {
                            "file": filename, "file_index": file_index, "total_files": total_files,
                            "percent": percent, "bytes_downloaded": downloaded, "bytes_total": total,
                        }
        part.replace(target)
    except requests.RequestException as exc:
        part.unlink(missing_ok=True)
        raise LlamaCppError(f"Could not download {filename}: {exc}") from exc
    yield {
        "file": filename, "file_index": file_index, "total_files": total_files,
        "percent": 100, "bytes_downloaded": downloaded, "bytes_total": total or downloaded,
    }


def _resolve_repo_and_file(model_id: str) -> tuple[str, str]:
    """Parse `owner/repo`, HF URL, `owner/repo:quant`, or `owner/repo::path/to/file.gguf`."""
    raw = (model_id or "").strip()
    if raw == "ggml-org/Qwen4-35B-A3B-GGUF":
        return "ggml-org/Qwen4-35B-A3B-GGUF", "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"

    if raw.startswith(("http://", "https://")):
        from urllib.parse import urlsplit
        parsed = urlsplit(raw)
        if parsed.netloc.lower() in ("huggingface.co", "www.huggingface.co", "hf.co"):
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2:
                raw = f"{parts[0]}/{parts[1]}"

    filename = ""
    if "::" in raw:
        repo, _, filename = raw.partition("::")
    elif ":" in raw:
        repo, _, hint = raw.partition(":")
        if hint.lower().endswith(".gguf"):
            filename = hint
        else:
            repo = repo.strip()
            filename = ""
    else:
        repo = raw

    repo = repo.strip()
    filename = filename.strip().lstrip("/")
    if not _re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise LlamaCppError("Provide a Hugging Face repo id ('owner/repo') or 'owner/repo::file.gguf'.")

    if not filename:
        from hearth.backends import lemonade_client as lemonade
        from hearth.core import host_profile
        try:
            picked = lemonade._pick_gguf_file(repo, max_load_gb=host_profile.detect_host_profile().max_load_gb())
        except TypeError:
            picked = lemonade._pick_gguf_file(repo)
        if not picked:
            raise LlamaCppError(f"No downloadable .gguf file found in '{repo}'.")
        filename = picked[0]

    if not filename.lower().endswith(".gguf") or ".." in Path(filename).parts:
        raise LlamaCppError("Download filename must be a safe relative '.gguf' path inside the repository.")
    return repo, filename


def _hf_file_sizes(repo: str, rel_files: list[str]) -> dict[str, int]:
    """Best-effort lookup of expected byte sizes for every shard in a multi-part set."""
    if len(rel_files) <= 1:
        return {}
    wanted = set(rel_files)
    url = f"https://huggingface.co/api/models/{repo}/tree/main"
    try:
        resp = requests.get(
            url,
            params={"recursive": "true"},
            headers=hf_auth.auth_headers(url=url),
            timeout=8,
        )
        resp.raise_for_status()
        sizes = {}
        for item in resp.json():
            if item.get("type") == "file" and item.get("path") in wanted:
                sz = int(item.get("size") or (item.get("lfs") or {}).get("size") or 0)
                if sz > 0:
                    sizes[item["path"]] = sz
        return sizes
    except (requests.RequestException, ValueError, TypeError):
        return {}


def download_model(model_id: str, cancelled=None):
    """Download a GGUF from Hugging Face into the LM Studio models folder
    (~/.lmstudio/models/<owner>/<repo>/...), which Hearth scans. Accepts either a bare
    Hugging Face repo id (`owner/repo`, auto-picking a balanced quantization) or an
    explicit `<owner>/<repo>::<file.gguf>` (including subdirectory paths). If the file
    is a split shard (`-00001-of-0000N.gguf`), all shards in the set are downloaded
    sequentially with aggregate progress across all file parts."""
    repo, rel_path = _resolve_repo_and_file(model_id)
    base_dir = _model_dirs()[0] if _model_dirs() else (Path.home() / ".lmstudio" / "models")
    # If the default scan root is the HF hub cache, keep downloads in LM Studio layout.
    if base_dir.name == "hub" and base_dir.parent.name == "huggingface":
        base_dir = Path.home() / ".lmstudio" / "models"
    target_dir = base_dir / repo

    rel_files = gguf_shards.expand_shard_paths(rel_path)
    total_files = len(rel_files)
    model_name = gguf_shards.strip_shard_suffix(Path(rel_path).name)
    part_names = [Path(f).name for f in rel_files]

    expected_sizes = _hf_file_sizes(repo, rel_files)
    known_total_bytes = sum(expected_sizes.get(f, 0) for f in rel_files) if len(expected_sizes) == total_files else 0
    completed_bytes = 0

    for idx, repo_file in enumerate(rel_files, start=1):
        url = f"https://huggingface.co/{repo}/resolve/main/{repo_file}"
        dest = target_dir / Path(repo_file).name
        last_part_bytes = 0
        for ev in _download_one(
            url, dest, Path(repo_file).name, cancelled=cancelled,
            file_index=idx, total_files=total_files,
        ):
            file_dl = int(ev.get("bytes_downloaded") or 0)
            file_tot = int(ev.get("bytes_total") or expected_sizes.get(repo_file, 0) or 0)
            file_pct = float(ev.get("percent") or 0.0)
            last_part_bytes = max(last_part_bytes, file_dl)

            if total_files > 1:
                if known_total_bytes > 0:
                    agg_dl = completed_bytes + file_dl
                    agg_tot = max(known_total_bytes, agg_dl)
                    agg_pct = round(min(100.0, agg_dl * 100.0 / agg_tot), 1)
                else:
                    agg_dl = completed_bytes + file_dl
                    agg_tot = (completed_bytes + file_tot) if (idx == total_files and file_tot > 0) else 0
                    agg_pct = round(min(100.0, ((idx - 1) + (file_pct / 100.0)) * 100.0 / total_files), 1)
            else:
                agg_dl = file_dl
                agg_tot = file_tot
                agg_pct = file_pct

            yield {
                **ev,
                "model_name": model_name,
                "part_files": part_names,
                "file_index": idx,
                "total_files": total_files,
                "file_percent": file_pct,
                "file_bytes_downloaded": file_dl,
                "file_bytes_total": file_tot,
                "percent": agg_pct,
                "bytes_downloaded": agg_dl,
                "bytes_total": agg_tot,
            }
        completed_bytes += last_part_bytes or expected_sizes.get(repo_file, 0)
        if cancelled and cancelled():
            return


def delete_model(model_id: str) -> None:
    if external_mlx():
        entry = next((m for m in _mlx_inventory() if m["id"] == model_id), None)
        if not entry or not entry["deletable"]:
            raise LlamaCppError("Model unavailable or this Hearth-MLX server does not allow deletion.")
        name = model_id.removeprefix(_ID_PREFIX)
        key = gguf_management.deletion_key()
        if not key:
            raise LlamaCppError("Hearth-MLX deletion authorization unavailable.")
        proof = gguf_management.signature(key, entry["delete_challenge"], name)
        try:
            response = requests.post(f"{base_url()}/v1/delete", json={"model":name},
                                     headers={"X-Hearth-Delete":proof}, timeout=30, allow_redirects=False)
            data = response.json()
            if response.status_code != 200 or data.get("deleted") != name:
                raise LlamaCppError(data.get("error", {}).get("message") or "Hearth-MLX deletion failed.")
        except (requests.RequestException, ValueError) as exc:
            raise LlamaCppError(f"Hearth-MLX deletion failed: {exc}") from exc
        return
    path = _path_for_id(model_id) if owns_model(model_id) else None
    if path is None:
        raise LlamaCppError(f"Unknown GGUF model: {model_id}")
    if _loaded_path() == path and _server_model():
        raise LlamaCppError("Unload this model before deleting it.")
    try:
        gguf_management.delete_files(path, _model_dirs())
    except (OSError, ValueError) as exc:
        raise LlamaCppError(f"Could not delete GGUF model: {exc}") from exc
