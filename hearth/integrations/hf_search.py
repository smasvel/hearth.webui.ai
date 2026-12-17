"""Universal Hugging Face model search with OS & hardware-aware Hearth compatibility.

Unlike single-backend GGUF or transformers filters (and avoiding Hugging Face's
comma-separated logical-AND filter pitfall), this module can search *anything* on
Hugging Face — by keyword, author, exact `owner/repo`, or pasted Hugging Face URL —
and evaluates every result against the detected host OS (Linux / macOS / Windows),
CPU architecture (x86_64 / Apple Silicon arm64), GPU/NPU accelerators (NVIDIA CUDA,
AMD ROCm/Vulkan, Apple Metal, Intel, CPU-only, Ryzen AI NPU), and host RAM/VRAM.
"""
from __future__ import annotations

import re
import threading
import time
from urllib.parse import urlsplit

import requests

from hearth.core.host_profile import HostProfile, detect_host_profile
from hearth.integrations import hf_auth

HF_API_MODELS = "https://huggingface.co/api/models"
_EXPAND_FIELDS = (
    "lastModified",
    "likes",
    "downloads",
    "pipeline_tag",
    "tags",
    "gated",
    "private",
    "library_name",
    "safetensors",
    "gguf",
    "config",
)

_TOOL_TEMPLATE_RE = re.compile(
    r"\btools\b|tool_calls?|\[TOOL_CALLS\]|<tool_call>|function_call|tool_use",
    re.I,
)
_NON_CHAT_TOOL_TYPES = {
    "embeddings", "embedding", "feature-extraction", "sentence-similarity",
    "reranking", "rerank", "automatic-speech-recognition", "text-to-speech",
    "text-to-audio", "audio-to-audio", "audio", "transcription", "tts",
    "text-to-image", "image-to-image", "text-to-video", "image-to-video",
    "image", "video", "image-classification", "object-detection",
    "zero-shot-classification", "token-classification", "fill-mask",
    "diffusers", "ocr",
}
_NON_CHAT_NAME_RE = re.compile(
    r"\b(embed|embedding|bge-|e5-|rerank|whisper|kokoro|parakeet|bark|musicgen|flux|sdxl|wan2|anima-turbo|stable-diffusion|mmproj)\b",
    re.I,
)
_TOOL_TAG_NAMES = {
    "tool-calling", "tool_calling", "tool-use", "tool_use",
    "function-calling", "function_calling", "tools", "hermes-tools",
}
_NON_TOOL_LEGACY_RE = re.compile(
    r"\b(tinyllama|gpt2|gpt-2|pythia|opt-\d|bloom-|falcon-7b|llama-?2|phi-?1|phi-?2|gemma-?2)\b",
    re.I,
)
_BASE_ONLY_RE = re.compile(r"(?:^|[-_/])(base|pt|pretrained)(?:$|[-_/.])", re.I)
_INSTRUCT_HINT_RE = re.compile(r"(?:^|[-_/])(instruct|it|chat|coder|code|tool|hermes|distill|mtp)(?:$|[-_/.])", re.I)
_TOOL_FAMILY_RE = re.compile(
    r"(qwen\s*(?:2\.5|3(?:\.\d+)?|4)|qwq|"
    r"llama[-_ ]?(?:3\.[123]|4)|"
    r"mistral|devstral|ministral|mixtral|codestral|magistral|pixtral|"
    r"granite[-_ ]?[34]|"
    r"glm[-_ ]?[45]|"
    r"deepseek[-_ ]?(?:r1|v[34])|"
    r"gemma[-_ ]?[34]|"
    r"nemotron|hermes|functionary|toolace|command[-_ ]?r|gpt[-_ ]?oss|"
    r"kimi|minimax|minicpm|ornith|inkling|bonsai|muse[-_ ]?glimmer|kat[-_ ]?coder|phi[-_ ]?4)",
    re.I,
)


def detect_tool_calling(raw: dict) -> bool | None:
    """Determine tool-calling support from explicit metadata, Jinja chat_template, tags, or family.

    Returns True, False, or None (unknown) when a model has no recognizable metadata.
    """
    if not isinstance(raw, dict):
        return None
    explicit = raw.get("supports_tool_calling")
    if isinstance(explicit, bool):
        return explicit

    model_id = str(raw.get("id") or raw.get("checkpoint") or raw.get("name") or "")
    pipeline = str(raw.get("pipeline_tag") or "").lower().strip()
    mtype = str(raw.get("type") or "").lower().strip()
    lib = str(raw.get("library_name") or "").lower().strip()
    labels = [str(x).lower().strip() for x in (raw.get("labels") or []) if isinstance(x, str)]
    tags = [str(x).lower().strip() for x in (raw.get("tags") or []) if isinstance(x, str)]
    all_tags = set(labels) | set(tags)

    # 1. Non-chat models (embeddings, speech, TTS, image/video, rerankers) never support tool calling.
    gguf_meta = raw.get("gguf") if isinstance(raw.get("gguf"), dict) else {}
    if (
        pipeline in _NON_CHAT_TOOL_TYPES
        or mtype in _NON_CHAT_TOOL_TYPES
        or lib == "diffusers"
        or bool(all_tags & _NON_CHAT_TOOL_TYPES)
        or gguf_meta.get("pooling_type") is not None
        or _NON_CHAT_NAME_RE.search(model_id)
    ):
        return False

    # 2. Authoritative Jinja chat_template from HF GGUF or tokenizer_config metadata.
    cfg_meta = raw.get("config") if isinstance(raw.get("config"), dict) else {}
    tok_cfg = cfg_meta.get("tokenizer_config") if isinstance(cfg_meta.get("tokenizer_config"), dict) else {}
    template = raw.get("chat_template") or gguf_meta.get("chat_template") or tok_cfg.get("chat_template")
    if isinstance(template, list):
        template = " ".join(str(item) for item in template)
    if isinstance(template, str) and template.strip():
        return bool(_TOOL_TEMPLATE_RE.search(template))

    # 3. Explicit tool-calling labels or HF tags.
    if all_tags & _TOOL_TAG_NAMES:
        return True

    # 4. Known non-tool legacy or pretrained base-only models.
    if _NON_TOOL_LEGACY_RE.search(model_id):
        return False
    if _BASE_ONLY_RE.search(model_id) and not _INSTRUCT_HINT_RE.search(model_id):
        return False

    # 5. Modern chat/instruct model families with native tool-calling templates.
    if _TOOL_FAMILY_RE.search(model_id):
        if re.search(r"gemma[-_ ]?[34]", model_id, re.I) and not (
            _INSTRUCT_HINT_RE.search(model_id) or "flm" in model_id.lower() or "conversational" in all_tags
        ):
            return None
        return True

    return None
_VALID_SORTS = {
    "downloads": "downloads",
    "likes": "likes",
    "lastModified": "lastModified",
    "recent": "lastModified",
    "trending": "trendingScore",
    "trendingScore": "trendingScore",
}
_VALID_FORMATS = ("all", "gguf", "safetensors", "mlx")
_CACHE: dict[tuple, tuple[float, list[dict]]] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_TTL = 60.0

_BACKEND_DISPLAY = {
    "llamacpp": "llama.cpp",
    "lemonade": "Ryzen AI / Lemonade",
    "lmstudio": "LM Studio",
    "kobold": "KoboldCPP",
    "vllm": "vLLM",
}

_MULTIMODAL_PIPELINES = {
    "image-text-to-text",
    "visual-question-answering",
    "image-to-text",
    "audio-text-to-text",
    "video-text-to-text",
    "any-to-any",
}
_DIFFUSERS_PIPELINES = {
    "text-to-image",
    "image-to-image",
    "text-to-video",
    "image-to-video",
    "unconditional-image-generation",
}
_AUDIO_PIPELINES = {
    "automatic-speech-recognition",
    "text-to-speech",
    "text-to-audio",
    "audio-classification",
    "audio-to-audio",
}
_EMBEDDING_PIPELINES = {
    "feature-extraction",
    "sentence-similarity",
}
_GPU_ONLY_QUANT_TAGS = {
    "awq", "gptq", "fp8", "exl2", "bitsandbytes", "bnb", "marlin", "nvfp4", "mxfp4",
}


class HFSearchError(RuntimeError):
    pass


def parse_hf_query(raw: str) -> tuple[str, str | None]:
    """Return `(search_text, exact_repo_id)` from free text, `owner/repo`, or an HF URL."""
    text = (raw or "").strip()
    if not text:
        return "", None

    if text.startswith(("http://", "https://")):
        parsed = urlsplit(text)
        if parsed.netloc.lower() in ("huggingface.co", "www.huggingface.co", "hf.co"):
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2 and parts[0] not in ("models", "datasets", "spaces", "docs"):
                repo = f"{parts[0]}/{parts[1]}"
                if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
                    return repo, repo

    repo_part = text.split("::", 1)[0].split(":", 1)[0].strip()
    if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo_part):
        return repo_part, repo_part

    return text, None


def _extract_param_billions(raw: dict) -> float | None:
    gguf_meta = raw.get("gguf") if isinstance(raw.get("gguf"), dict) else None
    if gguf_meta and isinstance(gguf_meta.get("total"), (int, float)) and gguf_meta["total"] > 0:
        return round(float(gguf_meta["total"]) / 1e9, 2)
    st_meta = raw.get("safetensors") if isinstance(raw.get("safetensors"), dict) else None
    if st_meta and isinstance(st_meta.get("total"), (int, float)) and st_meta["total"] > 0:
        return round(float(st_meta["total"]) / 1e9, 2)
    return None


def _extract_context_length(raw: dict) -> int | None:
    gguf_meta = raw.get("gguf") if isinstance(raw.get("gguf"), dict) else None
    if gguf_meta:
        ctx = gguf_meta.get("context_length")
        if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx > 0:
            return ctx
    return None


def _estimate_safetensors_gb(raw: dict) -> float | None:
    st_meta = raw.get("safetensors") if isinstance(raw.get("safetensors"), dict) else None
    if not st_meta or not isinstance(st_meta.get("parameters"), dict):
        return None
    bytes_per_dtype = {
        "F64": 8, "I64": 8,
        "F32": 4, "I32": 4, "U32": 4,
        "BF16": 2, "F16": 2, "I16": 2, "U16": 2,
        "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "Q4": 0.5,
    }
    total_bytes = 0.0
    for dtype, count in st_meta["parameters"].items():
        if isinstance(count, (int, float)) and count > 0:
            total_bytes += float(count) * bytes_per_dtype.get(str(dtype).upper(), 2.0)
    if total_bytes <= 0:
        return None
    return round(total_bytes / (1024**3), 1)


def clear_cache() -> None:
    """Clear cached HF search responses (e.g. after updating Hugging Face credentials)."""
    with _CACHE_LOCK:
        _CACHE.clear()


def assess_compatibility(
    raw: dict,
    profile: HostProfile | None = None,
    *,
    has_hf_token: bool | None = None,
) -> dict:
    """Classify a raw Hugging Face API model dict against the installed host OS & hardware."""
    host = profile or detect_host_profile()
    authed = hf_auth.has_token() if has_hf_token is None else bool(has_hf_token)
    repo_id = str(raw.get("id") or "")
    tags = [str(t) for t in (raw.get("tags") or []) if isinstance(t, str)]
    tags_lower = {t.lower() for t in tags}
    lib = str(raw.get("library_name") or "").lower()
    pipeline = str(raw.get("pipeline_tag") or "").lower()
    gated = bool(raw.get("gated"))
    private = bool(raw.get("private"))

    gguf_meta = raw.get("gguf") if isinstance(raw.get("gguf"), dict) else None
    st_meta = raw.get("safetensors") if isinstance(raw.get("safetensors"), dict) else None

    has_gguf = bool(gguf_meta) or "gguf" in tags_lower or lib == "gguf" or repo_id.lower().endswith("-gguf")
    is_mlx = "mlx" in tags_lower or lib == "mlx" or repo_id.lower().startswith("mlx-community/")
    is_diffusers = "diffusers" in tags_lower or lib == "diffusers" or pipeline in _DIFFUSERS_PIPELINES
    is_audio = pipeline in _AUDIO_PIPELINES
    is_onnx = ("onnx" in tags_lower or lib == "onnx") and not has_gguf
    is_embedding = pipeline in _EMBEDDING_PIPELINES
    has_safetensors = (bool(st_meta) or "safetensors" in tags_lower) and not is_mlx
    is_transformers = lib == "transformers" or "transformers" in tags_lower
    is_multimodal = pipeline in _MULTIMODAL_PIPELINES or bool(tags_lower & {"image-text-to-text", "visual-question-answering"})
    is_gpu_quant = bool(tags_lower & _GPU_ONLY_QUANT_TAGS)

    def _unsupported(fmt: str, reason: str) -> dict:
        return {
            "supported": False,
            "support_status": "unsupported",
            "supported_backends": [],
            "default_backend": None,
            "format": fmt,
            "support_reason": reason,
        }

    if private and not authed:
        return _unsupported(
            "Private",
            "Private Hugging Face repository — add a Hugging Face access token in Settings or Downloads.",
        )
    if gated and not authed:
        return _unsupported(
            "Gated",
            "Gated repository — add a Hugging Face access token in Settings or Downloads and accept the license on huggingface.co.",
        )

    def _with_auth_note(res: dict) -> dict:
        if (gated or private) and authed and res.get("supported"):
            kind = "Private" if private else "Gated"
            res = dict(res)
            res["requires_hf_auth"] = True
            res["support_reason"] = (
                f"{res['support_reason']} ({kind} repo — uses your stored Hugging Face token.)"
            )
        return res

    if has_gguf:
        backends = list(host.gguf_backends)
        names = ", ".join(_BACKEND_DISPLAY[b] for b in backends if b in _BACKEND_DISPLAY)
        return _with_auth_note({
            "supported": True,
            "support_status": "supported",
            "supported_backends": backends,
            "default_backend": backends[0],
            "format": "GGUF",
            "support_reason": f"Supported GGUF model on {host.os_label} ({host.gpu_label}) — ready for {names}.",
        })

    if is_mlx:
        if host.supports_mlx:
            return _with_auth_note({
                "supported": True,
                "support_status": "supported",
                "supported_backends": ["lmstudio"],
                "default_backend": "lmstudio",
                "format": "MLX",
                "support_reason": f"Supported MLX model on {host.os_label} ({host.gpu_label}) — ready for LM Studio.",
            })
        return _unsupported(
            "MLX",
            f"MLX format requires Apple Silicon macOS — not supported on {host.os_label} ({host.arch}). Search for a GGUF version instead.",
        )

    if is_diffusers:
        return _unsupported("Diffusers", f"Diffusers / {pipeline or 'media'} repo — not supported for direct download here.")
    if is_audio:
        return _unsupported(pipeline, f"Audio model ({pipeline}) — use Lemonade's built-in catalog for supported voice models.")
    if is_onnx:
        return _unsupported("ONNX", f"ONNX-only repo — not supported by Hearth's local downloaders on {host.os_label}.")
    if is_embedding:
        return _unsupported("Embeddings", "Non-GGUF embedding repo — search for a GGUF version or use Lemonade's catalog.")

    if (has_safetensors or is_transformers) and pipeline in ("text-generation", "", *_MULTIMODAL_PIPELINES):
        est_gb = _estimate_safetensors_gb(raw)
        if not host.supports_vllm:
            alt = "GGUF or MLX" if host.supports_mlx else "GGUF"
            return _unsupported(
                "Safetensors",
                f"Safetensors repos require vLLM (Linux-only) — not supported natively on {host.os_label} ({host.arch}). Search for a {alt} version instead.",
            )

        # Linux with GPU-accelerated vLLM (NVIDIA CUDA or ROCm)
        if host.vllm_gpu:
            if "exl2" in tags_lower and not host.has_cuda:
                return _unsupported(
                    "EXL2",
                    f"EXL2 quantization requires NVIDIA CUDA — not supported on {host.os_label} ({host.gpu_label}).",
                )
            if is_gpu_quant and not host.has_cuda and not host.has_rocm:
                return _unsupported(
                    "GPU quantized",
                    f"GPU-only quantized weights require CUDA/ROCm — not supported on {host.os_label} ({host.gpu_label}).",
                )
            vllm_max = host.vllm_max_load_gb()
            if est_gb is not None and vllm_max > 0 and est_gb > vllm_max:
                return _unsupported(
                    "Safetensors",
                    f"Model size (~{est_gb:.1f} GB) exceeds this device's vLLM GPU max loading limit ({vllm_max:.1f} GB). Search for a smaller or GGUF quantized version.",
                )
            kind = "multimodal safetensors" if is_multimodal else ("GPU-quantized" if is_gpu_quant else "safetensors")
            return _with_auth_note({
                "supported": True,
                "support_status": "supported",
                "supported_backends": ["vllm"],
                "default_backend": "vllm",
                "format": "Safetensors",
                "support_reason": f"Supported {kind} model on {host.os_label} ({host.gpu_label}) via vLLM.",
            })

        # Linux CPU-only vLLM (AMD iGPU without ROCm, Intel GPU, or CPU-only)
        if is_multimodal:
            return _unsupported(
                "Safetensors (multimodal)",
                f"Multimodal safetensors repo — vLLM runs CPU-only (text-only) on this {host.os_label} ({host.gpu_label}) host. Search with 'GGUF' for a compatible build.",
            )
        if is_gpu_quant:
            return _unsupported(
                "GPU quantized",
                f"GPU-only quantized weights (AWQ/GPTQ/FP8/EXL2) require NVIDIA CUDA — not supported on {host.os_label} ({host.gpu_label}). Search for a GGUF version instead.",
            )
        if est_gb is not None and host.ram_gb > 0:
            cap = host.vllm_max_load_gb()
            if est_gb > cap:
                return _unsupported(
                    "Safetensors",
                    f"Model size (~{est_gb:.1f} GB) exceeds this device's vLLM CPU max loading limit ({cap:.1f} GB, 65% RAM cap). Search for a smaller or GGUF quantized version.",
                )
        return _with_auth_note({
            "supported": True,
            "support_status": "supported",
            "supported_backends": ["vllm"],
            "default_backend": "vllm",
            "format": "Safetensors",
            "support_reason": f"Supported text-generation safetensors repo for vLLM CPU on {host.os_label} ({host.ram_gb} GB RAM). Check for a GGUF version for faster local decode.",
        })

    supported_desc = "GGUF and MLX models" if host.supports_mlx else (
        "GGUF models and Linux vLLM safetensors" if host.supports_vllm else "GGUF models"
    )
    return _unsupported(
        lib or pipeline or "Unknown",
        f"Unsupported task/format ({pipeline or lib or 'unknown'}) on {host.os_label} ({host.gpu_label}) — Hearth runs {supported_desc} here.",
    )


def apply_host_size_limits(results: list[dict], profile: HostProfile | None = None) -> list[dict]:
    """Compare each GGUF model against the max loading size this device can support."""
    host = profile or detect_host_profile()
    max_load = host.max_load_gb()
    comfortable_load = host.comfortable_load_gb()
    if max_load <= 0:
        return results
    for r in results:
        if not r.get("supported"):
            continue
        size_gb = r.get("size_gb")
        if not isinstance(size_gb, (int, float)) or size_gb <= 0:
            continue
        fmt = r.get("format")
        if fmt in ("GGUF", "MLX"):
            is_disk_streamed = "lookatmyquant" in str(r.get("id") or "").casefold()
            r["max_load_gb"] = max_load
            if size_gb > max_load and not is_disk_streamed:
                r["supported"] = False
                r["support_status"] = "unsupported"
                r["supported_backends"] = []
                r["default_backend"] = None
                r["support_reason"] = (
                    f"{fmt} size ({size_gb:.1f} GB) exceeds this device's max loading size "
                    f"({max_load:.1f} GB on {host.os_label}, {host.gpu_label})."
                )
                r["compatibility"] = r["support_reason"]
            elif size_gb > comfortable_load:
                r["support_reason"] = (
                    f"{r.get('support_reason', f'Supported {fmt} model.')} "
                    f"(Tight fit: {size_gb:.1f} GB uses mmap/swap within {max_load:.1f} GB max loading size.)"
                )
    return results


def _fetch_exact_repo(repo_id: str) -> dict | None:
    url = f"{HF_API_MODELS}/{repo_id}"
    try:
        resp = requests.get(
            url,
            params={"expand[]": list(_EXPAND_FIELDS)},
            headers=hf_auth.auth_headers(url=url),
            timeout=10,
        )
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, dict) and data.get("id") else None
    except requests.RequestException:
        return None


def _format_entry(raw: dict, host: HostProfile) -> dict:
    repo_id = str(raw.get("id") or "")
    compat = assess_compatibility(raw, profile=host)
    params_b = _extract_param_billions(raw)
    ctx = _extract_context_length(raw)
    size_gb = None if compat["format"] == "GGUF" else _estimate_safetensors_gb(raw)
    default_backend = compat["default_backend"] or "huggingface"
    backend_labels = [_BACKEND_DISPLAY[b] for b in compat["supported_backends"] if b in _BACKEND_DISPLAY]
    return {
        "id": repo_id,
        "checkpoint": repo_id,
        "source": "huggingface",
        "source_url": f"https://huggingface.co/{repo_id}",
        "backend": default_backend,
        "backend_label": " / ".join(backend_labels) if backend_labels else "Hugging Face",
        "supported": compat["supported"],
        "support_status": compat["support_status"],
        "supported_backends": compat["supported_backends"],
        "supported_backend_labels": {b: _BACKEND_DISPLAY[b] for b in compat["supported_backends"]},
        "default_backend": compat["default_backend"],
        "support_reason": compat["support_reason"],
        "format": compat["format"],
        "compatibility": compat["support_reason"],
        "size_gb": size_gb,
        "parameter_count_billions": params_b,
        "max_context_length": ctx,
        "pipeline_tag": raw.get("pipeline_tag"),
        "library_name": raw.get("library_name"),
        "gated": bool(raw.get("gated")),
        "last_modified": raw.get("lastModified"),
        "likes": raw.get("likes"),
        "downloads": raw.get("downloads"),
        "tags": raw.get("tags") or [],
        "labels": [raw.get("pipeline_tag")] if raw.get("pipeline_tag") else [],
        "downloaded": False,
        "suggested": False,
        "supports_tool_calling": detect_tool_calling(raw),
        "download_query": repo_id,
    }


def search_any(
    query: str,
    *,
    sort: str = "downloads",
    limit: int = 30,
    format_filter: str = "all",
    supported_only: bool = False,
    profile: HostProfile | None = None,
) -> list[dict]:
    """Search any public Hugging Face models and return normalized cards with host-aware support flags."""
    host = profile or detect_host_profile()
    sort_param = _VALID_SORTS.get(sort or "downloads", "downloads")
    fmt = format_filter if format_filter in _VALID_FORMATS else "all"
    limit = max(1, min(int(limit or 30), 60))
    search_text, exact_repo = parse_hf_query(query)

    authed = hf_auth.has_token()
    cache_key = (search_text.casefold(), exact_repo or "", sort_param, fmt, limit, host.summary, authed)
    now = time.monotonic()
    with _CACHE_LOCK:
        cached = _CACHE.get(cache_key)
        if cached and cached[0] + _CACHE_TTL > now:
            rows = [dict(r) for r in cached[1]]
            return [r for r in rows if r["supported"]] if supported_only else rows

    params: dict = {
        "limit": limit,
        "sort": sort_param,
        "direction": -1,
        "expand[]": list(_EXPAND_FIELDS),
    }
    if search_text:
        params["search"] = search_text
    if fmt in ("gguf", "safetensors", "mlx"):
        params["filter"] = fmt

    try:
        resp = requests.get(
            HF_API_MODELS,
            params=params,
            headers=hf_auth.auth_headers(url=HF_API_MODELS),
            timeout=12,
        )
        resp.raise_for_status()
        raw_items = [item for item in resp.json() if isinstance(item, dict) and item.get("id")]
    except requests.RequestException as exc:
        raise HFSearchError(f"Hugging Face search failed: {exc}") from exc

    if exact_repo:
        exact_item = _fetch_exact_repo(exact_repo)
        if exact_item:
            raw_items = [exact_item] + [m for m in raw_items if m.get("id", "").casefold() != exact_repo.casefold()]

    seen: set[str] = set()
    entries: list[dict] = []
    for raw in raw_items:
        rid = str(raw.get("id") or "")
        key = rid.casefold()
        if not rid or key in seen:
            continue
        seen.add(key)
        entries.append(_format_entry(raw, host))

    with _CACHE_LOCK:
        _CACHE[cache_key] = (now, [dict(e) for e in entries])
        while len(_CACHE) > 64:
            _CACHE.pop(next(iter(_CACHE)))

    return [r for r in entries if r["supported"]] if supported_only else entries
