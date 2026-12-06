"""Canonical short model names and `short model name - backend` dropdown labels.

Used across every Hearth model dropdown (Chat, Settings, Model Tests, Agents),
OpenCode configs, and persisted in PostgreSQL (`model_display_names`) so every
page displays consistent, readable model labels while keeping exact backend IDs
as form/API values.
"""
from __future__ import annotations

import re

from hearth.backends import gguf_shards

BACKEND_LABELS: dict[str, str] = {
    "llamacpp": "llama.cpp",
    "lmstudio": "LM Studio",
    "lemonade": "Lemonade",
    "vllm": "vLLM",
    "kobold": "KoboldCPP",
    "fastflowlm": "FastFlowLM",
    "hearth_npu": "Hearth-NPU",
    "q38rocm": "q38rocm",
    "opencode": "opencode.ai",
    "wan22": "Wan 2.2",
}

_BACKEND_PREFIXES = (
    "llamacpp/",
    "koboldcpp/",
    "flm/",
    "hearth-npu/",
    "opencode/",
    "user.",
)

# Trailing parenthetical suffixes added by OpenCode / provider display strings, e.g.
# "DeepSeek V4 Pro (opencode.ai)" or "Qwen4-35B-A3B (llama.cpp, LAN)".
_TRAILING_PAREN_RE = re.compile(
    r"\s*\((?:opencode\.ai|llama\.cpp|lm studio|ryzen ai(?:\s+npu)?|lemonade|vllm|koboldcpp|fastflowlm|hearth-npu|q38rocm|local[^)]*|[^)]*,\s*(?:lan|tailscale|local))\)\s*$",
    re.I,
)

_TRAILING_BACKEND_RE = re.compile(
    r"\s+-\s+(?:opencode\.ai|llama\.cpp|lm studio|ryzen ai(?:\s+npu)?|lemonade|vllm|koboldcpp|fastflowlm|hearth-npu|q38rocm|wan 2\.2)\s*$",
    re.I,
)

# Verbose publisher/marketing noise that makes dropdown entries unreadable.
_VENDOR_PREFIX_RE = re.compile(
    r"^(?:phillylabs|esatapedico|mradermacher|bartowski|unsloth|ggml-org|lmstudio-community|mlx-community|meta-llama|mistralai|nvidia|google|qwen|deepseek-ai)[-_]",
    re.I,
)
_BLOAT_SUFFIX_RE = re.compile(
    r"(?:[-_](?:abliterated|uncensored|philadelphia[-_]?class|heretic[-_]?satellite|heretic|gguf|flm|imatrix))+$",
    re.I,
)
_INLINE_BLOAT_RE = re.compile(
    r"[-_](?:abliterated|uncensored|philadelphia[-_]?class|heretic[-_]?satellite)(?=[-_]|$)",
    re.I,
)


def backend_label(backend: str | None) -> str:
    key = (backend or "").strip().lower()
    return BACKEND_LABELS.get(key) or (backend or "unknown")


def short_model_name(
    model_id: str,
    raw_name: str | None = None,
    backend: str | None = None,
) -> str:
    """Return a concise, human-readable model name without org/backend/shard/marketing bloat."""
    candidate = (raw_name or "").strip()
    if candidate:
        candidate = _TRAILING_PAREN_RE.sub("", candidate).strip()
        candidate = _TRAILING_BACKEND_RE.sub("", candidate).strip()
    if not candidate:
        candidate = (model_id or "").strip()
    if not candidate:
        return ""

    # Strip known backend prefixes (possibly repeated).
    changed = True
    while changed:
        changed = False
        low = candidate.lower()
        for prefix in _BACKEND_PREFIXES:
            if low.startswith(prefix):
                candidate = candidate[len(prefix):]
                changed = True
                break

    # If still path-shaped (`owner/repo` or `owner/repo::file.gguf`), take the model leaf.
    if "::" in candidate:
        candidate = candidate.split("::", 1)[1]
    if "/" in candidate:
        candidate = candidate.rsplit("/", 1)[1]

    # Strip split-GGUF shard counters and `.gguf` file extension.
    candidate = gguf_shards.strip_shard_suffix(candidate)

    # Strip noisy publisher prefix if it doesn't leave an empty name.
    stripped_vendor = _VENDOR_PREFIX_RE.sub("", candidate).strip("-_ ")
    if len(stripped_vendor) >= 4:
        candidate = stripped_vendor

    # Strip verbose marketing/format suffixes while preserving size & quant identifiers.
    cleaned = _INLINE_BLOAT_RE.sub("", candidate)
    cleaned = _BLOAT_SUFFIX_RE.sub("", cleaned).strip("-_ ")
    cleaned = re.sub(r"[-_]{2,}", "-", cleaned)
    if len(cleaned) >= 3:
        candidate = cleaned

    # Keep dropdown labels compact if a repo name is still unusually long.
    if len(candidate) > 40:
        candidate = candidate[:39].rstrip("-_ ") + "…"
    return candidate


def dropdown_label(
    model_id: str,
    backend: str | None,
    raw_name: str | None = None,
) -> str:
    """Return the standardized `<short model name> - <backend>` dropdown label."""
    short = short_model_name(model_id, raw_name=raw_name, backend=backend)
    be = backend_label(backend)
    if not short:
        return be
    if not backend:
        return short
    return f"{short} - {be}"
