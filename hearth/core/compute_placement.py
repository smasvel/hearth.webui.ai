"""Automatic CPU vs GPU compute placement for all local Hearth model backends.

Eliminates manual CPU/GPU or GPU-layer configuration by inspecting the host's
hardware profile (`host_profile.detect_host_profile()`), Linux AMD shared-memory
GTT pools, and each model's weight size, then selecting safe GPU offload or CPU
execution with automatic CPU fallback if a GPU load fails.
"""
from __future__ import annotations

from pathlib import Path
import re

from hearth.core import host_profile

_GPU_ERROR_RE = re.compile(
    r"(?:errordevicelost|vk_error|vk::|outofdevicememory|device\s*lost|"
    r"cuda\s+out\s+of\s+memory|cublas|hip\s+error|rocm|metal|"
    r"out\s+of\s+vram|vram|sigabrt|failed\s+to\s+allocate.*(?:gpu|buffer|vulkan|cuda)|"
    r"exited\s+before\s+becoming\s+healthy|vulkan)",
    re.I,
)


def amd_uma_pool_gb() -> tuple[float | None, float | None]:
    """Return `(vram_gb, gtt_gb)` for a single Linux AMD shared-memory (UMA) GPU, else `(None, None)`."""
    try:
        devices = list(Path("/sys/class/drm").glob("card[0-9]*/device/mem_info_gtt_total"))
        if len(devices) != 1:
            return None, None
        device = devices[0].parent
        gtt = int(devices[0].read_text().strip())
        vram = int((device / "mem_info_vram_total").read_text().strip())
        if 0 < vram < gtt:
            return round(vram / (1024**3), 2), round(gtt / (1024**3), 2)
    except (OSError, ValueError, TypeError):
        pass
    return None, None


def is_gpu_load_error(message: str | None) -> bool:
    """Return True when a backend load error indicates a GPU/Vulkan/VRAM/device-loss failure."""
    return bool(message and _GPU_ERROR_RE.search(str(message)))


def binary_supports_gpu(binary_path: str | None) -> bool:
    """Best-effort check whether a llama-server binary directory includes a GPU backend."""
    if not binary_path:
        return True
    raw = str(binary_path)
    low = raw.lower()
    if "-cpu" in low or "/cpu/" in low:
        # Still allow if GPU shared libs actually sit alongside the binary.
        try:
            parent = Path(raw).expanduser().resolve().parent
            if any(parent.glob("libggml-vulkan*")) or any(parent.glob("libggml-cuda*")) or any(parent.glob("libggml-hip*")) or any(parent.glob("libggml-metal*")):
                return True
        except OSError:
            pass
        return False
    try:
        p = Path(raw).expanduser()
        if p.is_absolute() and p.parent.is_dir():
            libs = [f.name.lower() for f in p.parent.iterdir()]
            has_ggml = any("libggml" in name for name in libs)
            if has_ggml:
                return any(
                    k in name for name in libs
                    for k in ("vulkan", "cuda", "hip", "rocm", "metal", "sycl")
                )
    except OSError:
        pass
    return True


def _has_gpu(host: host_profile.HostProfile) -> bool:
    return bool(
        host.has_cuda
        or host.has_rocm
        or host.has_metal
        or host.gpu_vendor in ("nvidia", "amd", "apple", "intel")
    )


def lmstudio_gpu_offload(
    model_size_gb: float | None,
    *,
    vision: bool = False,
    profile: host_profile.HostProfile | None = None,
    uma_vram_gb: float | None = None,
    uma_gtt_gb: float | None = None,
) -> str:
    """Automatically choose LM Studio `--gpu` placement (`max`, `auto`, ratio, or `off`)."""
    host = profile or host_profile.detect_host_profile()
    if not _has_gpu(host):
        return "off"
    if host.has_metal:
        return "max"

    vram_gb, gtt_gb = (
        (uma_vram_gb, uma_gtt_gb)
        if uma_gtt_gb is not None
        else (amd_uma_pool_gb() if profile is None else (None, None))
    )
    if vram_gb is not None and gtt_gb is not None and 0 < vram_gb < gtt_gb:
        if vision or (isinstance(model_size_gb, (int, float)) and model_size_gb > 14.0):
            return "auto"
        budget_gb = (gtt_gb + vram_gb) * 0.75
        if isinstance(model_size_gb, (int, float)) and model_size_gb > budget_gb > 0:
            ratio = int(100 * budget_gb / model_size_gb) / 100
            return str(ratio) if ratio > 0 else "off"
        return "max"

    # Discrete NVIDIA CUDA or discrete AMD GPU
    if host.vram_gb and isinstance(model_size_gb, (int, float)) and model_size_gb > 0:
        if model_size_gb <= host.vram_gb * 0.80:
            return "max"
        return "auto"
    return "max"


def llamacpp_gpu_layers(
    model_size_gb: float | None,
    *,
    binary_path: str | None = None,
    profile: host_profile.HostProfile | None = None,
    uma_vram_gb: float | None = None,
    uma_gtt_gb: float | None = None,
) -> str:
    """Automatically choose `LLAMACPP_NGL` (`99` full GPU, `''` auto-fit, or `0` CPU)."""
    if not binary_supports_gpu(binary_path):
        return "0"
    host = profile or host_profile.detect_host_profile()
    if not _has_gpu(host):
        return "0"
    if host.has_metal:
        return "99"

    vram_gb, gtt_gb = (
        (uma_vram_gb, uma_gtt_gb)
        if uma_gtt_gb is not None
        else (amd_uma_pool_gb() if profile is None else (None, None))
    )
    if vram_gb is not None and gtt_gb is not None and 0 < vram_gb < gtt_gb:
        pool_gb = gtt_gb + vram_gb
        if isinstance(model_size_gb, (int, float)) and model_size_gb > 0:
            if model_size_gb <= min(14.0, gtt_gb * 0.50):
                return "99"
            if model_size_gb <= pool_gb * 0.75:
                return ""
            return "0"
        return ""

    if host.vram_gb and isinstance(model_size_gb, (int, float)) and model_size_gb > 0:
        return "99" if model_size_gb <= host.vram_gb * 0.80 else ""
    return "99"


def kobold_gpu_layers(
    model_size_gb: float | None,
    *,
    profile: host_profile.HostProfile | None = None,
    uma_vram_gb: float | None = None,
    uma_gtt_gb: float | None = None,
) -> str:
    """Automatically choose `KOBOLD_GPU_LAYERS` (`99`, partial layer count, or `''` for CPU)."""
    host = profile or host_profile.detect_host_profile()
    if not _has_gpu(host):
        return ""
    if host.has_metal:
        return "99"

    vram_gb, gtt_gb = (
        (uma_vram_gb, uma_gtt_gb)
        if uma_gtt_gb is not None
        else (amd_uma_pool_gb() if profile is None else (None, None))
    )
    if vram_gb is not None and gtt_gb is not None and 0 < vram_gb < gtt_gb:
        if isinstance(model_size_gb, (int, float)) and model_size_gb > 0:
            if model_size_gb <= min(14.0, gtt_gb * 0.50):
                return "99"
            if model_size_gb <= (gtt_gb + vram_gb) * 0.75:
                layers = max(8, min(64, int(36 * (gtt_gb * 0.50) / model_size_gb)))
                return str(layers)
            return ""
        return "99"

    if host.vram_gb and isinstance(model_size_gb, (int, float)) and model_size_gb > 0:
        if model_size_gb <= host.vram_gb * 0.80:
            return "99"
        layers = max(8, min(64, int(36 * (host.vram_gb * 0.75) / model_size_gb)))
        return str(layers)
    return "99"
