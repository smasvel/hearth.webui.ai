"""Detect the local host's OS, CPU architecture, GPU/NPU accelerators, and memory.

Used by Hugging Face search compatibility assessment and the Downloads page so
"Supported" vs "Not supported" reflects the actual machine Hearth is installed on
(Linux vs macOS vs Windows, NVIDIA CUDA vs AMD ROCm/Vulkan vs Apple Silicon Metal
vs CPU-only, Ryzen AI NPU, and available RAM/VRAM).
"""
from __future__ import annotations

import functools
import glob
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass

import psutil


@dataclass(frozen=True)
class HostProfile:
    os_name: str           # "linux", "macos", "windows"
    os_label: str          # "Linux", "macOS", "Windows"
    arch: str              # normalized, e.g. "x86_64", "arm64"
    gpu_vendor: str        # "nvidia", "amd", "apple", "intel", "none"
    gpu_label: str         # human-readable accelerator description
    has_cuda: bool
    has_rocm: bool
    has_metal: bool
    has_npu: bool
    ram_gb: float
    vram_gb: float | None
    swap_gb: float
    supports_mlx: bool
    supports_vllm: bool
    vllm_gpu: bool
    gguf_backends: tuple[str, ...]
    summary: str

    def comfortable_load_gb(self) -> float:
        """Memory pool in RAM + dedicated VRAM (excluding swap)."""
        dedicated_vram = 0.0 if self.has_metal else (self.vram_gb or 0.0)
        return round(max(1.0, self.ram_gb + dedicated_vram), 1)

    def max_load_gb(self) -> float:
        """Maximum GGUF model loading size this device can support (RAM + dedicated VRAM + swap)."""
        dedicated_vram = 0.0 if self.has_metal else (self.vram_gb or 0.0)
        return round(max(1.0, self.ram_gb + dedicated_vram + max(0.0, self.swap_gb)), 1)

    def usable_memory_gb(self) -> float:
        """Alias for max_load_gb() — maximum model loading size this host can support."""
        return self.max_load_gb()

    def vllm_max_load_gb(self) -> float:
        """Maximum safetensors loading size supported by vLLM on this host."""
        if self.vllm_gpu and self.vram_gb and self.vram_gb > 0:
            return round(self.vram_gb * 0.90, 1)
        return round(self.ram_gb * 0.65, 1)

    def vllm_cpu_ram_cap_gb(self) -> float:
        """Safe safetensors memory cap when vLLM runs on CPU (65% of host RAM)."""
        return round(self.ram_gb * 0.65, 1)

    def _gguf_accel_label(self) -> str:
        if self.has_metal:
            return "Apple Silicon Metal"
        if self.has_cuda:
            return "NVIDIA CUDA"
        if self.has_rocm:
            return "AMD ROCm / Vulkan"
        if self.gpu_vendor == "amd":
            return "AMD Vulkan"
        if self.gpu_vendor == "intel":
            return "Intel Vulkan / CPU"
        return "CPU"

    def backend_compatibility(self) -> dict[str, dict]:
        """Return per-backend and capability support info for this detected host."""
        accel = self._gguf_accel_label()
        cpu_cap = self.vllm_cpu_ram_cap_gb()

        # vLLM
        if self.supports_vllm:
            if self.has_cuda:
                vllm_mode = "NVIDIA CUDA GPU"
                vllm_reason = f"Supported on Linux with {self.gpu_label} (safetensors, multimodal, AWQ/GPTQ/FP8)."
            elif self.has_rocm:
                vllm_mode = "AMD ROCm GPU"
                vllm_reason = f"Supported on Linux with {self.gpu_label} (safetensors and multimodal)."
            else:
                vllm_mode = f"CPU-only (≤ {cpu_cap:.1f} GB)"
                vllm_reason = (
                    f"Supported in CPU-only text mode on Linux ({self.ram_gb:.1f} GB RAM; "
                    f"safetensors repos over {cpu_cap:.1f} GB, multimodal, and CUDA-only quants are not supported)."
                )
        else:
            vllm_mode = "Linux only"
            vllm_reason = (
                f"vLLM requires Linux — not supported natively on {self.os_label}. "
                f"Use {'llama.cpp or LM Studio (GGUF / MLX)' if self.supports_mlx else 'llama.cpp, LM Studio, or KoboldCPP (GGUF)'} instead."
            )

        # Lemonade
        lemonade_ok = self.os_name in ("linux", "windows")
        if lemonade_ok:
            lemonade_mode = "Ryzen AI NPU + Vulkan" if self.has_npu else f"GGUF ({accel})"
            lemonade_reason = (
                f"Supported on {self.os_label} with Ryzen AI NPU and {accel} acceleration."
                if self.has_npu
                else f"Supported on {self.os_label} ({accel})."
            )
        else:
            lemonade_mode = "Linux / Windows only"
            lemonade_reason = (
                f"Ryzen AI / Lemonade is available on Linux and Windows — not supported on {self.os_label}. "
                "Use llama.cpp or LM Studio instead."
            )

        # FastFlowLM (NPU)
        npu_ok = self.os_name in ("linux", "windows") and self.has_npu
        if npu_ok:
            npu_mode = "AMD Ryzen AI NPU"
            npu_reason = f"Supported on {self.os_label} — AMD Ryzen AI NPU hardware detected."
        elif self.os_name == "macos":
            npu_mode = "Requires Ryzen AI NPU"
            npu_reason = "FastFlowLM requires an AMD Ryzen AI NPU on Linux or Windows — not supported on macOS."
        else:
            npu_mode = "No Ryzen AI NPU"
            npu_reason = f"No AMD Ryzen AI NPU detected on this {self.os_label} host — FastFlowLM requires Ryzen AI XDNA NPU hardware."

        # q38rocm
        q38_ok = self.os_name == "linux" and self.gpu_vendor == "amd"
        if q38_ok:
            q38_mode = "AMD ROCm / RADV Vulkan" if self.has_rocm else "AMD RADV Vulkan"
            q38_reason = f"Supported on Linux with {self.gpu_label}."
        else:
            q38_mode = "Linux AMD Radeon only"
            q38_reason = f"q38rocm targets Linux with an AMD Radeon GPU — not supported on {self.os_label} ({self.gpu_label})."

        # MLX
        if self.supports_mlx:
            mlx_mode = "Apple Silicon Metal"
            mlx_reason = "Supported on Apple Silicon macOS — downloads via LM Studio (--mlx)."
        else:
            mlx_mode = "Apple Silicon macOS only"
            mlx_reason = f"MLX requires Apple Silicon macOS — not supported on {self.os_label} ({self.arch})."

        # Local video generation
        if self.has_cuda and (self.vram_gb is None or self.vram_gb >= 12.0):
            video_ok = True
            video_mode = "NVIDIA CUDA (≥12 GB VRAM)"
            video_reason = f"Hardware-capable on {self.os_label} ({self.gpu_label}). Hearth never sends video prompts to an external service."
        elif self.supports_mlx and self.ram_gb >= 32.0:
            video_ok = True
            video_mode = "Apple Silicon (≥32 GB)"
            video_reason = f"Hardware-capable on Apple Silicon unified memory ({self.ram_gb:.1f} GB RAM). Hearth never sends video prompts to an external service."
        else:
            video_ok = False
            if self.has_cuda and self.vram_gb is not None:
                video_mode = f"Needs ≥12 GB VRAM ({self.vram_gb:.1f} GB)"
                video_reason = (
                    f"Local video generation requires at least 12 GB NVIDIA VRAM (detected {self.vram_gb:.1f} GB). "
                    "Hearth does not send video prompts to an external service."
                )
            elif self.gpu_vendor == "amd":
                video_mode = "Needs CUDA / Apple ≥32 GB"
                video_reason = (
                    f"No free local video model is currently supported on this {self.gpu_label}. "
                    "Hearth does not send video prompts to an external service."
                )
            else:
                video_mode = "Needs CUDA / Apple ≥32 GB"
                video_reason = (
                    f"No free local video model is currently supported on {self.os_label} ({self.gpu_label}). "
                    "Hearth does not send video prompts to an external service."
                )

        def _entry(
            key: str,
            label: str,
            supported: bool,
            mode: str,
            reason: str,
            platforms: str,
            section_id: str | None = None,
        ) -> dict:
            return {
                "key": key,
                "label": label,
                "supported": supported,
                "status": "supported" if supported else "unsupported",
                "mode": mode,
                "reason": reason,
                "platforms": platforms,
                "section_id": section_id,
            }

        return {
            "llamacpp": _entry(
                "llamacpp", "llama.cpp", True, f"GGUF ({accel})",
                f"Supported on {self.os_label} ({accel}) for GGUF models.",
                "Linux · macOS · Windows", "section-llamacpp",
            ),
            "lmstudio": _entry(
                "lmstudio", "LM Studio", True,
                "GGUF + MLX (Metal)" if self.supports_mlx else f"GGUF ({accel})",
                (
                    "Supported on Apple Silicon macOS for GGUF and MLX models."
                    if self.supports_mlx
                    else f"Supported on {self.os_label} ({accel}) for GGUF models."
                ),
                "Linux · macOS · Windows", "section-lmstudio",
            ),
            "kobold": _entry(
                "kobold", "KoboldCPP", True, f"GGUF ({accel})",
                f"Supported on {self.os_label} ({accel}) for GGUF models.",
                "Linux · macOS · Windows", "section-kobold",
            ),
            "lemonade": _entry(
                "lemonade", "Ryzen AI / Lemonade", lemonade_ok, lemonade_mode, lemonade_reason,
                "Linux · Windows", "section-lemonade",
            ),
            "vllm": _entry(
                "vllm", "vLLM", self.supports_vllm, vllm_mode, vllm_reason,
                "Linux", "section-vllm",
            ),
            "fastflowlm": _entry(
                "fastflowlm", "FastFlowLM (NPU)", npu_ok, npu_mode, npu_reason,
                "Linux · Windows (AMD NPU)", "section-fastflowlm",
            ),
            "hearth_npu": _entry(
                "hearth_npu", "Hearth-NPU (XDNA2)", npu_ok and self.os_family == "linux",
                "AMD XDNA2 NPU + AVX-512" if (npu_ok and self.os_family == "linux") else "Unavailable",
                (
                    "Supported on Linux with AMD XDNA2 NPU (/dev/accel/accel0) for Q4NX models."
                    if (npu_ok and self.os_family == "linux")
                    else "Requires Linux with an AMD XDNA2 NPU (/dev/accel/accel0)."
                ),
                "Linux (AMD XDNA2 NPU)", "section-fastflowlm",
            ),
            "q38rocm": _entry(
                "q38rocm", "q38rocm", q38_ok, q38_mode, q38_reason,
                "Linux (AMD Radeon)", "section-q38rocm",
            ),
            "mlx": _entry(
                "mlx", "MLX Format", self.supports_mlx, mlx_mode, mlx_reason,
                "macOS (Apple Silicon)", "section-hf",
            ),
            "video": _entry(
                "video", "Local Video", video_ok, video_mode, video_reason,
                "CUDA ≥12 GB · Apple ≥32 GB", "section-video",
            ),
        }

    def backend_status(self, key: str) -> dict | None:
        return self.backend_compatibility().get(key)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["gguf_backends"] = list(self.gguf_backends)
        data["max_load_gb"] = self.max_load_gb()
        data["vllm_max_load_gb"] = self.vllm_max_load_gb()
        data["backends"] = self.backend_compatibility()
        return data


def _normalize_os(raw: str) -> tuple[str, str]:
    low = (raw or "").strip().lower()
    if low == "darwin":
        return "macos", "macOS"
    if low == "windows":
        return "windows", "Windows"
    return "linux", "Linux"


def _normalize_arch(raw: str) -> str:
    low = (raw or "").strip().lower()
    if low in ("amd64", "x86_64", "x64"):
        return "x86_64"
    if low in ("arm64", "aarch64"):
        return "arm64"
    return low or "unknown"


def _nvidia_vram_gb() -> tuple[bool, float | None]:
    if not shutil.which("nvidia-smi"):
        return False, None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            mb_values = [float(line.strip()) for line in out.stdout.splitlines() if line.strip().replace(".", "", 1).isdigit()]
            if mb_values:
                return True, round(sum(mb_values) / 1024.0, 1)
            return True, None
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return False, None


def _linux_drm_vendors() -> set[str]:
    vendors: set[str] = set()
    for path in sorted(glob.glob("/sys/class/drm/card*/device/vendor")):
        try:
            with open(path, encoding="utf-8") as fh:
                code = fh.read().strip().lower()
        except OSError:
            continue
        if code == "0x10de":
            vendors.add("nvidia")
        elif code == "0x1002":
            vendors.add("amd")
        elif code == "0x8086":
            vendors.add("intel")
    return vendors


def _linux_amd_vram_gb() -> float | None:
    """Read dedicated AMD VRAM from Linux sysfs DRM (both discrete cards and APU carved VRAM)."""
    total_bytes = 0
    for vendor_path in sorted(glob.glob("/sys/class/drm/card*/device/vendor")):
        try:
            with open(vendor_path, encoding="utf-8") as fh:
                if fh.read().strip().lower() != "0x1002":
                    continue
            vram_path = vendor_path.rsplit("/", 1)[0] + "/mem_info_vram_total"
            with open(vram_path, encoding="utf-8") as fh:
                val = int(fh.read().strip())
            if val > 0:
                total_bytes += val
        except (OSError, ValueError):
            continue
    return round(total_bytes / (1024**3), 1) if total_bytes > 0 else None


def _windows_gpu_vendors() -> set[str]:
    vendors: set[str] = set()
    for cmd in (
        ["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"],
        ["wmic", "path", "win32_VideoController", "get", "name"],
    ):
        if not shutil.which(cmd[0]):
            continue
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=4, check=False)
            text = (out.stdout or "").lower()
            if "nvidia" in text:
                vendors.add("nvidia")
            if "amd" in text or "radeon" in text:
                vendors.add("amd")
            if "intel" in text:
                vendors.add("intel")
            if vendors:
                return vendors
        except (OSError, subprocess.SubprocessError):
            continue
    return vendors


def build_host_profile(
    *,
    os_name: str,
    arch: str,
    gpu_vendor: str = "none",
    has_cuda: bool = False,
    has_rocm: bool = False,
    has_metal: bool = False,
    has_npu: bool = False,
    ram_gb: float = 16.0,
    vram_gb: float | None = None,
    swap_gb: float = 0.0,
) -> HostProfile:
    """Construct a normalized HostProfile (useful both at runtime and in multi-device tests)."""
    os_norm, os_label = _normalize_os("Darwin" if os_name == "macos" else os_name)
    arch_norm = _normalize_arch(arch)
    is_apple_silicon = os_norm == "macos" and arch_norm == "arm64"
    if is_apple_silicon:
        gpu_vendor = "apple"
        has_metal = True

    if gpu_vendor == "nvidia":
        gpu_label = f"NVIDIA CUDA GPU ({vram_gb} GB VRAM)" if vram_gb else "NVIDIA CUDA GPU"
    elif gpu_vendor == "apple":
        gpu_label = "Apple Silicon (Metal)"
    elif gpu_vendor == "amd":
        gpu_label = "AMD GPU (ROCm/Vulkan)" if has_rocm else "AMD GPU (Vulkan)"
    elif gpu_vendor == "intel":
        gpu_label = "Intel GPU"
    else:
        gpu_label = "CPU only"

    supports_mlx = is_apple_silicon
    supports_vllm = os_norm == "linux"
    # On Linux, vLLM supports GPU acceleration on NVIDIA CUDA (and discrete ROCm when installed).
    vllm_gpu = os_norm == "linux" and (has_cuda or has_rocm)
    if os_norm == "macos":
        gguf_backends: tuple[str, ...] = ("llamacpp", "lmstudio", "kobold")
    else:
        gguf_backends = ("llamacpp", "lemonade", "lmstudio", "kobold")

    parts = [f"{os_label} ({arch_norm})", gpu_label]
    if has_npu:
        parts.append("Ryzen AI NPU")
    if ram_gb > 0:
        parts.append(f"{ram_gb:.1f} GB RAM")

    profile = HostProfile(
        os_name=os_norm,
        os_label=os_label,
        arch=arch_norm,
        gpu_vendor=gpu_vendor,
        gpu_label=gpu_label,
        has_cuda=has_cuda,
        has_rocm=has_rocm,
        has_metal=has_metal,
        has_npu=has_npu,
        ram_gb=round(float(ram_gb), 1),
        vram_gb=round(float(vram_gb), 1) if vram_gb is not None else None,
        swap_gb=round(max(0.0, float(swap_gb)), 1),
        supports_mlx=supports_mlx,
        supports_vllm=supports_vllm,
        vllm_gpu=vllm_gpu,
        gguf_backends=gguf_backends,
        summary="",
    )
    parts.append(f"Max load {profile.max_load_gb():.1f} GB")
    return HostProfile(
        **{**asdict(profile), "summary": " · ".join(parts)},
    )


@functools.lru_cache(maxsize=1)
def detect_host_profile() -> HostProfile:
    """Detect the current host's OS, architecture, GPU/NPU, and memory."""
    os_norm, _ = _normalize_os(platform.system())
    arch_norm = _normalize_arch(platform.machine())
    ram_gb = round(psutil.virtual_memory().total / (1024**3), 1)
    try:
        swap_gb = round(psutil.swap_memory().total / (1024**3), 1)
    except Exception:
        swap_gb = 0.0

    has_cuda = False
    has_rocm = False
    has_metal = False
    has_npu = False
    vram_gb: float | None = None
    gpu_vendor = "none"

    if os_norm == "macos":
        if arch_norm == "arm64":
            gpu_vendor = "apple"
            has_metal = True
        else:
            gpu_vendor = "intel"
    elif os_norm == "linux":
        has_npu = bool(glob.glob("/dev/accel/accel*"))
        has_cuda, vram_gb = _nvidia_vram_gb()
        vendors = _linux_drm_vendors()
        if has_cuda or "nvidia" in vendors:
            gpu_vendor = "nvidia"
            has_cuda = has_cuda or bool(glob.glob("/dev/nvidia0"))
        elif "amd" in vendors:
            gpu_vendor = "amd"
            # Treat ROCm as available only if rocm-smi is installed and a discrete/supported ROCm stack exists;
            # on AMD APU/iGPU without rocm-smi, Hearth uses Vulkan for GGUF and CPU for vLLM.
            has_rocm = bool(shutil.which("rocm-smi") or shutil.which("rocminfo"))
            vram_gb = _linux_amd_vram_gb()
        elif "intel" in vendors:
            gpu_vendor = "intel"
    elif os_norm == "windows":
        has_cuda, vram_gb = _nvidia_vram_gb()
        vendors = _windows_gpu_vendors()
        if has_cuda or "nvidia" in vendors:
            gpu_vendor = "nvidia"
        elif "amd" in vendors:
            gpu_vendor = "amd"
        elif "intel" in vendors:
            gpu_vendor = "intel"

    return build_host_profile(
        os_name=os_norm,
        arch=arch_norm,
        gpu_vendor=gpu_vendor,
        has_cuda=has_cuda,
        has_rocm=has_rocm,
        has_metal=has_metal,
        has_npu=has_npu,
        ram_gb=ram_gb,
        vram_gb=vram_gb,
        swap_gb=swap_gb,
    )
