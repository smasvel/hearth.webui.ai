"""Python ctypes bridge to libhearth_npu.so (XRT 2.21 + custom AIE2P xclbins) and Q4NX model inventory."""
from __future__ import annotations

import ctypes
import json
import os
import re
from pathlib import Path
import resource
import threading
from typing import Any

import numpy as np
from ml_dtypes import bfloat16
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIB_PATH = ROOT / "build" / "cpp" / "libhearth_npu.so"
DEFAULT_XCLBIN = ROOT / "build" / "kernels" / "aie.xclbin"
DEFAULT_INSTS = ROOT / "build" / "kernels" / "insts_main_sequence.bin"
DEFAULT_GEMM8_XCLBIN = ROOT / "build" / "kernels_gemm_8col" / "aie.xclbin"
DEFAULT_GEMM8_INSTS = ROOT / "build" / "kernels_gemm_8col" / "insts_main_sequence.bin"
DEFAULT_Q4K_XCLBIN = ROOT / "build" / "kernels_q4k_gemv_8col" / "aie.xclbin"
DEFAULT_Q4K_INSTS = ROOT / "build" / "kernels_q4k_gemv_8col" / "insts_main_sequence.bin"
DEFAULT_Q4K_DOWN_XCLBIN = ROOT / "build" / "kernels_q4k_down_8col" / "aie.xclbin"
DEFAULT_Q4K_DOWN_INSTS = ROOT / "build" / "kernels_q4k_down_8col" / "insts_main_sequence.bin"
DEFAULT_Q8NX_XCLBIN = ROOT / "build" / "kernels_q8nx_gemv_8col" / "aie.xclbin"
DEFAULT_Q8NX_INSTS = ROOT / "build" / "kernels_q8nx_gemv_8col" / "insts_main_sequence.bin"
DEFAULT_Q8NX_DOWN_XCLBIN = ROOT / "build" / "kernels_q8nx_down_8col" / "aie.xclbin"
DEFAULT_Q8NX_DOWN_INSTS = ROOT / "build" / "kernels_q8nx_down_8col" / "insts_main_sequence.bin"
DEFAULT_Q8NX_2048_XCLBIN = ROOT / "build" / "kernels_q8nx_2048_32core" / "aie.xclbin"
DEFAULT_Q8NX_2048_INSTS = ROOT / "build" / "kernels_q8nx_2048_32core" / "insts_main_sequence.bin"
DEFAULT_Q4K_FAST_XCLBIN = ROOT / "build" / "kernels_q4k_1024_fast" / "aie.xclbin"
DEFAULT_Q4K_FAST_INSTS = ROOT / "build" / "kernels_q4k_1024_fast" / "insts_main_sequence.bin"
DEFAULT_Q8NX_FAST_XCLBIN = ROOT / "build" / "kernels_q8nx_1024_fast" / "aie.xclbin"
DEFAULT_Q8NX_FAST_INSTS = ROOT / "build" / "kernels_q8nx_1024_fast" / "insts_main_sequence.bin"
DEFAULT_Q8NX_M8_XCLBIN = ROOT / "build" / "kernels_q8nx_gemm_m8_fast" / "aie.xclbin"
DEFAULT_Q8NX_M8_INSTS = ROOT / "build" / "kernels_q8nx_gemm_m8_fast" / "insts_main_sequence.bin"
DEFAULT_Q8NX_M7_XCLBIN = ROOT / "build" / "kernels_q8nx_1024_m7" / "aie.xclbin"
DEFAULT_Q8NX_M7_INSTS = ROOT / "build" / "kernels_q8nx_1024_m7" / "insts_main_sequence.bin"
DEFAULT_Q8NX_M16_M7_XCLBIN = ROOT / "build" / "kernels_q8nx_gemm_m16_m7" / "aie.xclbin"
DEFAULT_Q8NX_M16_M7_INSTS = ROOT / "build" / "kernels_q8nx_gemm_m16_m7" / "insts_main_sequence.bin"
DEFAULT_MODELS_DIR = Path(os.environ.get("HEARTH_NPU_MODELS_DIR", str(Path.home() / ".config/flm/models"))).expanduser()
DEFAULT_HEARTH_MODELS_DIR = Path(os.environ.get("HEARTH_NPU_USER_MODELS_DIR", str(Path.home() / ".local/share/hearth-npu/models"))).expanduser()


class _RunStats(ctypes.Structure):
    _fields_ = [
        ("kernel_us", ctypes.c_double),
        ("total_us", ctypes.c_double),
        ("tiles", ctypes.c_uint32),
        ("kernel_state", ctypes.c_uint32),
    ]


class _Qwen4StepStats(ctypes.Structure):
    _fields_ = [
        ("wall_ms", ctypes.c_double),
        ("npu_kernel_ms", ctypes.c_double),
        ("npu_total_ms", ctypes.c_double),
        ("cpu_ops_ms", ctypes.c_double),
        ("lm_head_ms", ctypes.c_double),
        ("igpu_ms", ctypes.c_double),
        ("npu_dispatches", ctypes.c_uint32),
        ("npu_evicts", ctypes.c_uint32),
        ("igpu_dispatches", ctypes.c_uint32),
    ]


def memlock_status() -> dict[str, Any]:
    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    inf = resource.RLIM_INFINITY
    min_needed = 64 * 1024 * 1024
    ok = (soft == inf) or (soft >= min_needed)
    return {
        "soft_bytes": None if soft == inf else int(soft),
        "hard_bytes": None if hard == inf else int(hard),
        "unlimited": soft == inf,
        "min_required_bytes": min_needed,
        "ok": ok,
    }


def discover_q4nx_models(models_dir: Path | None = None) -> list[dict[str, Any]]:
    """Scan Hearth-NPU / FLM model directories containing `model.q4nx`."""
    if models_dir is not None:
        search_dirs = [Path(models_dir).expanduser()]
    else:
        search_dirs = []
        for candidate in (DEFAULT_HEARTH_MODELS_DIR, DEFAULT_MODELS_DIR):
            if candidate not in search_dirs:
                search_dirs.append(candidate)
    found: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for base in search_dirs:
        if not base.is_dir():
            continue
        for entry in sorted(base.iterdir()):
            if not entry.is_dir() or entry.name in seen_ids:
                continue
            q4nx = entry / "model.q4nx"
            if not q4nx.is_file():
                continue
            seen_ids.add(entry.name)
            cfg = {}
            cfg_path = entry / "config.json"
            if cfg_path.is_file():
                try:
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                except ValueError:
                    cfg = {}
            manifest = {}
            man_path = entry / "npu_conversion_manifest.json"
            if man_path.is_file():
                try:
                    manifest = json.loads(man_path.read_text(encoding="utf-8"))
                except ValueError:
                    manifest = {}
            ple_path = entry / "ple_table.safetensors"
            size_bytes = q4nx.stat().st_size + (ple_path.stat().st_size if ple_path.is_file() else 0)
            raw_max_ctx = cfg.get("max_position_embeddings") or cfg.get("max_context_length")
            max_ctx = int(raw_max_ctx) if isinstance(raw_max_ctx, int) and not isinstance(raw_max_ctx, bool) and raw_max_ctx > 0 else None
            raw_rec_ctx = cfg.get("recommended_context_length")
            rec_ctx = int(raw_rec_ctx) if isinstance(raw_rec_ctx, int) and not isinstance(raw_rec_ctx, bool) and raw_rec_ctx > 0 else 65536
            if max_ctx is not None:
                rec_ctx = min(rec_ctx, max_ctx)
            found.append({
                "id": entry.name,
                "path": str(entry),
                "format": "q4nx",
                "gguf_path": None,
                "model_q4nx": str(q4nx),
                "ple_sidecar": str(ple_path) if ple_path.is_file() else None,
                "size_gb": round(size_bytes / (1024 ** 3), 2),
                "architecture": cfg.get("model_type") or manifest.get("model", {}).get("architecture") or "unknown",
                "hidden_size": cfg.get("hidden_size"),
                "num_hidden_layers": cfg.get("num_hidden_layers"),
                "max_context_length": max_ctx,
                "recommended_context_length": rec_ctx,
                "npu_target": cfg.get("npu_target") or {},
                "has_manifest": bool(manifest),
            })
    return found


def default_gguf_dirs() -> list[Path]:
    """Default local directories scanned for directly loadable `.gguf` models."""
    raw = (os.environ.get("HEARTH_NPU_GGUF_DIRS") or "").strip()
    dirs: list[Path] = []
    if raw:
        for part in raw.split(os.pathsep):
            if part.strip():
                p = Path(part.strip()).expanduser()
                if p not in dirs:
                    dirs.append(p)
        return dirs
    for candidate in (
        DEFAULT_HEARTH_MODELS_DIR,
        Path.home() / ".lmstudio" / "models",
        Path.home() / ".cache" / "huggingface" / "hub",
    ):
        if candidate not in dirs:
            dirs.append(candidate)
    return dirs


def discover_gguf_models(gguf_dirs: list[Path | str] | Path | str | None = None) -> list[dict[str, Any]]:
    """Scan local directories for `.gguf` models supported directly by Hearth-NPU without conversion."""
    from hearth_npu.gguf_direct import inspect_gguf_model, is_auxiliary_gguf, is_secondary_shard

    if gguf_dirs is None:
        search_dirs = default_gguf_dirs()
    elif isinstance(gguf_dirs, (str, Path)):
        search_dirs = [Path(gguf_dirs).expanduser()]
    else:
        search_dirs = [Path(d).expanduser() for d in gguf_dirs]

    found: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for root in search_dirs:
        if not root.is_dir():
            continue
        try:
            candidates = sorted(root.rglob("*.gguf"))
        except OSError:
            continue
        for path in candidates:
            if not path.is_file() or is_auxiliary_gguf(path) or is_secondary_shard(path.name):
                continue
            info = inspect_gguf_model(path)
            if not info or info["id"] in seen_ids:
                continue
            seen_ids.add(info["id"])
            found.append(info)
    return found


def discover_models(
    models_dir: Path | str | None = None,
    gguf_dirs: list[Path | str] | Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return both pre-converted Q4NX models and directly loadable `.gguf` models."""
    q4nx = discover_q4nx_models(Path(models_dir) if models_dir is not None else None)
    seen = {m["id"] for m in q4nx}
    # Normalize pre-converted Q4NX IDs (stripping trailing -NPU2) so a raw .gguf
    # discovered from ~/.lmstudio/models is hidden when its -NPU2 Q4NX copy exists.
    q4nx_bases = set()
    for m in q4nx:
        low = m["id"].lower()
        q4nx_bases.add(low)
        if low.endswith("-npu2"):
            q4nx_bases.add(low[:-5])
    # When an explicit models_dir is given without explicit gguf_dirs (e.g. unit tests),
    # also scan models_dir itself for `.gguf` files rather than leaking host-home GGUFs.
    effective_gguf_dirs = gguf_dirs if gguf_dirs is not None else ([models_dir] if models_dir is not None else None)
    ggufs = discover_gguf_models(effective_gguf_dirs)
    out = list(q4nx)
    for item in ggufs:
        gid = item["id"]
        glow = gid.lower()
        # Strip common trailing quant suffix (e.g. -q4_k_m, -q8_0) to match base -NPU2 Q4NX
        gbase = re.sub(r"[-_](?:ud[-_])?(?:q[2-8]_[0-9a-z_]+|iq[1-4]_[a-z]+|bf16|f16|nvfp4.*)$", "", glow)
        if gid not in seen and glow not in q4nx_bases and gbase not in q4nx_bases:
            seen.add(gid)
            out.append(item)
    return out


def dequant_flm_q4k_matrix(raw_blocks: np.ndarray) -> np.ndarray:
    """Vectorized CPU reference dequantizer for FLM `q4k_block_t` `(rb, kc, 4736)` -> `(rb*32, kc*256)` float32."""
    rb, kc, cb = raw_blocks.shape
    assert cb == 4736, f"Expected 4736-byte FLM q4k_block_t chunks, got {cb}"
    u8 = np.ascontiguousarray(raw_blocks).view(np.uint8)
    scales = u8[..., 0:256].reshape(rb, kc, 8, 32).astype(np.float32)
    mins = u8[..., 256:512].reshape(rb, kc, 8, 32).astype(np.float32)
    qs_packed = u8[..., 512:4608].reshape(rb, kc, 8, 32, 16)
    q_vals = np.empty((rb, kc, 8, 32, 32), dtype=np.float32)
    q_vals[..., 0::2] = (qs_packed & 0x0F).astype(np.float32)
    q_vals[..., 1::2] = (qs_packed >> 4).astype(np.float32)
    S = u8[..., 4608:4672].copy().view(bfloat16).astype(np.float32).reshape(rb, kc, 1, 32)
    M = u8[..., 4672:4736].copy().view(bfloat16).astype(np.float32).reshape(rb, kc, 1, 32)
    t = S * scales                                                       # (rb, kc, 8, 32)
    u = M * mins                                                         # (rb, kc, 8, 32)
    w = q_vals * t[:, :, :, None, :] + u[:, :, :, None, :]               # (rb, kc, 8, 32_c, 32_r)
    return w.transpose(0, 4, 1, 2, 3).reshape(rb * 32, kc * 256)


def dequant_flm_q8nx_matrix(raw_blocks: np.ndarray) -> np.ndarray:
    """Vectorized CPU reference dequantizer for FLM `Q8NX` `(rb, kc, 8704)` -> `(rb*32, kc*256)` float32."""
    rb, kc, cb = raw_blocks.shape
    assert cb == 8704, f"Expected 8704-byte FLM Q8NX chunks, got {cb}"
    u8 = np.ascontiguousarray(raw_blocks).view(np.uint8)
    scales = u8[..., 0:512].copy().view(bfloat16).astype(np.float32).reshape(rb, kc, 8, 32)
    quants = u8[..., 512:8704].view(np.int8).astype(np.float32).reshape(rb, kc, 8, 32, 32)
    w = quants * scales[:, :, :, None, :]                                # (rb, kc, 8, 32_c, 32_r)
    return w.transpose(0, 4, 1, 2, 3).reshape(rb * 32, kc * 256)


class NpuGemmEngine:
    """Managed wrapper around libhearth_npu.so with a persistent multi-slot XRT pool.

    Keeps one `xrt::device(0)` open and registers custom AIE2P kernel slots on demand:
      - `gemm_1col`:     1-col scalar BF16 32x32 GEMM (16 tiles)
      - `gemm_8col`:     8-col vectorized BF16 32x32 GEMM (128 tiles)
      - `q4k_gemv_8col`: 8-col FLM Q4_K 512x2048 GEMV (MoE gate/up experts)
      - `q4k_down_8col`: 8-col FLM Q4_K 2048x512 GEMV (MoE down experts)
      - `q8nx_gemv_8col`: 8-col FLM Q8NX 512x2048 GEMV (attention, SSM, shared gate/up, lm_head)
      - `q8nx_down_8col`: 8-col FLM Q8NX 2048x512 GEMV (shared down)
    """

    def __init__(
        self,
        *,
        lib_path: Path = DEFAULT_LIB_PATH,
        xclbin_path: Path = DEFAULT_XCLBIN,
        insts_path: Path = DEFAULT_INSTS,
        n_tiles: int = 16,
    ):
        self.lib_path = Path(lib_path)
        self.xclbin_path = Path(xclbin_path)
        self.insts_path = Path(insts_path)
        self.n_tiles = int(n_tiles)
        self._lib: ctypes.CDLL | None = None
        self._pool: ctypes.c_void_p | None = None
        self._registered_slots: set[str] = set()
        self._last_slot: str | None = None
        self._lock = threading.Lock()
        self.device_name: str | None = None
        self.kernel_name: str | None = "MLIR_AIE"
        self.last_error: str | None = None
        self._load_lib()

    def _load_lib(self) -> None:
        if not self.lib_path.is_file():
            self.last_error = f"Shared library not built yet: {self.lib_path}"
            return
        try:
            ctypes.CDLL("libxrt_coreutil.so.2", mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass
        lib = ctypes.CDLL(str(self.lib_path), mode=ctypes.RTLD_GLOBAL)
        lib.hearth_npu_pool_create.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        lib.hearth_npu_pool_create.restype = ctypes.c_void_p
        lib.hearth_npu_pool_register_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.hearth_npu_pool_register_slot.restype = ctypes.c_int
        lib.hearth_npu_pool_exec.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(_RunStats), ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.hearth_npu_pool_exec.restype = ctypes.c_int
        lib.hearth_npu_pool_exec_tiled_rows.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32,
            ctypes.POINTER(_RunStats), ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.hearth_npu_pool_exec_tiled_rows.restype = ctypes.c_int
        lib.hearth_npu_pool_info.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.hearth_npu_pool_info.restype = ctypes.c_int
        lib.hearth_npu_pool_destroy.argtypes = [ctypes.c_void_p]
        lib.hearth_npu_pool_destroy.restype = None
        if hasattr(lib, "hearth_qwen4_open"):
            lib.hearth_qwen4_open.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t,
            ]
            lib.hearth_qwen4_open.restype = ctypes.c_void_p
            if hasattr(lib, "hearth_qwen4_open_with_context"):
                lib.hearth_qwen4_open_with_context.argtypes = [
                    ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32,
                    ctypes.c_char_p, ctypes.c_size_t,
                ]
                lib.hearth_qwen4_open_with_context.restype = ctypes.c_void_p
            lib.hearth_qwen4_reset.argtypes = [ctypes.c_void_p]
            lib.hearth_qwen4_reset.restype = None
            if hasattr(lib, "hearth_qwen4_gpu_decode"):
                lib.hearth_qwen4_gpu_decode.argtypes = [ctypes.c_void_p]
                lib.hearth_qwen4_gpu_decode.restype = ctypes.c_int
            if hasattr(lib, "hearth_qwen4_save_prefix"):
                lib.hearth_qwen4_save_prefix.argtypes = [ctypes.c_void_p, ctypes.c_int]
                lib.hearth_qwen4_save_prefix.restype = ctypes.c_int
                lib.hearth_qwen4_restore_prefix.argtypes = [ctypes.c_void_p, ctypes.c_int]
                lib.hearth_qwen4_restore_prefix.restype = ctypes.c_int
            if hasattr(lib, "hearth_qwen4_save_spec"):
                lib.hearth_qwen4_save_spec.argtypes = [ctypes.c_void_p]
                lib.hearth_qwen4_save_spec.restype = ctypes.c_int
                lib.hearth_qwen4_restore_spec.argtypes = [ctypes.c_void_p]
                lib.hearth_qwen4_restore_spec.restype = ctypes.c_int
            if hasattr(lib, "hearth_qwen4_save_prefix_file"):
                lib.hearth_qwen4_save_prefix_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
                lib.hearth_qwen4_save_prefix_file.restype = ctypes.c_int
                lib.hearth_qwen4_load_prefix_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
                lib.hearth_qwen4_load_prefix_file.restype = ctypes.c_int
            if hasattr(lib, "hearth_qwen4_set_cancel"):
                lib.hearth_qwen4_set_cancel.argtypes = [ctypes.c_void_p, ctypes.c_int]
                lib.hearth_qwen4_set_cancel.restype = None
            lib.hearth_qwen4_forward_token.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int,
                ctypes.c_void_p, ctypes.POINTER(_Qwen4StepStats), ctypes.c_char_p, ctypes.c_size_t,
            ]
            lib.hearth_qwen4_forward_token.restype = ctypes.c_int
            if hasattr(lib, "hearth_qwen4_prefill_tokens"):
                lib.hearth_qwen4_prefill_tokens.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
                    ctypes.c_void_p, ctypes.POINTER(_Qwen4StepStats), ctypes.c_char_p, ctypes.c_size_t,
                ]
                lib.hearth_qwen4_prefill_tokens.restype = ctypes.c_int
            if hasattr(lib, "hearth_qwen4_verify_tokens"):
                lib.hearth_qwen4_verify_tokens.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
                    ctypes.c_void_p, ctypes.POINTER(_Qwen4StepStats), ctypes.c_char_p, ctypes.c_size_t,
                ]
                lib.hearth_qwen4_verify_tokens.restype = ctypes.c_int
            lib.hearth_qwen4_close.argtypes = [ctypes.c_void_p]
            lib.hearth_qwen4_close.restype = None
        if hasattr(lib, "hearth_q8nx_gemm_f32"):
            lib.hearth_q8nx_gemm_f32.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int,
            ]
            lib.hearth_q8nx_gemm_f32.restype = ctypes.c_int
        if hasattr(lib, "hearth_nvfp4_gemm_f32"):
            lib.hearth_nvfp4_gemm_f32.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_float,
                ctypes.c_void_p,
            ]
            lib.hearth_nvfp4_gemm_f32.restype = ctypes.c_int
        if hasattr(lib, "hearth_q8nx_gemm_hetero_f32"):
            lib.hearth_q8nx_gemm_hetero_f32.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_RunStats),
            ]
            lib.hearth_q8nx_gemm_hetero_f32.restype = ctypes.c_int
        if hasattr(lib, "hearth_deltanet_batch_f32"):
            lib.hearth_deltanet_batch_f32.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            lib.hearth_deltanet_batch_f32.restype = ctypes.c_int
        self._lib = lib

    def _slot_specs(self) -> dict[str, tuple[Path, Path, int, int, int, int]]:
        b1 = self.n_tiles * 32 * 32 * 2
        b8 = 128 * 32 * 32 * 2
        return {
            "gemm_1col": (self.xclbin_path, self.insts_path, b1, b1, b1, self.n_tiles),
            "gemm_8col": (DEFAULT_GEMM8_XCLBIN, DEFAULT_GEMM8_INSTS, b8, b8, b8, 128),
            "q4k_gemv_8col": (DEFAULT_Q4K_XCLBIN, DEFAULT_Q4K_INSTS, 2048 * 2, 16 * 8 * 4736, 512 * 2, 512),
            "q4k_down_8col": (DEFAULT_Q4K_DOWN_XCLBIN, DEFAULT_Q4K_DOWN_INSTS, 512 * 2, 64 * 2 * 4736, 2048 * 2, 2048),
            "q8nx_gemv_8col": (DEFAULT_Q8NX_XCLBIN, DEFAULT_Q8NX_INSTS, 2048 * 2, 16 * 8 * 8704, 512 * 2, 512),
            "q8nx_down_8col": (DEFAULT_Q8NX_DOWN_XCLBIN, DEFAULT_Q8NX_DOWN_INSTS, 512 * 2, 64 * 2 * 8704, 2048 * 2, 2048),
            "q8nx_2048_32core": (DEFAULT_Q8NX_2048_XCLBIN, DEFAULT_Q8NX_2048_INSTS, 2048 * 2, 64 * 8 * 8704, 2048 * 2, 2048),
            "q4k_1024_fast": (DEFAULT_Q4K_FAST_XCLBIN, DEFAULT_Q4K_FAST_INSTS, 2048 * 2, 32 * 8 * 4736, 1024 * 2, 1024),
            "q8nx_1024_fast": (DEFAULT_Q8NX_FAST_XCLBIN, DEFAULT_Q8NX_FAST_INSTS, 2048 * 2, 32 * 8 * 8704, 1024 * 2, 1024),
            "q8nx_gemm_m8_fast": (DEFAULT_Q8NX_M8_XCLBIN, DEFAULT_Q8NX_M8_INSTS, 8 * 2048 * 2, 32 * 8 * 8704, 8 * 1024 * 2, 8192),
            "q8nx_1024_m7": (DEFAULT_Q8NX_M7_XCLBIN, DEFAULT_Q8NX_M7_INSTS, 4352, 32 * 8 * 8704, 1024 * 2, 1024),
            "q8nx_gemm_m16_m7": (DEFAULT_Q8NX_M16_M7_XCLBIN, DEFAULT_Q8NX_M16_M7_INSTS, 36864, 32 * 8 * 8704, 16 * 1024 * 2, 16384),
        }

    def ensure_pool(self) -> ctypes.c_void_p:
        with self._lock:
            if not self._ensure_pool_unlocked():
                raise RuntimeError(self.last_error or "Failed to open XRT NPU pool")
            assert self._pool is not None
            return self._pool

    def ensure_slot(self, slot: str) -> bool:
        with self._lock:
            return self._ensure_slot_unlocked(slot)

    def _ensure_pool_unlocked(self) -> bool:
        if self._pool is not None:
            return True
        if self._lib is None:
            return False
        err = ctypes.create_string_buffer(512)
        pool = self._lib.hearth_npu_pool_create(err, len(err))
        if not pool:
            self.last_error = err.value.decode("utf-8", errors="replace") or "Failed to open XRT NPU pool"
            return False
        self._pool = ctypes.c_void_p(pool)
        dev = ctypes.create_string_buffer(128)
        self._lib.hearth_npu_pool_info(self._pool, dev, len(dev))
        self.device_name = dev.value.decode("utf-8", errors="replace")
        self.last_error = None
        return True

    def _ensure_slot_unlocked(self, slot: str) -> bool:
        if not self._ensure_pool_unlocked():
            return False
        if slot in self._registered_slots:
            return True
        specs = self._slot_specs()
        if slot not in specs:
            self.last_error = f"Unknown NPU slot '{slot}'"
            return False
        xclbin, insts, b0, b1, b2, wu = specs[slot]
        if not xclbin.is_file() or not insts.is_file():
            self.last_error = f"Compiled kernel artifacts missing for '{slot}': {xclbin}"
            return False
        assert self._lib is not None and self._pool is not None
        err = ctypes.create_string_buffer(512)
        rc = self._lib.hearth_npu_pool_register_slot(
            self._pool,
            slot.encode("utf-8"),
            str(xclbin).encode("utf-8"),
            str(insts).encode("utf-8"),
            b0, b1, b2, wu, err, len(err),
        )
        if rc != 0:
            self.last_error = err.value.decode("utf-8", errors="replace") or f"Failed to register slot '{slot}'"
            return False
        self._registered_slots.add(slot)
        self.last_error = None
        return True

    def open(self) -> bool:
        with self._lock:
            return self._ensure_slot_unlocked("gemm_1col")

    def close(self) -> None:
        with self._lock:
            if self._lib is not None and self._pool is not None:
                self._lib.hearth_npu_pool_destroy(self._pool)
            self._pool = None
            self._registered_slots.clear()
            self._last_slot = None

    def _exec_slot_tiled_unlocked(
        self,
        slot: str,
        in0_ptr: int,
        w_ptr: int,
        w_stride: int,
        out_ptr: int,
        out_stride: int,
        num_tiles: int,
    ) -> _RunStats:
        if not self._ensure_slot_unlocked(slot):
            raise RuntimeError(self.last_error or f"NPU slot '{slot}' could not be opened")
        assert self._lib is not None and self._pool is not None
        stats = _RunStats()
        err = ctypes.create_string_buffer(512)
        rc = self._lib.hearth_npu_pool_exec_tiled_rows(
            self._pool,
            slot.encode("utf-8"),
            in0_ptr,
            w_ptr,
            w_stride,
            out_ptr,
            out_stride,
            num_tiles,
            ctypes.byref(stats),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(err.value.decode("utf-8", errors="replace") or f"NPU kernel error rc={rc} in '{slot}'")
        self._last_slot = slot
        return stats

    def npu_q4k_512x2048(self, x_bf16: np.ndarray, w_blocks: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        """Execute y[512] = W_q4k[16, 8, 4736] @ x[2048] on all 8 AIE2P columns."""
        x_u16 = np.ascontiguousarray(x_bf16, dtype=bfloat16).view(np.uint16)
        w_c = np.ascontiguousarray(w_blocks)
        if x_u16.shape != (2048,) or w_c.shape != (16, 8, 4736):
            raise ValueError(f"Expected x=(2048,) and w=(16,8,4736), got {x_u16.shape} and {w_c.shape}")
        y_u16 = np.empty((512,), dtype=np.uint16)
        with self._lock:
            st = self._exec_slot_tiled_unlocked("q4k_gemv_8col", x_u16.ctypes.data, w_c.ctypes.data, 0, y_u16.ctypes.data, 0, 1)
        return y_u16.view(bfloat16), {"kernel_us": float(st.kernel_us), "total_us": float(st.total_us)}

    def npu_q4k_2048x512(self, x_bf16: np.ndarray, w_blocks: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        """Execute y[2048] = W_q4k[64, 2, 4736] @ x[512] on all 8 AIE2P columns."""
        x_u16 = np.ascontiguousarray(x_bf16, dtype=bfloat16).view(np.uint16)
        w_c = np.ascontiguousarray(w_blocks)
        if x_u16.shape != (512,) or w_c.shape != (64, 2, 4736):
            raise ValueError(f"Expected x=(512,) and w=(64,2,4736), got {x_u16.shape} and {w_c.shape}")
        y_u16 = np.empty((2048,), dtype=np.uint16)
        with self._lock:
            st = self._exec_slot_tiled_unlocked("q4k_down_8col", x_u16.ctypes.data, w_c.ctypes.data, 0, y_u16.ctypes.data, 0, 1)
        return y_u16.view(bfloat16), {"kernel_us": float(st.kernel_us), "total_us": float(st.total_us)}

    def npu_q8nx_matvec(self, x_bf16: np.ndarray, w_blocks: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        """Execute y[rb*32] = W_q8nx[rb, kc, 8704] @ x[kc*256] on all 8 AIE2P columns.

        Automatically tiles row blocks in a tight C++ loop for K=2048 (`kc=8`), K=4096 (`kc=16`,
        two K-halves summed), and K=512 (`kc=2`, 2048x512 down kernel). Falls back cleanly to
        exact CPU dequant for tiny K=256 (`kc=1`, e.g. `hc_attn_up`).
        """
        rb, kc, cb = w_blocks.shape
        if cb != 8704:
            raise ValueError(f"Expected 8704-byte Q8NX chunks, got {cb}")
        x_c = np.ascontiguousarray(x_bf16, dtype=bfloat16)
        if x_c.shape != (kc * 256,):
            raise ValueError(f"Input x shape {x_c.shape} does not match weight K={kc * 256}")

        if kc == 8 and (rb % 64) == 0 and DEFAULT_Q8NX_2048_XCLBIN.is_file():
            n_tiles = rb // 64
            x_u16 = x_c.view(np.uint16)
            w_c = np.ascontiguousarray(w_blocks)
            y_u16 = np.empty((rb * 32,), dtype=np.uint16)
            with self._lock:
                st = self._exec_slot_tiled_unlocked(
                    "q8nx_2048_32core",
                    x_u16.ctypes.data,
                    w_c.ctypes.data,
                    64 * 8 * 8704,
                    y_u16.ctypes.data,
                    2048 * 2,
                    n_tiles,
                )
            return y_u16.view(bfloat16), {"kernel_us": float(st.kernel_us), "total_us": float(st.total_us), "dispatches": float(n_tiles)}

        if kc == 8 and (rb % 16) == 0:
            n_tiles = rb // 16
            x_u16 = x_c.view(np.uint16)
            w_c = np.ascontiguousarray(w_blocks)
            y_u16 = np.empty((rb * 32,), dtype=np.uint16)
            with self._lock:
                st = self._exec_slot_tiled_unlocked(
                    "q8nx_gemv_8col",
                    x_u16.ctypes.data,
                    w_c.ctypes.data,
                    16 * 8 * 8704,
                    y_u16.ctypes.data,
                    512 * 2,
                    n_tiles,
                )
            return y_u16.view(bfloat16), {"kernel_us": float(st.kernel_us), "total_us": float(st.total_us), "dispatches": float(n_tiles)}

        if kc > 8 and (kc % 8) == 0 and (rb % 16) == 0:
            # Split K = 2048 * chunks into K=2048 NPU chunks (e.g. 4096, 6144, 10240, 17408) and sum on host.
            y_acc = np.zeros((rb * 32,), dtype=np.float32)
            k_us = 0.0
            t_us = 0.0
            disp = 0.0
            for c0 in range(0, kc, 8):
                w_chunk = np.ascontiguousarray(w_blocks[:, c0 : c0 + 8, :])
                x_chunk = x_c[c0 * 256 : (c0 + 8) * 256]
                yc, sc = self.npu_q8nx_matvec(x_chunk, w_chunk)
                y_acc += yc.astype(np.float32)
                k_us += sc["kernel_us"]
                t_us += sc["total_us"]
                disp += sc["dispatches"]
            return y_acc.astype(bfloat16), {
                "kernel_us": k_us,
                "total_us": t_us,
                "dispatches": disp,
            }

        if kc == 2 and (rb % 64) == 0:
            n_tiles = rb // 64
            x_u16 = x_c.view(np.uint16)
            w_c = np.ascontiguousarray(w_blocks)
            y_u16 = np.empty((rb * 32,), dtype=np.uint16)
            with self._lock:
                st = self._exec_slot_tiled_unlocked(
                    "q8nx_down_8col",
                    x_u16.ctypes.data,
                    w_c.ctypes.data,
                    64 * 2 * 8704,
                    y_u16.ctypes.data,
                    2048 * 2,
                    n_tiles,
                )
            return y_u16.view(bfloat16), {"kernel_us": float(st.kernel_us), "total_us": float(st.total_us), "dispatches": float(n_tiles)}

        # Fallback for narrow K=256 (e.g. hc_attn_up [256, 1, 8704])
        w_f32 = dequant_flm_q8nx_matrix(w_blocks)
        y = (w_f32 @ x_c.astype(np.float32)).astype(bfloat16)
        return y, {"kernel_us": 0.0, "total_us": 0.0, "dispatches": 0.0}

    def _run_bf16_gemm_slot(self, slot: str, n_tiles: int, seed: int) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        a = rng.uniform(-1.0, 1.0, size=(n_tiles, 32, 32)).astype(bfloat16)
        b = rng.uniform(-1.0, 1.0, size=(n_tiles, 32, 32)).astype(bfloat16)
        c = np.zeros_like(a)

        a_u16 = np.ascontiguousarray(a).view(np.uint16)
        b_u16 = np.ascontiguousarray(b).view(np.uint16)
        c_u16 = np.ascontiguousarray(c).view(np.uint16)

        with self._lock:
            stats = self._exec_slot_tiled_unlocked(slot, a_u16.ctypes.data, b_u16.ctypes.data, 0, c_u16.ctypes.data, 0, 1)

        ref = np.matmul(a.astype(np.float32), b.astype(np.float32)).astype(bfloat16).astype(np.float32)
        got = c_u16.view(bfloat16).astype(np.float32)
        max_abs_err = float(np.max(np.abs(got - ref)))
        cos = float(np.sum(got * ref) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
        flops = n_tiles * 2 * 32 * 32 * 32
        gflops = (flops / (stats.kernel_us * 1e-6)) / 1e9 if stats.kernel_us > 0 else 0.0
        return {
            "ok": max_abs_err <= 0.0625 and cos > 0.9999,
            "slot": slot,
            "device": self.device_name,
            "kernel": self.kernel_name,
            "tiles": int(stats.tiles),
            "kernel_us": round(float(stats.kernel_us), 2),
            "total_us": round(float(stats.total_us), 2),
            "gflops": round(gflops, 3),
            "max_abs_err": round(max_abs_err, 6),
            "cosine_similarity": round(cos, 8),
        }

    def run_bf16_gemm_verify(self, seed: int = 42) -> dict[str, Any]:
        return self._run_bf16_gemm_slot("gemm_1col", self.n_tiles, seed)

    def run_bf16_gemm_8col_verify(self, seed: int = 42, tiles: int = 128) -> dict[str, Any]:
        return self._run_bf16_gemm_slot("gemm_8col", tiles, seed)

    def run_q4k_qwen4_expert_verify(
        self,
        *,
        model_q4nx_path: Path | str | None = None,
        layer: int = 0,
        expert: int = 0,
        proj: str = "gate",
        seed: int = 42,
    ) -> dict[str, Any]:
        """Verify one REAL Qwen4 MoE expert (`gate`/`up`: 512x2048, or `down`: 2048x512) on all 8 AIE2P columns."""
        if proj not in ("gate", "up", "down"):
            raise ValueError("proj must be 'gate', 'up', or 'down'")
        q4nx = Path(model_q4nx_path) if model_q4nx_path else (DEFAULT_MODELS_DIR / "Qwen4-35B-A3B-NPU2" / "model.q4nx")
        if not q4nx.is_file():
            raise FileNotFoundError(f"Qwen4 model.q4nx not found at {q4nx}")
        tensor_name = f"model.layer.{layer}.mlp.{proj}_exps_proj.weight"
        rb_per_exp = 64 if proj == "down" else 16
        row_start = expert * rb_per_exp
        with safe_open(str(q4nx), framework="numpy", device="cpu") as sf:
            w_expert = np.ascontiguousarray(sf.get_slice(tensor_name)[row_start:row_start + rb_per_exp, :, :])

        rng = np.random.default_rng(seed)
        if proj == "down":
            x = rng.uniform(-0.5, 0.5, size=(512,)).astype(bfloat16)
            y_bf16, st = self.npu_q4k_2048x512(x, w_expert)
            slot, shape = "q4k_down_8col", [2048, 512]
        else:
            x = rng.uniform(-0.5, 0.5, size=(2048,)).astype(bfloat16)
            y_bf16, st = self.npu_q4k_512x2048(x, w_expert)
            slot, shape = "q4k_gemv_8col", [512, 2048]

        w_f32 = dequant_flm_q4k_matrix(w_expert)
        ref = (w_f32 @ x.astype(np.float32)).astype(bfloat16).astype(np.float32)
        got = y_bf16.astype(np.float32)
        max_abs_err = float(np.max(np.abs(got - ref)))
        cos = float(np.sum(got * ref) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
        bw_gbps = (w_expert.nbytes / (st["kernel_us"] * 1e-6)) / 1e9 if st["kernel_us"] > 0 else 0.0
        return {
            "ok": cos > 0.9995,
            "slot": slot,
            "device": self.device_name,
            "kernel": self.kernel_name,
            "model_tensor": tensor_name,
            "layer": layer,
            "expert": expert,
            "weight_bytes": int(w_expert.nbytes),
            "shape": shape,
            "kernel_us": round(st["kernel_us"], 2),
            "total_us": round(st["total_us"], 2),
            "effective_weight_bw_gbps": round(bw_gbps, 3),
            "max_abs_err": round(max_abs_err, 6),
            "cosine_similarity": round(cos, 8),
        }

    def run_q8nx_verify(
        self,
        *,
        model_q4nx_path: Path | str | None = None,
        layer: int = 0,
        tensor: str = "share_gate",
        seed: int = 42,
    ) -> dict[str, Any]:
        """Verify REAL Qwen4 Q8NX projection (`share_gate`, `share_up`, `share_down`, `qkv_proj`, `ssm_out_proj`, `k_proj`, `o_proj`)."""
        tensor_map = {
            "share_gate": f"model.layer.{layer}.mlp.share_gate_exps_proj.weight",
            "share_up": f"model.layer.{layer}.mlp.share_up_exps_proj.weight",
            "share_down": f"model.layer.{layer}.mlp.share_down_exps_proj.weight",
            "qkv_proj": f"model.layer.{layer}.linear_attn.qkv_proj.weight",
            "ssm_out_proj": f"model.layer.{layer}.linear_attn.ssm_out_proj.weight",
            "gate_proj": f"model.layer.{layer}.self_attn.gate_proj.weight",
            "k_proj": f"model.layer.{layer}.self_attn.k_proj.weight",
            "v_proj": f"model.layer.{layer}.self_attn.v_proj.weight",
            "q_proj": f"model.layer.{layer}.self_attn.q_proj.weight",
            "o_proj": f"model.layer.{layer}.self_attn.o_proj.weight",
        }
        if tensor not in tensor_map:
            raise ValueError(f"Unknown Q8NX tensor alias '{tensor}'; valid: {sorted(tensor_map)}")
        q4nx = Path(model_q4nx_path) if model_q4nx_path else (DEFAULT_MODELS_DIR / "Qwen4-35B-A3B-NPU2" / "model.q4nx")
        if not q4nx.is_file():
            raise FileNotFoundError(f"Qwen4 model.q4nx not found at {q4nx}")
        tensor_name = tensor_map[tensor]
        with safe_open(str(q4nx), framework="numpy", device="cpu") as sf:
            w = np.ascontiguousarray(sf.get_tensor(tensor_name))

        rb, kc, _ = w.shape
        out_dim, in_dim = rb * 32, kc * 256
        rng = np.random.default_rng(seed)
        x = rng.uniform(-0.5, 0.5, size=(in_dim,)).astype(bfloat16)

        y_bf16, st = self.npu_q8nx_matvec(x, w)
        w_f32 = dequant_flm_q8nx_matrix(w)
        ref = (w_f32 @ x.astype(np.float32)).astype(bfloat16).astype(np.float32)
        got = y_bf16.astype(np.float32)
        max_abs_err = float(np.max(np.abs(got - ref)))
        cos = float(np.sum(got * ref) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
        bw_gbps = (w.nbytes / (st["kernel_us"] * 1e-6)) / 1e9 if st["kernel_us"] > 0 else 0.0
        return {
            "ok": cos > 0.9995,
            "slot": "q8nx_down_8col" if kc == 2 else "q8nx_gemv_8col",
            "device": self.device_name,
            "kernel": self.kernel_name,
            "model_tensor": tensor_name,
            "layer": layer,
            "shape": [out_dim, in_dim],
            "weight_bytes": int(w.nbytes),
            "dispatches": int(st.get("dispatches", 1)),
            "kernel_us": round(st["kernel_us"], 2),
            "total_us": round(st["total_us"], 2),
            "effective_weight_bw_gbps": round(bw_gbps, 3),
            "max_abs_err": round(max_abs_err, 6),
            "cosine_similarity": round(cos, 8),
        }

    def run_m6_fast_verify(self, *, layer: int = 0, seed: int = 42) -> dict[str, Any]:
        """Verify accuracy & raw throughput of all 3 Milestone 6 1-BD 32-core int16xint8 kernels on real weights."""
        q4nx = DEFAULT_MODELS_DIR / "Qwen4-35B-A3B-NPU2" / "model.q4nx"
        if not q4nx.is_file():
            raise FileNotFoundError(f"Qwen4 model.q4nx not found at {q4nx}")
        rng = np.random.default_rng(seed)
        results: dict[str, Any] = {"device": self.device_name, "ok": True}

        with safe_open(str(q4nx), framework="numpy", device="cpu") as sf:
            w_qkv = np.ascontiguousarray(sf.get_tensor(f"model.layer.{layer}.linear_attn.qkv_proj.weight"))   # (256, 8, 8704)
            w_exp01 = np.ascontiguousarray(sf.get_slice(f"model.layer.{layer}.mlp.gate_exps_proj.weight")[0:32, :, :])  # 2 experts = (32, 8, 4736)

        # 1) q8nx_1024_fast (8 tiles = 8192x2048, 17.8 MB)
        x = rng.uniform(-0.5, 0.5, size=(2048,)).astype(bfloat16)
        x_u16 = np.ascontiguousarray(x).view(np.uint16)
        y_q8_u16 = np.empty((8192,), dtype=np.uint16)
        with self._lock:
            st1 = self._exec_slot_tiled_unlocked(
                "q8nx_1024_fast", x_u16.ctypes.data, w_qkv.ctypes.data, 32 * 8 * 8704,
                y_q8_u16.ctypes.data, 1024 * 2, 8,
            )
        w_qkv_f32 = dequant_flm_q8nx_matrix(w_qkv)
        ref1 = (w_qkv_f32 @ x.astype(np.float32)).astype(bfloat16).astype(np.float32)
        got1 = y_q8_u16.view(bfloat16).astype(np.float32)
        cos1 = float(np.sum(got1 * ref1) / (np.linalg.norm(got1) * np.linalg.norm(ref1) + 1e-12))
        err1 = float(np.max(np.abs(got1 - ref1)))
        bw1 = (w_qkv.nbytes / (st1.kernel_us * 1e-6)) / 1e9 if st1.kernel_us > 0 else 0.0
        results["q8nx_1024_fast"] = {
            "ok": cos1 > 0.9995, "shape": [8192, 2048], "tiles": 8,
            "kernel_us": round(float(st1.kernel_us), 2), "total_us": round(float(st1.total_us), 2),
            "bw_gbps": round(bw1, 3), "cosine_similarity": round(cos1, 8), "max_abs_err": round(err1, 6),
        }

        # 2) q4k_1024_fast (2 MoE experts = 1024x2048, 1.21 MB)
        y_q4_u16 = np.empty((1024,), dtype=np.uint16)
        with self._lock:
            st2 = self._exec_slot_tiled_unlocked(
                "q4k_1024_fast", x_u16.ctypes.data, w_exp01.ctypes.data, 0,
                y_q4_u16.ctypes.data, 0, 1,
            )
        ref2 = (dequant_flm_q4k_matrix(w_exp01) @ x.astype(np.float32)).astype(bfloat16).astype(np.float32)
        got2 = y_q4_u16.view(bfloat16).astype(np.float32)
        cos2 = float(np.sum(got2 * ref2) / (np.linalg.norm(got2) * np.linalg.norm(ref2) + 1e-12))
        err2 = float(np.max(np.abs(got2 - ref2)))
        bw2 = (w_exp01.nbytes / (st2.kernel_us * 1e-6)) / 1e9 if st2.kernel_us > 0 else 0.0
        results["q4k_1024_fast"] = {
            "ok": cos2 > 0.9995, "shape": [1024, 2048], "tiles": 1,
            "kernel_us": round(float(st2.kernel_us), 2), "total_us": round(float(st2.total_us), 2),
            "bw_gbps": round(bw2, 3), "cosine_similarity": round(cos2, 8), "max_abs_err": round(err2, 6),
        }

        # 3) q8nx_gemm_m8_fast (8 tokens x 8192x2048 = 8 tiles, 8x weight reuse!)
        xm = rng.uniform(-0.5, 0.5, size=(8, 2048)).astype(bfloat16)
        xm_packed = np.ascontiguousarray(xm.reshape(8, 8, 256).transpose(1, 0, 2).reshape(8 * 2048)).view(np.uint16)
        ym_raw = np.empty((8, 32, 8, 32), dtype=np.uint16)
        with self._lock:
            st3 = self._exec_slot_tiled_unlocked(
                "q8nx_gemm_m8_fast", xm_packed.ctypes.data, w_qkv.ctypes.data, 32 * 8 * 8704,
                ym_raw.ctypes.data, 8 * 1024 * 2, 8,
            )
        got3 = ym_raw.view(bfloat16).transpose(2, 0, 1, 3).reshape(8, 8192).astype(np.float32)
        ref3 = (xm.astype(np.float32) @ w_qkv_f32.T).astype(bfloat16).astype(np.float32)
        cos3 = float(np.sum(got3 * ref3) / (np.linalg.norm(got3) * np.linalg.norm(ref3) + 1e-12))
        err3 = float(np.max(np.abs(got3 - ref3)))
        eff_gflops = (2.0 * 8 * 8192 * 2048 / (st3.kernel_us * 1e-6)) / 1e9 if st3.kernel_us > 0 else 0.0
        results["q8nx_gemm_m8_fast"] = {
            "ok": cos3 > 0.9995, "shape": [8, 8192, 2048], "tiles": 8,
            "kernel_us": round(float(st3.kernel_us), 2), "total_us": round(float(st3.total_us), 2),
            "gflops": round(eff_gflops, 2), "cosine_similarity": round(cos3, 8), "max_abs_err": round(err3, 6),
        }
        results["ok"] = bool(results["q8nx_1024_fast"]["ok"] and results["q4k_1024_fast"]["ok"] and results["q8nx_gemm_m8_fast"]["ok"])
        return results

    def run_m7_verify(self, *, layer: int = 0, seed: int = 42) -> dict[str, Any]:
        """Verify accuracy & raw throughput of Milestone 7 host-pre-quantized `q8nx_1024_m7` & M=16 `mmul<8,8,8>` kernels."""
        q4nx = DEFAULT_MODELS_DIR / "Qwen4-35B-A3B-NPU2" / "model.q4nx"
        if not q4nx.is_file():
            raise FileNotFoundError(f"Qwen4 model.q4nx not found at {q4nx}")
        rng = np.random.default_rng(seed)
        results: dict[str, Any] = {"device": self.device_name, "ok": True}

        with safe_open(str(q4nx), framework="numpy", device="cpu") as sf:
            w_qkv = np.ascontiguousarray(sf.get_tensor(f"model.layer.{layer}.linear_attn.qkv_proj.weight"))
        w_qkv_f32 = dequant_flm_q8nx_matrix(w_qkv)

        # 1) q8nx_1024_m7 (host pre-quantized int16 X, 8 tiles = 8192x2048)
        x1 = rng.uniform(-0.5, 0.5, size=(2048,)).astype(np.float32)
        in0_m1 = np.zeros((2, 2176), dtype=np.uint8)
        for h in range(2):
            xg = x1[h * 1024:(h + 1) * 1024].reshape(32, 32)
            amax = np.max(np.abs(xg), axis=1)
            scales = np.where(amax > 0, amax / 32767.0, 0.0).astype(np.float32)
            inv_s = np.where(amax > 0, 32767.0 / np.maximum(amax, 1e-30), 0.0).astype(np.float32)
            xq = np.clip(np.rint(xg * inv_s[:, None]), -32767, 32767).astype(np.int16).reshape(-1)
            in0_m1[h, :2048] = xq.view(np.uint8)
            in0_m1[h, 2048:] = scales.view(np.uint8)
        in0_m1 = np.ascontiguousarray(in0_m1)
        y1_u16 = np.empty((8192,), dtype=np.uint16)
        with self._lock:
            st1 = self._exec_slot_tiled_unlocked(
                "q8nx_1024_m7", in0_m1.ctypes.data, w_qkv.ctypes.data, 32 * 8 * 8704,
                y1_u16.ctypes.data, 1024 * 2, 8,
            )
        ref1 = (w_qkv_f32 @ x1).astype(bfloat16).astype(np.float32)
        got1 = y1_u16.view(bfloat16).astype(np.float32)
        cos1 = float(np.sum(got1 * ref1) / (np.linalg.norm(got1) * np.linalg.norm(ref1) + 1e-12))
        err1 = float(np.max(np.abs(got1 - ref1)))
        bw1 = (w_qkv.nbytes / (st1.kernel_us * 1e-6)) / 1e9 if st1.kernel_us > 0 else 0.0
        results["q8nx_1024_m7"] = {
            "ok": cos1 > 0.9995, "shape": [8192, 2048], "tiles": 8,
            "kernel_us": round(float(st1.kernel_us), 2), "total_us": round(float(st1.total_us), 2),
            "bw_gbps": round(bw1, 3), "cosine_similarity": round(cos1, 8), "max_abs_err": round(err1, 6),
        }

        # 2) q8nx_gemm_m16_m7 (M=16 tokens, native AIE2P mmul<8,8,8,int8,int8> 512 MACs/cycle!)
        xm = rng.uniform(-0.5, 0.5, size=(16, 2048)).astype(np.float32)
        in0_m16 = np.zeros((2, 18432), dtype=np.uint8)
        for h in range(2):
            xq_buf = np.zeros((4, 8, 4, 2, 8, 8), dtype=np.int8)
            xs_buf = np.zeros((4, 8, 16), dtype=np.float32)
            for k in range(4):
                for g in range(8):
                    col_off = ((h * 4 + k) * 8 + g) * 32
                    blk = xm[:, col_off:col_off + 32]  # (16, 32)
                    amax = np.max(np.abs(blk), axis=1)
                    scales = np.where(amax > 0, amax / 127.0, 0.0).astype(np.float32)
                    inv_s = np.where(amax > 0, 127.0 / np.maximum(amax, 1e-30), 0.0).astype(np.float32)
                    q = np.clip(np.rint(blk * inv_s[:, None]), -127, 127).astype(np.int8)  # (16, 32)
                    xs_buf[k, g, :] = scales
                    # Reshape (2_mhalves, 8_m, 4_k8, 8_c) -> transpose to (4_k8, 2_mhalves, 8_m, 8_c)
                    xq_buf[k, g] = q.reshape(2, 8, 4, 8).transpose(2, 0, 1, 3)
            in0_m16[h, :16384] = xq_buf.reshape(-1).view(np.uint8)
            in0_m16[h, 16384:] = xs_buf.reshape(-1).view(np.uint8)
        in0_m16 = np.ascontiguousarray(in0_m16)
        ym_raw = np.empty((8, 32, 16, 32), dtype=np.uint16)
        with self._lock:
            st2 = self._exec_slot_tiled_unlocked(
                "q8nx_gemm_m16_m7", in0_m16.ctypes.data, w_qkv.ctypes.data, 32 * 8 * 8704,
                ym_raw.ctypes.data, 16 * 1024 * 2, 8,
            )
        got2 = ym_raw.view(bfloat16).transpose(2, 0, 1, 3).reshape(16, 8192).astype(np.float32)
        ref2 = (xm @ w_qkv_f32.T).astype(bfloat16).astype(np.float32)
        cos2 = float(np.sum(got2 * ref2) / (np.linalg.norm(got2) * np.linalg.norm(ref2) + 1e-12))
        err2 = float(np.max(np.abs(got2 - ref2)))
        eff_gflops = (2.0 * 16 * 8192 * 2048 / (st2.kernel_us * 1e-6)) / 1e9 if st2.kernel_us > 0 else 0.0
        bw2 = (w_qkv.nbytes / (st2.kernel_us * 1e-6)) / 1e9 if st2.kernel_us > 0 else 0.0
        results["q8nx_gemm_m16_m7"] = {
            "ok": cos2 > 0.9990, "shape": [16, 8192, 2048], "tiles": 8,
            "kernel_us": round(float(st2.kernel_us), 2), "total_us": round(float(st2.total_us), 2),
            "bw_gbps": round(bw2, 3), "gflops": round(eff_gflops, 2),
            "cosine_similarity": round(cos2, 8), "max_abs_err": round(err2, 6),
        }
        results["ok"] = bool(results["q8nx_1024_m7"]["ok"] and results["q8nx_gemm_m16_m7"]["ok"])
        return results

    def status(self) -> dict[str, Any]:
        return {
            "lib_exists": self.lib_path.is_file(),
            "xclbin_exists": self.xclbin_path.is_file(),
            "insts_exists": self.insts_path.is_file(),
            "gemm_8col_ready": DEFAULT_GEMM8_XCLBIN.is_file() and DEFAULT_GEMM8_INSTS.is_file(),
            "q4k_gemv_8col_ready": DEFAULT_Q4K_XCLBIN.is_file() and DEFAULT_Q4K_INSTS.is_file(),
            "q4k_down_8col_ready": DEFAULT_Q4K_DOWN_XCLBIN.is_file() and DEFAULT_Q4K_DOWN_INSTS.is_file(),
            "q8nx_gemv_8col_ready": DEFAULT_Q8NX_XCLBIN.is_file() and DEFAULT_Q8NX_INSTS.is_file(),
            "q8nx_down_8col_ready": DEFAULT_Q8NX_DOWN_XCLBIN.is_file() and DEFAULT_Q8NX_DOWN_INSTS.is_file(),
            "q8nx_2048_32core_ready": DEFAULT_Q8NX_2048_XCLBIN.is_file() and DEFAULT_Q8NX_2048_INSTS.is_file(),
            "m6_fast_kernels_ready": (
                DEFAULT_Q4K_FAST_XCLBIN.is_file()
                and DEFAULT_Q8NX_FAST_XCLBIN.is_file()
                and DEFAULT_Q8NX_M8_XCLBIN.is_file()
            ),
            "m7_kernels_ready": (
                DEFAULT_Q8NX_M7_XCLBIN.is_file()
                and DEFAULT_Q8NX_M7_INSTS.is_file()
                and DEFAULT_Q8NX_M16_M7_XCLBIN.is_file()
                and DEFAULT_Q8NX_M16_M7_INSTS.is_file()
            ),
            "cpp_qwen4_runner_ready": bool(self._lib is not None and hasattr(self._lib, "hearth_qwen4_open")),
            "accel_device_exists": Path("/dev/accel/accel0").exists(),
            "memlock": memlock_status(),
            "pool_open": self._pool is not None,
            "registered_slots": sorted(self._registered_slots),
            "active_slot": self._last_slot,
            "device_name": self.device_name,
            "kernel_name": self.kernel_name,
            "last_error": self.last_error,
            "n_tiles": self.n_tiles,
        }
