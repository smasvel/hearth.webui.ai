"""Machine-profile-aware Qwen4 GGUF -> AMD NPU (FLM / Q4NX) converter.

Inspects the current machine's AMD NPU stack (AIE2P / XDNA2 vs AIE2 / XDNA1,
column count, firmware, memlock limit, RAM/swap/disk, and installed FLM xclbins),
reads single- or multi-shard Qwen4 (`qwen4exp`) GGUF files natively without
requiring a 33 GB pre-merge, maps 100% of tensors (splitting Qwen4's fused
`attn_qkv_gate` and `ssm_beta_alpha` projections to match FLM's Gated DeltaNet
layout while preserving Hyper-Connections, Attention Indexer, and PLE weights),
and writes FLM-compatible `model.q4nx` (safetensors) + sidecar/config/manifest
artifacts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
try:
    import resource
except ImportError:
    resource = None  # Windows
import shutil
import struct
import subprocess
import sys
import time
from typing import Any, Callable

from hearth.backends import gguf_shards
from hearth.core import host_profile

CONVERTER_ROOT = Path(os.environ.get(
    "FLM_CONVERTER_ROOT", str(Path.home() / ".local/share/hearth/FLM_Q4NX_Converter")
)).expanduser()
CONVERTER_PYTHON = Path(os.environ.get(
    "FLM_CONVERTER_PYTHON", str(CONVERTER_ROOT / "venv/bin/python")
)).expanduser()
GGUF_PY_DIR = Path(os.environ.get(
    "FLM_GGUF_PY", str(Path.home() / ".local/share/hearth/llama.cpp/gguf-py")
)).expanduser()
FLM_XCLBIN_ROOT = Path(os.environ.get(
    "FLM_XCLBIN_ROOT", "/opt/fastflowlm/share/flm/xclbins"
))
DEFAULT_OUTPUT_ROOT = Path(os.environ.get(
    "FLM_CONVERSION_OUTPUT_ROOT", str(Path.home() / ".config/flm/conversions")
)).expanduser()
DEFAULT_SEARCH_ROOTS = (
    Path.home() / ".lmstudio" / "models",
    Path.home() / ".cache" / "huggingface" / "hub",
)

# GGML quantization type IDs -> (name, block_elements, type_bytes)
GGML_TYPE_INFO: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
}

_GGUF_FIXED_SCALAR_SIZES = {
    0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8,
}
_GGUF_SCALAR_FMTS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}

_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


class Qwen4NpuError(RuntimeError):
    """Raised when Qwen4 GGUF inspection or AMD NPU conversion cannot proceed."""


@dataclass(frozen=True)
class NpuMachineProfile:
    os_name: str
    arch: str
    ram_gb: float
    swap_gb: float
    vram_gb: float | None
    has_npu: bool
    npu_device: str | None
    npu_platform: str          # "aie2p", "aie2", "none", "unknown"
    npu_cols: int
    npu_fw_version: str | None
    drm_version: str | None
    kernel: str | None
    kernel_ok: bool | None
    memlock_limit_bytes: int | None
    memlock_ok: bool
    flm_binary: str | None
    flm_version: str | None
    xclbin_dirs: tuple[str, ...]
    has_qwen36_35b_xclbins: bool
    has_qwen4_xclbins: bool
    converter_available: bool
    converter_python: str | None
    output_free_gb: float
    # Machine-tailored conversion defaults
    row_block_size: int
    col_block_size: int
    parallel_size: int
    keep_block_in_2d: bool
    recommended_ple_mode: str  # "sidecar" or "embed"
    recommended_ctx_len: int
    recommended_expert_chunk: int
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _probe_flm_validate() -> dict[str, Any]:
    flm_bin = shutil.which("flm")
    if not flm_bin:
        return {}
    try:
        proc = subprocess.run(
            [flm_bin, "validate", "--json"],
            capture_output=True, text=True, timeout=15, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    raw = (proc.stdout or "").strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end <= start:
        return {}
    try:
        data = json.loads(raw[start:end + 1])
        return data if isinstance(data, dict) else {}
    except ValueError:
        return {}


def _probe_flm_version(flm_bin: str | None) -> str | None:
    if not flm_bin:
        return None
    try:
        proc = subprocess.run(
            [flm_bin, "--version"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        out = (proc.stdout or proc.stderr or "").strip().splitlines()
        return out[0].strip() if out else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _current_memlock_limit() -> tuple[int | None, bool]:
    if resource is None:
        return None, True
    try:
        soft, _hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        if soft == resource.RLIM_INFINITY:
            return None, True
        return int(soft), int(soft) >= 1024 * 1024 * 1024
    except (AttributeError, OSError, ValueError):
        return None, False


def detect_npu_machine_profile(
    output_dir: Path | str | None = None,
    *,
    host: host_profile.HostProfile | None = None,
    flm_validate_data: dict[str, Any] | None = None,
) -> NpuMachineProfile:
    """Detect AMD NPU hardware, FLM stack, RAM/disk capacity, and optimal Q4NX tiling."""
    hp = host or host_profile.detect_host_profile()
    flm_bin = shutil.which("flm") if flm_validate_data is None else ("/usr/bin/flm" if flm_validate_data else None)
    flm_ver = _probe_flm_version(flm_bin) if flm_validate_data is None else (flm_validate_data.get("flm_version") or None)
    val = flm_validate_data if flm_validate_data is not None else _probe_flm_validate()

    devices = val.get("devices") if isinstance(val.get("devices"), list) else []
    first_dev = devices[0] if devices and isinstance(devices[0], dict) else {}
    npu_device = first_dev.get("device") or ("/dev/accel/accel0" if Path("/dev/accel/accel0").exists() else None)
    has_npu = bool(hp.has_npu or val.get("amd_device_found") or npu_device)
    npu_platform = str(val.get("npu_platform") or ("aie2p" if has_npu else "none")).lower()
    npu_cols = int(first_dev.get("cols") or (8 if npu_platform == "aie2p" else (4 if npu_platform == "aie2" else 0)))

    fw_version = None
    if first_dev and "fw_major" in first_dev:
        fw_version = f"{first_dev.get('fw_major')}.{first_dev.get('fw_minor')}.{first_dev.get('fw_patch')}.{first_dev.get('fw_build')}"

    memlock_bytes, memlock_ok = _current_memlock_limit()
    if "memlock_ok" in val:
        memlock_ok = bool(val.get("memlock_ok"))
        raw_ml = val.get("memlock_limit")
        if isinstance(raw_ml, (int, str)) and str(raw_ml).isdigit():
            memlock_bytes = int(raw_ml)

    xclbin_dirs: tuple[str, ...] = ()
    if FLM_XCLBIN_ROOT.is_dir():
        xclbin_dirs = tuple(sorted(p.name for p in FLM_XCLBIN_ROOT.iterdir() if p.is_dir()))
    has_qwen36_35b = any("qwen3.6-35b-a3b" in d.lower() for d in xclbin_dirs)
    has_qwen4_xcl = any("qwen4" in d.lower() for d in xclbin_dirs)

    target_dir = Path(output_dir).expanduser() if output_dir else DEFAULT_OUTPUT_ROOT
    probe_dir = target_dir
    while not probe_dir.exists() and probe_dir.parent != probe_dir:
        probe_dir = probe_dir.parent
    try:
        free_gb = round(shutil.disk_usage(probe_dir).free / (1024 ** 3), 2)
    except OSError:
        free_gb = 0.0

    # Optimal FLM Q4NX tiling based on AMD NPU generation:
    # AIE2P (XDNA2, Ryzen AI 300/400 Strix/Krackan, 8 cols) uses 32x256 Q4_K blocks (4,736 B/chunk).
    # AIE2 (XDNA1, Ryzen 7040/8040 Hawk/Phoenix, 4 cols) uses 32x128 blocks.
    if npu_platform == "aie2" and npu_cols <= 4:
        row_block_size, col_block_size, parallel_size = 32, 128, 32
    else:
        row_block_size, col_block_size, parallel_size = 32, 256, 32

    # Memory-aware tuning for Qwen4-35B-A3B (~22 GB core + ~10.8 GB PLE n-gram table):
    if hp.ram_gb < 56.0:
        recommended_ple_mode = "sidecar"
        recommended_expert_chunk = 32
    else:
        recommended_ple_mode = "embed"
        recommended_expert_chunk = 64

    if hp.ram_gb >= 64.0:
        recommended_ctx_len = 65536
    elif hp.ram_gb >= 36.0:
        recommended_ctx_len = 32768
    else:
        recommended_ctx_len = 16384

    converter_py = str(CONVERTER_PYTHON) if CONVERTER_PYTHON.is_file() else None
    converter_available = bool(converter_py and (CONVERTER_ROOT / "q4nx" / "model_converter.py").is_file())

    warnings: list[str] = []
    if not has_npu:
        warnings.append("No AMD Ryzen AI NPU (/dev/accel/accel0) detected on this host; conversion can still run with --allow-no-npu.")
    if has_npu and not memlock_ok:
        warnings.append(
            "Current shell RLIMIT_MEMLOCK is restricted "
            f"({memlock_bytes} bytes). FLM runtime requires unlimited memlock "
            "(systemd LimitMEMLOCK=infinity or `ulimit -l unlimited`) to run NPU models."
        )
    if flm_bin and not has_qwen4_xcl:
        if has_qwen36_35b:
            warnings.append(
                f"Installed {flm_ver or 'FLM'} ships Qwen3.6-35B-A3B-NPU2 xclbins (matching Qwen4-35B-A3B's "
                "40-layer 256x8 MoE + Gated DeltaNet core) but does not yet include native `qwen4exp` "
                "xclbins for Hyper-Connections, Attention Indexer, or PLE n-gram tables. "
                "The converted `model.q4nx` + manifest preserves all tensors for NPU2/hybrid runtime use."
            )
        else:
            warnings.append("No Qwen4 or Qwen3.6-35B-A3B NPU2 xclbin directory found under FLM xclbins.")
    if hp.ram_gb < 32.0:
        warnings.append(f"Host RAM ({hp.ram_gb:.1f} GB) is tight for a 35B-A3B model (~22 GB core Q4NX + ~11 GB PLE table).")

    return NpuMachineProfile(
        os_name=hp.os_name,
        arch=hp.arch,
        ram_gb=hp.ram_gb,
        swap_gb=hp.swap_gb,
        vram_gb=hp.vram_gb,
        has_npu=has_npu,
        npu_device=npu_device,
        npu_platform=npu_platform,
        npu_cols=npu_cols,
        npu_fw_version=fw_version,
        drm_version=str(val.get("drm_version")) if val.get("drm_version") is not None else None,
        kernel=str(val.get("kernel")) if val.get("kernel") is not None else None,
        kernel_ok=bool(val["kernel_ok"]) if "kernel_ok" in val else None,
        memlock_limit_bytes=memlock_bytes,
        memlock_ok=memlock_ok,
        flm_binary=flm_bin,
        flm_version=flm_ver,
        xclbin_dirs=xclbin_dirs,
        has_qwen36_35b_xclbins=has_qwen36_35b,
        has_qwen4_xclbins=has_qwen4_xcl,
        converter_available=converter_available,
        converter_python=converter_py,
        output_free_gb=free_gb,
        row_block_size=row_block_size,
        col_block_size=col_block_size,
        parallel_size=parallel_size,
        keep_block_in_2d=True,
        recommended_ple_mode=recommended_ple_mode,
        recommended_ctx_len=recommended_ctx_len,
        recommended_expert_chunk=recommended_expert_chunk,
        warnings=tuple(warnings),
    )


# ---------------------------------------------------------------------------
# Pure-Python Multi-Shard GGUF v2/v3 Reader
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GgufTensorEntry:
    name: str
    shape: tuple[int, ...]     # GGUF ne0, ne1, ... (ne0 = innermost / columns)
    ggml_type: int
    ggml_type_name: str
    shard_path: Path
    data_offset: int           # absolute file offset in shard_path
    nbytes: int


def _gguf_tensor_nbytes(shape: tuple[int, ...], ggml_type: int) -> int:
    info = GGML_TYPE_INFO.get(ggml_type)
    if info is None:
        raise Qwen4NpuError(f"Unsupported GGML tensor type ID {ggml_type}")
    _name, block_elems, type_bytes = info
    nelems = 1
    for dim in shape:
        nelems *= int(dim)
    if nelems % block_elems != 0:
        raise Qwen4NpuError(
            f"Tensor element count {nelems} (shape={shape}) is not divisible by "
            f"{info[0]} block size {block_elems}"
        )
    return (nelems // block_elems) * type_bytes


def _read_gguf_string(f) -> str:
    raw_len = f.read(8)
    if len(raw_len) < 8:
        raise Qwen4NpuError("Truncated GGUF string length")
    length = struct.unpack("<Q", raw_len)[0]
    return f.read(length).decode("utf-8", errors="replace")


def _read_gguf_value(f, vtype: int, *, keep_large_arrays: bool = False) -> Any:
    if vtype in _GGUF_SCALAR_FMTS:
        size = _GGUF_FIXED_SCALAR_SIZES[vtype]
        return struct.unpack(_GGUF_SCALAR_FMTS[vtype], f.read(size))[0]
    if vtype == 8:
        return _read_gguf_string(f)
    if vtype == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if not keep_large_arrays and cnt > 64:
            if et in _GGUF_FIXED_SCALAR_SIZES:
                f.seek(cnt * _GGUF_FIXED_SCALAR_SIZES[et], 1)
            elif et == 8:
                for _ in range(cnt):
                    slen = struct.unpack("<Q", f.read(8))[0]
                    f.seek(slen, 1)
            else:
                for _ in range(cnt):
                    _read_gguf_value(f, et, keep_large_arrays=False)
            return {"_skipped_array_len": int(cnt), "_elem_type": int(et)}
        return [_read_gguf_value(f, et, keep_large_arrays=keep_large_arrays) for _ in range(cnt)]
    raise Qwen4NpuError(f"Unknown GGUF metadata value type: {vtype}")


def _align_up(offset: int, alignment: int) -> int:
    return ((offset + alignment - 1) // alignment) * alignment


def resolve_gguf_shards(source: Path | str) -> list[Path]:
    """Resolve a single GGUF file, shard file, or directory into ordered shard paths."""
    path = Path(source).expanduser().resolve()
    if path.is_dir():
        ggufs = sorted(
            p for p in path.glob("*.gguf")
            if p.is_file() and not p.name.lower().startswith("mmproj")
        )
        if not ggufs:
            raise Qwen4NpuError(f"No GGUF model files found in directory: {path}")
        path = ggufs[0]
    if not path.is_file() or path.suffix.lower() != ".gguf":
        raise Qwen4NpuError(f"Not a GGUF file: {path}")
    group = gguf_shards.local_shard_group(path)
    expected = gguf_shards.local_shard_count(path)
    if expected > 1 and len(group) != expected:
        raise Qwen4NpuError(
            f"Incomplete GGUF shard set for {path.name}: found {len(group)} of {expected} shards."
        )
    return sorted(group)


def discover_qwen4_ggufs(search_roots: tuple[Path, ...] = DEFAULT_SEARCH_ROOTS) -> list[Path]:
    """Discover primary Qwen4 GGUF shard files across local model directories."""
    found: list[Path] = []
    seen: set[Path] = set()
    for root in search_roots:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*.gguf")):
            if "/blobs/" in p.as_posix() or p.name.lower().startswith("mmproj"):
                continue
            if gguf_shards.is_secondary_shard(p.name):
                continue
            low = p.as_posix().lower()
            if "qwen4" not in low and "qwen-4" not in low:
                continue
            resolved = p.resolve()
            if resolved not in seen and resolved.is_file():
                seen.add(resolved)
                found.append(resolved)
    return found


class GgufShardSet:
    """Read merged metadata and tensor indices across a 1..N shard GGUF model."""

    def __init__(self, shards: list[Path]):
        if not shards:
            raise Qwen4NpuError("No GGUF shard paths provided.")
        self.shards: tuple[Path, ...] = tuple(shards)
        self.metadata: dict[str, Any] = {}
        self.tensors: dict[str, GgufTensorEntry] = {}
        self.total_source_bytes: int = sum(p.stat().st_size for p in self.shards)
        self._load_headers()

    @classmethod
    def open(cls, source: Path | str) -> "GgufShardSet":
        return cls(resolve_gguf_shards(source))

    def _load_headers(self) -> None:
        for shard in self.shards:
            with shard.open("rb") as f:
                magic = f.read(4)
                if magic != b"GGUF":
                    raise Qwen4NpuError(f"Invalid GGUF magic in {shard.name}: {magic!r}")
                ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
                if ver not in (2, 3):
                    raise Qwen4NpuError(f"Unsupported GGUF version {ver} in {shard.name}")
                shard_meta: dict[str, Any] = {}
                for _ in range(n_kv):
                    key = _read_gguf_string(f)
                    vtype = struct.unpack("<I", f.read(4))[0]
                    keep = key in (
                        "general.tags", "qwen4exp.ple.layers", "qwen4exp.rope.dimension_sections",
                        "qwen4exp.attention.recurrent_layers", "qwen4exp.attention.compress_ratios",
                    )
                    val = _read_gguf_value(f, vtype, keep_large_arrays=keep)
                    shard_meta[key] = val
                    if key not in self.metadata:
                        self.metadata[key] = val

                alignment = int(shard_meta.get("general.alignment") or self.metadata.get("general.alignment") or 32)
                raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
                for _ in range(n_tensors):
                    tname = _read_gguf_string(f)
                    ndims = struct.unpack("<I", f.read(4))[0]
                    dims = struct.unpack(f"<{ndims}Q", f.read(8 * ndims))
                    ttype, rel_off = struct.unpack("<IQ", f.read(12))
                    raw_tensors.append((tname, tuple(int(d) for d in dims), int(ttype), int(rel_off)))

                data_base = _align_up(f.tell(), alignment)
                for tname, dims, ttype, rel_off in raw_tensors:
                    info = GGML_TYPE_INFO.get(ttype)
                    tname_label = info[0] if info else f"UNKNOWN_{ttype}"
                    nbytes = _gguf_tensor_nbytes(dims, ttype)
                    self.tensors[tname] = GgufTensorEntry(
                        name=tname,
                        shape=dims,
                        ggml_type=ttype,
                        ggml_type_name=tname_label,
                        shard_path=shard,
                        data_offset=data_base + rel_off,
                        nbytes=nbytes,
                    )

    @property
    def architecture(self) -> str:
        return str(self.metadata.get("general.architecture") or "").strip().lower()

    def arch_field(self, suffix: str, default: Any = None) -> Any:
        arch = self.architecture
        if arch:
            key = f"{arch}.{suffix}"
            if key in self.metadata:
                return self.metadata[key]
        for k, v in self.metadata.items():
            if k.endswith(f".{suffix}"):
                return v
        return default

    def read_tensor_bytes(self, name: str) -> bytes:
        entry = self.tensors[name]
        with entry.shard_path.open("rb") as f:
            f.seek(entry.data_offset)
            data = f.read(entry.nbytes)
        if len(data) != entry.nbytes:
            raise Qwen4NpuError(
                f"Short read for tensor {name} in {entry.shard_path.name}: "
                f"expected {entry.nbytes} bytes, got {len(data)}"
            )
        return data

    def read_tensor_slice(self, name: str, rel_offset: int, length: int) -> bytes:
        """Read a byte slice of a tensor directly from its shard without loading the whole tensor."""
        entry = self.tensors[name]
        with entry.shard_path.open("rb") as f:
            f.seek(entry.data_offset + rel_offset)
            data = f.read(length)
        if len(data) != length:
            raise Qwen4NpuError(
                f"Short slice read for tensor {name} in {entry.shard_path.name}: "
                f"expected {length} bytes, got {len(data)}"
            )
        return data

    def summary(self) -> dict[str, Any]:
        arch = self.architecture
        qtypes: dict[str, int] = {}
        for t in self.tensors.values():
            qtypes[t.ggml_type_name] = qtypes.get(t.ggml_type_name, 0) + 1
        return {
            "name": self.metadata.get("general.name") or self.shards[0].stem,
            "architecture": arch,
            "shards": [str(p) for p in self.shards],
            "shard_count": len(self.shards),
            "total_source_gb": round(self.total_source_bytes / (1024 ** 3), 2),
            "tensor_count": len(self.tensors),
            "quant_type_counts": dict(sorted(qtypes.items())),
            "block_count": int(self.arch_field("block_count") or 0),
            "embedding_length": int(self.arch_field("embedding_length") or 0),
            "context_length": int(self.arch_field("context_length") or 0),
            "head_count": int(self.arch_field("attention.head_count") or 0),
            "head_count_kv": int(self.arch_field("attention.head_count_kv") or 0),
            "key_length": int(self.arch_field("attention.key_length") or 0),
            "value_length": int(self.arch_field("attention.value_length") or 0),
            "full_attention_interval": int(self.arch_field("full_attention_interval") or 4),
            "expert_count": int(self.arch_field("expert_count") or 0),
            "expert_used_count": int(self.arch_field("expert_used_count") or 0),
            "expert_feed_forward_length": int(self.arch_field("expert_feed_forward_length") or 0),
            "expert_shared_feed_forward_length": int(self.arch_field("expert_shared_feed_forward_length") or 0),
            "ssm_state_size": int(self.arch_field("ssm.state_size") or 0),
            "ssm_inner_size": int(self.arch_field("ssm.inner_size") or 0),
            "ssm_group_count": int(self.arch_field("ssm.group_count") or 0),
            "ssm_time_step_rank": int(self.arch_field("ssm.time_step_rank") or 0),
            "hyper_connection_count": int(self.arch_field("hyper_connection.count") or 0),
            "hyper_connection_low_rank": int(self.arch_field("hyper_connection.low_rank") or 0),
            "indexer_head_count": int(self.arch_field("attention.indexer.head_count") or 0),
            "indexer_top_k": int(self.arch_field("attention.indexer.top_k") or 0),
            "ple_layers": self.arch_field("ple.layers") or [],
            "ple_ngram_size": int(self.arch_field("ple.ngram_size") or 0),
            "ple_embedding_length": int(self.arch_field("embedding_length_per_layer_input") or 0),
        }


# ---------------------------------------------------------------------------
# Qwen4 (`qwen4exp`) -> FLM AIE2P Q4NX Tensor Mapping & Conversion Plan
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TensorConversionAction:
    gguf_name: str
    category: str              # core_flm_npu2 | qwen4_hyper_connection | qwen4_attention_indexer | qwen4_ple
    outputs: tuple[str, ...]   # 1 output name, or 2 when splitting fused tensors
    operation: str             # pack_q4k | pack_q8nx | bf16 | f32 | split_qkv_gate | split_beta_alpha | ple_sidecar | skip
    layer_id: int | None
    source_type: str
    source_shape: tuple[int, ...]
    source_bytes: int
    est_output_bytes: int


def _estimate_packed_bytes(shape: tuple[int, ...], op: str, row_blk: int, col_blk: int) -> int:
    if op == "skip":
        return 0
    nelems = 1
    for d in shape:
        nelems *= int(d)
    if op == "bf16":
        return nelems * 2
    if op == "f32":
        return nelems * 4
    if op == "ple_sidecar":
        return (nelems // 32) * 18  # raw IQ4_NL byte preservation
    cols = int(shape[0])
    rows = nelems // cols
    if op in ("pack_q4k", "split_qkv_gate"):
        # FLM q4k_block_t: 32x256 -> 4,736 bytes (4.625 bits/weight)
        r_blocks = math.ceil(rows / row_blk)
        c_blocks = math.ceil(cols / col_blk)
        bytes_per_chunk = (
            (col_blk // 32) * row_blk            # uint8 scales
            + (col_blk // 32) * row_blk          # uint8 mins
            + col_blk * (row_blk // 2)           # uint4 nibbles
            + (col_blk // 256) * row_blk * 2     # bf16 S
            + (col_blk // 256) * row_blk * 2     # bf16 M
        )
        return r_blocks * c_blocks * bytes_per_chunk
    if op == "pack_q8nx":
        # Q8NX: 1 byte weight + 2 bytes BF16 scale per 32 weights (~1.0625 B/weight)
        return int(nelems * 1.0625)
    if op == "split_beta_alpha":
        return nelems * 2  # BF16 transposed
    return nelems * 2


def classify_qwen4_tensor(
    entry: GgufTensorEntry,
    *,
    ple_mode: str = "sidecar",
    target_quant: str = "auto",
    row_blk: int = 32,
    col_blk: int = 256,
) -> TensorConversionAction | None:
    """Map one Qwen4 (`qwen4exp`) GGUF tensor to its FLM/NPU2 output action."""
    name = entry.name

    def _quant_op() -> str:
        if target_quant == "q8_0":
            return "pack_q8nx"
        if target_quant == "q4_k":
            return "pack_q4k"
        # auto: preserve Q4_K natively as FLM q4k_block_t, preserve Q8_0 natively as Q8NX, else Q4_K/BF16
        if entry.ggml_type_name == "Q4_K":
            return "pack_q4k"
        if entry.ggml_type_name == "Q8_0":
            return "pack_q8nx"
        return "bf16"

    # Global (non-layer) tensors
    if name == "token_embd.weight":
        op = "bf16"
        return TensorConversionAction(name, "core_flm_npu2", ("model.embed_tokens.weight",), op, None,
                                      entry.ggml_type_name, entry.shape, entry.nbytes,
                                      _estimate_packed_bytes(entry.shape, op, row_blk, col_blk))
    if name in ("output.weight", "lm_head.weight"):
        op = "pack_q8nx"
        return TensorConversionAction(name, "core_flm_npu2", ("lm_head.weight",), op, None,
                                      entry.ggml_type_name, entry.shape, entry.nbytes,
                                      _estimate_packed_bytes(entry.shape, op, row_blk, col_blk))
    if name == "output_norm.weight":
        op = "bf16"
        return TensorConversionAction(name, "core_flm_npu2", ("model.norm.weight",), op, None,
                                      entry.ggml_type_name, entry.shape, entry.nbytes,
                                      _estimate_packed_bytes(entry.shape, op, row_blk, col_blk))
    if name in ("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight"):
        op = "bf16"
        out_name = f"model.qwen4_hc.{name}"
        return TensorConversionAction(name, "qwen4_hyper_connection", (out_name,), op, None,
                                      entry.ggml_type_name, entry.shape, entry.nbytes,
                                      _estimate_packed_bytes(entry.shape, op, row_blk, col_blk))
    if name == "per_layer_token_embd.weight":
        if ple_mode == "skip":
            op, out = "skip", ()
        elif ple_mode == "sidecar":
            op, out = "ple_sidecar", ("model.qwen4_ple.per_layer_token_embd.weight",)
        else:
            op, out = "ple_sidecar", ("model.qwen4_ple.per_layer_token_embd.weight",)
        return TensorConversionAction(name, "qwen4_ple", out, op, None,
                                      entry.ggml_type_name, entry.shape, entry.nbytes,
                                      0 if op == "skip" else entry.nbytes)

    m = _BLK_RE.match(name)
    if not m:
        return None
    bid = int(m.group(1))
    suffix = m.group(2)

    # Full-attention & shared core projections
    core_single: dict[str, tuple[str, str]] = {
        "attn_q.weight": (f"model.layer.{bid}.self_attn.q_proj.weight", _quant_op()),
        "attn_k.weight": (f"model.layer.{bid}.self_attn.k_proj.weight", _quant_op()),
        "attn_v.weight": (f"model.layer.{bid}.self_attn.v_proj.weight", _quant_op()),
        "attn_output.weight": (f"model.layer.{bid}.self_attn.o_proj.weight", _quant_op()),
        "attn_q_norm.weight": (f"model.layer.{bid}.self_attn.q_norm.weight", "bf16"),
        "attn_k_norm.weight": (f"model.layer.{bid}.self_attn.k_norm.weight", "bf16"),
        "attn_norm.weight": (f"model.layer.{bid}.input_layernorm.weight", "bf16"),
        "post_attention_norm.weight": (f"model.layer.{bid}.post_attention_layernorm.weight", "bf16"),
        # Gated DeltaNet / SSM tensors
        "attn_qkv.weight": (f"model.layer.{bid}.linear_attn.qkv_proj.weight", _quant_op()),
        "attn_gate.weight": (f"model.layer.{bid}.self_attn.gate_proj.weight", _quant_op()),
        "ssm_conv1d.weight": (f"model.layer.{bid}.linear_attn.ssm_conv1d.weight", "bf16"),
        "ssm_a": (f"model.layer.{bid}.linear_attn.ssm_a", "f32"),
        "ssm_dt.bias": (f"model.layer.{bid}.linear_attn.ssm_dt_bias", "f32"),
        "ssm_norm.weight": (f"model.layer.{bid}.linear_attn.ssm_norm.weight", "bf16"),
        "ssm_out.weight": (f"model.layer.{bid}.linear_attn.ssm_out_proj.weight", _quant_op()),
        "ssm_alpha.weight": (f"model.layer.{bid}.linear_attn.ssm_alpha_proj.weight", "bf16"),
        "ssm_beta.weight": (f"model.layer.{bid}.linear_attn.ssm_beta_proj.weight", "bf16"),
        # MoE + shared expert MLP
        "ffn_gate_inp.weight": (f"model.layer.{bid}.moe_router.weight", "bf16"),
        "ffn_gate_inp_shexp.weight": (f"model.layer.{bid}.shared_expert_gate.weight", "bf16"),
        "ffn_gate_exps.weight": (f"model.layer.{bid}.mlp.gate_exps_proj.weight", "pack_q4k" if entry.ggml_type_name == "Q4_K" else _quant_op()),
        "ffn_up_exps.weight": (f"model.layer.{bid}.mlp.up_exps_proj.weight", "pack_q4k" if entry.ggml_type_name == "Q4_K" else _quant_op()),
        "ffn_down_exps.weight": (f"model.layer.{bid}.mlp.down_exps_proj.weight", "pack_q4k" if entry.ggml_type_name == "Q4_K" else _quant_op()),
        "ffn_gate_shexp.weight": (f"model.layer.{bid}.mlp.share_gate_exps_proj.weight", _quant_op()),
        "ffn_up_shexp.weight": (f"model.layer.{bid}.mlp.share_up_exps_proj.weight", _quant_op()),
        "ffn_down_shexp.weight": (f"model.layer.{bid}.mlp.share_down_exps_proj.weight", _quant_op()),
    }
    if suffix in core_single:
        out_name, op = core_single[suffix]
        return TensorConversionAction(name, "core_flm_npu2", (out_name,), op, bid,
                                      entry.ggml_type_name, entry.shape, entry.nbytes,
                                      _estimate_packed_bytes(entry.shape, op, row_blk, col_blk))

    # Qwen4 fused linear-attention projections -> split into FLM's separate qkv_proj + gate_proj / beta + alpha
    if suffix == "attn_qkv_gate.weight":
        op = "split_qkv_gate"
        outs = (
            f"model.layer.{bid}.linear_attn.qkv_proj.weight",
            f"model.layer.{bid}.self_attn.gate_proj.weight",
        )
        return TensorConversionAction(name, "core_flm_npu2", outs, op, bid,
                                      entry.ggml_type_name, entry.shape, entry.nbytes,
                                      _estimate_packed_bytes(entry.shape, _quant_op(), row_blk, col_blk))
    if suffix == "ssm_beta_alpha.weight":
        op = "split_beta_alpha"
        outs = (
            f"model.layer.{bid}.linear_attn.ssm_beta_proj.weight",
            f"model.layer.{bid}.linear_attn.ssm_alpha_proj.weight",
        )
        return TensorConversionAction(name, "core_flm_npu2", outs, op, bid,
                                      entry.ggml_type_name, entry.shape, entry.nbytes,
                                      _estimate_packed_bytes(entry.shape, op, row_blk, col_blk))

    # Qwen4 Hyper-Connections
    if suffix.startswith("hc_"):
        op = "pack_q8nx" if entry.ggml_type_name == "Q8_0" and len(entry.shape) == 2 and entry.shape[0] % 32 == 0 and entry.shape[1] % 32 == 0 else "bf16"
        return TensorConversionAction(name, "qwen4_hyper_connection", (f"model.layer.{bid}.qwen4_hc.{suffix}",), op, bid,
                                      entry.ggml_type_name, entry.shape, entry.nbytes,
                                      _estimate_packed_bytes(entry.shape, op, row_blk, col_blk))

    # Qwen4 Sparse Attention Indexer
    if suffix.startswith("indexer."):
        op = "bf16"
        return TensorConversionAction(name, "qwen4_attention_indexer", (f"model.layer.{bid}.qwen4_{suffix}",), op, bid,
                                      entry.ggml_type_name, entry.shape, entry.nbytes,
                                      _estimate_packed_bytes(entry.shape, op, row_blk, col_blk))

    # Qwen4 Per-Layer Embeddings (PLE) layer weights
    if suffix.startswith("ple_"):
        op = "pack_q8nx" if entry.ggml_type_name == "Q8_0" and len(entry.shape) == 2 and entry.shape[0] % 32 == 0 and entry.shape[1] % 32 == 0 else "bf16"
        return TensorConversionAction(name, "qwen4_ple", (f"model.layer.{bid}.qwen4_ple.{suffix}",), op, bid,
                                      entry.ggml_type_name, entry.shape, entry.nbytes,
                                      _estimate_packed_bytes(entry.shape, op, row_blk, col_blk))

    return None


def build_qwen4_conversion_plan(
    shard_set: GgufShardSet,
    profile: NpuMachineProfile,
    *,
    ple_mode: str = "auto",
    target_quant: str = "auto",
    layers: set[int] | None = None,
    include_globals: bool = True,
) -> dict[str, Any]:
    """Validate Qwen4 GGUF and build a complete machine-tailored conversion plan."""
    arch = shard_set.architecture
    if not arch.startswith("qwen4"):
        raise Qwen4NpuError(
            f"Expected a Qwen4 GGUF (general.architecture='qwen4exp' / 'qwen4*'), got '{arch or 'unknown'}'."
        )
    resolved_ple_mode = profile.recommended_ple_mode if ple_mode == "auto" else ple_mode
    if resolved_ple_mode not in ("sidecar", "embed", "skip"):
        raise Qwen4NpuError(f"Invalid ple_mode '{resolved_ple_mode}'; expected auto, sidecar, embed, or skip.")
    if target_quant not in ("auto", "q4_k", "q8_0"):
        raise Qwen4NpuError(f"Invalid target_quant '{target_quant}'; expected auto, q4_k, or q8_0.")

    actions: list[TensorConversionAction] = []
    unmapped: list[str] = []
    category_counts: dict[str, int] = {}
    est_q4nx_bytes = 0
    est_ple_sidecar_bytes = 0

    for entry in shard_set.tensors.values():
        act = classify_qwen4_tensor(
            entry,
            ple_mode=resolved_ple_mode,
            target_quant=target_quant,
            row_blk=profile.row_block_size,
            col_blk=profile.col_block_size,
        )
        if act is None:
            unmapped.append(entry.name)
            continue
        if not include_globals and act.layer_id is None:
            continue
        if layers is not None and act.layer_id is not None and act.layer_id not in layers:
            continue
        actions.append(act)
        category_counts[act.category] = category_counts.get(act.category, 0) + 1
        if act.operation == "ple_sidecar" and resolved_ple_mode == "sidecar":
            est_ple_sidecar_bytes += act.est_output_bytes
        else:
            est_q4nx_bytes += act.est_output_bytes

    total_est_gb = round((est_q4nx_bytes + est_ple_sidecar_bytes) / (1024 ** 3), 2)
    disk_ok = profile.output_free_gb >= (total_est_gb + 2.0)

    return {
        "model": shard_set.summary(),
        "machine_profile": profile.to_dict(),
        "conversion_settings": {
            "row_block_size": profile.row_block_size,
            "col_block_size": profile.col_block_size,
            "parallel_size": profile.parallel_size,
            "keep_block_in_2d": profile.keep_block_in_2d,
            "ple_mode": resolved_ple_mode,
            "target_quant": target_quant,
            "expert_chunk": profile.recommended_expert_chunk,
            "recommended_ctx_len": profile.recommended_ctx_len,
            "selected_layers": sorted(layers) if layers is not None else "all",
        },
        "tensor_coverage": {
            "total_source_tensors": len(shard_set.tensors),
            "planned_source_tensors": len(actions),
            "planned_output_tensors": sum(len(a.outputs) for a in actions),
            "unmapped_count": len(unmapped),
            "unmapped_names": unmapped[:20],
            "by_category": dict(sorted(category_counts.items())),
        },
        "estimates": {
            "model_q4nx_gb": round(est_q4nx_bytes / (1024 ** 3), 2),
            "ple_sidecar_gb": round(est_ple_sidecar_bytes / (1024 ** 3), 2),
            "total_output_gb": total_est_gb,
            "output_free_gb": profile.output_free_gb,
            "disk_space_ok": disk_ok,
        },
        "npu_runtime_status": {
            "npu_detected": profile.has_npu,
            "npu_platform": profile.npu_platform,
            "npu_cols": profile.npu_cols,
            "flm_version": profile.flm_version,
            "core_geometry_matches_qwen36_35b_npu2": (
                shard_set.arch_field("block_count") == 40
                and shard_set.arch_field("embedding_length") == 2048
                and shard_set.arch_field("expert_count") == 256
                and shard_set.arch_field("expert_used_count") == 8
                and shard_set.arch_field("expert_feed_forward_length") == 512
            ),
            "xclbins_qwen36_35b_present": profile.has_qwen36_35b_xclbins,
            "xclbins_qwen4_native_present": profile.has_qwen4_xclbins,
            "qwen4_extra_subsystems": [
                s for s, present in (
                    ("hyper_connections", category_counts.get("qwen4_hyper_connection", 0) > 0),
                    ("attention_indexer", category_counts.get("qwen4_attention_indexer", 0) > 0),
                    ("per_layer_embeddings", category_counts.get("qwen4_ple", 0) > 0),
                ) if present
            ],
            "direct_flm_run_ready": bool(profile.has_npu and profile.has_qwen4_xclbins and profile.memlock_ok),
        },
        "_actions": actions,
    }


def generate_flm_config_json(shard_set: GgufShardSet, profile: NpuMachineProfile, ple_mode: str) -> dict[str, Any]:
    """Build an FLM-style config.json capturing Qwen4 architecture and NPU2 tiling parameters."""
    s = shard_set.summary()
    return {
        "architectures": ["Qwen4MoeForCausalLM"],
        "model_type": s["architecture"],
        "model_name": s["name"],
        "hidden_size": s["embedding_length"],
        "num_hidden_layers": s["block_count"],
        "num_attention_heads": s["head_count"],
        "num_key_value_heads": s["head_count_kv"],
        "head_dim": s["key_length"] or 256,
        "full_attention_interval": s["full_attention_interval"],
        "max_position_embeddings": s["context_length"],
        "recommended_context_length": profile.recommended_ctx_len,
        "num_experts": s["expert_count"],
        "num_experts_per_tok": s["expert_used_count"],
        "moe_intermediate_size": s["expert_feed_forward_length"],
        "shared_expert_intermediate_size": s["expert_shared_feed_forward_length"],
        "linear_conv_kernel_dim": int(shard_set.arch_field("ssm.conv_kernel") or 4),
        "linear_key_head_dim": s["ssm_state_size"],
        "linear_value_head_dim": s["ssm_state_size"],
        "linear_num_key_heads": s["ssm_group_count"],
        "linear_num_value_heads": s["ssm_time_step_rank"],
        "hyper_connection_count": s["hyper_connection_count"],
        "hyper_connection_low_rank": s["hyper_connection_low_rank"],
        "attention_indexer_heads": s["indexer_head_count"],
        "attention_indexer_top_k": s["indexer_top_k"],
        "ple_layers": s["ple_layers"],
        "ple_ngram_size": s["ple_ngram_size"],
        "ple_embedding_length": s["ple_embedding_length"],
        "ple_storage_mode": ple_mode,
        "rms_norm_eps": float(shard_set.arch_field("attention.layer_norm_rms_epsilon") or 1e-6),
        "rope_theta": float(shard_set.arch_field("rope.freq_base") or 10000000.0),
        "eos_token_id": shard_set.metadata.get("tokenizer.ggml.eos_token_id"),
        "bos_token_id": shard_set.metadata.get("tokenizer.ggml.bos_token_id"),
        "npu_target": {
            "platform": profile.npu_platform,
            "columns": profile.npu_cols,
            "q4nx_row_block_size": profile.row_block_size,
            "q4nx_col_block_size": profile.col_block_size,
            "q4nx_parallel_size": profile.parallel_size,
            "keep_block_in_2D": profile.keep_block_in_2d,
        },
    }


# ---------------------------------------------------------------------------
# Streaming Q4NX / Q4_K / Q8NX Binary Packing Engine (requires torch + safetensors + einops)
# ---------------------------------------------------------------------------

def _ensure_torch_runtime() -> tuple[Any, Any, Any, Any]:
    """Import numpy, torch, einops, and safetensors (or raise an actionable error)."""
    try:
        import numpy as np
        import torch
        import einops
        from safetensors.torch import save_file
    except ImportError as exc:
        hint = (
            f" Run with `{CONVERTER_PYTHON}` or pass `--auto-venv` (default in CLI)."
            if CONVERTER_PYTHON.is_file() else
            " Install `torch`, `safetensors`, `einops`, and `numpy` in the conversion environment."
        )
        raise Qwen4NpuError(f"Conversion requires torch, safetensors, einops, and numpy ({exc}).{hint}") from exc
    return np, torch, einops, save_file


def _to_bf16_up_np(np, x):
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = np.where(u & np.uint32(0xFFFF), np.uint32(0x10000), np.uint32(0))
    return ((u + r) & np.uint32(0xFFFF0000)).view(np.float32)


def _bf16_next_up_np(np, x, n: int):
    if n == 0:
        return np.asarray(x, dtype=np.float32)
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return (u + np.uint32(n) * np.uint32(0x10000)).view(np.float32)


def _refit_one_side_np(np, t, search: int = 3, cap: float = 255.0):
    """Exact FLM Q4_K super-block metadata refit: exact per-group float32 -> (BF16 P', uint8 p'_j)."""
    t = np.ascontiguousarray(t, dtype=np.float32)
    tmax = np.abs(t).max(axis=-1)
    lead = np.take_along_axis(t, np.argmax(np.abs(t), axis=-1)[..., None], axis=-1)[..., 0]
    sigma = np.where(lead < 0, np.float32(-1.0), np.float32(1.0))
    t = sigma[..., None] * t
    live = tmax > 0
    base = _to_bf16_up_np(np, tmax / np.float32(cap))

    best_P = np.zeros_like(base)
    best_p = np.zeros_like(t)
    best_e = np.full(base.shape, np.inf, dtype=np.float64)
    for c in range(search + 1):
        Pc = np.where(live, _bf16_next_up_np(np, base, c), np.float32(0.0)).astype(np.float32)
        inv = np.where(live, 1.0 / np.where(live, Pc, np.float32(1.0)), np.float32(0.0)).astype(np.float32)
        pc = np.clip(np.rint(t * inv[..., None]), 0.0, cap).astype(np.float32)
        err = np.sum((Pc[..., None] * pc - t).astype(np.float64) ** 2, axis=-1)
        take = err < best_e
        best_e = np.where(take, err, best_e)
        best_P = np.where(take, Pc, best_P)
        best_p = np.where(take[..., None], pc, best_p)
    return (sigma * best_P).astype(np.float32), best_p


def _unpack_q4_k_raw(np, torch, raw: bytes, cols: int):
    """Unpack raw GGML Q4_K bytes into (t, u, q) float32 tensors shaped (rows, cols//32) & (rows, cols)."""
    block_size, type_size = 256, 144
    data = np.frombuffer(raw, dtype=np.uint8)
    n_blocks = data.size // type_size
    blocks = data.reshape((n_blocks, type_size))

    S = blocks[:, 0:2].view(np.float16).astype(np.float32).reshape(n_blocks)
    M = blocks[:, 2:4].view(np.float16).astype(np.float32).reshape(n_blocks)
    scales = blocks[:, 4:16]
    qs = blocks[:, 16:144]

    lo = scales[:, 0:4]
    hi = scales[:, 4:8]
    top = scales[:, 8:12]
    s6 = np.concatenate([
        lo & np.uint8(0x3F),
        (top & np.uint8(0x0F)) | ((lo >> np.uint8(6)) << np.uint8(4)),
    ], axis=1).astype(np.float32)
    m6 = np.concatenate([
        hi & np.uint8(0x3F),
        (top >> np.uint8(4)) | ((hi >> np.uint8(6)) << np.uint8(4)),
    ], axis=1).astype(np.float32)

    qb = qs.reshape((n_blocks, 4, 32))
    q = np.stack([qb & np.uint8(0x0F), qb >> np.uint8(4)], axis=2).reshape((n_blocks, block_size)).astype(np.float32)

    t = (S[:, None] * s6).astype(np.float32)
    u = (M[:, None] * m6).astype(np.float32)

    n_groups = cols // 32
    return (
        torch.from_numpy(t).contiguous().view(-1, n_groups),
        torch.from_numpy(u).contiguous().view(-1, n_groups),
        torch.from_numpy(q).contiguous().view(-1, cols),
    )


def _unpack_q8_0_raw(np, torch, raw: bytes, cols: int):
    """Unpack raw GGML Q8_0 bytes into (scales_fp16, quants_int8) shaped (rows, cols//32) & (rows, cols)."""
    data = np.frombuffer(raw, dtype=np.uint8)
    n_blocks = data.size // 34
    blocks = data.reshape((n_blocks, 34))
    scales = np.ascontiguousarray(blocks[:, 0:2].view(np.float16)).reshape(-1, cols // 32)
    quants = np.ascontiguousarray(blocks[:, 2:34].view(np.int8)).reshape(-1, cols)
    return torch.from_numpy(scales.copy()), torch.from_numpy(quants.copy())


def _dequant_raw_to_bf16(np, torch, raw: bytes, entry: GgufTensorEntry):
    """Decode F32/F16/BF16/Q8_0/Q4_K raw GGUF bytes to a contiguous BF16 torch.Tensor."""
    # GGUF dims are reversed relative to PyTorch row-major order: shape[::-1]
    pt_shape = tuple(reversed(entry.shape))
    tname = entry.ggml_type_name
    if tname == "F32":
        arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(pt_shape)
        return torch.from_numpy(arr).to(torch.bfloat16).contiguous()
    if tname == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(pt_shape)
        return torch.from_numpy(arr).to(torch.bfloat16).contiguous()
    if tname == "BF16":
        arr = np.frombuffer(raw, dtype=np.uint16).copy().reshape(pt_shape)
        return torch.from_numpy(arr).view(torch.bfloat16).contiguous()
    if tname == "Q8_0":
        cols = entry.shape[0]
        scales, quants = _unpack_q8_0_raw(np, torch, raw, cols)
        w = (scales.to(torch.float32).unsqueeze(-1) * quants.view(-1, cols // 32, 32).to(torch.float32)).reshape(pt_shape)
        return w.to(torch.bfloat16).contiguous()
    if tname == "Q4_K":
        cols = entry.shape[0]
        t, u, q = _unpack_q4_k_raw(np, torch, raw, cols)
        w = (
            t.unsqueeze(-1) * q.view(-1, cols // 32, 32)
            - u.unsqueeze(-1)
        ).reshape(pt_shape)
        return w.to(torch.bfloat16).contiguous()
    if tname == "Q6_K":
        # Q6_K: 256 elements per 210-byte block (ql[128], qh[64], scales[16] int8, d[2] fp16)
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 210)
        nb = b.shape[0]
        ql = b[:, 0:128].reshape(nb, 2, 64)
        qh = b[:, 128:192].reshape(nb, 2, 32)
        sc = b[:, 192:208].view(np.int8).astype(np.float32).reshape(nb, 2, 8)
        d = b[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(nb, 1, 1)
        out = np.empty((nb, 2, 128), dtype=np.float32)
        q1 = ((ql[:, :, 0:32] & 0xF) | (((qh[:, :, 0:32] >> 0) & 3) << 4)).astype(np.int32) - 32
        q2 = ((ql[:, :, 32:64] & 0xF) | (((qh[:, :, 0:32] >> 2) & 3) << 4)).astype(np.int32) - 32
        q3 = ((ql[:, :, 0:32] >> 4) | (((qh[:, :, 0:32] >> 4) & 3) << 4)).astype(np.int32) - 32
        q4 = ((ql[:, :, 32:64] >> 4) | (((qh[:, :, 0:32] >> 6) & 3) << 4)).astype(np.int32) - 32
        out[:, :, 0:16] = d * sc[:, :, 0:1] * q1[:, :, 0:16]
        out[:, :, 16:32] = d * sc[:, :, 1:2] * q1[:, :, 16:32]
        out[:, :, 32:48] = d * sc[:, :, 2:3] * q2[:, :, 0:16]
        out[:, :, 48:64] = d * sc[:, :, 3:4] * q2[:, :, 16:32]
        out[:, :, 64:80] = d * sc[:, :, 4:5] * q3[:, :, 0:16]
        out[:, :, 80:96] = d * sc[:, :, 5:6] * q3[:, :, 16:32]
        out[:, :, 96:112] = d * sc[:, :, 6:7] * q4[:, :, 0:16]
        out[:, :, 112:128] = d * sc[:, :, 7:8] * q4[:, :, 16:32]
        return torch.from_numpy(out.reshape(pt_shape)).to(torch.bfloat16).contiguous()
    raise Qwen4NpuError(f"Cannot dequantize {entry.name} ({tname}) to BF16 directly.")


def _pack_q4k_flm(np, torch, einops, t, u, q, *, row_block_size: int, col_block_size: int, keep_block_in_2d: bool = True, search: int = 3):
    """Pack (t, u, q) into FLM AIE2P `q4k_block_t` binary layout (matches FLM_Q4NX_Converter._pack_q4k)."""
    import torch.nn.functional as F

    q4_group_size = 32
    q4k_super = 256
    t = t.to(torch.float32).contiguous()
    u = u.to(torch.float32).contiguous()
    q = q.contiguous()

    rows, cols = q.shape
    if rows % row_block_size != 0:
        r_pad = row_block_size - (rows % row_block_size)
        t = F.pad(t, (0, 0, 0, r_pad), "constant", 0)
        u = F.pad(u, (0, 0, 0, r_pad), "constant", 0)
        q = F.pad(q, (0, 0, 0, r_pad), "constant", 0)
    if cols % col_block_size != 0:
        c_pad = col_block_size - (cols % col_block_size)
        t = F.pad(t, (0, c_pad // q4_group_size), "constant", 0)
        u = F.pad(u, (0, c_pad // q4_group_size), "constant", 0)
        q = F.pad(q, (0, c_pad), "constant", 0)

    groups_per_super = q4k_super // q4_group_size
    S, s8 = _refit_one_side_np(np, t.numpy().reshape(-1, groups_per_super), search=search)
    M, m8 = _refit_one_side_np(np, u.numpy().reshape(-1, groups_per_super), search=search)
    S = torch.from_numpy(S).view(t.shape[0], -1)
    M = torch.from_numpy(M).view(u.shape[0], -1)
    s8 = torch.from_numpy(s8).view_as(t)
    m8 = torch.from_numpy(m8).view_as(u)

    rearrange = einops.rearrange
    s8 = rearrange(s8, "(p r) (u c) -> p u (c r)", r=row_block_size, c=col_block_size // q4_group_size).contiguous()
    m8 = rearrange(m8, "(p r) (u c) -> p u (c r)", r=row_block_size, c=col_block_size // q4_group_size).contiguous()
    S = rearrange(S, "(p r) (u c) -> p u (c r)", r=row_block_size, c=col_block_size // q4k_super).contiguous()
    M = rearrange(M, "(p r) (u c) -> p u (c r)", r=row_block_size, c=col_block_size // q4k_super).contiguous()

    q = rearrange(q, "(p r) (u c) -> p u r c", r=row_block_size, c=col_block_size)
    q = rearrange(q, "p u (r b) c -> p u c r b", b=2).contiguous().to(torch.int8)
    q[..., 1] = torch.bitwise_and(torch.bitwise_left_shift(q[..., 1], 4), 0xF0)
    q[..., 0] = torch.bitwise_or(torch.bitwise_and(q[..., 0], 0x0F), q[..., 1])
    q = rearrange(q[..., 0].contiguous(), "p u c r -> p u (c r)").contiguous()

    s8_b = s8.to(torch.uint8).view(torch.int8).numpy()
    m8_b = m8.to(torch.uint8).view(torch.int8).numpy()
    S_b = S.to(torch.bfloat16).view(torch.int8).numpy()
    M_b = (-M).to(torch.bfloat16).view(torch.int8).numpy()
    q_b = q.view(torch.int8).numpy()

    merged = torch.from_numpy(np.concatenate([s8_b, m8_b, q_b, S_b, M_b], axis=-1).copy())
    if not keep_block_in_2d:
        merged = merged.reshape(-1, merged.shape[-1])
    return merged


def _pack_q8nx_flm(np, torch, einops, scales, quants, *, row_block_size: int, col_block_size: int, keep_block_in_2d: bool = True):
    """Pack Q8_0 (scales, int8 quants) into FLM AIE2P Q8NX block-tiled layout."""
    import torch.nn.functional as F

    q8_group = 32
    scales = scales.to(torch.bfloat16).contiguous()
    quants = quants.to(torch.int8).contiguous()

    rows, cols = quants.shape
    if rows % row_block_size != 0:
        r_pad = row_block_size - (rows % row_block_size)
        scales = F.pad(scales, (0, 0, 0, r_pad), "constant", 0)
        quants = F.pad(quants, (0, 0, 0, r_pad), "constant", 0)
    if cols % col_block_size != 0:
        c_pad = col_block_size - (cols % col_block_size)
        scales = F.pad(scales, (0, c_pad // q8_group), "constant", 0)
        quants = F.pad(quants, (0, c_pad), "constant", 0)

    rearrange = einops.rearrange
    sb = rearrange(scales, "(p r) (u c) -> p u (c r)", r=row_block_size, c=col_block_size // q8_group).contiguous()
    qb = rearrange(quants, "(p r) (u c) -> p u (c r)", r=row_block_size, c=col_block_size).contiguous()

    sb_bytes = sb.view(torch.int8).numpy()
    qb_bytes = qb.view(torch.int8).numpy()
    merged = torch.from_numpy(np.concatenate([sb_bytes, qb_bytes], axis=-1).copy())
    if not keep_block_in_2d:
        merged = merged.reshape(-1, merged.shape[-1])
    return merged


def _torch_dtype_to_safetensors(torch, dtype) -> str:
    mapping = {
        torch.bool: "BOOL",
        torch.uint8: "U8",
        torch.int8: "I8",
        torch.int16: "I16",
        torch.int32: "I32",
        torch.int64: "I64",
        torch.float16: "F16",
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.float64: "F64",
    }
    if dtype not in mapping:
        raise Qwen4NpuError(f"Unsupported torch dtype for safetensors streaming: {dtype}")
    return mapping[dtype]


class _StreamingSafetensorsWriter:
    """Write a spec-compliant safetensors file tensor-by-tensor with <1 GB peak RAM.

    Streams raw tensor bytes into a temporary `.data.tmp` file as each tensor is
    converted, then writes `[8-byte header_len][JSON header]` followed by chunked
    16 MB copies from `.data.tmp` into the final target path and removes `.data.tmp`.
    """

    def __init__(self, target_path: Path, metadata: dict[str, str]):
        self.target_path = Path(target_path)
        self.tmp_data_path = self.target_path.with_suffix(self.target_path.suffix + ".data.tmp")
        self.metadata = {str(k): str(v) for k, v in metadata.items()}
        self.header_entries: dict[str, dict[str, Any]] = {}
        self.offset = 0
        self.tensor_count = 0
        self._fp = self.tmp_data_path.open("wb")

    def add_tensor(self, torch, name: str, tensor) -> None:
        t = tensor.detach().cpu().contiguous()
        dtype_str = _torch_dtype_to_safetensors(torch, t.dtype)
        shape = [int(d) for d in t.shape]
        raw_bytes = t.reshape(-1).view(torch.uint8).numpy().tobytes()
        start = self.offset
        self._fp.write(raw_bytes)
        self.offset += len(raw_bytes)
        self.header_entries[name] = {
            "dtype": dtype_str,
            "shape": shape,
            "data_offsets": [start, self.offset],
        }
        self.tensor_count += 1

    def add_streamed_gguf_bytes(self, name: str, entry: GgufTensorEntry, *, chunk_bytes: int = 16 * 1024 * 1024) -> None:
        """Stream raw uint8 bytes directly from a GGUF shard without loading into RAM."""
        start = self.offset
        remaining = entry.nbytes
        with entry.shard_path.open("rb") as src:
            src.seek(entry.data_offset)
            while remaining > 0:
                chunk = src.read(min(chunk_bytes, remaining))
                if not chunk:
                    raise Qwen4NpuError(f"Unexpected EOF while streaming {entry.name} from {entry.shard_path.name}")
                self._fp.write(chunk)
                self.offset += len(chunk)
                remaining -= len(chunk)
        self.header_entries[name] = {
            "dtype": "U8",
            "shape": [int(entry.nbytes)],
            "data_offsets": [start, self.offset],
        }
        self.tensor_count += 1

    def finalize(self) -> Path:
        self._fp.flush()
        self._fp.close()
        header_obj: dict[str, Any] = {"__metadata__": self.metadata}
        for key in sorted(self.header_entries):
            header_obj[key] = self.header_entries[key]
        header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
        # Pad header with spaces to 8-byte alignment per safetensors best practice
        pad = (8 - (len(header_bytes) % 8)) % 8
        if pad:
            header_bytes += b" " * pad

        tmp_final = self.target_path.with_suffix(self.target_path.suffix + ".writing")
        with tmp_final.open("wb") as out_f:
            out_f.write(struct.pack("<Q", len(header_bytes)))
            out_f.write(header_bytes)
            with self.tmp_data_path.open("rb") as in_f:
                shutil.copyfileobj(in_f, out_f, length=16 * 1024 * 1024)
        self.tmp_data_path.unlink(missing_ok=True)
        tmp_final.replace(self.target_path)
        return self.target_path

    def abort(self) -> None:
        try:
            self._fp.close()
        except Exception:
            pass
        self.tmp_data_path.unlink(missing_ok=True)


def _pack_q4k_chunked_experts(
    np, torch, einops, shard_set: GgufShardSet, entry: GgufTensorEntry, *,
    row_block_size: int, col_block_size: int, keep_block_in_2d: bool, expert_chunk: int,
):
    """Pack a 3D MoE expert tensor `(cols, out_per_exp, num_experts)` chunk-by-chunk directly from disk."""
    cols, out_per_exp, num_experts = entry.shape
    bytes_per_expert = entry.nbytes // num_experts
    parts = []
    for start_exp in range(0, num_experts, expert_chunk):
        end_exp = min(num_experts, start_exp + expert_chunk)
        slice_raw = shard_set.read_tensor_slice(
            entry.name, start_exp * bytes_per_expert, (end_exp - start_exp) * bytes_per_expert
        )
        t, u, q = _unpack_q4_k_raw(np, torch, slice_raw, cols)
        packed = _pack_q4k_flm(
            np, torch, einops, t, u, q,
            row_block_size=row_block_size,
            col_block_size=col_block_size,
            keep_block_in_2d=keep_block_in_2d,
        )
        parts.append(packed)
        del slice_raw, t, u, q
    return torch.cat(parts, dim=0).contiguous()


def convert_qwen4_to_npu(
    source: Path | str,
    output_dir: Path | str,
    *,
    ple_mode: str = "auto",
    target_quant: str = "auto",
    layers: set[int] | None = None,
    include_globals: bool = True,
    allow_no_npu: bool = False,
    overwrite: bool = False,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Convert a Qwen4 (`qwen4exp`) single- or multi-shard GGUF to AMD NPU Q4NX artifacts."""
    log = progress_cb or (lambda msg: print(msg, flush=True))
    out_path = Path(output_dir).expanduser().resolve()
    profile = detect_npu_machine_profile(out_path)
    if not profile.has_npu and not allow_no_npu:
        raise Qwen4NpuError(
            "No AMD Ryzen AI NPU detected on this machine. Pass --allow-no-npu to build NPU2 artifacts offline."
        )

    shard_set = GgufShardSet.open(source)
    plan = build_qwen4_conversion_plan(
        shard_set, profile, ple_mode=ple_mode, target_quant=target_quant,
        layers=layers, include_globals=include_globals,
    )
    if plan["tensor_coverage"]["unmapped_count"] > 0:
        raise Qwen4NpuError(
            "Unmapped Qwen4 tensors detected: " + ", ".join(plan["tensor_coverage"]["unmapped_names"])
        )
    if not plan["estimates"]["disk_space_ok"]:
        raise Qwen4NpuError(
            f"Insufficient free disk space at {out_path}: need ~{plan['estimates']['total_output_gb'] + 2.0:.1f} GB, "
            f"available {plan['estimates']['output_free_gb']:.1f} GB."
        )

    if out_path.exists() and any(out_path.iterdir()) and not overwrite:
        raise Qwen4NpuError(f"Output directory is not empty: {out_path} (pass --overwrite to replace).")

    np, torch, einops, save_file = _ensure_torch_runtime()
    rearrange = einops.rearrange

    actions: list[TensorConversionAction] = plan["_actions"]
    resolved_ple_mode = plan["conversion_settings"]["ple_mode"]
    row_blk = profile.row_block_size
    col_blk = profile.col_block_size
    keep_2d = profile.keep_block_in_2d
    expert_chunk = profile.recommended_expert_chunk
    ssm_state_size = int(shard_set.arch_field("ssm.state_size") or 128)
    ssm_inner_size = int(shard_set.arch_field("ssm.inner_size") or 4096)
    val_head_dim = int(shard_set.arch_field("attention.value_length") or 256)

    out_path.mkdir(parents=True, exist_ok=True)
    model_file = out_path / "model.q4nx"
    writer = _StreamingSafetensorsWriter(model_file, metadata={
        "format": "flm-q4nx",
        "source_architecture": shard_set.architecture,
        "npu_platform": profile.npu_platform,
        "q4nx_row_block_size": str(row_blk),
        "q4nx_col_block_size": str(col_blk),
    })
    ple_file: Path | None = None
    written_ple_tensors = 0
    t0 = time.monotonic()

    try:
      total = len(actions)
      for idx, act in enumerate(actions, 1):
        entry = shard_set.tensors[act.gguf_name]
        if act.operation == "skip":
            log(f"[{idx}/{total}] Skipping {act.gguf_name} (--ple-mode=skip)")
            continue

        log(f"[{idx}/{total}] {act.gguf_name} ({entry.ggml_type_name} {entry.shape}) -> {', '.join(act.outputs)} [{act.operation}]")

        if act.operation == "ple_sidecar":
            # Stream raw IQ4_NL byte buffer directly in 16 MB chunks (<32 MB RAM!)
            if resolved_ple_mode == "sidecar":
                ple_file = out_path / "ple_table.safetensors"
                ple_writer = _StreamingSafetensorsWriter(ple_file, metadata={
                    "ggml_type": entry.ggml_type_name,
                    "source_tensor": entry.name,
                    "shape": json.dumps(list(entry.shape)),
                })
                try:
                    ple_writer.add_streamed_gguf_bytes(act.outputs[0], entry)
                    ple_writer.finalize()
                    written_ple_tensors += 1
                except Exception:
                    ple_writer.abort()
                    raise
            else:
                writer.add_streamed_gguf_bytes(act.outputs[0], entry)
            continue

        if act.operation == "pack_q4k" and len(entry.shape) == 3 and entry.ggml_type_name == "Q4_K":
            packed = _pack_q4k_chunked_experts(
                np, torch, einops, shard_set, entry,
                row_block_size=row_blk, col_block_size=col_blk,
                keep_block_in_2d=keep_2d, expert_chunk=expert_chunk,
            )
            writer.add_tensor(torch, act.outputs[0], packed)
            del packed
            continue

        raw = shard_set.read_tensor_bytes(act.gguf_name)

        if act.operation == "f32":
            arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(tuple(reversed(entry.shape)))
            val = torch.from_numpy(arr).contiguous()
            if act.gguf_name.endswith("ssm_a") or act.gguf_name.endswith("ssm_dt.bias"):
                val = rearrange(val, "(q g) -> (g q)", q=2).contiguous()
            writer.add_tensor(torch, act.outputs[0], val)
            del raw, arr, val
            continue

        if act.operation == "bf16":
            w = _dequant_raw_to_bf16(np, torch, raw, entry)
            if act.outputs[0].endswith("moe_router.weight"):
                w = w.transpose(0, 1).contiguous()
            elif act.outputs[0].endswith("ssm_conv1d.weight"):
                d0, d1 = w.chunk(2, dim=0)
                d1 = rearrange(d1, "(q g p) c -> (g q p) c", p=ssm_state_size, q=2).contiguous()
                w = torch.cat([d0, d1], dim=0).transpose(0, 1).contiguous()
            writer.add_tensor(torch, act.outputs[0], w)
            del raw, w
            continue

        if act.operation == "split_beta_alpha":
            w = _dequant_raw_to_bf16(np, torch, raw, entry)  # shape (64, 2048)
            half = w.shape[0] // 2
            beta_w = rearrange(w[:half], "(q g) c -> (g q) c", q=2).transpose(0, 1).contiguous()
            alpha_w = rearrange(w[half:], "(q g) c -> (g q) c", q=2).transpose(0, 1).contiguous()
            writer.add_tensor(torch, act.outputs[0], beta_w)
            writer.add_tensor(torch, act.outputs[1], alpha_w)
            del raw, w, beta_w, alpha_w
            continue

        if act.operation == "split_qkv_gate":
            cols = entry.shape[0]
            qkv_rows = entry.shape[1] - ssm_inner_size
            if entry.ggml_type_name == "Q8_0":
                scales, quants = _unpack_q8_0_raw(np, torch, raw, cols)
                s_qkv, s_gate = scales[:qkv_rows], scales[qkv_rows:]
                q_qkv, q_gate = quants[:qkv_rows], quants[qkv_rows:]
                sq0, sq1 = s_qkv.chunk(2, dim=0)
                qq0, qq1 = q_qkv.chunk(2, dim=0)
                sq1 = rearrange(sq1, "(q g p) c -> (g q p) c", p=ssm_state_size, q=2).contiguous()
                qq1 = rearrange(qq1, "(q g p) c -> (g q p) c", p=ssm_state_size, q=2).contiguous()
                s_qkv = torch.cat([sq0, sq1], dim=0).contiguous()
                q_qkv = torch.cat([qq0, qq1], dim=0).contiguous()
                s_gate = rearrange(s_gate, "(q g p) c -> (g q p) c", p=ssm_state_size, q=2).contiguous()
                q_gate = rearrange(q_gate, "(q g p) c -> (g q p) c", p=ssm_state_size, q=2).contiguous()
                writer.add_tensor(torch, act.outputs[0], _pack_q8nx_flm(
                    np, torch, einops, s_qkv, q_qkv,
                    row_block_size=row_blk, col_block_size=col_blk, keep_block_in_2d=keep_2d,
                ))
                writer.add_tensor(torch, act.outputs[1], _pack_q8nx_flm(
                    np, torch, einops, s_gate, q_gate,
                    row_block_size=row_blk, col_block_size=col_blk, keep_block_in_2d=keep_2d,
                ))
            elif entry.ggml_type_name == "Q4_K":
                t, u, q = _unpack_q4_k_raw(np, torch, raw, cols)
                t_qkv, t_gate = t[:qkv_rows], t[qkv_rows:]
                u_qkv, u_gate = u[:qkv_rows], u[qkv_rows:]
                q_qkv, q_gate = q[:qkv_rows], q[qkv_rows:]
                tq0, tq1 = t_qkv.chunk(2, dim=0)
                uq0, uq1 = u_qkv.chunk(2, dim=0)
                qq0, qq1 = q_qkv.chunk(2, dim=0)
                tq1 = rearrange(tq1, "(q g p) c -> (g q p) c", p=ssm_state_size, q=2).contiguous()
                uq1 = rearrange(uq1, "(q g p) c -> (g q p) c", p=ssm_state_size, q=2).contiguous()
                qq1 = rearrange(qq1, "(q g p) c -> (g q p) c", p=ssm_state_size, q=2).contiguous()
                t_gate = rearrange(t_gate, "(q g p) c -> (g q p) c", p=ssm_state_size, q=2).contiguous()
                u_gate = rearrange(u_gate, "(q g p) c -> (g q p) c", p=ssm_state_size, q=2).contiguous()
                q_gate = rearrange(q_gate, "(q g p) c -> (g q p) c", p=ssm_state_size, q=2).contiguous()
                writer.add_tensor(torch, act.outputs[0], _pack_q4k_flm(
                    np, torch, einops, torch.cat([tq0, tq1], dim=0), torch.cat([uq0, uq1], dim=0), torch.cat([qq0, qq1], dim=0),
                    row_block_size=row_blk, col_block_size=col_blk, keep_block_in_2d=keep_2d,
                ))
                writer.add_tensor(torch, act.outputs[1], _pack_q4k_flm(
                    np, torch, einops, t_gate, u_gate, q_gate,
                    row_block_size=row_blk, col_block_size=col_blk, keep_block_in_2d=keep_2d,
                ))
            else:
                w = _dequant_raw_to_bf16(np, torch, raw, entry)
                writer.add_tensor(torch, act.outputs[0], w[:qkv_rows].contiguous())
                writer.add_tensor(torch, act.outputs[1], w[qkv_rows:].contiguous())
            del raw
            continue

        if act.operation == "pack_q4k":
            if entry.ggml_type_name == "Q4_K":
                t, u, q = _unpack_q4_k_raw(np, torch, raw, entry.shape[0])
                if act.outputs[0].endswith("self_attn.q_proj.weight"):
                    t = rearrange(t, "(g p h) c -> (p g h) c", p=2, h=val_head_dim).contiguous()
                    u = rearrange(u, "(g p h) c -> (p g h) c", p=2, h=val_head_dim).contiguous()
                    q = rearrange(q, "(g p h) c -> (p g h) c", p=2, h=val_head_dim).contiguous()
                elif act.outputs[0].endswith("ssm_out_proj.weight"):
                    dh_g = ssm_state_size // 32
                    t = rearrange(t, "r (q g p) -> r (g q p)", p=dh_g, q=2).contiguous()
                    u = rearrange(u, "r (q g p) -> r (g q p)", p=dh_g, q=2).contiguous()
                    q = rearrange(q, "r (q g p) -> r (g q p)", p=ssm_state_size, q=2).contiguous()
                writer.add_tensor(torch, act.outputs[0], _pack_q4k_flm(
                    np, torch, einops, t, u, q,
                    row_block_size=row_blk, col_block_size=col_blk, keep_block_in_2d=keep_2d,
                ))
            elif entry.ggml_type_name == "Q8_0":
                scales, quants = _unpack_q8_0_raw(np, torch, raw, entry.shape[0])
                writer.add_tensor(torch, act.outputs[0], _pack_q8nx_flm(
                    np, torch, einops, scales, quants,
                    row_block_size=row_blk, col_block_size=col_blk, keep_block_in_2d=keep_2d,
                ))
            else:
                writer.add_tensor(torch, act.outputs[0], _dequant_raw_to_bf16(np, torch, raw, entry))
            del raw
            continue

        if act.operation == "pack_q8nx":
            if entry.ggml_type_name == "Q8_0":
                scales, quants = _unpack_q8_0_raw(np, torch, raw, entry.shape[0])
                if act.outputs[0].endswith("self_attn.q_proj.weight"):
                    scales = rearrange(scales, "(g p h) c -> (p g h) c", p=2, h=val_head_dim).contiguous()
                    quants = rearrange(quants, "(g p h) c -> (p g h) c", p=2, h=val_head_dim).contiguous()
                elif act.outputs[0].endswith("ssm_out_proj.weight"):
                    dh_g = ssm_state_size // 32
                    scales = rearrange(scales, "r (q g p) -> r (g q p)", p=dh_g, q=2).contiguous()
                    quants = rearrange(quants, "r (q g p) -> r (g q p)", p=ssm_state_size, q=2).contiguous()
                writer.add_tensor(torch, act.outputs[0], _pack_q8nx_flm(
                    np, torch, einops, scales, quants,
                    row_block_size=row_blk, col_block_size=col_blk, keep_block_in_2d=keep_2d,
                ))
            else:
                writer.add_tensor(torch, act.outputs[0], _dequant_raw_to_bf16(np, torch, raw, entry))
            del raw
            continue

      log(f"Finalizing {writer.tensor_count} tensors into {model_file} ...")
      writer.finalize()
    except Exception:
      writer.abort()
      raise

    cfg = generate_flm_config_json(shard_set, profile, resolved_ple_mode)
    (out_path / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    chat_tpl = shard_set.metadata.get("tokenizer.chat_template")
    if isinstance(chat_tpl, str) and chat_tpl.strip():
        (out_path / "chat_template.jinja").write_text(chat_tpl, encoding="utf-8")

    q4nx_cfg = {
        "q4nx_config": {
            "row_block_size": row_blk,
            "col_block_size": col_blk,
            "parallel_size": profile.parallel_size,
            "keep_block_in_2D": keep_2d,
        },
        "default_tensor_type": "Q4_K",
        "source_architecture": shard_set.architecture,
    }
    (out_path / "qwen4_q4nx_config.json").write_text(json.dumps(q4nx_cfg, indent=2) + "\n", encoding="utf-8")

    elapsed = round(time.monotonic() - t0, 2)
    manifest = {k: v for k, v in plan.items() if not k.startswith("_")}
    manifest["output"] = {
        "directory": str(out_path),
        "model_q4nx": str(model_file),
        "model_q4nx_bytes": model_file.stat().st_size,
        "ple_sidecar": str(ple_file) if ple_file else None,
        "ple_sidecar_bytes": ple_file.stat().st_size if ple_file else 0,
        "written_model_tensors": writer.tensor_count,
        "written_ple_tensors": written_ple_tensors,
        "elapsed_seconds": elapsed,
    }
    (out_path / "npu_conversion_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(f"Conversion complete in {elapsed}s -> {out_path}")
    return manifest
