"""Direct zero-conversion GGUF loader and on-demand AIE2P Q8NX/Q4K packer for Hearth-NPU.

Allows Hearth-NPU to discover, load, and run standard single-file or split-shard
`.gguf` models directly (just like Hearth-MTX) without running a separate offline
`GGUF -> model.q4nx` conversion step:

  - Memory-maps `.gguf` shard(s) directly (zero duplicate weight archive on disk).
  - Extracts architecture config and BPE tokenizer directly from GGUF metadata.
  - Serves `dense_transformer`, `qwen35`, `inkling2_loop`, and `qwen4exp` engines
    through the same `.keys()` / `.get_tensor()` / `.get_slice()` interface as
    `_MmapSafetensors`, packing 2D projections on demand into exact AMD XDNA2
    AIE2P Q8NX `(rb, kc, 8704)` tiles (cached in a bounded LRU RAM cache).
  - Provides zero-RAM row-level lookups for `token_embd.weight` and Qwen4 PLE
    `IQ4_NL` tables, plus true zero-copy mmap views for Inkling-2 MoE experts.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
import mmap
import os
from pathlib import Path
import re
import struct
import threading
from typing import Any

import numpy as np
from ml_dtypes import bfloat16


_GGUF_MAGIC = b"GGUF"
_SHARD_RE = re.compile(r"^(.*)-(\d{3,5})-of-(\d{3,5})\.gguf$", re.IGNORECASE)

_SKIP_ARCHES = frozenset({
    "t5", "t5encoder", "umt5", "clip", "siglip", "wan", "flux", "sdxl", "sd3",
    "bert", "nomic-bert", "jina-bert-v2", "whisper", "kokoro", "dflash",
})

_NORM_ROPE_ARCHES = frozenset({
    "muse-glimmer", "muse-spark", "llama", "mistral", "mistral3", "mistral4",
    "deepseek", "deepseek2", "deepseek32", "granite", "granite_moe",
    "granite_hybrid", "cohere2", "command-r", "baichuan", "internlm2",
    "minicpm", "olmo", "chatglm", "smollm3",
})

# ggml_type -> (name, block_size, type_size_bytes)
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
    20: ("IQ4_NL", 32, 18),
    23: ("IQ4_XS", 256, 136),
    30: ("BF16", 1, 2),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
}

_SUPPORTED_GGML_TYPES = frozenset({0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 20, 23, 30, 39, 40})

_SCALAR_FMTS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}

_IQ4NL_KVALUES = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)
_FP4_KVALUES = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=np.float32,
)
_UE4M3_LUT = np.array(
    [
        0.0
        if (x == 0 or x == 0x7F)
        else (
            math.ldexp(float(x & 0x7), -9) * 0.5
            if ((x >> 3) & 0xF) == 0
            else math.ldexp(1.0 + float(x & 0x7) / 8.0, ((x >> 3) & 0xF) - 7) * 0.5
        )
        for x in range(256)
    ],
    dtype=np.float32,
)

_TOKENIZER_KV_KEYS = frozenset({
    "tokenizer.ggml.model",
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.scores",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.unknown_token_id",
    "tokenizer.ggml.add_bos_token",
    "tokenizer.chat_template",
})


@dataclass(frozen=True)
class GgufTensorEntry:
    name: str
    shard_index: int
    shard_path: Path
    shape: tuple[int, ...]   # GGUF ne[] order: (in_dim, out_dim[, n_exp])
    ggml_type: int
    offset: int              # absolute byte offset inside shard_path
    nbytes: int

    @property
    def ggml_type_name(self) -> str:
        return GGML_TYPE_INFO.get(self.ggml_type, (f"type_{self.ggml_type}", 1, 1))[0]

    @property
    def nelems(self) -> int:
        n = 1
        for d in self.shape:
            n *= int(d)
        return n


def strip_shard_suffix(name: str) -> str:
    m = _SHARD_RE.match(name.strip())
    if m:
        return m.group(1)
    return name[:-5] if name.lower().endswith(".gguf") else name


def is_secondary_shard(name: str) -> bool:
    m = _SHARD_RE.match(name.strip())
    return bool(m and int(m.group(2)) > 1)


def is_auxiliary_gguf(path: Path) -> bool:
    low = path.name.lower()
    if not low.endswith(".gguf"):
        return True
    if "/blobs/" in path.as_posix():
        return True
    if "mmproj" in low:
        return True
    if low.startswith(("dflash-", "dflash_", "draft-", "draft_")) or "-dflash-" in low or "-draft-" in low:
        return True
    return False


def resolve_shard_paths(primary_path: Path | str) -> list[Path]:
    p = Path(primary_path).expanduser().resolve()
    m = _SHARD_RE.match(p.name)
    if not m:
        return [p]
    base, _idx_s, total_s = m.group(1), m.group(2), m.group(3)
    total = int(total_s)
    width = len(total_s)
    shards = [p.parent / f"{base}-{i:0{width}d}-of-{total:0{width}d}.gguf" for i in range(1, total + 1)]
    existing = [s for s in shards if s.is_file()]
    return existing or [p]


def _read_str(fh) -> str:
    (n,) = struct.unpack("<Q", fh.read(8))
    return fh.read(n).decode("utf-8", errors="replace")


def _skip_kv_val(fh, kind: int) -> None:
    if kind in _SCALAR_FMTS:
        fh.seek(_SCALAR_FMTS[kind][1], os.SEEK_CUR)
    elif kind == 8:
        (n,) = struct.unpack("<Q", fh.read(8))
        fh.seek(n, os.SEEK_CUR)
    elif kind == 9:
        elem, count = struct.unpack("<IQ", fh.read(12))
        if elem in _SCALAR_FMTS:
            fh.seek(_SCALAR_FMTS[elem][1] * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_kv_val(fh, elem)
    else:
        raise ValueError(f"Unsupported GGUF metadata type {kind}")


def _read_kv_val(fh, kind: int):
    if kind in _SCALAR_FMTS:
        fmt, sz = _SCALAR_FMTS[kind]
        return struct.unpack(fmt, fh.read(sz))[0]
    if kind == 8:
        return _read_str(fh)
    if kind == 9:
        elem, count = struct.unpack("<IQ", fh.read(12))
        if elem in _SCALAR_FMTS:
            fmt, sz = _SCALAR_FMTS[elem]
            raw = fh.read(sz * count)
            return list(struct.unpack(f"<{count}{fmt[1]}", raw))
        return [_read_kv_val(fh, elem) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata type {kind}")


def _tensor_nbytes(shape: tuple[int, ...], ggml_type: int) -> int:
    info = GGML_TYPE_INFO.get(ggml_type)
    if info is None:
        return 0
    _name, blk, tsz = info
    nelems = 1
    for d in shape:
        nelems *= int(d)
    return (nelems // blk) * tsz if blk > 1 else nelems * tsz


def parse_gguf_header(
    gguf_path: Path,
    *,
    read_tokenizer: bool = False,
) -> tuple[dict[str, Any], list[tuple[str, tuple[int, ...], int, int]], int]:
    """Parse GGUF header metadata and tensor directory without reading tensor payloads."""
    kv: dict[str, Any] = {}
    raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
    with gguf_path.open("rb") as fh:
        if fh.read(4) != _GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file: {gguf_path}")
        (version,) = struct.unpack("<I", fh.read(4))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {gguf_path}")
        n_tensors, n_kv = struct.unpack("<QQ", fh.read(16))
        for _ in range(n_kv):
            key = _read_str(fh)
            (kind,) = struct.unpack("<I", fh.read(4))
            is_tok_array = key in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type", "tokenizer.ggml.scores")
            if is_tok_array and not read_tokenizer:
                _skip_kv_val(fh, kind)
                continue
            if kind == 9 and not is_tok_array:
                # Keep small numeric arrays (head_count lists, sliding_window_pattern, PLE primes), skip huge unknown arrays.
                pos_before = fh.tell()
                elem, count = struct.unpack("<IQ", fh.read(12))
                fh.seek(pos_before)
                if count > 4096 and key not in _TOKENIZER_KV_KEYS:
                    _skip_kv_val(fh, kind)
                    continue
            kv[key] = _read_kv_val(fh, kind)

        for _ in range(n_tensors):
            name = _read_str(fh)
            (ndims,) = struct.unpack("<I", fh.read(4))
            shape = tuple(int(x) for x in struct.unpack(f"<{ndims}Q", fh.read(8 * ndims)))
            ggml_type, rel_offset = struct.unpack("<IQ", fh.read(12))
            raw_tensors.append((name, shape, int(ggml_type), int(rel_offset)))

        alignment = int(kv.get("general.alignment") or 32)
        pos = fh.tell()
        data_offset = (pos + alignment - 1) // alignment * alignment
    return kv, raw_tensors, data_offset


class GgufShardReader:
    """Zero-copy mmap reader over a single or multi-part split GGUF model."""

    def __init__(self, primary_path: Path | str, *, read_tokenizer: bool = False):
        self.shards: list[Path] = resolve_shard_paths(primary_path)
        self.kv: dict[str, Any] = {}
        self.tensors: dict[str, GgufTensorEntry] = {}
        self._fhs: list[Any] = []
        self._mms: list[mmap.mmap] = []

        for idx, shard_path in enumerate(self.shards):
            kv, raw_tensors, data_offset = parse_gguf_header(
                shard_path,
                read_tokenizer=(read_tokenizer and idx == 0),
            )
            if idx == 0:
                self.kv = kv
            for name, shape, gtype, rel_off in raw_tensors:
                nbytes = _tensor_nbytes(shape, gtype)
                self.tensors[name] = GgufTensorEntry(
                    name=name,
                    shard_index=idx,
                    shard_path=shard_path,
                    shape=shape,
                    ggml_type=gtype,
                    offset=data_offset + rel_off,
                    nbytes=nbytes,
                )

    @property
    def architecture(self) -> str:
        return str(self.kv.get("general.architecture") or "").strip().lower()

    def arch_field(self, suffix: str, default: Any = None) -> Any:
        arch = self.architecture
        if arch:
            val = self.kv.get(f"{arch}.{suffix}")
            if val is not None:
                return val
        return default

    def open_mmaps(self) -> None:
        if self._mms:
            return
        try:
            for shard in self.shards:
                fh = shard.open("rb")
                mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
                self._fhs.append(fh)
                self._mms.append(mm)
        except Exception:
            self.close()
            raise

    def tensor_memoryview(self, name: str) -> memoryview:
        self.open_mmaps()
        entry = self.tensors[name]
        mm = self._mms[entry.shard_index]
        return memoryview(mm)[entry.offset : entry.offset + entry.nbytes]

    def read_tensor_slice_bytes(self, name: str, rel_offset: int, nbytes: int) -> bytes:
        self.open_mmaps()
        entry = self.tensors[name]
        mm = self._mms[entry.shard_index]
        start = entry.offset + rel_offset
        return bytes(mm[start : start + nbytes])

    def close(self) -> None:
        for mm in self._mms:
            try:
                mm.close()
            except BufferError:
                pass
        self._mms.clear()
        for fh in self._fhs:
            try:
                fh.close()
            except OSError:
                pass
        self._fhs.clear()


# ---------------------------------------------------------------------------
# Pure-NumPy GGML dequantization & AIE2P Q8NX / Q4K tile packing
# ---------------------------------------------------------------------------
def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded >> np.uint32(16)).astype(np.uint16)


def _bf16_u16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    return (raw_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _get_scale_min_k4(scales_12: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = scales_12.astype(np.uint8)
    sc = np.empty((s.shape[0], 8), dtype=np.uint8)
    mn = np.empty((s.shape[0], 8), dtype=np.uint8)
    sc[:, 0:4] = s[:, 0:4] & 0x3F
    mn[:, 0:4] = s[:, 4:8] & 0x3F
    sc[:, 4:8] = (s[:, 8:12] & 0x0F) | ((s[:, 0:4] >> 6) << 4)
    mn[:, 4:8] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    return sc, mn


def dequant_ggml_to_f32(raw: bytes | memoryview, ggml_type: int, nelems: int) -> np.ndarray:
    """Vectorized NumPy dequantization of raw GGML tensor bytes -> 1D float32."""
    if ggml_type == 0:  # F32
        return np.frombuffer(raw, dtype="<f4", count=nelems).copy()
    if ggml_type == 1:  # F16
        return np.frombuffer(raw, dtype="<f2", count=nelems).astype(np.float32)
    if ggml_type == 30:  # BF16
        return _bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2", count=nelems))
    if ggml_type == 8:  # Q8_0
        nb = nelems // 32
        u8 = np.frombuffer(raw, dtype=np.uint8, count=nb * 34).reshape(nb, 34)
        d = u8[:, :2].copy().view("<f2").astype(np.float32)
        qs = u8[:, 2:34].view(np.int8).astype(np.float32)
        return (qs * d).reshape(nelems)
    if ggml_type == 2:  # Q4_0
        nb = nelems // 32
        u8 = np.frombuffer(raw, dtype=np.uint8, count=nb * 18).reshape(nb, 18)
        d = u8[:, :2].copy().view("<f2").astype(np.float32)
        qs = u8[:, 2:18]
        out = np.empty((nb, 32), dtype=np.float32)
        out[:, :16] = (qs & 0x0F).astype(np.float32) - 8.0
        out[:, 16:] = (qs >> 4).astype(np.float32) - 8.0
        return (out * d).reshape(nelems)
    if ggml_type == 3:  # Q4_1
        nb = nelems // 32
        u8 = np.frombuffer(raw, dtype=np.uint8, count=nb * 20).reshape(nb, 20)
        d = u8[:, :2].copy().view("<f2").astype(np.float32)
        m = u8[:, 2:4].copy().view("<f2").astype(np.float32)
        qs = u8[:, 4:20]
        out = np.empty((nb, 32), dtype=np.float32)
        out[:, :16] = (qs & 0x0F).astype(np.float32)
        out[:, 16:] = (qs >> 4).astype(np.float32)
        return (out * d + m).reshape(nelems)
    if ggml_type == 6:  # Q5_0
        nb = nelems // 32
        u8 = np.frombuffer(raw, dtype=np.uint8, count=nb * 22).reshape(nb, 22)
        d = u8[:, :2].copy().view("<f2").astype(np.float32)
        qh = u8[:, 2:6].copy().view("<u4")
        qs = u8[:, 6:22]
        out = np.empty((nb, 32), dtype=np.float32)
        shifts_lo = np.arange(16, dtype=np.uint32)[None, :]
        shifts_hi = np.arange(16, 32, dtype=np.uint32)[None, :]
        hb_lo = ((qh >> shifts_lo) & 1).astype(np.uint8) << 4
        hb_hi = ((qh >> shifts_hi) & 1).astype(np.uint8) << 4
        out[:, :16] = ((qs & 0x0F) | hb_lo).astype(np.float32) - 16.0
        out[:, 16:] = ((qs >> 4) | hb_hi).astype(np.float32) - 16.0
        return (out * d).reshape(nelems)
    if ggml_type == 7:  # Q5_1
        nb = nelems // 32
        u8 = np.frombuffer(raw, dtype=np.uint8, count=nb * 24).reshape(nb, 24)
        d = u8[:, :2].copy().view("<f2").astype(np.float32)
        m = u8[:, 2:4].copy().view("<f2").astype(np.float32)
        qh = u8[:, 4:8].copy().view("<u4")
        qs = u8[:, 8:24]
        out = np.empty((nb, 32), dtype=np.float32)
        shifts_lo = np.arange(16, dtype=np.uint32)[None, :]
        shifts_hi = np.arange(16, 32, dtype=np.uint32)[None, :]
        hb_lo = ((qh >> shifts_lo) & 1).astype(np.uint8) << 4
        hb_hi = ((qh >> shifts_hi) & 1).astype(np.uint8) << 4
        out[:, :16] = ((qs & 0x0F) | hb_lo).astype(np.float32)
        out[:, 16:] = ((qs >> 4) | hb_hi).astype(np.float32)
        return (out * d + m).reshape(nelems)
    if ggml_type == 12:  # Q4_K
        nb = nelems // 256
        u8 = np.frombuffer(raw, dtype=np.uint8, count=nb * 144).reshape(nb, 144)
        d = u8[:, 0:2].copy().view("<f2").astype(np.float32)
        dmin = u8[:, 2:4].copy().view("<f2").astype(np.float32)
        sc, mn = _get_scale_min_k4(u8[:, 4:16])
        d_sc = d * sc.astype(np.float32)
        d_mn = dmin * mn.astype(np.float32)
        qs = u8[:, 16:144].reshape(nb, 4, 32)
        out = np.empty((nb, 8, 32), dtype=np.float32)
        for j in range(4):
            q = qs[:, j, :]
            out[:, 2 * j, :] = (q & 0x0F).astype(np.float32) * d_sc[:, 2 * j : 2 * j + 1] - d_mn[:, 2 * j : 2 * j + 1]
            out[:, 2 * j + 1, :] = (q >> 4).astype(np.float32) * d_sc[:, 2 * j + 1 : 2 * j + 2] - d_mn[:, 2 * j + 1 : 2 * j + 2]
        return out.reshape(nelems)
    if ggml_type == 13:  # Q5_K
        nb = nelems // 256
        u8 = np.frombuffer(raw, dtype=np.uint8, count=nb * 176).reshape(nb, 176)
        d = u8[:, 0:2].copy().view("<f2").astype(np.float32)
        dmin = u8[:, 2:4].copy().view("<f2").astype(np.float32)
        sc, mn = _get_scale_min_k4(u8[:, 4:16])
        d_sc = d * sc.astype(np.float32)
        d_mn = dmin * mn.astype(np.float32)
        qh = u8[:, 16:48]
        qs = u8[:, 48:176].reshape(nb, 4, 32)
        out = np.empty((nb, 8, 32), dtype=np.float32)
        u1, u2 = 1, 2
        for j in range(4):
            q = qs[:, j, :]
            h1 = np.where((qh & u1) != 0, 16.0, 0.0).astype(np.float32)
            h2 = np.where((qh & u2) != 0, 16.0, 0.0).astype(np.float32)
            out[:, 2 * j, :] = ((q & 0x0F).astype(np.float32) + h1) * d_sc[:, 2 * j : 2 * j + 1] - d_mn[:, 2 * j : 2 * j + 1]
            out[:, 2 * j + 1, :] = ((q >> 4).astype(np.float32) + h2) * d_sc[:, 2 * j + 1 : 2 * j + 2] - d_mn[:, 2 * j + 1 : 2 * j + 2]
            u1 <<= 2
            u2 <<= 2
        return out.reshape(nelems)
    if ggml_type == 14:  # Q6_K
        nb = nelems // 256
        u8 = np.frombuffer(raw, dtype=np.uint8, count=nb * 210).reshape(nb, 210)
        ql = u8[:, 0:128].reshape(nb, 2, 64)
        qh = u8[:, 128:192].reshape(nb, 2, 32)
        sc = u8[:, 192:208].view(np.int8).astype(np.float32)
        d = u8[:, 208:210].copy().view("<f2").astype(np.float32)
        out = np.empty((nb, 2, 4, 32), dtype=np.float32)
        for h in range(2):
            ql_h = ql[:, h, :]
            qh_h = qh[:, h, :]
            sb = h * 8
            q1 = ((ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.float32) - 32.0
            q2 = ((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.float32) - 32.0
            q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.float32) - 32.0
            q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.float32) - 32.0
            s_lo = d * sc[:, sb : sb + 8]
            out[:, h, 0, :16] = q1[:, :16] * s_lo[:, 0:1]
            out[:, h, 0, 16:] = q1[:, 16:] * s_lo[:, 1:2]
            out[:, h, 1, :16] = q2[:, :16] * s_lo[:, 2:3]
            out[:, h, 1, 16:] = q2[:, 16:] * s_lo[:, 3:4]
            out[:, h, 2, :16] = q3[:, :16] * s_lo[:, 4:5]
            out[:, h, 2, 16:] = q3[:, 16:] * s_lo[:, 5:6]
            out[:, h, 3, :16] = q4[:, :16] * s_lo[:, 6:7]
            out[:, h, 3, 16:] = q4[:, 16:] * s_lo[:, 7:8]
        return out.reshape(nelems)
    if ggml_type == 10:  # Q2_K
        nb = nelems // 256
        u8 = np.frombuffer(raw, dtype=np.uint8, count=nb * 84).reshape(nb, 84)
        sc = u8[:, 0:16]
        qs = u8[:, 16:80].reshape(nb, 2, 32)
        d = u8[:, 80:82].copy().view("<f2").astype(np.float32)
        dmin = u8[:, 82:84].copy().view("<f2").astype(np.float32)
        dl = d * (sc & 0x0F).astype(np.float32)
        ml = dmin * (sc >> 4).astype(np.float32)
        out = np.empty((nb, 16, 16), dtype=np.float32)
        idx = 0
        for h in range(2):
            qh = qs[:, h, :]
            for sh in (0, 2, 4, 6):
                q0 = ((qh[:, 0:16] >> sh) & 3).astype(np.float32)
                q1 = ((qh[:, 16:32] >> sh) & 3).astype(np.float32)
                out[:, idx, :] = q0 * dl[:, idx : idx + 1] - ml[:, idx : idx + 1]
                out[:, idx + 1, :] = q1 * dl[:, idx + 1 : idx + 2] - ml[:, idx + 1 : idx + 2]
                idx += 2
        return out.reshape(nelems)
    if ggml_type == 11:  # Q3_K
        nb = nelems // 256
        u8 = np.frombuffer(raw, dtype=np.uint8, count=nb * 110).reshape(nb, 110)
        hmask = u8[:, 0:32]
        qs = u8[:, 32:96].reshape(nb, 2, 32)
        scales_raw = u8[:, 96:108]
        d = u8[:, 108:110].copy().view("<f2").astype(np.float32)
        aux0 = scales_raw[:, 0:4].copy().view("<u4")
        aux1 = scales_raw[:, 4:8].copy().view("<u4")
        aux2 = scales_raw[:, 8:12].copy().view("<u4")
        km1 = np.uint32(0x0F0F0F0F)
        km2 = np.uint32(0x03030303)
        w0 = (aux0 & km1) | ((aux2 & km2) << 4)
        w1 = (aux1 & km1) | (((aux2 >> 2) & km2) << 4)
        w2 = ((aux0 >> 4) & km1) | (((aux2 >> 4) & km2) << 4)
        w3 = ((aux1 >> 4) & km1) | (((aux2 >> 6) & km2) << 4)
        sc_u8 = np.concatenate([w0, w1, w2, w3], axis=1).view(np.uint8).reshape(nb, 16)
        sc_f = d * (sc_u8.astype(np.float32) - 32.0)
        out = np.empty((nb, 16, 16), dtype=np.float32)
        mbit = 0
        idx = 0
        for h in range(2):
            qh = qs[:, h, :]
            for sh in (0, 2, 4, 6):
                hb0 = np.where((hmask[:, 0:16] & (1 << mbit)) != 0, 0.0, 4.0).astype(np.float32)
                hb1 = np.where((hmask[:, 16:32] & (1 << mbit)) != 0, 0.0, 4.0).astype(np.float32)
                out[:, idx, :] = (((qh[:, 0:16] >> sh) & 3).astype(np.float32) - hb0) * sc_f[:, idx : idx + 1]
                out[:, idx + 1, :] = (((qh[:, 16:32] >> sh) & 3).astype(np.float32) - hb1) * sc_f[:, idx + 1 : idx + 2]
                mbit += 1
                idx += 2
        return out.reshape(nelems)
    if ggml_type == 20:  # IQ4_NL
        nb = nelems // 32
        u8 = np.frombuffer(raw, dtype=np.uint8, count=nb * 18).reshape(nb, 18)
        d = u8[:, :2].copy().view("<f2").astype(np.float32)
        qs = u8[:, 2:18]
        out = np.empty((nb, 32), dtype=np.float32)
        out[:, :16] = _IQ4NL_KVALUES[qs & 0x0F]
        out[:, 16:] = _IQ4NL_KVALUES[qs >> 4]
        return (out * d).reshape(nelems)
    if ggml_type == 23:  # IQ4_XS
        nb = nelems // 256
        u8 = np.frombuffer(raw, dtype=np.uint8, count=nb * 136).reshape(nb, 136)
        d = u8[:, 0:2].copy().view("<f2").astype(np.float32)
        scales_h = u8[:, 2:4].copy().view("<u2")
        scales_l = u8[:, 4:8]
        qs = u8[:, 8:136].reshape(nb, 8, 16)
        out = np.empty((nb, 8, 32), dtype=np.float32)
        for ib in range(8):
            sl = (scales_l[:, ib // 2] >> (4 * (ib % 2))) & 0x0F
            sh = ((scales_h[:, 0] >> (2 * ib)) & 3).astype(np.uint8)
            ls = (sl | (sh << 4)).astype(np.float32) - 32.0
            dl = d * ls[:, None]
            out[:, ib, :16] = _IQ4NL_KVALUES[qs[:, ib, :] & 0x0F] * dl
            out[:, ib, 16:] = _IQ4NL_KVALUES[qs[:, ib, :] >> 4] * dl
        return out.reshape(nelems)
    if ggml_type == 39:  # MXFP4
        nb = nelems // 32
        b = np.frombuffer(raw, dtype=np.uint8, count=nb * 17).reshape(nb, 17)
        e = b[:, 0].astype(np.int32)
        d = np.where(e >= 2, np.ldexp(np.float32(0.5), e - 127), np.float32(0.0)).astype(np.float32)[:, None]
        qs = b[:, 1:17]
        out = np.empty((nb, 32), dtype=np.float32)
        out[:, :16] = _FP4_KVALUES[qs & 0x0F] * d
        out[:, 16:] = _FP4_KVALUES[qs >> 4] * d
        return out.reshape(nelems)
    if ggml_type == 40:  # NVFP4
        nb = nelems // 64
        b = np.frombuffer(raw, dtype=np.uint8, count=nb * 36).reshape(nb, 36)
        d = _UE4M3_LUT[b[:, 0:4]]
        qs = b[:, 4:36].reshape(nb, 4, 8)
        out = np.empty((nb, 4, 16), dtype=np.float32)
        out[:, :, :8] = _FP4_KVALUES[qs & 0x0F] * d[:, :, None]
        out[:, :, 8:] = _FP4_KVALUES[qs >> 4] * d[:, :, None]
        return out.reshape(nelems)
    tname = GGML_TYPE_INFO.get(ggml_type, (f"type_{ggml_type}",))[0]
    raise ValueError(f"Unsupported GGML quantization type: {tname} ({ggml_type})")


def pack_q8nx_np(w_f32: np.ndarray, *, row_block: int = 32, col_block: int = 256) -> np.ndarray:
    """Pack a 2D float32 weight `(rows, cols)` into AIE2P Q8NX `(rb, kc, 8704)` int8."""
    if w_f32.ndim != 2:
        raise ValueError(f"pack_q8nx_np expects 2D weight, got shape {w_f32.shape}")
    rows, cols = w_f32.shape
    r_pad = (-rows) % row_block
    c_pad = (-cols) % col_block
    if r_pad or c_pad:
        w = np.pad(w_f32, ((0, r_pad), (0, c_pad)), mode="constant", constant_values=0.0)
    else:
        w = np.ascontiguousarray(w_f32, dtype=np.float32)
    rows_p, cols_p = w.shape
    rb = rows_p // row_block
    kc = cols_p // col_block
    groups_per_kc = col_block // 32  # 8

    wg = w.reshape(rows_p, cols_p // 32, 32)
    amax = np.max(np.abs(wg), axis=-1)
    scales_u16 = _f32_to_bf16_u16(amax / 127.0)
    scales_bf16_f32 = _bf16_u16_to_f32(scales_u16)
    safe_scales = np.where(scales_bf16_f32 > 0.0, scales_bf16_f32, 1.0)
    inv_s = np.where(scales_bf16_f32 > 0.0, 1.0 / safe_scales, 0.0)
    quants = np.clip(np.rint(wg * inv_s[..., None]), -127, 127).astype(np.int8)

    sb = scales_u16.reshape(rb, row_block, kc, groups_per_kc).transpose(0, 2, 3, 1)
    sb_bytes = np.ascontiguousarray(sb).view(np.int8).reshape(rb, kc, 512)
    qb = quants.reshape(rb, row_block, kc, groups_per_kc, 32).transpose(0, 2, 3, 4, 1)
    qb_bytes = np.ascontiguousarray(qb).reshape(rb, kc, 8192)
    return np.concatenate([sb_bytes, qb_bytes], axis=-1)


def pack_q4k_flm_from_raw(raw_q4k: bytes | memoryview, rows: int, cols: int) -> np.ndarray:
    """Repack a 2D GGML Q4_K matrix `(rows, cols)` into AIE2P `q4k_block_t` `(rb, kc, 4736)` uint8."""
    assert rows % 32 == 0 and cols % 256 == 0, f"Q4K FLM tile requires multiples of (32, 256), got {(rows, cols)}"
    rb = rows // 32
    kc = cols // 256
    nb = rows * kc
    u8 = np.frombuffer(raw_q4k, dtype=np.uint8, count=nb * 144).reshape(rows, kc, 144)
    d = u8[:, :, 0:2].copy().view("<f2").astype(np.float32).reshape(rb, 32, kc, 1)
    dmin = (-u8[:, :, 2:4].copy().view("<f2").astype(np.float32)).reshape(rb, 32, kc, 1)
    sc, mn = _get_scale_min_k4(u8[:, :, 4:16].reshape(nb, 12))
    sc = sc.reshape(rb, 32, kc, 8)
    mn = mn.reshape(rb, 32, kc, 8)
    qs = u8[:, :, 16:144].reshape(rb, 32, kc, 4, 32)

    q_vals = np.empty((rb, 32, kc, 8, 32), dtype=np.uint8)
    for j in range(4):
        q_vals[:, :, :, 2 * j, :] = qs[:, :, :, j, :] & 0x0F
        q_vals[:, :, :, 2 * j + 1, :] = qs[:, :, :, j, :] >> 4

    # Pack into FLM q4k_block_t (rb, kc, 4736):
    # [0:256] scales (rb, kc, 8, 32), [256:512] mins (rb, kc, 8, 32),
    # [512:4608] qs_packed (rb, kc, 8, 32_c, 16_r_pairs),
    # [4608:4672] S bf16 (rb, kc, 32_r), [4672:4736] M bf16 (rb, kc, 32_r)
    out = np.empty((rb, kc, 4736), dtype=np.uint8)
    out[:, :, 0:256] = np.ascontiguousarray(sc.transpose(0, 2, 3, 1)).reshape(rb, kc, 256)
    out[:, :, 256:512] = np.ascontiguousarray(mn.transpose(0, 2, 3, 1)).reshape(rb, kc, 256)
    qt = q_vals.transpose(0, 2, 3, 4, 1)  # (rb, kc, 8, 32_c, 32_r)
    packed_q = (qt[..., 0::2] & 0x0F) | ((qt[..., 1::2] & 0x0F) << 4)
    out[:, :, 512:4608] = np.ascontiguousarray(packed_q).reshape(rb, kc, 4096)
    s_bf16 = _f32_to_bf16_u16(d.squeeze(-1).transpose(0, 2, 1)).view(np.uint8).reshape(rb, kc, 64)
    m_bf16 = _f32_to_bf16_u16(dmin.squeeze(-1).transpose(0, 2, 1)).view(np.uint8).reshape(rb, kc, 64)
    out[:, :, 4608:4672] = s_bf16
    out[:, :, 4672:4736] = m_bf16
    return out


# ---------------------------------------------------------------------------
# Architecture classification, config & tokenizer synthesis from GGUF headers
# ---------------------------------------------------------------------------
def classify_gguf(reader: GgufShardReader) -> tuple[str, bool, str]:
    arch = reader.architecture
    if arch in _SKIP_ARCHES:
        return arch, False, f"Non-chat architecture ({arch})."
    if arch == "qwen4exp":
        return "qwen4exp", True, "Direct Qwen4-35B-A3B GGUF (on-demand NPU Q4_K/Q8NX + zero-RAM PLE)."
    if arch in ("inkling2", "inkling2_loop"):
        has_exps = "blk.0.ffn_gate_up_exps.weight" in reader.tensors and "blk.0.ffn_down_exps.weight" in reader.tensors
        if has_exps and "token_embd.weight" in reader.tensors and "output.weight" in reader.tensors:
            return "inkling2_loop", True, "Direct Inkling-2 looped MoE GGUF (zero-copy experts + on-demand Q8NX)."
        return arch, False, "Incomplete Inkling-2 tensor layout."
    if arch == "qwen35":
        has_qkv = "blk.0.attn_qkv.weight" in reader.tensors or "blk.0.attn_q.weight" in reader.tensors
        has_ffn = "blk.0.ffn_down.weight" in reader.tensors
        if has_qkv and has_ffn and "token_embd.weight" in reader.tensors:
            return "qwen35", True, "Direct Qwen3.5 hybrid DeltaNet+GQA GGUF (on-demand Q8NX)."
        return "qwen35", False, "Unsupported MoE or non-standard qwen35 layout."
    has_moe_exps = any("_exps." in k or ".ffn_gate_inp." in k for k in reader.tensors)
    has_attn = all(f"blk.0.attn_{k}.weight" in reader.tensors for k in ("q", "k", "v", "output"))
    has_ffn = all(f"blk.0.ffn_{k}.weight" in reader.tensors for k in ("gate", "up", "down"))
    has_emb = "token_embd.weight" in reader.tensors and "output_norm.weight" in reader.tensors
    if has_attn and has_ffn and has_emb and not has_moe_exps:
        return "dense_transformer", True, f"Direct dense transformer GGUF ({arch or 'gguf'})."
    return arch or "unknown", False, f"Architecture '{arch or 'unknown'}' is not yet supported by Hearth-NPU."


def build_tokenizer_dict(kv: dict[str, Any]) -> dict[str, Any]:
    tokens = kv.get("tokenizer.ggml.tokens") or []
    if not tokens:
        raise ValueError("GGUF file does not contain embedded tokenizer tokens.")
    return {
        "model": kv.get("tokenizer.ggml.model") or "gpt2",
        "tokens": tokens,
        "merges": kv.get("tokenizer.ggml.merges") or [],
        "token_type": kv.get("tokenizer.ggml.token_type") or [],
        "scores": kv.get("tokenizer.ggml.scores") or [],
        "bos_token_id": kv.get("tokenizer.ggml.bos_token_id"),
        "eos_token_id": kv.get("tokenizer.ggml.eos_token_id", 2),
        "pad_token_id": kv.get("tokenizer.ggml.padding_token_id"),
        "unk_token_id": kv.get("tokenizer.ggml.unknown_token_id"),
        "add_bos_token": kv.get("tokenizer.ggml.add_bos_token"),
        "chat_template": kv.get("tokenizer.chat_template") or "",
    }


def _gguf_tensor_logical_shape(entry: GgufTensorEntry) -> list[int]:
    if len(entry.shape) == 2:
        return [int(entry.shape[1]), int(entry.shape[0])]
    if len(entry.shape) == 3:
        return [int(entry.shape[2]), int(entry.shape[1]), int(entry.shape[0])]
    return [int(d) for d in entry.shape]


def build_config_dict(
    reader: GgufShardReader,
    target_arch: str,
    model_name: str,
    tok_data: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, list[int]], dict[str, int]]:
    """Construct the engine config, `true_shapes`, and `expert_ggml_types` directly from GGUF headers."""
    tok_data = tok_data or {}
    src_arch = reader.architecture or target_arch
    num_layers = int(reader.arch_field("block_count") or 0)
    hidden_size = int(reader.arch_field("embedding_length") or 0)
    max_ctx = int(reader.arch_field("context_length") or 32768)
    rms_eps = float(reader.arch_field("attention.layer_norm_rms_epsilon") or 1e-6)
    true_shapes: dict[str, list[int]] = {}
    expert_ggml_types: dict[str, int] = {}

    if target_arch == "inkling2_loop":
        head_counts = reader.arch_field("attention.head_count")
        kv_counts = reader.arch_field("attention.head_count_kv")
        head_dim = int(reader.arch_field("attention.key_length") or 128)
        swa_pattern = reader.arch_field("attention.sliding_window_pattern")
        if isinstance(head_counts, int):
            head_counts = [head_counts] * num_layers
        if isinstance(kv_counts, int):
            kv_counts = [kv_counts] * num_layers
        if not isinstance(swa_pattern, list):
            swa_pattern = [True] * num_layers

        q8nx_2d_suffixes = {
            "attn_q.weight", "attn_k.weight", "attn_v.weight",
            "attn_gate.weight", "attn_output.weight", "attn_rel.weight",
        }
        for name, entry in reader.tensors.items():
            if name == "token_embd.weight":
                true_shapes["model.embed_tokens.weight"] = _gguf_tensor_logical_shape(entry)
            elif name == "output.weight":
                true_shapes["lm_head.weight"] = _gguf_tensor_logical_shape(entry)
            else:
                m = re.match(r"^blk\.(\d+)\.(.+)$", name)
                if not m:
                    continue
                layer_idx, suffix = int(m.group(1)), m.group(2)
                out_key = f"model.layers.{layer_idx}.{suffix}"
                if len(entry.shape) == 3 and suffix.endswith("_exps.weight"):
                    true_shapes[out_key] = _gguf_tensor_logical_shape(entry)
                    expert_ggml_types[out_key] = int(entry.ggml_type)
                elif len(entry.shape) == 2 and suffix in q8nx_2d_suffixes:
                    true_shapes[out_key] = _gguf_tensor_logical_shape(entry)

        vocab_len = len(tok_data.get("tokens") or [])
        emb_e = reader.tensors.get("token_embd.weight")
        emb_vocab = int(emb_e.shape[1]) if (emb_e and len(emb_e.shape) == 2) else vocab_len
        is_loop = src_arch == "inkling2_loop"
        cfg: dict[str, Any] = {
            "architectures": ["Inkling2LoopForCausalLM"],
            "model_type": "inkling2_loop",
            "source_architecture": src_arch,
            "model_name": model_name,
            "hidden_size": hidden_size,
            "num_hidden_layers": num_layers,
            "num_attention_heads": int((head_counts or [16])[0]),
            "num_key_value_heads": int((kv_counts or [4])[0]),
            "head_counts": [int(x) for x in (head_counts or [])],
            "kv_head_counts": [int(x) for x in (kv_counts or [])],
            "head_dim": head_dim,
            "vocab_size": int(reader.arch_field("vocab_size") or emb_vocab),
            "vocab_size_unpadded": int(reader.arch_field("vocab_size_unpadded") or emb_vocab),
            "max_position_embeddings": max_ctx,
            "recommended_context_length": min(65536, max_ctx),
            "rms_norm_eps": rms_eps,
            "sliding_window": int(reader.arch_field("attention.sliding_window") or 1024),
            "sliding_window_pattern": [bool(x) for x in swa_pattern],
            "n_relative": int(reader.arch_field("attention.relative_length") or 16),
            "n_relative_extent": int(reader.arch_field("attention.relative_extent") or 1024),
            "qk_clip": float(reader.arch_field("attention.qk_clip") or 22.6274166),
            "relative_clip": float(reader.arch_field("attention.relative_clip") or 8.0),
            "log_scale_floor": int(reader.arch_field("attention.log_scale_floor") or 8192),
            "log_scale_alpha": float(reader.arch_field("attention.log_scale_alpha") or 0.1),
            "attn_res_block_size": int(reader.arch_field("attn_res.block_size") or 6),
            "shortconv_l_cache": int(reader.arch_field("shortconv.l_cache") or 4),
            "situ_beta": float(reader.arch_field("activation.situ_beta") or 4.0),
            "situ_linear_beta": float(reader.arch_field("activation.situ_linear_beta") or 25.0),
            "expert_count": int(reader.arch_field("expert_count") or 128),
            "expert_used_count": int(reader.arch_field("expert_used_count") or 8),
            "expert_feed_forward_length": int(reader.arch_field("expert_feed_forward_length") or 1152),
            "expert_weights_scale": float(reader.arch_field("expert_weights_scale") or 8.0),
            "final_logit_softcapping": float(reader.arch_field("final_logit_softcapping") or 0.0),
            "loop_start": int(reader.arch_field("loop.start") or 0) if is_loop else 0,
            "loop_end": int(reader.arch_field("loop.end") or 0) if is_loop else 0,
            "loop_count": int(reader.arch_field("loop.count") or 1) if is_loop else 1,
            "loop_gate_rank": int(reader.arch_field("loop.gate_rank") or 64) if is_loop else 0,
            "bos_token_id": tok_data.get("bos_token_id"),
            "eos_token_id": tok_data.get("eos_token_id"),
            "true_shapes": true_shapes,
            "expert_ggml_types": expert_ggml_types,
            "npu_target": {
                "platform": "aie2p",
                "columns": 8,
                "q4nx_row_block_size": 32,
                "q4nx_col_block_size": 256,
                "keep_block_in_2D": True,
                "direct_gguf": True,
            },
        }
        return cfg, true_shapes, expert_ggml_types

    if target_arch == "qwen4exp":
        emb_e = reader.tensors.get("token_embd.weight")
        vocab_size = int(emb_e.shape[1]) if (emb_e and len(emb_e.shape) == 2) else 248320
        cfg = {
            "architectures": ["Qwen4ExpForCausalLM"],
            "model_type": "qwen4exp",
            "source_architecture": src_arch,
            "model_name": model_name,
            "hidden_size": hidden_size or 2048,
            "num_hidden_layers": num_layers or 40,
            "num_attention_heads": int(reader.arch_field("attention.head_count") or 16),
            "num_key_value_heads": int(reader.arch_field("attention.head_count_kv") or 2),
            "vocab_size": vocab_size,
            "max_position_embeddings": max_ctx,
            "recommended_context_length": min(32768, max_ctx),
            "rms_norm_eps": rms_eps,
            "bos_token_id": tok_data.get("bos_token_id"),
            "eos_token_id": tok_data.get("eos_token_id"),
            "npu_target": {"platform": "aie2p", "columns": 8, "direct_gguf": True},
        }
        return cfg, true_shapes, expert_ggml_types

    # dense_transformer or qwen35
    num_heads = int(reader.arch_field("attention.head_count") or 0)
    num_kv_heads = int(reader.arch_field("attention.head_count_kv") or num_heads)
    head_dim = int(reader.arch_field("attention.key_length") or (hidden_size // max(1, num_heads)))
    intermediate_size = int(reader.arch_field("feed_forward_length") or 0)
    nextn = int(reader.arch_field("nextn_predict_layers") or 0)
    rope_theta = float(reader.arch_field("rope.freq_base") or 1000000.0)
    rope_dim = int(reader.arch_field("rope.dimension_count") or head_dim)
    full_attn_interval = int(reader.arch_field("full_attention_interval") or 4) if target_arch == "qwen35" else 1
    conv_kernel = int(reader.arch_field("ssm.conv_kernel") or 4)
    ssm_inner = int(reader.arch_field("ssm.inner_size") or hidden_size)
    ssm_state = int(reader.arch_field("ssm.state_size") or 128)
    ssm_groups = int(reader.arch_field("ssm.group_count") or 16)
    ssm_ts_rank = int(reader.arch_field("ssm.time_step_rank") or 16)
    emb_e = reader.tensors["token_embd.weight"]
    vocab_size = int(emb_e.shape[1]) if len(emb_e.shape) == 2 else int(emb_e.shape[0])
    tie_embeddings = "output.weight" not in reader.tensors

    true_shapes["model.embed_tokens.weight"] = [vocab_size, hidden_size]
    if tie_embeddings:
        true_shapes["lm_head.weight"] = [vocab_size, hidden_size]
    else:
        true_shapes["lm_head.weight"] = _gguf_tensor_logical_shape(reader.tensors["output.weight"])

    mtp_layers = 0
    for name, entry in reader.tensors.items():
        m = re.match(r"^blk\.(\d+)\.(.+)$", name)
        if not m:
            continue
        layer_idx, suffix = int(m.group(1)), m.group(2)
        if layer_idx < num_layers:
            out_key = f"model.layers.{layer_idx}.{suffix}"
        elif target_arch == "qwen35" and nextn > 0 and layer_idx < num_layers + nextn:
            out_key = f"model.mtp.{layer_idx - num_layers}.{suffix}"
            mtp_layers = max(mtp_layers, (layer_idx - num_layers) + 1)
        else:
            continue
        is_small_proj = suffix in ("ssm_conv1d.weight", "ssm_alpha.weight", "ssm_beta.weight")
        if len(entry.shape) == 2 and suffix.endswith(".weight") and not is_small_proj:
            out_d, in_d = int(entry.shape[1]), int(entry.shape[0])
            if out_d >= 32 and in_d >= 64:
                true_shapes[out_key] = [out_d, in_d]

    rope_type = "norm" if src_arch in _NORM_ROPE_ARCHES else "neox"
    cfg = {
        "architectures": ["Qwen35ForCausalLM" if target_arch == "qwen35" else "HearthDenseForCausalLM"],
        "model_type": target_arch,
        "source_architecture": src_arch,
        "model_name": model_name,
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "intermediate_size": intermediate_size,
        "vocab_size": vocab_size,
        "max_position_embeddings": max_ctx,
        "recommended_context_length": min(65536, max_ctx),
        "rms_norm_eps": rms_eps,
        "rope_theta": rope_theta,
        "rope_dim": rope_dim,
        "rope_type": rope_type,
        "full_attention_interval": full_attn_interval,
        "linear_conv_kernel_dim": conv_kernel,
        "linear_inner_size": ssm_inner,
        "linear_key_head_dim": ssm_state,
        "linear_value_head_dim": ssm_inner // max(1, ssm_ts_rank),
        "linear_num_key_heads": ssm_groups,
        "linear_num_value_heads": ssm_ts_rank,
        "tie_word_embeddings": tie_embeddings,
        "bos_token_id": tok_data.get("bos_token_id"),
        "eos_token_id": tok_data.get("eos_token_id"),
        "true_shapes": true_shapes,
        "npu_target": {
            "platform": "aie2p",
            "columns": 8,
            "q4nx_row_block_size": 32,
            "q4nx_col_block_size": 256,
            "keep_block_in_2D": True,
            "direct_gguf": True,
        },
    }
    sw = reader.arch_field("attention.sliding_window")
    if isinstance(sw, (int, float)) and sw > 0:
        cfg["sliding_window"] = int(sw)
    sw_pat = reader.arch_field("attention.sliding_window_pattern")
    if isinstance(sw_pat, (int, float)) and sw_pat > 0:
        cfg["sliding_window_pattern"] = int(sw_pat)
    softcap = reader.arch_field("final_logit_softcapping")
    if isinstance(softcap, (int, float)) and softcap > 0:
        cfg["final_logit_softcapping"] = float(softcap)
    logit_scale = reader.arch_field("logit_scale")
    if isinstance(logit_scale, (int, float)) and logit_scale > 0:
        cfg["logit_scale"] = float(logit_scale)
    if src_arch == "muse-glimmer":
        cfg["embed_rms_norm"] = True
        cfg["nope_global_layers"] = True
        cfg["post_norm_eps"] = 1e-8
    elif src_arch in ("gemma", "gemma2", "gemma3"):
        cfg["embedding_scale"] = float(math.sqrt(hidden_size))
    if mtp_layers > 0:
        cfg["mtp_num_hidden_layers"] = int(mtp_layers)
    return cfg, true_shapes, expert_ggml_types


# ---------------------------------------------------------------------------
# DirectGgufStore: drop-in zero-conversion tensor store for Hearth-NPU engines
# ---------------------------------------------------------------------------
class _DirectGgufSlice:
    """Lazy row/expert slice adapter matching `safetensors.safe_open.get_slice()`."""

    def __init__(self, store: "DirectGgufStore", key: str):
        self._store = store
        self._key = key

    def __getitem__(self, idx):
        return self._store.get_slice_item(self._key, idx)


class DirectGgufStore:
    """Drop-in replacement for `_MmapSafetensors` / `safe_open` backed directly by `.gguf` shards."""

    def __init__(
        self,
        gguf_path: Path | str,
        *,
        target_arch: str | None = None,
        ram_cache_bytes: int | None = None,
    ):
        self.gguf_path = Path(gguf_path).expanduser().resolve()
        self.reader = GgufShardReader(self.gguf_path, read_tokenizer=True)
        detected_arch, supported, note = classify_gguf(self.reader)
        if target_arch is None:
            if not supported:
                self.reader.close()
                raise ValueError(f"GGUF '{self.gguf_path.name}' is not supported by Hearth-NPU: {note}")
            target_arch = detected_arch
        self.target_arch = target_arch
        self.model_name = strip_shard_suffix(self.gguf_path.name)
        self.tokenizer_data = build_tokenizer_dict(self.reader.kv)
        self.config, self.true_shapes, self.expert_ggml_types = build_config_dict(
            self.reader, target_arch, self.model_name, self.tokenizer_data
        )
        self.reader.open_mmaps()

        env_gb = os.environ.get("HEARTH_NPU_GGUF_RAM_CACHE_GB", "").strip()
        if ram_cache_bytes is not None:
            self._cache_limit = max(0, int(ram_cache_bytes))
        elif env_gb:
            self._cache_limit = max(0, int(float(env_gb) * (1024 ** 3)))
        else:
            self._cache_limit = 6 * 1024 * 1024 * 1024  # 6 GiB LRU cache for packed Q8NX tiles

        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_bytes = 0
        self._cache_lock = threading.Lock()
        self._key_map: dict[str, tuple[str, str]] = {}  # logical_key -> (gguf_name, mode)
        self._build_key_map()

    def _build_key_map(self) -> None:
        tensors = self.reader.tensors
        num_layers = int(self.config.get("num_hidden_layers") or 0)

        if self.target_arch == "inkling2_loop":
            q8nx_2d = {
                "attn_q.weight", "attn_k.weight", "attn_v.weight",
                "attn_gate.weight", "attn_output.weight", "attn_rel.weight",
            }
            if "token_embd.weight" in tensors:
                self._key_map["model.embed_tokens.weight"] = ("token_embd.weight", "embed_bf16")
            if "token_embd_norm.weight" in tensors:
                self._key_map["model.embed_norm.weight"] = ("token_embd_norm.weight", "f32")
            if "output.weight" in tensors:
                self._key_map["lm_head.weight"] = ("output.weight", "q8nx")
            if "output_norm.weight" in tensors:
                self._key_map["model.norm.weight"] = ("output_norm.weight", "f32")
            if "output_res_query.weight" in tensors:
                self._key_map["model.output_res_query.weight"] = ("output_res_query.weight", "f32")
            for name, entry in tensors.items():
                m = re.match(r"^blk\.(\d+)\.(.+)$", name)
                if not m:
                    continue
                layer_idx, suffix = int(m.group(1)), m.group(2)
                out_key = f"model.layers.{layer_idx}.{suffix}"
                if len(entry.shape) == 3 and suffix.endswith("_exps.weight"):
                    self._key_map[out_key] = (name, "raw_u8_3d")
                elif len(entry.shape) == 2 and suffix in q8nx_2d:
                    self._key_map[out_key] = (name, "q8nx")
                else:
                    self._key_map[out_key] = (name, "f32")
            return

        if self.target_arch == "qwen4exp":
            if "token_embd.weight" in tensors:
                self._key_map["model.embed_tokens.weight"] = ("token_embd.weight", "embed_bf16")
            if "output.weight" in tensors:
                self._key_map["lm_head.weight"] = ("output.weight", "q8nx")
            elif "token_embd.weight" in tensors:
                self._key_map["lm_head.weight"] = ("token_embd.weight", "q8nx")
            if "output_norm.weight" in tensors:
                self._key_map["model.norm.weight"] = ("output_norm.weight", "bf16")
            for hc_key in ("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight"):
                if hc_key in tensors:
                    self._key_map[f"model.qwen4_hc.{hc_key}"] = (hc_key, "bf16")

            layer_map = {
                "attn_q.weight": ("self_attn.q_proj.weight", "q8nx"),
                "attn_k.weight": ("self_attn.k_proj.weight", "q8nx"),
                "attn_v.weight": ("self_attn.v_proj.weight", "q8nx"),
                "attn_output.weight": ("self_attn.o_proj.weight", "q8nx"),
                "attn_q_norm.weight": ("self_attn.q_norm.weight", "bf16"),
                "attn_k_norm.weight": ("self_attn.k_norm.weight", "bf16"),
                "attn_qkv.weight": ("linear_attn.qkv_proj.weight", "q8nx"),
                "attn_gate.weight": ("self_attn.gate_proj.weight", "q8nx"),
                "ssm_conv1d.weight": ("linear_attn.ssm_conv1d.weight", "bf16"),
                "ssm_a": ("linear_attn.ssm_a", "f32"),
                "ssm_dt.bias": ("linear_attn.ssm_dt_bias", "f32"),
                "ssm_norm.weight": ("linear_attn.ssm_norm.weight", "bf16"),
                "ssm_out.weight": ("linear_attn.ssm_out_proj.weight", "q8nx"),
                "ssm_alpha.weight": ("linear_attn.ssm_alpha_proj.weight", "bf16"),
                "ssm_beta.weight": ("linear_attn.ssm_beta_proj.weight", "bf16"),
                "ffn_gate_inp.weight": ("moe_router.weight", "bf16"),
                "ffn_gate_inp_shexp.weight": ("shared_expert_gate.weight", "bf16"),
                "ffn_gate_exps.weight": ("mlp.gate_exps_proj.weight", "q4k_exps"),
                "ffn_up_exps.weight": ("mlp.up_exps_proj.weight", "q4k_exps"),
                "ffn_down_exps.weight": ("mlp.down_exps_proj.weight", "q4k_exps"),
                "ffn_gate_shexp.weight": ("mlp.share_gate_exps_proj.weight", "q8nx"),
                "ffn_up_shexp.weight": ("mlp.share_up_exps_proj.weight", "q8nx"),
                "ffn_down_shexp.weight": ("mlp.share_down_exps_proj.weight", "q8nx"),
            }
            for name in tensors:
                m = re.match(r"^blk\.(\d+)\.(.+)$", name)
                if not m:
                    continue
                bid, suffix = int(m.group(1)), m.group(2)
                if suffix in layer_map:
                    out_suf, mode = layer_map[suffix]
                    self._key_map[f"model.layer.{bid}.{out_suf}"] = (name, mode)
                elif suffix.startswith("hc_"):
                    self._key_map[f"model.layer.{bid}.qwen4_hc.{suffix}"] = (name, "bf16")
                elif suffix.startswith("indexer."):
                    self._key_map[f"model.layer.{bid}.qwen4_{suffix}"] = (name, "bf16")
                elif suffix.startswith("ple_"):
                    mode = "q8nx" if suffix in ("ple_key.weight", "ple_value.weight") else "bf16"
                    self._key_map[f"model.layer.{bid}.qwen4_ple.{suffix}"] = (name, mode)
            return

        # dense_transformer / qwen35
        if "token_embd.weight" in tensors:
            self._key_map["model.embed_tokens.weight"] = ("token_embd.weight", "embed_bf16")
        if "output.weight" in tensors:
            self._key_map["lm_head.weight"] = ("output.weight", "q8nx")
        elif "token_embd.weight" in tensors:
            self._key_map["lm_head.weight"] = ("token_embd.weight", "q8nx")
        if "output_norm.weight" in tensors:
            self._key_map["model.norm.weight"] = ("output_norm.weight", "f32")

        nextn = int(self.config.get("mtp_num_hidden_layers") or 0)
        for name, entry in tensors.items():
            m = re.match(r"^blk\.(\d+)\.(.+)$", name)
            if not m:
                continue
            layer_idx, suffix = int(m.group(1)), m.group(2)
            if layer_idx < num_layers:
                out_key = f"model.layers.{layer_idx}.{suffix}"
            elif self.target_arch == "qwen35" and nextn > 0 and layer_idx < num_layers + nextn:
                out_key = f"model.mtp.{layer_idx - num_layers}.{suffix}"
            else:
                continue
            is_small_proj = suffix in ("ssm_conv1d.weight", "ssm_alpha.weight", "ssm_beta.weight")
            if len(entry.shape) == 2 and suffix.endswith(".weight") and not is_small_proj:
                out_d, in_d = int(entry.shape[1]), int(entry.shape[0])
                mode = "q8nx" if (out_d >= 32 and in_d >= 64) else "f32"
            else:
                mode = "f32"
            self._key_map[out_key] = (name, mode)

    def keys(self) -> list[str]:
        return list(self._key_map.keys())

    def ple_location(self) -> dict[str, Any] | None:
        """Return direct GGUF shard offset and metadata for Qwen4's IQ4_NL PLE table."""
        entry = self.reader.tensors.get("per_layer_token_embd.weight") or self.reader.tensors.get("blk.1.per_layer_token_embd.weight")
        if entry is None:
            return None
        embed_dim = int(entry.shape[0])
        num_buckets = int(entry.shape[1]) if len(entry.shape) >= 2 else 1
        ple_cfg = {
            "layer_multipliers": self.reader.arch_field("ple.layer_multipliers") or [23703573157769, 20109073645365, 8052911324071],
            "head_offsets": self.reader.arch_field("ple.head_offsets") or [],
            "head_vocab_sizes": self.reader.arch_field("ple.head_vocab_sizes") or [],
            "eos_token_id": self.tokenizer_data.get("eos_token_id") or 248044,
            "ngram_size": int(self.reader.arch_field("ple.ngram_size") or 3),
            "heads_per_ngram": int(self.reader.arch_field("ple.heads_per_ngram") or 8),
        }
        return {
            "path": entry.shard_path,
            "data_start": entry.offset,
            "data_nbytes": entry.nbytes,
            "embed_dim": embed_dim,
            "num_buckets": num_buckets,
            "ple_cfg": ple_cfg,
        }

    def _read_f32_tensor(self, gguf_name: str) -> np.ndarray:
        entry = self.reader.tensors[gguf_name]
        mv = self.reader.tensor_memoryview(gguf_name)
        flat = dequant_ggml_to_f32(mv, entry.ggml_type, entry.nelems)
        if len(entry.shape) == 1:
            return flat
        if len(entry.shape) == 2:
            return flat.reshape(int(entry.shape[1]), int(entry.shape[0]))
        if len(entry.shape) == 3:
            return flat.reshape(int(entry.shape[2]), int(entry.shape[1]), int(entry.shape[0]))
        return flat.reshape(tuple(reversed(entry.shape)))

    def get_embedding_rows(self, token_ids: list[int] | np.ndarray) -> np.ndarray:
        """Zero-RAM row lookup into `token_embd.weight` directly from the mmap'd `.gguf`."""
        entry = self.reader.tensors["token_embd.weight"]
        in_dim = int(entry.shape[0])
        vocab = int(entry.shape[1]) if len(entry.shape) == 2 else 1
        info = GGML_TYPE_INFO.get(entry.ggml_type)
        if info is None:
            full = self._read_f32_tensor("token_embd.weight")
            ids = np.clip(np.asarray(token_ids, dtype=np.int64), 0, vocab - 1)
            return np.ascontiguousarray(full[ids], dtype=np.float32)
        _name, blk, tsz = info
        row_bytes = (in_dim // blk) * tsz if blk > 1 else in_dim * tsz
        ids = [max(0, min(vocab - 1, int(t))) for t in token_ids]
        out = np.empty((len(ids), in_dim), dtype=np.float32)
        for i, tid in enumerate(ids):
            raw = self.reader.read_tensor_slice_bytes("token_embd.weight", tid * row_bytes, row_bytes)
            out[i] = dequant_ggml_to_f32(raw, entry.ggml_type, in_dim)
        return out

    def _cache_put(self, key: str, arr: np.ndarray) -> None:
        if self._cache_limit <= 0 or arr.nbytes > self._cache_limit:
            return
        with self._cache_lock:
            existing = self._cache.pop(key, None)
            if existing is not None:
                self._cache_bytes -= existing.nbytes
            while self._cache and (self._cache_bytes + arr.nbytes) > self._cache_limit:
                _, evicted = self._cache.popitem(last=False)
                self._cache_bytes -= evicted.nbytes
            self._cache[key] = arr
            self._cache_bytes += arr.nbytes

    def get_tensor(self, key: str) -> np.ndarray:
        with self._cache_lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached

        mapping = self._key_map.get(key)
        if mapping is None:
            raise KeyError(f"Tensor '{key}' not found in GGUF {self.gguf_path.name}")
        gguf_name, mode = mapping
        entry = self.reader.tensors[gguf_name]

        if mode == "raw_u8_3d":
            # True zero-copy uint8 mmap view over 3D MoE experts (no RAM allocation).
            in_dim, out_dim, n_exp = int(entry.shape[0]), int(entry.shape[1]), int(entry.shape[2])
            row_bytes = entry.nbytes // (n_exp * out_dim)
            mv = self.reader.tensor_memoryview(gguf_name)
            return np.frombuffer(mv, dtype=np.uint8, count=entry.nbytes).reshape(n_exp, out_dim, row_bytes)

        if mode == "q8nx":
            arr_f32 = self._read_f32_tensor(gguf_name)
            arr = pack_q8nx_np(arr_f32)
            self._cache_put(key, arr)
            return arr

        if mode == "embed_bf16":
            arr_f32 = self._read_f32_tensor(gguf_name)
            arr = _f32_to_bf16_u16(arr_f32).view(bfloat16)
            self._cache_put(key, arr)
            return arr

        if mode == "bf16":
            arr_f32 = self._read_f32_tensor(gguf_name)
            arr = _f32_to_bf16_u16(arr_f32).view(bfloat16)
            self._cache_put(key, arr)
            return arr

        if mode == "f32":
            arr = np.ascontiguousarray(self._read_f32_tensor(gguf_name), dtype=np.float32)
            self._cache_put(key, arr)
            return arr

        raise ValueError(f"Unsupported direct GGUF tensor mode '{mode}' for '{key}'")

    def get_slice(self, key: str) -> _DirectGgufSlice:
        return _DirectGgufSlice(self, key)

    def get_slice_item(self, key: str, idx: Any) -> np.ndarray:
        mapping = self._key_map.get(key)
        if mapping is None:
            raise KeyError(f"Tensor '{key}' not found in GGUF {self.gguf_path.name}")
        gguf_name, mode = mapping
        entry = self.reader.tensors[gguf_name]

        if key == "model.embed_tokens.weight":
            # Support `emb_sl[tid, :]` or `emb_sl[tid]` without dequantizing full vocab.
            row_idx = idx[0] if isinstance(idx, tuple) else idx
            if isinstance(row_idx, (int, np.integer)):
                row = self.get_embedding_rows([int(row_idx)])[0]
                return _f32_to_bf16_u16(row).view(bfloat16)
            return self.get_tensor(key)[idx]

        if mode == "q4k_exps" and len(entry.shape) == 3:
            # Slice `[rb_start:rb_end, :, :]` over 256 routed experts packed into 32-row blocks.
            in_dim, out_dim, n_exp = int(entry.shape[0]), int(entry.shape[1]), int(entry.shape[2])
            rb_per_exp = out_dim // 32
            sl = idx[0] if isinstance(idx, tuple) else idx
            if isinstance(sl, slice):
                start_rb = int(sl.start or 0)
                stop_rb = int(sl.stop if sl.stop is not None else n_exp * rb_per_exp)
                exp_idx = start_rb // rb_per_exp
                if (start_rb % rb_per_exp == 0) and (stop_rb - start_rb == rb_per_exp):
                    exp_bytes = entry.nbytes // n_exp
                    raw = self.reader.read_tensor_slice_bytes(gguf_name, exp_idx * exp_bytes, exp_bytes)
                    if entry.ggml_type == 12:
                        return pack_q4k_flm_from_raw(raw, out_dim, in_dim)
                    arr_f32 = dequant_ggml_to_f32(raw, entry.ggml_type, out_dim * in_dim).reshape(out_dim, in_dim)
                    return pack_q8nx_np(arr_f32)
            raise ValueError(f"Unsupported slice {idx!r} on direct GGUF expert tensor '{key}'")

        return self.get_tensor(key)[idx]

    def close(self) -> None:
        with self._cache_lock:
            self._cache.clear()
            self._cache_bytes = 0
        self.reader.close()


def inspect_gguf_model(gguf_path: Path | str) -> dict[str, Any] | None:
    """Fast header-only inspection of a `.gguf` file for Hearth-NPU model discovery."""
    p = Path(gguf_path).expanduser().resolve()
    if not p.is_file() or is_auxiliary_gguf(p) or is_secondary_shard(p.name):
        return None
    try:
        reader = GgufShardReader(p, read_tokenizer=False)
    except (OSError, ValueError, struct.error):
        return None
    try:
        target_arch, supported, _note = classify_gguf(reader)
        if not supported:
            return None
        shards = reader.shards
        total_bytes = sum(s.stat().st_size for s in shards if s.is_file())
        raw_max_ctx = reader.arch_field("context_length")
        max_ctx = int(raw_max_ctx) if isinstance(raw_max_ctx, (int, float)) and raw_max_ctx >= 512 else None
        rec_ctx = min(65536, max_ctx) if max_ctx else 32768
        model_id = strip_shard_suffix(p.name)
        return {
            "id": model_id,
            "path": str(p.parent),
            "gguf_path": str(p),
            "format": "gguf",
            "model_q4nx": None,
            "ple_sidecar": None,
            "size_gb": round(total_bytes / (1024 ** 3), 2),
            "part_count": len(shards),
            "architecture": target_arch,
            "source_architecture": reader.architecture or target_arch,
            "hidden_size": reader.arch_field("embedding_length"),
            "num_hidden_layers": reader.arch_field("block_count"),
            "max_context_length": max_ctx,
            "recommended_context_length": rec_ctx,
            "npu_target": {"platform": "aie2p", "columns": 8, "direct_gguf": True},
            "has_manifest": False,
        }
    finally:
        reader.close()
