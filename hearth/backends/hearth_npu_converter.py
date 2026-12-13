"""Universal local GGUF -> Hearth-NPU (AMD XDNA2 / AIE2P Q4NX) model converter.

Discovers any downloaded GGUF models on the host (LM Studio, Hugging Face cache,
Lemonade cache, llama.cpp folders), inspects architecture & compatibility, and
converts them into Hearth-NPU Q4NX packages (`model.q4nx` + `config.json` +
`tokenizer.json` + `npu_conversion_manifest.json`) inside the user's home model
folder (`~/.local/share/hearth-npu/models` or `~/.config/flm/models`).

- `qwen4exp` GGUFs delegate to `tools/convert_qwen4_npu.py` (preserving Qwen4's
  MoE Q4_K + PLE sidecar + M7 C++20 engine layout).
- `qwen35` (hybrid 3:1 Gated DeltaNet + Full GQA dense, e.g. Qwen3.8-2B / 27B)
  and standard dense transformer GGUFs (Llama, Qwen2, Qwen3, Mistral, Gemma,
  Phi, Granite, OLMo, etc.) convert directly in pure NumPy with streaming
  O(1)-RAM safetensors output — no PyTorch dependency required.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Callable

import numpy as np

from hearth.backends import gguf_header, gguf_shards, qwen4_npu_converter as q4conv
from hearth.storage import settings_store

DEFAULT_OUTPUT_ROOT = Path(
    os.environ.get("HEARTH_NPU_CONVERSION_DIR", str(Path.home() / ".local/share/hearth-npu/models"))
).expanduser()
FLM_MODELS_ROOT = Path.home() / ".config/flm/models"

_SKIP_ARCHES = frozenset({
    "t5", "t5encoder", "umt5", "clip", "siglip", "wan", "flux", "sdxl", "sd3",
    "bert", "nomic-bert", "jina-bert-v2", "whisper", "kokoro",
})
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
_SUPPORTED_GGML_TYPES = frozenset({0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 20, 23, 30, 39, 40})


class HearthNpuConversionError(RuntimeError):
    """Raised when a GGUF cannot be inspected or converted to Hearth-NPU format."""


# ---------------------------------------------------------------------------
# Pure-NumPy BF16 & GGML dequantization + FLM AIE2P Q8NX 2D tile packing
# ---------------------------------------------------------------------------
def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> uint16 BF16 bit representation."""
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded >> np.uint32(16)).astype(np.uint16)


def _bf16_u16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    return (raw_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _get_scale_min_k4(scales_12: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode GGML Q4_K / Q5_K 12-byte packed 6-bit scales & mins -> (N, 8) uint8 each."""
    s = scales_12.astype(np.uint8)
    sc = np.empty((s.shape[0], 8), dtype=np.uint8)
    mn = np.empty((s.shape[0], 8), dtype=np.uint8)
    sc[:, 0:4] = s[:, 0:4] & 0x3F
    mn[:, 0:4] = s[:, 4:8] & 0x3F
    sc[:, 4:8] = (s[:, 8:12] & 0x0F) | ((s[:, 0:4] >> 6) << 4)
    mn[:, 4:8] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    return sc, mn


def dequant_ggml_to_f32(raw: bytes, ggml_type: int, nelems: int) -> np.ndarray:
    """Dequantize raw GGML tensor bytes into a 1D float32 numpy array of length `nelems`."""
    if ggml_type == 0:  # F32
        return np.frombuffer(raw, dtype="<f4", count=nelems).copy()
    if ggml_type == 1:  # F16
        return np.frombuffer(raw, dtype="<f2", count=nelems).astype(np.float32)
    if ggml_type == 30:  # BF16
        return _bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2", count=nelems))
    if ggml_type == 8:  # Q8_0: 34 bytes / 32 elems (f16 d + 32 int8)
        nb = nelems // 32
        u8 = np.frombuffer(raw, dtype=np.uint8, count=nb * 34).reshape(nb, 34)
        d = u8[:, :2].copy().view("<f2").astype(np.float32)
        qs = u8[:, 2:34].view(np.int8).astype(np.float32)
        return (qs * d).reshape(nelems)
    if ggml_type == 2:  # Q4_0: 18 bytes / 32 elems (f16 d + 16 packed nibbles, split lo/hi)
        nb = nelems // 32
        u8 = np.frombuffer(raw, dtype=np.uint8, count=nb * 18).reshape(nb, 18)
        d = u8[:, :2].copy().view("<f2").astype(np.float32)
        qs = u8[:, 2:18]
        out = np.empty((nb, 32), dtype=np.float32)
        out[:, :16] = (qs & 0x0F).astype(np.float32) - 8.0
        out[:, 16:] = (qs >> 4).astype(np.float32) - 8.0
        return (out * d).reshape(nelems)
    if ggml_type == 3:  # Q4_1: 20 bytes / 32 elems (f16 d + f16 m + 16 packed)
        nb = nelems // 32
        u8 = np.frombuffer(raw, dtype=np.uint8, count=nb * 20).reshape(nb, 20)
        d = u8[:, :2].copy().view("<f2").astype(np.float32)
        m = u8[:, 2:4].copy().view("<f2").astype(np.float32)
        qs = u8[:, 4:20]
        out = np.empty((nb, 32), dtype=np.float32)
        out[:, :16] = (qs & 0x0F).astype(np.float32)
        out[:, 16:] = (qs >> 4).astype(np.float32)
        return (out * d + m).reshape(nelems)
    if ggml_type == 6:  # Q5_0: 22 bytes / 32 elems (f16 d + 4 qh + 16 qs)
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
    if ggml_type == 7:  # Q5_1: 24 bytes / 32 elems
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
    if ggml_type == 12:  # Q4_K: 144 bytes / 256 elems
        nb = nelems // 256
        u8 = np.frombuffer(raw, dtype=np.uint8, count=nb * 144).reshape(nb, 144)
        d = u8[:, 0:2].copy().view("<f2").astype(np.float32)
        dmin = u8[:, 2:4].copy().view("<f2").astype(np.float32)
        sc, mn = _get_scale_min_k4(u8[:, 4:16])
        qs = u8[:, 16:144].reshape(nb, 4, 32)
        out = np.empty((nb, 8, 32), dtype=np.float32)
        sc_f = d * sc.astype(np.float32)
        mn_f = dmin * mn.astype(np.float32)
        for j in range(4):
            out[:, 2 * j, :] = (qs[:, j, :] & 0x0F).astype(np.float32) * sc_f[:, 2 * j : 2 * j + 1] - mn_f[:, 2 * j : 2 * j + 1]
            out[:, 2 * j + 1, :] = (qs[:, j, :] >> 4).astype(np.float32) * sc_f[:, 2 * j + 1 : 2 * j + 2] - mn_f[:, 2 * j + 1 : 2 * j + 2]
        return out.reshape(nelems)
    if ggml_type == 13:  # Q5_K: 176 bytes / 256 elems
        nb = nelems // 256
        u8 = np.frombuffer(raw, dtype=np.uint8, count=nb * 176).reshape(nb, 176)
        d = u8[:, 0:2].copy().view("<f2").astype(np.float32)
        dmin = u8[:, 2:4].copy().view("<f2").astype(np.float32)
        sc, mn = _get_scale_min_k4(u8[:, 4:16])
        qh = u8[:, 16:48]  # (nb, 32)
        qs = u8[:, 48:176].reshape(nb, 4, 32)
        out = np.empty((nb, 8, 32), dtype=np.float32)
        sc_f = d * sc.astype(np.float32)
        mn_f = dmin * mn.astype(np.float32)
        for j in range(4):
            hb0 = ((qh >> (2 * j)) & 1).astype(np.uint8) << 4
            hb1 = ((qh >> (2 * j + 1)) & 1).astype(np.uint8) << 4
            out[:, 2 * j, :] = ((qs[:, j, :] & 0x0F) | hb0).astype(np.float32) * sc_f[:, 2 * j : 2 * j + 1] - mn_f[:, 2 * j : 2 * j + 1]
            out[:, 2 * j + 1, :] = ((qs[:, j, :] >> 4) | hb1).astype(np.float32) * sc_f[:, 2 * j + 1 : 2 * j + 2] - mn_f[:, 2 * j + 1 : 2 * j + 2]
        return out.reshape(nelems)
    if ggml_type == 14:  # Q6_K: 210 bytes / 256 elems
        nb = nelems // 256
        u8 = np.frombuffer(raw, dtype=np.uint8, count=nb * 210).reshape(nb, 210)
        ql = u8[:, 0:128].reshape(nb, 2, 64)
        qh = u8[:, 128:192].reshape(nb, 2, 32)
        sc = u8[:, 192:208].view(np.int8).astype(np.float32).reshape(nb, 2, 8)
        d = u8[:, 208:210].copy().view("<f2").astype(np.float32).reshape(nb, 1, 1)
        out = np.empty((nb, 2, 128), dtype=np.float32)
        for h in range(2):
            ql_h = ql[:, h, :]  # (nb, 64)
            qh_h = qh[:, h, :]  # (nb, 32)
            q1 = ((ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.int8) - 32
            q2 = ((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int8) - 32
            q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int8) - 32
            q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int8) - 32
            s_h = sc[:, h, :] * d[:, 0, :]  # (nb, 8)
            out[:, h, 0:16] = q1[:, 0:16] * s_h[:, 0:1]
            out[:, h, 16:32] = q1[:, 16:32] * s_h[:, 1:2]
            out[:, h, 32:48] = q2[:, 0:16] * s_h[:, 2:3]
            out[:, h, 48:64] = q2[:, 16:32] * s_h[:, 3:4]
            out[:, h, 64:80] = q3[:, 0:16] * s_h[:, 4:5]
            out[:, h, 80:96] = q3[:, 16:32] * s_h[:, 5:6]
            out[:, h, 96:112] = q4[:, 0:16] * s_h[:, 6:7]
            out[:, h, 112:128] = q4[:, 16:32] * s_h[:, 7:8]
        return out.reshape(nelems)
    if ggml_type == 10:  # Q2_K: 84 bytes / 256 elems
        nb = nelems // 256
        u8 = np.frombuffer(raw, dtype=np.uint8, count=nb * 84).reshape(nb, 84)
        scales = u8[:, 0:16]
        qs = u8[:, 16:80].reshape(nb, 2, 32)
        d = u8[:, 80:82].copy().view("<f2").astype(np.float32)
        dmin = u8[:, 82:84].copy().view("<f2").astype(np.float32)
        out = np.empty((nb, 16, 16), dtype=np.float32)
        sc_f = d * (scales & 0x0F).astype(np.float32)
        mn_f = dmin * (scales >> 4).astype(np.float32)
        idx = 0
        for h in range(2):
            qh = qs[:, h, :]
            for sh in (0, 2, 4, 6):
                q_lo = ((qh[:, 0:16] >> sh) & 3).astype(np.float32)
                q_hi = ((qh[:, 16:32] >> sh) & 3).astype(np.float32)
                out[:, idx, :] = q_lo * sc_f[:, idx : idx + 1] - mn_f[:, idx : idx + 1]
                out[:, idx + 1, :] = q_hi * sc_f[:, idx + 1 : idx + 2] - mn_f[:, idx + 1 : idx + 2]
                idx += 2
        return out.reshape(nelems)
    if ggml_type == 11:  # Q3_K: 110 bytes / 256 elems
        nb = nelems // 256
        u8 = np.frombuffer(raw, dtype=np.uint8, count=nb * 110).reshape(nb, 110)
        hmask = u8[:, 0:32]
        qs = u8[:, 32:96].reshape(nb, 2, 32)
        sc_raw = u8[:, 96:108]
        d = u8[:, 108:110].copy().view("<f2").astype(np.float32)
        aux0 = sc_raw[:, 0:4].copy().view("<u4")
        aux1 = sc_raw[:, 4:8].copy().view("<u4")
        aux2 = sc_raw[:, 8:12].copy().view("<u4")
        km1, km2 = np.uint32(0x0F0F0F0F), np.uint32(0x03030303)
        w0 = (aux0 & km1) | (((aux2 >> 0) & km2) << 4)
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
    if ggml_type == 20:  # IQ4_NL: 18 bytes / 32 elems
        nb = nelems // 32
        u8 = np.frombuffer(raw, dtype=np.uint8, count=nb * 18).reshape(nb, 18)
        d = u8[:, :2].copy().view("<f2").astype(np.float32)
        qs = u8[:, 2:18]
        out = np.empty((nb, 32), dtype=np.float32)
        out[:, :16] = _IQ4NL_KVALUES[qs & 0x0F]
        out[:, 16:] = _IQ4NL_KVALUES[qs >> 4]
        return (out * d).reshape(nelems)
    if ggml_type == 23:  # IQ4_XS: 136 bytes / 256 elems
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
    if ggml_type == 39:  # MXFP4 (32 elems, 17 bytes: 1 E8M0 + 16 nibbles)
        nb = nelems // 32
        b = np.frombuffer(raw, dtype=np.uint8, count=nb * 17).reshape(nb, 17)
        e = b[:, 0].astype(np.int32)
        d = np.where(e >= 2, np.ldexp(np.float32(0.5), e - 127), np.float32(0.0)).astype(np.float32)[:, None]
        qs = b[:, 1:17]
        out = np.empty((nb, 32), dtype=np.float32)
        out[:, :16] = _FP4_KVALUES[qs & 0x0F] * d
        out[:, 16:] = _FP4_KVALUES[qs >> 4] * d
        return out.reshape(nelems)
    if ggml_type == 40:  # NVFP4 (64 elems, 36 bytes: 4 UE4M3 scales + 32 nibbles)
        nb = nelems // 64
        b = np.frombuffer(raw, dtype=np.uint8, count=nb * 36).reshape(nb, 36)
        d = _UE4M3_LUT[b[:, 0:4]]  # (nb, 4)
        qs = b[:, 4:36].reshape(nb, 4, 8)
        out = np.empty((nb, 4, 16), dtype=np.float32)
        out[:, :, :8] = _FP4_KVALUES[qs & 0x0F] * d[:, :, None]
        out[:, :, 8:] = _FP4_KVALUES[qs >> 4] * d[:, :, None]
        return out.reshape(nelems)
    tname = q4conv.GGML_TYPE_INFO.get(ggml_type, (f"type_{ggml_type}",))[0]
    raise HearthNpuConversionError(f"Unsupported GGML quantization type: {tname} ({ggml_type})")


def pack_q8nx_np(w_f32: np.ndarray, *, row_block: int = 32, col_block: int = 256) -> np.ndarray:
    """Quantize and pack a 2D float32 weight `(rows, cols)` into FLM AIE2P `Q8NX` `(rb, kc, 8704)` int8.

    Matches `hearth_npu.runtime.dequant_flm_q8nx_matrix()` and AIE2P `q8nx_*` kernels bit-for-bit:
      - `[0:512]`   : BF16 scales reshaped as `(rb, kc, 8_groups, 32_rows)` uint16 -> 512 bytes
      - `[512:8704]`: int8 quants reshaped as `(rb, kc, 8_groups, 32_cols_in_group, 32_rows)` -> 8192 bytes
    """
    if w_f32.ndim != 2:
        raise HearthNpuConversionError(f"pack_q8nx_np expects 2D weight, got shape {w_f32.shape}")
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

    # Group along cols in blocks of 32: shape (rows_p, cols_p // 32, 32)
    wg = w.reshape(rows_p, cols_p // 32, 32)
    amax = np.max(np.abs(wg), axis=-1)  # (rows_p, cols_p // 32)
    scales_f32 = amax / 127.0
    scales_u16 = _f32_to_bf16_u16(scales_f32)
    # Quantize against the exact rounded BF16 scale so dequant matches NPU kernels accurately.
    scales_bf16_f32 = _bf16_u16_to_f32(scales_u16)
    safe_scales = np.where(scales_bf16_f32 > 0.0, scales_bf16_f32, 1.0)
    inv_s = np.where(scales_bf16_f32 > 0.0, 1.0 / safe_scales, 0.0)
    quants = np.clip(np.rint(wg * inv_s[..., None]), -127, 127).astype(np.int8)

    # Rearrange scales: (rb, 32_r, kc, 8_g) -> (rb, kc, 8_g, 32_r) -> bytes (rb, kc, 512)
    sb = scales_u16.reshape(rb, row_block, kc, groups_per_kc).transpose(0, 2, 3, 1)
    sb_bytes = np.ascontiguousarray(sb).view(np.int8).reshape(rb, kc, 512)

    # Rearrange quants: (rb, 32_r, kc, 8_g, 32_c) -> (rb, kc, 8_g, 32_c, 32_r) -> (rb, kc, 8192)
    qb = quants.reshape(rb, row_block, kc, groups_per_kc, 32).transpose(0, 2, 3, 4, 1)
    qb_bytes = np.ascontiguousarray(qb).reshape(rb, kc, 8192)

    return np.concatenate([sb_bytes, qb_bytes], axis=-1)


# ---------------------------------------------------------------------------
# Pure-Python Streaming Safetensors Writer (zero safetensors / torch deps)
# ---------------------------------------------------------------------------
class _NumpySafetensorsWriter:
    """Streams numpy tensors to disk with O(1) RAM and finalizes a valid `.safetensors` file."""

    _DTYPE_MAP = {
        np.dtype(np.int8): "I8",
        np.dtype(np.uint8): "U8",
        np.dtype(np.int16): "I16",
        np.dtype(np.uint16): "U16",
        np.dtype(np.int32): "I32",
        np.dtype(np.int64): "I64",
        np.dtype(np.float16): "F16",
        np.dtype(np.float32): "F32",
        np.dtype(np.float64): "F64",
    }

    def __init__(self, target_path: Path, metadata: dict[str, str] | None = None):
        self.target_path = Path(target_path)
        self.target_path.parent.mkdir(parents=True, exist_ok=True)
        self._tmp_data = self.target_path.with_suffix(self.target_path.suffix + ".data.tmp")
        self._tmp_final = self.target_path.with_suffix(self.target_path.suffix + ".final.tmp")
        self._metadata = {str(k): str(v) for k, v in (metadata or {}).items()}
        self._header: dict[str, Any] = {}
        self._offset = 0
        self._fh = self._tmp_data.open("wb")

    def add(self, name: str, arr: np.ndarray, *, st_dtype: str | None = None) -> None:
        contig = np.ascontiguousarray(arr)
        dtype_str = st_dtype or self._DTYPE_MAP.get(contig.dtype)
        if not dtype_str:
            raise HearthNpuConversionError(f"Unsupported safetensors dtype for {name}: {contig.dtype}")
        raw = contig.tobytes()
        start = self._offset
        end = start + len(raw)
        self._fh.write(raw)
        self._offset = end
        self._header[name] = {
            "dtype": dtype_str,
            "shape": [int(d) for d in contig.shape],
            "data_offsets": [start, end],
        }

    def add_bf16_from_f32(self, name: str, arr_f32: np.ndarray) -> None:
        u16 = _f32_to_bf16_u16(arr_f32)
        self.add(name, u16, st_dtype="BF16")

    def finalize(self) -> None:
        try:
            self._fh.flush()
            self._fh.close()
            header_obj: dict[str, Any] = {}
            if self._metadata:
                header_obj["__metadata__"] = self._metadata
            header_obj.update(self._header)
            header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
            with self._tmp_final.open("wb") as out:
                out.write(struct.pack("<Q", len(header_bytes)))
                out.write(header_bytes)
                with self._tmp_data.open("rb") as src:
                    shutil.copyfileobj(src, out, length=16 * 1024 * 1024)
            os.replace(self._tmp_final, self.target_path)
        finally:
            self.cleanup()

    def cleanup(self) -> None:
        try:
            if not self._fh.closed:
                self._fh.close()
        except OSError:
            pass
        for p in (self._tmp_data, self._tmp_final):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# GGUF Tokenizer Extractor (reads full tokenizer arrays from GGUF header)
# ---------------------------------------------------------------------------
def extract_gguf_tokenizer(gguf_path: Path) -> dict[str, Any]:
    """Read tokenizer metadata (`tokens`, `merges`, `token_type`, IDs, chat template) from GGUF."""
    wanted = {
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
    }
    scalar_fmts = {
        0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
        4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
        10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
    }

    def _read_str(fh) -> str:
        (n,) = struct.unpack("<Q", fh.read(8))
        return fh.read(n).decode("utf-8", errors="replace")

    def _skip_val(fh, kind: int) -> None:
        if kind in scalar_fmts:
            fh.seek(scalar_fmts[kind][1], os.SEEK_CUR)
        elif kind == 8:
            (n,) = struct.unpack("<Q", fh.read(8))
            fh.seek(n, os.SEEK_CUR)
        elif kind == 9:
            elem, count = struct.unpack("<IQ", fh.read(12))
            if elem in scalar_fmts:
                fh.seek(scalar_fmts[elem][1] * count, os.SEEK_CUR)
            else:
                for _ in range(count):
                    _skip_val(fh, elem)
        else:
            raise HearthNpuConversionError(f"Unsupported GGUF metadata type {kind}")

    def _read_val(fh, kind: int):
        if kind in scalar_fmts:
            fmt, sz = scalar_fmts[kind]
            return struct.unpack(fmt, fh.read(sz))[0]
        if kind == 8:
            return _read_str(fh)
        if kind == 9:
            elem, count = struct.unpack("<IQ", fh.read(12))
            if elem in scalar_fmts:
                fmt, sz = scalar_fmts[elem]
                raw = fh.read(sz * count)
                return list(struct.unpack(f"<{count}{fmt[1]}", raw))
            return [_read_val(fh, elem) for _ in range(count)]
        raise HearthNpuConversionError(f"Unsupported GGUF metadata type {kind}")

    out: dict[str, Any] = {}
    with Path(gguf_path).open("rb") as fh:
        if fh.read(4) != b"GGUF":
            raise HearthNpuConversionError(f"Not a GGUF file: {gguf_path}")
        fh.read(4)  # version
        _n_tensors, n_kv = struct.unpack("<QQ", fh.read(16))
        for _ in range(n_kv):
            key = _read_str(fh)
            (kind,) = struct.unpack("<I", fh.read(4))
            if key in wanted:
                out[key] = _read_val(fh, kind)
            else:
                _skip_val(fh, kind)

    tokens = out.get("tokenizer.ggml.tokens") or []
    if not tokens:
        raise HearthNpuConversionError(f"GGUF file {gguf_path.name} does not contain embedded tokenizer tokens.")
    return {
        "model": out.get("tokenizer.ggml.model") or "gpt2",
        "tokens": tokens,
        "merges": out.get("tokenizer.ggml.merges") or [],
        "token_type": out.get("tokenizer.ggml.token_type") or [],
        "scores": out.get("tokenizer.ggml.scores") or [],
        "bos_token_id": out.get("tokenizer.ggml.bos_token_id"),
        "eos_token_id": out.get("tokenizer.ggml.eos_token_id", 2),
        "pad_token_id": out.get("tokenizer.ggml.padding_token_id"),
        "unk_token_id": out.get("tokenizer.ggml.unknown_token_id"),
        "add_bos_token": out.get("tokenizer.ggml.add_bos_token"),
        "chat_template": out.get("tokenizer.chat_template") or "",
    }


# ---------------------------------------------------------------------------
# Candidate GGUF discovery & compatibility check
# ---------------------------------------------------------------------------
def _gguf_search_roots() -> list[Path]:
    roots: list[Path] = []
    raw = settings_store.get("llamacpp_model_dirs")
    if raw:
        for part in raw.split(os.pathsep):
            if part.strip():
                roots.append(Path(os.path.expanduser(part.strip())))
    for default_root in (
        Path.home() / ".lmstudio/models",
        Path.home() / ".cache/huggingface/hub",
        Path.home() / "lemonade-hf-cache",
        Path.home() / ".local/share/llama-web/models",
    ):
        if default_root not in roots:
            roots.append(default_root)
    return roots


def npu_model_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("HEARTH_NPU_MODELS_DIR")
    if env_dir:
        dirs.append(Path(env_dir).expanduser())
    for d in (DEFAULT_OUTPUT_ROOT, FLM_MODELS_ROOT):
        if d not in dirs:
            dirs.append(d)
    return dirs


def _existing_npu_model_names() -> set[str]:
    names: set[str] = set()
    for root in npu_model_dirs():
        if not root.is_dir():
            continue
        for entry in root.iterdir():
            if entry.is_dir() and (entry / "model.q4nx").is_file():
                names.add(entry.name)
    return names


def sanitize_output_name(raw_name: str) -> str:
    cleaned = re.sub(r"\.{2,}", "-", (raw_name or "").strip())
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", cleaned)
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-.")
    return cleaned[:120] or "Converted-NPU2"


def _classify_gguf(ss: q4conv.GgufShardSet) -> tuple[str, bool, str]:
    """Return `(target_arch, supported, note)` for a GGUF shard set."""
    arch = (ss.architecture or "").strip().lower()
    if arch in _SKIP_ARCHES:
        return arch, False, f"Non-chat architecture ({arch})."
    if arch == "qwen4exp":
        return "qwen4exp", True, "Full Qwen4-35B-A3B XDNA2 M7 NPU pipeline (Q4_K MoE + Q8NX + PLE sidecar)."
    if arch in ("inkling2", "inkling2_loop"):
        has_exps = "blk.0.ffn_gate_up_exps.weight" in ss.tensors and "blk.0.ffn_down_exps.weight" in ss.tensors
        if has_exps and "token_embd.weight" in ss.tensors and "output.weight" in ss.tensors:
            return "inkling2_loop", True, "Inkling-2 looped MoE + Attention-Residuals + ShortConv; converts dense weights to Q8NX and streams NVFP4/Q5_K experts."
        return arch, False, "Incomplete Inkling-2 tensor layout."
    if arch == "qwen35":
        has_qkv = "blk.0.attn_qkv.weight" in ss.tensors or "blk.0.attn_q.weight" in ss.tensors
        has_ffn = "blk.0.ffn_down.weight" in ss.tensors
        if has_qkv and has_ffn and "token_embd.weight" in ss.tensors:
            return "qwen35", True, "Hybrid Gated DeltaNet + GQA dense model; converts to Q8NX for XDNA2 NPU."
        return "qwen35", False, "Unsupported MoE or non-standard qwen35 layout."
    # Check standard dense transformer tensor pattern (Llama/Qwen2/Qwen3/Mistral/Gemma/Phi/Granite/etc.)
    has_moe_exps = any("_exps." in k or ".ffn_gate_inp." in k for k in ss.tensors)
    has_attn = all(f"blk.0.attn_{k}.weight" in ss.tensors for k in ("q", "k", "v", "output"))
    has_ffn = all(f"blk.0.ffn_{k}.weight" in ss.tensors for k in ("gate", "up", "down"))
    has_emb = "token_embd.weight" in ss.tensors and "output_norm.weight" in ss.tensors
    if has_attn and has_ffn and has_emb and not has_moe_exps:
        return "dense_transformer", True, f"Standard dense transformer ({arch or 'gguf'}); converts to Q8NX for XDNA2 NPU."
    return arch or "unknown", False, f"Architecture '{arch or 'unknown'}' uses custom layers not yet supported by Hearth-NPU."


def discover_gguf_candidates() -> list[dict[str, Any]]:
    """List all downloaded local GGUF models with Hearth-NPU conversion metadata."""
    found: dict[str, Path] = {}
    for root in _gguf_search_roots():
        if not root.is_dir():
            continue
        for path in root.rglob("*.gguf"):
            if "/blobs/" in path.as_posix() or path.name.lower().startswith("mmproj"):
                continue
            if not path.is_file() or gguf_shards.is_secondary_shard(path.name):
                continue
            key = gguf_shards.strip_shard_suffix(path.name)
            found.setdefault(key, path)

    existing_npu = _existing_npu_model_names()
    candidates: list[dict[str, Any]] = []
    for stem in sorted(found):
        path = found[stem]
        arch = (gguf_header.architecture(str(path)) or "").strip().lower()
        if arch in _SKIP_ARCHES:
            continue
        group = gguf_shards.local_shard_group(path)
        part_count = max(len(group), gguf_shards.local_shard_count(path))
        total_bytes = sum(p.stat().st_size for p in group if p.is_file()) or path.stat().st_size
        try:
            ss = q4conv.GgufShardSet.open(path)
            target_arch, supported, note = _classify_gguf(ss)
            max_ctx = ss.arch_field("context_length")
        except Exception as exc:
            target_arch, supported, note = arch or "unknown", False, f"Could not inspect GGUF: {exc}"
            max_ctx = gguf_header.trained_context_length(str(path))
        suggested = sanitize_output_name(f"{stem}-NPU2")
        already = suggested in existing_npu or any(
            name.lower().startswith(stem.lower().split("-q")[0]) and "npu" in name.lower()
            for name in existing_npu
        )
        candidates.append({
            "id": stem,
            "name": stem,
            "path": str(path),
            "source_dir": str(path.parent),
            "architecture": arch or "unknown",
            "target_architecture": target_arch,
            "supported": supported,
            "support_note": note,
            "size_gb": round(total_bytes / 1e9, 2),
            "part_count": part_count,
            "max_context_length": int(max_ctx) if isinstance(max_ctx, int) and max_ctx > 0 else None,
            "suggested_output_name": suggested,
            "already_converted": already,
        })
    candidates.sort(key=lambda c: (not c["supported"], c["size_gb"]))
    return candidates


# ---------------------------------------------------------------------------
# Generic GGUF -> Hearth-NPU Q4NX Conversion
# ---------------------------------------------------------------------------
def _read_f32_tensor(ss: q4conv.GgufShardSet, name: str) -> np.ndarray:
    entry = ss.tensors[name]
    if entry.ggml_type not in _SUPPORTED_GGML_TYPES:
        raise HearthNpuConversionError(f"Tensor {name} uses unsupported GGML quant type {entry.ggml_type_name} ({entry.ggml_type}).")
    raw = ss.read_tensor_bytes(name)
    nelems = math.prod(entry.shape)
    flat = dequant_ggml_to_f32(raw, entry.ggml_type, nelems)
    # GGUF shapes are reversed vs row-major PyTorch/NumPy `(out_features, in_features)`.
    if len(entry.shape) == 2:
        in_dim, out_dim = entry.shape
        return flat.reshape(out_dim, in_dim)
    if len(entry.shape) == 1:
        return flat.reshape(entry.shape[0])
    return flat.reshape(tuple(reversed(entry.shape)))


def _convert_generic_gguf(
    ss: q4conv.GgufShardSet,
    target_arch: str,
    output_dir: Path,
    *,
    overwrite: bool = False,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Stream-convert a `qwen35` or standard `dense_transformer` GGUF into Hearth-NPU Q4NX."""
    t0 = time.perf_counter()
    output_dir = Path(output_dir).expanduser().resolve()
    q4nx_path = output_dir / "model.q4nx"
    if q4nx_path.exists() and not overwrite:
        raise HearthNpuConversionError(f"Output model already exists at {output_dir}. Enable Overwrite to replace it.")
    output_dir.mkdir(parents=True, exist_ok=True)

    def emit(phase: str, percent: float, detail: str, done: int = 0, total: int = 0) -> None:
        if progress_cb:
            progress_cb({
                "phase": phase,
                "percent": round(min(100.0, max(0.0, percent)), 1),
                "detail": detail,
                "done_tensors": done,
                "total_tensors": total,
            })

    def check_cancel() -> None:
        if cancel_event and cancel_event.is_set():
            raise HearthNpuConversionError("Conversion cancelled by user.")

    emit("tokenizer", 2.0, "Extracting tokenizer from GGUF metadata…")
    tok_data = extract_gguf_tokenizer(ss.shards[0])
    (output_dir / "tokenizer.json").write_text(
        json.dumps(tok_data, ensure_ascii=False), encoding="utf-8"
    )
    check_cancel()

    block_count = int(ss.arch_field("block_count") or 0)
    nextn = int(ss.arch_field("nextn_predict_layers") or 0)
    num_layers = block_count - nextn if (target_arch == "qwen35" and nextn > 0 and block_count > nextn) else block_count
    hidden_size = int(ss.arch_field("embedding_length") or 0)
    num_heads = int(ss.arch_field("attention.head_count") or 0)
    num_kv_heads = int(ss.arch_field("attention.head_count_kv") or num_heads)
    head_dim = int(ss.arch_field("attention.key_length") or (hidden_size // max(1, num_heads)))
    intermediate_size = int(ss.arch_field("feed_forward_length") or 0)
    max_ctx = int(ss.arch_field("context_length") or 32768)
    rms_eps = float(ss.arch_field("attention.layer_norm_rms_epsilon") or 1e-6)
    rope_theta = float(ss.arch_field("rope.freq_base") or 10000.0)
    rope_dim = int(ss.arch_field("rope.dimension_count") or head_dim)
    full_attn_interval = int(ss.arch_field("full_attention_interval") or 4) if target_arch == "qwen35" else 1
    conv_kernel = int(ss.arch_field("ssm.conv_kernel") or 4)
    ssm_inner = int(ss.arch_field("ssm.inner_size") or hidden_size)
    ssm_state = int(ss.arch_field("ssm.state_size") or 128)
    ssm_groups = int(ss.arch_field("ssm.group_count") or 16)
    ssm_ts_rank = int(ss.arch_field("ssm.time_step_rank") or 16)

    emb_entry = ss.tensors["token_embd.weight"]
    vocab_size = int(emb_entry.shape[1]) if len(emb_entry.shape) == 2 else int(emb_entry.shape[0])
    tie_embeddings = "output.weight" not in ss.tensors

    # Collect ordered tensor plan (trunk layers 0..num_layers-1 + optional MTP layers >= num_layers)
    layer_tensors: list[tuple[int, str, str, bool]] = []
    mtp_layers_written = 0
    for name in sorted(ss.tensors):
        m = re.match(r"^blk\.(\d+)\.(.+)$", name)
        if not m:
            continue
        layer_idx = int(m.group(1))
        suffix = m.group(2)
        if layer_idx < num_layers:
            layer_tensors.append((layer_idx, suffix, name, False))
        elif target_arch == "qwen35" and nextn > 0 and layer_idx < num_layers + nextn:
            layer_tensors.append((layer_idx - num_layers, suffix, name, True))
            mtp_layers_written = max(mtp_layers_written, (layer_idx - num_layers) + 1)
    layer_tensors.sort(key=lambda item: (item[3], item[0], item[1]))

    total_steps = len(layer_tensors) + 3  # embed + output_norm + lm_head
    done_steps = 0
    true_shapes: dict[str, list[int]] = {}

    writer = _NumpySafetensorsWriter(
        q4nx_path,
        metadata={
            "format": "hearth_npu_q4nx",
            "model_type": target_arch,
            "source_architecture": str(ss.architecture or ""),
            "source_gguf": ss.shards[0].name,
        },
    )
    try:
        # 1. token_embd -> BF16 (and lm_head Q8NX if tied)
        check_cancel()
        emit("converting", 5.0, "Converting token embeddings…", done_steps, total_steps)
        emb_f32 = _read_f32_tensor(ss, "token_embd.weight")
        writer.add_bf16_from_f32("model.embed_tokens.weight", emb_f32)
        true_shapes["model.embed_tokens.weight"] = [int(emb_f32.shape[0]), int(emb_f32.shape[1])]
        done_steps += 1

        if tie_embeddings:
            check_cancel()
            emit("converting", 5.0 + 90.0 * done_steps / total_steps, "Packing tied lm_head into Q8NX…", done_steps, total_steps)
            lm_q8 = pack_q8nx_np(emb_f32)
            writer.add("lm_head.weight", lm_q8)
            true_shapes["lm_head.weight"] = [int(emb_f32.shape[0]), int(emb_f32.shape[1])]
            done_steps += 1
        del emb_f32

        if not tie_embeddings:
            check_cancel()
            emit("converting", 5.0 + 90.0 * done_steps / total_steps, "Packing lm_head into Q8NX…", done_steps, total_steps)
            lm_f32 = _read_f32_tensor(ss, "output.weight")
            writer.add("lm_head.weight", pack_q8nx_np(lm_f32))
            true_shapes["lm_head.weight"] = [int(lm_f32.shape[0]), int(lm_f32.shape[1])]
            del lm_f32
            done_steps += 1

        # 2. output_norm -> F32
        check_cancel()
        out_norm = _read_f32_tensor(ss, "output_norm.weight")
        writer.add("model.norm.weight", out_norm.astype(np.float32))
        done_steps += 1

        # 3. Per-layer tensors (trunk + optional MTP draft blocks)
        for layer_idx, suffix, gguf_name, is_mtp in layer_tensors:
            check_cancel()
            arr = _read_f32_tensor(ss, gguf_name)
            out_key = f"model.mtp.{layer_idx}.{suffix}" if is_mtp else f"model.layers.{layer_idx}.{suffix}"
            # Pack 2D linear projections into Q8NX (except tiny 1D/conv/gate vectors like ssm_conv1d, ssm_alpha/beta)
            is_small_proj = suffix in ("ssm_conv1d.weight", "ssm_alpha.weight", "ssm_beta.weight")
            if arr.ndim == 2 and suffix.endswith(".weight") and not is_small_proj and arr.shape[0] >= 32 and arr.shape[1] >= 64:
                true_shapes[out_key] = [int(arr.shape[0]), int(arr.shape[1])]
                writer.add(out_key, pack_q8nx_np(arr))
            else:
                writer.add(out_key, arr.astype(np.float32))
            done_steps += 1
            if done_steps % 8 == 0 or done_steps == total_steps:
                pct = 5.0 + 90.0 * (done_steps / max(1, total_steps))
                emit(
                    "converting",
                    pct,
                    f"Converted layer {layer_idx + 1}/{num_layers} ({done_steps}/{total_steps} tensors)…",
                    done_steps,
                    total_steps,
                )

        emit("finalizing", 96.0, "Writing model.q4nx safetensors archive…", total_steps, total_steps)
        writer.finalize()
    except Exception:
        writer.cleanup()
        raise

    src_arch = (ss.architecture or target_arch).strip().lower()
    norm_rope_arches = {
        "muse-glimmer", "muse-spark", "llama", "mistral", "mistral3", "mistral4",
        "deepseek", "deepseek2", "deepseek32", "granite", "granite_moe",
        "granite_hybrid", "cohere2", "command-r", "baichuan", "internlm2",
        "minicpm", "olmo", "chatglm", "smollm3",
    }
    rope_type = "norm" if src_arch in norm_rope_arches else "neox"
    config: dict[str, Any] = {
        "architectures": ["Qwen35ForCausalLM" if target_arch == "qwen35" else "HearthDenseForCausalLM"],
        "model_type": target_arch,
        "source_architecture": ss.architecture or target_arch,
        "model_name": output_dir.name,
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
        },
    }
    sw = ss.arch_field("attention.sliding_window")
    if isinstance(sw, (int, float)) and sw > 0:
        config["sliding_window"] = int(sw)
    sw_pat = ss.arch_field("attention.sliding_window_pattern")
    if isinstance(sw_pat, (int, float)) and sw_pat > 0:
        config["sliding_window_pattern"] = int(sw_pat)
    softcap = ss.arch_field("final_logit_softcapping")
    if isinstance(softcap, (int, float)) and softcap > 0:
        config["final_logit_softcapping"] = float(softcap)
    logit_scale = ss.arch_field("logit_scale")
    if isinstance(logit_scale, (int, float)) and logit_scale > 0:
        config["logit_scale"] = float(logit_scale)
    if src_arch == "muse-glimmer":
        config["embed_rms_norm"] = True
        config["nope_global_layers"] = True
        config["post_norm_eps"] = 1e-8
    elif src_arch in ("gemma", "gemma2", "gemma3"):
        config["embedding_scale"] = float(math.sqrt(hidden_size))
    if mtp_layers_written > 0:
        config["mtp_num_hidden_layers"] = int(mtp_layers_written)
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    manifest = {
        "converter": "hearth_npu_converter",
        "converted_at": time.time(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "source_gguf": str(ss.shards[0]),
        "shard_count": len(ss.shards),
        "model": {
            "id": output_dir.name,
            "architecture": target_arch,
            "source_architecture": ss.architecture,
            "size_gb": round(q4nx_path.stat().st_size / (1024 ** 3), 2),
        },
    }
    (output_dir / "npu_conversion_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    emit("done", 100.0, f"Converted {output_dir.name} ({manifest['model']['size_gb']} GB) in {manifest['elapsed_s']}s.", total_steps, total_steps)
    return manifest


def _convert_qwen4_via_script(
    source_path: Path,
    output_dir: Path,
    *,
    overwrite: bool = False,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    script = Path(__file__).resolve().parents[2] / "tools" / "convert_qwen4_npu.py"
    cmd = [sys.executable, str(script), str(source_path), "-o", str(output_dir)]
    if overwrite:
        cmd.append("--overwrite")
    if progress_cb:
        progress_cb({"phase": "converting", "percent": 5.0, "detail": "Starting Qwen4 NPU2 converter…", "done_tensors": 0, "total_tensors": 0})
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        if cancel_event and cancel_event.is_set():
            proc.terminate()
            raise HearthNpuConversionError("Conversion cancelled by user.")
        text = line.strip()
        if text:
            lines.append(text)
            if progress_cb:
                progress_cb({"phase": "converting", "percent": 50.0, "detail": text[:200], "done_tensors": 0, "total_tensors": 0})
    rc = proc.wait()
    if rc != 0:
        tail = " | ".join(lines[-5:]) if lines else f"exit code {rc}"
        raise HearthNpuConversionError(f"Qwen4 conversion failed: {tail}")
    q4nx = output_dir / "model.q4nx"
    size_gb = round(q4nx.stat().st_size / (1024 ** 3), 2) if q4nx.is_file() else 0.0
    if progress_cb:
        progress_cb({"phase": "done", "percent": 100.0, "detail": f"Converted {output_dir.name} ({size_gb} GB).", "done_tensors": 1, "total_tensors": 1})
    return {"model": {"id": output_dir.name, "architecture": "qwen4exp", "size_gb": size_gb}}


def _convert_inkling2_gguf(
    ss: q4conv.GgufShardSet,
    output_dir: Path,
    *,
    overwrite: bool = False,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Stream-convert an `inkling2` / `inkling2_loop` GGUF into Hearth-NPU Q4NX.

    - 2D dense linear weights (`attn_q/k/v/gate/output/rel`, `output.weight`) are packed into Q8NX.
    - 3D MoE expert weights (`ffn_gate_up_exps.weight`, `ffn_down_exps.weight`) are streamed
      directly as raw GGML byte arrays (`U8`) with per-tensor `expert_ggml_types` metadata,
      preserving native NVFP4/Q5_K compactness (~16.6 GB total) with zero requantization loss.
    - Norms, ShortConv taps, Attention-Residual queries, loop controllers, and scales are F32.
    """
    t0 = time.perf_counter()
    output_dir = Path(output_dir).expanduser().resolve()
    q4nx_path = output_dir / "model.q4nx"
    if q4nx_path.exists() and not overwrite:
        raise HearthNpuConversionError(f"Output model already exists at {output_dir}. Enable Overwrite to replace it.")
    output_dir.mkdir(parents=True, exist_ok=True)

    def emit(phase: str, percent: float, detail: str, done: int = 0, total: int = 0) -> None:
        if progress_cb:
            progress_cb({
                "phase": phase,
                "percent": round(min(100.0, max(0.0, percent)), 1),
                "detail": detail,
                "done_tensors": done,
                "total_tensors": total,
            })

    def check_cancel() -> None:
        if cancel_event and cancel_event.is_set():
            raise HearthNpuConversionError("Conversion cancelled by user.")

    emit("tokenizer", 2.0, "Extracting Inkling-2 tokenizer from GGUF metadata…")
    tok_data = extract_gguf_tokenizer(ss.shards[0])
    (output_dir / "tokenizer.json").write_text(json.dumps(tok_data, ensure_ascii=False), encoding="utf-8")
    check_cancel()

    n_phys = int(ss.arch_field("block_count") or 0)
    hidden_size = int(ss.arch_field("embedding_length") or 0)
    max_ctx = int(ss.arch_field("context_length") or 1048576)
    rms_eps = float(ss.arch_field("attention.layer_norm_rms_epsilon") or 1e-6)
    head_counts = ss.arch_field("attention.head_count")
    kv_counts = ss.arch_field("attention.head_count_kv")
    head_dim = int(ss.arch_field("attention.key_length") or 128)
    swa_pattern = ss.arch_field("attention.sliding_window_pattern")
    if isinstance(head_counts, int):
        head_counts = [head_counts] * n_phys
    if isinstance(kv_counts, int):
        kv_counts = [kv_counts] * n_phys
    if not isinstance(swa_pattern, list):
        swa_pattern = [True] * n_phys

    all_names = sorted(ss.tensors.keys())
    total_steps = len(all_names)
    done_steps = 0
    true_shapes: dict[str, list[int]] = {}
    expert_ggml_types: dict[str, int] = {}

    q8nx_2d_suffixes = {
        "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_gate.weight", "attn_output.weight", "attn_rel.weight",
    }

    writer = _NumpySafetensorsWriter(
        q4nx_path,
        metadata={
            "format": "hearth_npu_q4nx",
            "model_type": "inkling2_loop",
            "source_architecture": str(ss.architecture or "inkling2_loop"),
            "source_gguf": ss.shards[0].name,
        },
    )
    try:
        for gguf_name in all_names:
            check_cancel()
            entry = ss.tensors[gguf_name]
            if gguf_name == "token_embd.weight":
                emb_f32 = _read_f32_tensor(ss, gguf_name)
                writer.add_bf16_from_f32("model.embed_tokens.weight", emb_f32)
                true_shapes["model.embed_tokens.weight"] = [int(emb_f32.shape[0]), int(emb_f32.shape[1])]
            elif gguf_name == "token_embd_norm.weight":
                writer.add("model.embed_norm.weight", _read_f32_tensor(ss, gguf_name).astype(np.float32))
            elif gguf_name == "output.weight":
                lm_f32 = _read_f32_tensor(ss, gguf_name)
                true_shapes["lm_head.weight"] = [int(lm_f32.shape[0]), int(lm_f32.shape[1])]
                writer.add("lm_head.weight", pack_q8nx_np(lm_f32))
            elif gguf_name == "output_norm.weight":
                writer.add("model.norm.weight", _read_f32_tensor(ss, gguf_name).astype(np.float32))
            elif gguf_name == "output_res_query.weight":
                writer.add("model.output_res_query.weight", _read_f32_tensor(ss, gguf_name).astype(np.float32))
            else:
                m = re.match(r"^blk\.(\d+)\.(.+)$", gguf_name)
                if not m:
                    done_steps += 1
                    continue
                layer_idx, suffix = int(m.group(1)), m.group(2)
                out_key = f"model.layers.{layer_idx}.{suffix}"
                if len(entry.shape) == 3 and suffix.endswith("_exps.weight"):
                    # Stream raw GGML expert bytes: GGUF shape is (in_dim, out_dim, n_expert).
                    in_dim, out_dim, n_exp = int(entry.shape[0]), int(entry.shape[1]), int(entry.shape[2])
                    raw = ss.read_tensor_bytes(gguf_name)
                    row_bytes = len(raw) // (n_exp * out_dim)
                    arr_u8 = np.frombuffer(raw, dtype=np.uint8, count=len(raw)).reshape(n_exp, out_dim, row_bytes)
                    writer.add(out_key, arr_u8)
                    true_shapes[out_key] = [n_exp, out_dim, in_dim]
                    expert_ggml_types[out_key] = int(entry.ggml_type)
                elif len(entry.shape) == 2 and suffix in q8nx_2d_suffixes:
                    arr_f32 = _read_f32_tensor(ss, gguf_name)
                    true_shapes[out_key] = [int(arr_f32.shape[0]), int(arr_f32.shape[1])]
                    writer.add(out_key, pack_q8nx_np(arr_f32))
                else:
                    arr_f32 = _read_f32_tensor(ss, gguf_name)
                    writer.add(out_key, arr_f32.astype(np.float32))
            done_steps += 1
            if done_steps % 16 == 0 or done_steps == total_steps:
                pct = 5.0 + 90.0 * (done_steps / max(1, total_steps))
                emit("converting", pct, f"Converted {done_steps}/{total_steps} Inkling-2 tensors…", done_steps, total_steps)

        emit("finalizing", 96.0, "Writing Inkling-2 model.q4nx archive…", total_steps, total_steps)
        writer.finalize()
    except Exception:
        writer.cleanup()
        raise

    is_loop = str(ss.architecture or "").strip().lower() == "inkling2_loop"
    config: dict[str, Any] = {
        "architectures": ["Inkling2LoopForCausalLM"],
        "model_type": "inkling2_loop",
        "source_architecture": str(ss.architecture or "inkling2_loop"),
        "model_name": output_dir.name,
        "hidden_size": hidden_size,
        "num_hidden_layers": n_phys,
        "num_attention_heads": int(head_counts[0]),
        "num_key_value_heads": int(kv_counts[0]),
        "head_counts": [int(x) for x in head_counts],
        "kv_head_counts": [int(x) for x in kv_counts],
        "head_dim": head_dim,
        "vocab_size": int(ss.arch_field("vocab_size") or len(tok_data.get("vocab", []))),
        "vocab_size_unpadded": int(ss.arch_field("vocab_size_unpadded") or len(tok_data.get("vocab", []))),
        "max_position_embeddings": max_ctx,
        "recommended_context_length": min(65536, max_ctx),
        "rms_norm_eps": rms_eps,
        "sliding_window": int(ss.arch_field("attention.sliding_window") or 1024),
        "sliding_window_pattern": [bool(x) for x in swa_pattern],
        "n_relative": int(ss.arch_field("attention.relative_length") or 16),
        "n_relative_extent": int(ss.arch_field("attention.relative_extent") or 1024),
        "qk_clip": float(ss.arch_field("attention.qk_clip") or 22.6274166),
        "relative_clip": float(ss.arch_field("attention.relative_clip") or 8.0),
        "log_scale_floor": int(ss.arch_field("attention.log_scale_floor") or 8192),
        "log_scale_alpha": float(ss.arch_field("attention.log_scale_alpha") or 0.1),
        "attn_res_block_size": int(ss.arch_field("attn_res.block_size") or 6),
        "shortconv_l_cache": int(ss.arch_field("shortconv.l_cache") or 4),
        "situ_beta": float(ss.arch_field("activation.situ_beta") or 4.0),
        "situ_linear_beta": float(ss.arch_field("activation.situ_linear_beta") or 25.0),
        "expert_count": int(ss.arch_field("expert_count") or 128),
        "expert_used_count": int(ss.arch_field("expert_used_count") or 8),
        "expert_feed_forward_length": int(ss.arch_field("expert_feed_forward_length") or 1152),
        "expert_weights_scale": float(ss.arch_field("expert_weights_scale") or 8.0),
        "final_logit_softcapping": float(ss.arch_field("final_logit_softcapping") or 0.0),
        "loop_start": int(ss.arch_field("loop.start") or 0) if is_loop else 0,
        "loop_end": int(ss.arch_field("loop.end") or 0) if is_loop else 0,
        "loop_count": int(ss.arch_field("loop.count") or 1) if is_loop else 1,
        "loop_gate_rank": int(ss.arch_field("loop.gate_rank") or 64) if is_loop else 0,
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
        },
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "converter": "hearth_npu_converter",
        "converted_at": time.time(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "source_gguf": str(ss.shards[0]),
        "shard_count": len(ss.shards),
        "model": {
            "id": output_dir.name,
            "architecture": "inkling2_loop",
            "source_architecture": ss.architecture,
            "size_gb": round(q4nx_path.stat().st_size / (1024 ** 3), 2),
        },
    }
    (output_dir / "npu_conversion_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    emit("done", 100.0, f"Converted {output_dir.name} ({manifest['model']['size_gb']} GB) in {manifest['elapsed_s']}s.", total_steps, total_steps)
    return manifest


def convert_gguf_to_hearth_npu(
    source_path: str | Path,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    src = Path(source_path).expanduser().resolve()
    if not src.is_file():
        raise HearthNpuConversionError(f"Source GGUF file not found: {src}")
    ss = q4conv.GgufShardSet.open(src)
    target_arch, supported, note = _classify_gguf(ss)
    if not supported:
        raise HearthNpuConversionError(note)
    out = Path(output_dir).expanduser().resolve()
    if target_arch == "qwen4exp":
        return _convert_qwen4_via_script(
            src, out, overwrite=overwrite, progress_cb=progress_cb, cancel_event=cancel_event
        )
    if target_arch == "inkling2_loop":
        return _convert_inkling2_gguf(
            ss, out, overwrite=overwrite, progress_cb=progress_cb, cancel_event=cancel_event
        )
    return _convert_generic_gguf(
        ss, target_arch, out, overwrite=overwrite, progress_cb=progress_cb, cancel_event=cancel_event
    )


# ---------------------------------------------------------------------------
# Background Conversion Manager for WebUI API
# ---------------------------------------------------------------------------
class ConversionManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._state: dict[str, Any] = {"status": "idle"}

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def start(self, source_path: Path, output_dir: Path, *, overwrite: bool = False) -> dict[str, Any]:
        with self._lock:
            if self._thread and self._thread.is_alive():
                raise HearthNpuConversionError("A Hearth-NPU model conversion is already running.")
            self._cancel = threading.Event()
            self._state = {
                "status": "running",
                "phase": "starting",
                "percent": 0.0,
                "detail": f"Preparing conversion of {source_path.name}…",
                "done_tensors": 0,
                "total_tensors": 0,
                "source_path": str(source_path),
                "output_dir": str(output_dir),
                "output_name": output_dir.name,
                "started_at": time.time(),
                "error": None,
            }
            cancel_ev = self._cancel

            def _progress(update: dict[str, Any]) -> None:
                with self._lock:
                    self._state.update(update)

            def _worker() -> None:
                try:
                    result = convert_gguf_to_hearth_npu(
                        source_path,
                        output_dir,
                        overwrite=overwrite,
                        progress_cb=_progress,
                        cancel_event=cancel_ev,
                    )
                    with self._lock:
                        self._state.update({
                            "status": "completed",
                            "percent": 100.0,
                            "result": result,
                            "finished_at": time.time(),
                        })
                except Exception as exc:
                    with self._lock:
                        self._state.update({
                            "status": "cancelled" if cancel_ev.is_set() else "error",
                            "error": str(exc),
                            "detail": str(exc),
                            "finished_at": time.time(),
                        })

            self._thread = threading.Thread(target=_worker, daemon=True, name="hearth-npu-convert")
            self._thread.start()
            return dict(self._state)

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            if self._thread and self._thread.is_alive():
                self._cancel.set()
                self._state["detail"] = "Cancelling conversion…"
            return dict(self._state)


manager = ConversionManager()
