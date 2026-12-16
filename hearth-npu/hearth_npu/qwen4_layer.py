"""Milestone 3 & 4: Exact Qwen4-35B-A3B (`qwen4exp`) NPU2 layer operations.

Matches `qwen4exp` architecture equations verified against `Qwen4-35B-A3B-NPU2/model.q4nx`
and `ple_table.safetensors`:
  - 4-stream Hyper-Connections (`build_hc_mix` + `build_hc_combine` + `output_hc_*`)
  - Gated DeltaNet recurrent SSM (`layers l % 4 != 3`, `iq = iv % 16`, `scale = 1/sqrt(128)`,
    `decay = exp(softplus(alpha + dt_bias) * ssm_a)`, `sigmoid(z)` output gate)
  - Full GQA + Partial RoPE (`rope_dim = 64`, `theta = 1e7`) + Sparse Attention Indexer (`layers l % 4 == 3`)
  - Exact 16-head n-gram PLE (`ple_config.json` primes/offsets, 72 B/head `IQ4_NL` zero-RAM reads,
    dilated causal conv1d) at Layer 1
  - 256x8 routed MoE (`q4k_gemv_8col` + `q4k_down_8col`) + shared expert (`q8nx_gemv_8col` + `q8nx_down_8col`)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import struct
import time
from typing import Any

import numpy as np
from ml_dtypes import bfloat16
from safetensors import safe_open

from hearth_npu.runtime import (
    DEFAULT_MODELS_DIR,
    NpuGemmEngine,
    dequant_flm_q4k_matrix,
    dequant_flm_q8nx_matrix,
)

# GGML IQ4_NL non-linear 4-bit quantization table (16 entries).
_KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

_U64_MASK = (1 << 64) - 1


def _silu(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32)
    return xf / (1.0 + np.exp(-np.clip(xf, -40.0, 40.0)))


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _softplus(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32)
    return np.where(xf > 20.0, xf, np.log1p(np.exp(np.clip(xf, -40.0, 20.0))))


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xf = x.astype(np.float32)
    inv_rms = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return xf * inv_rms * weight.astype(np.float32)


def _softmax(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32)
    m = np.max(xf, axis=-1, keepdims=True)
    e = np.exp(xf - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def _apply_partial_rope(
    x: np.ndarray,
    pos: int,
    *,
    rope_dim: int = 64,
    theta: float = 10000000.0,
) -> np.ndarray:
    """Apply NeoX-style partial RoPE to the first `rope_dim` elements of `x` shaped `(heads, head_dim)`."""
    out = x.astype(np.float32, copy=True)
    half = rope_dim // 2
    freqs = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) * 2.0 / float(rope_dim)))
    angles = float(pos) * freqs
    cos = np.cos(angles)[None, :]
    sin = np.sin(angles)[None, :]
    x0 = out[..., :half]
    x1 = out[..., half:rope_dim]
    out[..., :half] = x0 * cos - x1 * sin
    out[..., half:rope_dim] = x0 * sin + x1 * cos
    return out


class LazyPleTable:
    """Zero-RAM random-access reader for Qwen4's 10.73 GiB `ple_table.safetensors` (`IQ4_NL`, 160M x 128).

    Supports both single-bucket lookup (72 B I/O) and Qwen4's exact 16-head n-gram gather
    (16 x 72 B = 1,152 B I/O -> 2048-dim embedding) using `ple_config.json`.
    """

    def __init__(self, sidecar_path: Path | str, ple_config_path: Path | str | None = None):
        self.path = Path(sidecar_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"PLE sidecar not found: {self.path}")
        with self.path.open("rb") as fp:
            header_len = struct.unpack("<Q", fp.read(8))[0]
            header = json.loads(fp.read(header_len).decode("utf-8"))
        meta = header.get("__metadata__", {})
        entry = header["model.qwen4_ple.per_layer_token_embd.weight"]
        self.data_start = 8 + header_len + int(entry["data_offsets"][0])
        self.data_nbytes = int(entry["data_offsets"][1]) - int(entry["data_offsets"][0])
        shape_str = meta.get("shape", "[128, 160003584]")
        dims = [int(v.strip()) for v in shape_str.strip("[]").split(",")]
        self.embed_dim = dims[0]        # 128
        self.num_buckets = dims[1]      # 160,003,584
        self.blocks_per_row = self.embed_dim // 32
        self.row_bytes = self.blocks_per_row * 18  # 72 bytes
        if self.num_buckets * self.row_bytes != self.data_nbytes:
            raise ValueError(
                f"PLE table byte size mismatch: {self.num_buckets}*{self.row_bytes} != {self.data_nbytes}"
            )

        cfg_path = Path(ple_config_path) if ple_config_path else (self.path.parent / "ple_config.json")
        self.ple_cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        self.multipliers: list[int] = [int(v) for v in self.ple_cfg.get("layer_multipliers", [23703573157769, 20109073645365, 8052911324071])]
        self.head_offsets: list[int] = [int(v) for v in self.ple_cfg.get("head_offsets", [])]
        self.head_vocab_sizes: list[int] = [int(v) for v in self.ple_cfg.get("head_vocab_sizes", [])]
        self.eos_token_id: int = int(self.ple_cfg.get("eos_token_id", 248044))
        self.ngram_size: int = int(self.ple_cfg.get("ngram_size", 3))
        self.heads_per_ngram: int = int(self.ple_cfg.get("heads_per_ngram", 8))
        self._fp = self.path.open("rb")

    @classmethod
    def from_gguf(
        cls,
        shard_path: Path | str,
        *,
        data_start: int,
        data_nbytes: int,
        embed_dim: int,
        num_buckets: int,
        ple_cfg: dict[str, Any] | None = None,
    ) -> "LazyPleTable":
        """Open Qwen4's IQ4_NL PLE table directly inside a `.gguf` shard (zero conversion)."""
        obj = cls.__new__(cls)
        obj.path = Path(shard_path)
        if not obj.path.is_file():
            raise FileNotFoundError(f"GGUF shard for PLE table not found: {obj.path}")
        obj.data_start = int(data_start)
        obj.data_nbytes = int(data_nbytes)
        obj.embed_dim = int(embed_dim)
        obj.num_buckets = int(num_buckets)
        obj.blocks_per_row = obj.embed_dim // 32
        obj.row_bytes = obj.blocks_per_row * 18
        if obj.num_buckets * obj.row_bytes != obj.data_nbytes:
            raise ValueError(
                f"Direct GGUF PLE table byte size mismatch: {obj.num_buckets}*{obj.row_bytes} != {obj.data_nbytes}"
            )
        obj.ple_cfg = dict(ple_cfg or {})
        obj.multipliers = [int(v) for v in obj.ple_cfg.get("layer_multipliers", [23703573157769, 20109073645365, 8052911324071])]
        obj.head_offsets = [int(v) for v in obj.ple_cfg.get("head_offsets", [])]
        obj.head_vocab_sizes = [int(v) for v in obj.ple_cfg.get("head_vocab_sizes", [])]
        obj.eos_token_id = int(obj.ple_cfg.get("eos_token_id", 248044))
        obj.ngram_size = int(obj.ple_cfg.get("ngram_size", 3))
        obj.heads_per_ngram = int(obj.ple_cfg.get("heads_per_ngram", 8))
        obj._fp = obj.path.open("rb")
        return obj

    def close(self) -> None:
        if self._fp and not self._fp.closed:
            self._fp.close()

    def hash_ngram(self, token_ids: list[int] | tuple[int, ...]) -> int:
        """Hash latest 3-gram into head 0 bucket (convenience helper)."""
        rows = self.ngram_row_indices(list(token_ids))
        return rows[0] if rows else 0

    def ngram_row_indices(self, token_history: list[int]) -> list[int]:
        """Compute exact 16 Qwen4 PLE row indices for the latest token in `token_history`."""
        if not token_history:
            return [0] * (len(self.head_offsets) or 16)
        ctx = [int(token_history[-1])]
        cut = False
        for s in range(1, self.ngram_size):
            pos = len(token_history) - 1 - s
            t = -1 if (cut or pos < 0) else int(token_history[pos])
            cut = cut or (t < 0) or (t == self.eos_token_id)
            ctx.append(self.eos_token_id if cut else t)

        if not self.head_offsets or not self.head_vocab_sizes:
            h = (ctx[0] * self.multipliers[0]) & _U64_MASK
            for j in range(1, len(ctx)):
                h ^= (ctx[j] * self.multipliers[j]) & _U64_MASK
            return [int(h % self.num_buckets)]

        indices: list[int] = []
        for n in range(2, self.ngram_size + 1):
            mixed = (ctx[0] * self.multipliers[0]) & _U64_MASK
            for j in range(1, n):
                mixed ^= (ctx[j] * self.multipliers[j]) & _U64_MASK
            base = (n - 2) * self.heads_per_ngram
            for g in range(self.heads_per_ngram):
                h_i = base + g
                indices.append(int((mixed % self.head_vocab_sizes[h_i]) + self.head_offsets[h_i]))
        return indices

    def _dequant_row(self, raw: bytes) -> np.ndarray:
        buf = np.frombuffer(raw, dtype=np.uint8).reshape(self.blocks_per_row, 18)
        scales = buf[:, 0:2].copy().view(np.float16).astype(np.float32)      # (4, 1)
        qs = buf[:, 2:18]                                                    # (4, 16)
        out = np.empty((self.blocks_per_row, 32), dtype=np.float32)
        out[:, 0:16] = _KVALUES_IQ4NL[qs & 0x0F] * scales
        out[:, 16:32] = _KVALUES_IQ4NL[qs >> 4] * scales
        return out.reshape(self.embed_dim)

    def lookup(self, bucket_index: int) -> np.ndarray:
        """Seek and dequantize one 128-dim `IQ4_NL` embedding row (72 bytes I/O, 0 MB RAM)."""
        idx = int(bucket_index) % self.num_buckets
        self._fp.seek(self.data_start + idx * self.row_bytes)
        raw = self._fp.read(self.row_bytes)
        if len(raw) != self.row_bytes:
            raise IOError(f"Short read from PLE sidecar at bucket {idx}")
        return self._dequant_row(raw)

    def gather_token_embedding(self, token_history: list[int]) -> tuple[np.ndarray, list[int]]:
        """Gather all 16 PLE heads (1,152 B total I/O) -> flat float32 `(2048,)` embedding."""
        rows = self.ngram_row_indices(token_history)
        vecs = [self.lookup(r) for r in rows]
        return np.concatenate(vecs, axis=0), rows


@dataclass
class Qwen4DeltaNetState:
    conv_state: np.ndarray = field(default_factory=lambda: np.zeros((4, 8192), dtype=np.float32))
    ssm_state: np.ndarray = field(default_factory=lambda: np.zeros((32, 128, 128), dtype=np.float32))


@dataclass
class Qwen4PleState:
    # Dilated causal conv1d: kernel=4, dilation=3 -> history length (4-1)*3 = 9, total window 10
    conv_hist: np.ndarray = field(default_factory=lambda: np.zeros((10, 8192), dtype=np.float32))


@dataclass
class Qwen4KvCache:
    k_cache: list[np.ndarray] = field(default_factory=list)        # list of (2, 256)
    v_cache: list[np.ndarray] = field(default_factory=list)        # list of (2, 256)
    idx_k_raw: list[np.ndarray] = field(default_factory=list)      # list of (128,)


def _load_bf16_f32(sf: Any, name: str) -> np.ndarray:
    arr = sf.get_tensor(name)
    if arr.dtype == np.uint16:
        return arr.view(bfloat16).astype(np.float32)
    return arr.astype(np.float32)


def hc_mix(
    res_hc: np.ndarray,
    *,
    norm_w: np.ndarray,
    down_inject_w: np.ndarray | None,
    up_w: np.ndarray,
    down_w: np.ndarray | None = None,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Exact Qwen4 `build_hc_mix`: `(4, 2048)` -> `(cur[2048], inject[4] | None)`."""
    # Grouped RMSNorm over each stream of length 2048, then scale with [4, 2048] gamma
    xn_4 = _rms_norm(res_hc, norm_w.reshape(4, 2048), eps=eps)
    xn = xn_4.reshape(8192)

    if down_inject_w is not None:
        lo_inj = (down_inject_w @ xn) * 0.25                                 # (260,)
        lo = _silu(lo_inj[:256])
        inject: np.ndarray | None = lo_inj[256:260]
    else:
        assert down_w is not None
        lo = _silu((down_w @ xn) * 0.25)                                     # (256,)
        inject = None

    if up_w.ndim == 3 and up_w.shape[-1] == 8704:
        up_f32 = dequant_flm_q8nx_matrix(up_w)                               # (8192, 256)
    else:
        up_f32 = up_w                                                        # (8192, 256)
    gate = up_f32 @ lo                                                       # (8192,)
    gated = (xn * _sigmoid(gate)).reshape(4, 2048)
    mixed = np.mean(gated, axis=0).astype(np.float32)                        # (2048,)
    return mixed, inject


def hc_combine(res_hc: np.ndarray, block_out: np.ndarray, inject: np.ndarray) -> np.ndarray:
    """Exact Qwen4 `build_hc_combine`: `res_hc + (2 * sigmoid(inject))[:, None] * block_out[None, :]`."""
    w = (2.0 * _sigmoid(inject)).astype(np.float32)                          # (4,)
    return (res_hc + w[:, None] * block_out.astype(np.float32)[None, :]).astype(np.float32)


def run_ple_injection(
    engine: NpuGemmEngine,
    sf: Any,
    ple_table: LazyPleTable,
    ple_state: Qwen4PleState,
    token_history: list[int],
    res_hc: np.ndarray,
    layer: int = 1,
    eps: float = 1e-6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact Qwen4 Layer 1 `build_ple`: 16-head zero-RAM IQ4_NL gather + NPU Q8NX key/value + dilated conv1d."""
    t0 = time.perf_counter()
    emb_f32, rows = ple_table.gather_token_embedding(token_history)          # (2048,)
    lookup_us = (time.perf_counter() - t0) * 1e6
    emb_bf16 = emb_f32.astype(bfloat16)

    w_key = np.ascontiguousarray(sf.get_tensor(f"model.layer.{layer}.qwen4_ple.ple_key.weight"))
    w_val = np.ascontiguousarray(sf.get_tensor(f"model.layer.{layer}.qwen4_ple.ple_value.weight"))
    key_bf16, s1 = engine.npu_q8nx_matvec(emb_bf16, w_key)                   # (8192,)
    val_bf16, s2 = engine.npu_q8nx_matvec(emb_bf16, w_val)                   # (2048,)

    norm_k = _load_bf16_f32(sf, f"model.layer.{layer}.qwen4_ple.ple_norm_key.weight").reshape(4, 2048)
    norm_q = _load_bf16_f32(sf, f"model.layer.{layer}.qwen4_ple.ple_norm_query.weight").reshape(4, 2048)
    norm_c = _load_bf16_f32(sf, f"model.layer.{layer}.qwen4_ple.ple_norm_conv.weight").reshape(4, 2048)
    conv_w = _load_bf16_f32(sf, f"model.layer.{layer}.qwen4_ple.ple_conv1d.weight")  # (8192, 4)

    key_4 = _rms_norm(key_bf16.astype(np.float32).reshape(4, 2048), norm_k, eps=eps)
    qry_4 = _rms_norm(res_hc, norm_q, eps=eps)
    s = np.sum(key_4 * qry_4, axis=-1) / np.sqrt(2048.0)                     # (4,)
    gate = _sigmoid(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))       # (4,)

    gated = val_bf16.astype(np.float32)[None, :] * gate[:, None]             # (4, 2048)
    normalized = _rms_norm(gated, norm_c, eps=eps).reshape(8192)

    # Dilated causal conv1d: kernel=4, dilation=3 -> taps at t-9, t-6, t-3, t
    ple_state.conv_hist[:-1] = ple_state.conv_hist[1:]
    ple_state.conv_hist[-1] = normalized
    taps = ple_state.conv_hist[[0, 3, 6, 9], :]                              # (4, 8192)
    conv_out = _silu(np.sum(taps * conv_w.T, axis=0)).reshape(4, 2048)

    out_hc = (res_hc + gated + conv_out).astype(np.float32)
    return out_hc, {
        "buckets_sample": rows[:4],
        "num_heads": len(rows),
        "lookup_us": round(lookup_us, 2),
        "npu_dispatches": int(s1["dispatches"] + s2["dispatches"]),
        "npu_kernel_us": round(s1["kernel_us"] + s2["kernel_us"], 2),
        "npu_total_us": round(s1["total_us"] + s2["total_us"], 2),
        "finite": bool(np.all(np.isfinite(out_hc))),
    }


def run_qwen4_moe_block(
    engine: NpuGemmEngine,
    sf: Any,
    layer: int,
    x_bf16: np.ndarray,
    *,
    verify_cpu_ref: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run a COMPLETE Qwen4 256x8 MoE + Shared Expert block on all 8 AIE2P columns (27 NPU dispatches)."""
    t0 = time.perf_counter()
    x_f32 = x_bf16.astype(np.float32)
    router_w = _load_bf16_f32(sf, f"model.layer.{layer}.moe_router.weight")        # (2048, 256)
    shared_gate_w = _load_bf16_f32(sf, f"model.layer.{layer}.shared_expert_gate.weight")  # (2048,)

    logits = x_f32 @ router_w                                                       # (256,)
    top_idx = np.argpartition(logits, -8)[-8:]
    top_idx = top_idx[np.argsort(logits[top_idx])[::-1]]
    top_weights = _softmax(logits[top_idx])

    gate_sl = sf.get_slice(f"model.layer.{layer}.mlp.gate_exps_proj.weight")
    up_sl = sf.get_slice(f"model.layer.{layer}.mlp.up_exps_proj.weight")
    down_sl = sf.get_slice(f"model.layer.{layer}.mlp.down_exps_proj.weight")

    selected_w: list[tuple[int, float, np.ndarray, np.ndarray, np.ndarray]] = []
    for idx, w_route in zip(top_idx.tolist(), top_weights.tolist()):
        wg = np.ascontiguousarray(gate_sl[idx * 16:(idx + 1) * 16, :, :])
        wu = np.ascontiguousarray(up_sl[idx * 16:(idx + 1) * 16, :, :])
        wd = np.ascontiguousarray(down_sl[idx * 64:(idx + 1) * 64, :, :])
        selected_w.append((idx, float(w_route), wg, wu, wd))

    w_sg = np.ascontiguousarray(sf.get_tensor(f"model.layer.{layer}.mlp.share_gate_exps_proj.weight"))
    w_su = np.ascontiguousarray(sf.get_tensor(f"model.layer.{layer}.mlp.share_up_exps_proj.weight"))
    w_sd = np.ascontiguousarray(sf.get_tensor(f"model.layer.{layer}.mlp.share_down_exps_proj.weight"))

    npu_kernel_us = 0.0
    npu_total_us = 0.0
    y_acc = np.zeros((2048,), dtype=np.float32)

    for _idx, w_route, wg, wu, wd in selected_w:
        g_out, s1 = engine.npu_q4k_512x2048(x_bf16, wg)
        u_out, s2 = engine.npu_q4k_512x2048(x_bf16, wu)
        h_bf16 = (_silu(g_out) * u_out.astype(np.float32)).astype(bfloat16)
        d_out, s3 = engine.npu_q4k_2048x512(h_bf16, wd)
        y_acc += w_route * d_out.astype(np.float32)
        npu_kernel_us += s1["kernel_us"] + s2["kernel_us"] + s3["kernel_us"]
        npu_total_us += s1["total_us"] + s2["total_us"] + s3["total_us"]

    sg_out, s4 = engine.npu_q8nx_matvec(x_bf16, w_sg)
    su_out, s5 = engine.npu_q8nx_matvec(x_bf16, w_su)
    sh_bf16 = (_silu(sg_out) * su_out.astype(np.float32)).astype(bfloat16)
    sd_out, s6 = engine.npu_q8nx_matvec(sh_bf16, w_sd)
    npu_kernel_us += s4["kernel_us"] + s5["kernel_us"] + s6["kernel_us"]
    npu_total_us += s4["total_us"] + s5["total_us"] + s6["total_us"]

    g_share = float(_sigmoid(float(np.dot(shared_gate_w, x_f32))))
    y_acc += g_share * sd_out.astype(np.float32)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    meta: dict[str, Any] = {
        "layer": layer,
        "top8_experts": [int(i) for i in top_idx.tolist()],
        "top8_weights": [round(float(w), 5) for w in top_weights.tolist()],
        "shared_gate": round(g_share, 5),
        "npu_dispatches": 27,
        "npu_kernel_us": round(npu_kernel_us, 2),
        "npu_total_us": round(npu_total_us, 2),
        "wall_ms": round(wall_ms, 2),
    }

    if verify_cpu_ref:
        ref = np.zeros((2048,), dtype=np.float32)
        for _idx, w_route, wg, wu, wd in selected_w:
            g_ref = dequant_flm_q4k_matrix(wg) @ x_f32
            u_ref = dequant_flm_q4k_matrix(wu) @ x_f32
            h_ref = (_silu(g_ref) * u_ref).astype(bfloat16).astype(np.float32)
            d_ref = dequant_flm_q4k_matrix(wd) @ h_ref
            ref += w_route * d_ref
        sg_ref = dequant_flm_q8nx_matrix(w_sg) @ x_f32
        su_ref = dequant_flm_q8nx_matrix(w_su) @ x_f32
        sh_ref = (_silu(sg_ref) * su_ref).astype(bfloat16).astype(np.float32)
        sd_ref = dequant_flm_q8nx_matrix(w_sd) @ sh_ref
        ref += g_share * sd_ref

        max_err = float(np.max(np.abs(y_acc - ref)))
        cos = float(np.sum(y_acc * ref) / (np.linalg.norm(y_acc) * np.linalg.norm(ref) + 1e-12))
        meta["max_abs_err"] = round(max_err, 6)
        meta["cosine_similarity"] = round(cos, 8)
        meta["ok"] = bool(cos > 0.999)

    return y_acc.astype(bfloat16), meta


def run_gated_deltanet_step(
    engine: NpuGemmEngine,
    sf: Any,
    layer: int,
    x_bf16: np.ndarray,
    state: Qwen4DeltaNetState,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact Qwen4 Gated DeltaNet recurrent SSM step (`layers l % 4 != 3`) using NPU Q8NX."""
    x_f32 = x_bf16.astype(np.float32)

    w_qkv = np.ascontiguousarray(sf.get_tensor(f"model.layer.{layer}.linear_attn.qkv_proj.weight"))
    w_gate = np.ascontiguousarray(sf.get_tensor(f"model.layer.{layer}.self_attn.gate_proj.weight"))
    w_out = np.ascontiguousarray(sf.get_tensor(f"model.layer.{layer}.linear_attn.ssm_out_proj.weight"))

    qkv_bf16, s1 = engine.npu_q8nx_matvec(x_bf16, w_qkv)             # (8192,)
    z_bf16, s2 = engine.npu_q8nx_matvec(x_bf16, w_gate)              # (4096,)

    # Causal depthwise conv1d (kernel=4, channels=8192)
    conv_w = _load_bf16_f32(sf, f"model.layer.{layer}.linear_attn.ssm_conv1d.weight")  # (4, 8192)
    state.conv_state[:-1] = state.conv_state[1:]
    state.conv_state[-1] = qkv_bf16.astype(np.float32)
    conv_out = _silu(np.sum(state.conv_state * conv_w, axis=0))      # (8192,)

    # Split Q(16x128), K(16x128), V(32x128); L2-normalize Q/K.
    # Converter rearranged V/alpha/beta/ssm_a/z/ssm_out from (q=2,g=16) -> (g=16,q=2),
    # so each of the 16 Q/K heads pairs with two consecutive value heads (`np.repeat`).
    q_raw = conv_out[0:2048].reshape(16, 128)
    k_raw = conv_out[2048:4096].reshape(16, 128)
    v = conv_out[4096:8192].reshape(32, 128)
    q_n = q_raw / np.sqrt(np.sum(q_raw * q_raw, axis=-1, keepdims=True) + 1e-6)
    k_n = k_raw / np.sqrt(np.sum(k_raw * k_raw, axis=-1, keepdims=True) + 1e-6)
    q = np.repeat(q_n, 2, axis=0) * (1.0 / np.sqrt(128.0))           # (32, 128), exact scale=1/sqrt(S_v)
    k = np.repeat(k_n, 2, axis=0)                                    # (32, 128)

    ssm_a = sf.get_tensor(f"model.layer.{layer}.linear_attn.ssm_a").astype(np.float32)             # already -A_log.exp()
    ssm_dt_bias = sf.get_tensor(f"model.layer.{layer}.linear_attn.ssm_dt_bias").astype(np.float32) # (32,)
    alpha_w = _load_bf16_f32(sf, f"model.layer.{layer}.linear_attn.ssm_alpha_proj.weight")         # (2048, 32)
    beta_w = _load_bf16_f32(sf, f"model.layer.{layer}.linear_attn.ssm_beta_proj.weight")           # (2048, 32)
    ssm_norm_w = _load_bf16_f32(sf, f"model.layer.{layer}.linear_attn.ssm_norm.weight")            # (128,)

    alpha_raw = x_f32 @ alpha_w + ssm_dt_bias
    g_log = np.clip(_softplus(alpha_raw) * ssm_a, -50.0, 0.0)
    decay = np.exp(g_log)                                                                          # (32,)
    beta = _sigmoid(x_f32 @ beta_w)                                                                # (32,)

    # Exact DeltaNet recurrent state update
    state.ssm_state *= decay[:, None, None]
    v_pred = np.einsum("hvd,hd->hv", state.ssm_state, k)
    delta = (v - v_pred) * beta[:, None]
    state.ssm_state += delta[:, :, None] * k[:, None, :]
    o = np.einsum("hvd,hd->hv", state.ssm_state, q)                                                # (32, 128)

    # Exact Qwen4 build_norm_gated: RMSNorm * sigmoid(z) (NOT silu!)
    o_norm = _rms_norm(o, ssm_norm_w).reshape(4096)
    o_gated = (o_norm * _sigmoid(z_bf16.astype(np.float32))).astype(bfloat16)

    y_bf16, s3 = engine.npu_q8nx_matvec(o_gated, w_out)                                            # (2048,)
    return y_bf16, {
        "mixer": "gated_deltanet",
        "npu_dispatches": int(s1["dispatches"] + s2["dispatches"] + s3["dispatches"]),
        "npu_kernel_us": round(s1["kernel_us"] + s2["kernel_us"] + s3["kernel_us"], 2),
        "npu_total_us": round(s1["total_us"] + s2["total_us"] + s3["total_us"], 2),
    }


def run_full_attention_step(
    engine: NpuGemmEngine,
    sf: Any,
    layer: int,
    x_bf16: np.ndarray,
    kv_cache: Qwen4KvCache,
    pos: int = 0,
    top_k: int = 2048,
    rope_dim: int = 64,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact Qwen4 Full GQA Attention + Partial RoPE (64) + Sparse Indexer (`layers l % 4 == 3`)."""
    x_f32 = x_bf16.astype(np.float32)

    w_q = np.ascontiguousarray(sf.get_tensor(f"model.layer.{layer}.self_attn.q_proj.weight"))
    w_k = np.ascontiguousarray(sf.get_tensor(f"model.layer.{layer}.self_attn.k_proj.weight"))
    w_v = np.ascontiguousarray(sf.get_tensor(f"model.layer.{layer}.self_attn.v_proj.weight"))
    w_o = np.ascontiguousarray(sf.get_tensor(f"model.layer.{layer}.self_attn.o_proj.weight"))

    q_full, s1 = engine.npu_q8nx_matvec(x_bf16, w_q)
    k_raw, s2 = engine.npu_q8nx_matvec(x_bf16, w_k)
    v_raw, s3 = engine.npu_q8nx_matvec(x_bf16, w_v)

    q_norm_w = _load_bf16_f32(sf, f"model.layer.{layer}.self_attn.q_norm.weight")
    k_norm_w = _load_bf16_f32(sf, f"model.layer.{layer}.self_attn.k_norm.weight")

    # Converter de-interleaved q_proj from (16, 2, 256) -> (2, 16, 256): [0:4096]=Q, [4096:8192]=gate
    q_f = q_full.astype(np.float32)
    q = _apply_partial_rope(_rms_norm(q_f[:4096].reshape(16, 256), q_norm_w), pos=pos, rope_dim=rope_dim)
    q_gate = q_f[4096:8192].reshape(16, 256)
    k = _apply_partial_rope(_rms_norm(k_raw.astype(np.float32).reshape(2, 256), k_norm_w), pos=pos, rope_dim=rope_dim)
    v = v_raw.astype(np.float32).reshape(2, 256)

    # Track indexer raw key for sparse top-k selection when sequence exceeds top_k
    idx_kw = _load_bf16_f32(sf, f"model.layer.{layer}.qwen4_indexer.k_proj.weight")                # (128, 2048)
    kv_cache.idx_k_raw.append(idx_kw @ x_f32)
    kv_cache.k_cache.append(k)
    kv_cache.v_cache.append(v)

    k_all = np.stack(kv_cache.k_cache, axis=0)                                                     # (T, 2, 256)
    v_all = np.stack(kv_cache.v_cache, axis=0)                                                     # (T, 2, 256)
    if len(kv_cache.idx_k_raw) > top_k:
        idx_qw = _load_bf16_f32(sf, f"model.layer.{layer}.qwen4_indexer.q_proj.weight")
        idx_qn = _load_bf16_f32(sf, f"model.layer.{layer}.qwen4_indexer.q_norm.weight")
        idx_kn = _load_bf16_f32(sf, f"model.layer.{layer}.qwen4_indexer.k_norm.weight")
        idx_q = _apply_partial_rope(_rms_norm((idx_qw @ x_f32).reshape(4, 128), idx_qn), pos=pos, rope_dim=rope_dim)
        idx_k_all = _rms_norm(np.stack(kv_cache.idx_k_raw, axis=0), idx_kn)
        idx_scores = np.sum(np.maximum(idx_k_all @ idx_q.T, 0.0), axis=-1) / np.sqrt(128.0)
        keep = np.argpartition(idx_scores, -top_k)[-top_k:]
        k_all = k_all[keep]
        v_all = v_all[keep]

    k_rep = np.repeat(k_all, 8, axis=1)                                                            # (T, 16, 256)
    v_rep = np.repeat(v_all, 8, axis=1)                                                            # (T, 16, 256)
    scores = np.einsum("hd,thd->ht", q, k_rep) / np.sqrt(256.0)
    probs = _softmax(scores)
    ctx = np.einsum("ht,thd->hd", probs, v_rep)                                                    # (16, 256)
    gated = (ctx * _sigmoid(q_gate)).reshape(4096).astype(bfloat16)

    y_bf16, s4 = engine.npu_q8nx_matvec(gated, w_o)
    return y_bf16, {
        "mixer": "full_gqa_indexer",
        "kv_seq_len": len(kv_cache.k_cache),
        "npu_dispatches": int(s1["dispatches"] + s2["dispatches"] + s3["dispatches"] + s4["dispatches"]),
        "npu_kernel_us": round(s1["kernel_us"] + s2["kernel_us"] + s3["kernel_us"] + s4["kernel_us"], 2),
        "npu_total_us": round(s1["total_us"] + s2["total_us"] + s3["total_us"] + s4["total_us"], 2),
    }


def run_single_layer(
    engine: NpuGemmEngine,
    sf: Any,
    layer: int,
    res_hc: np.ndarray,
    *,
    pos: int,
    deltanet_state: Qwen4DeltaNetState | None = None,
    kv_cache: Qwen4KvCache | None = None,
    ple_table: LazyPleTable | None = None,
    ple_state: Qwen4PleState | None = None,
    token_history: list[int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run one full Qwen4 (`qwen4exp`) layer on `(4, 2048)` residual streams `res_hc`."""
    ple_meta: dict[str, Any] | None = None
    if layer == 1 and ple_table is not None and ple_state is not None and token_history is not None:
        res_hc, ple_meta = run_ple_injection(engine, sf, ple_table, ple_state, token_history, res_hc, layer=layer)

    hc_attn_norm = _load_bf16_f32(sf, f"model.layer.{layer}.qwen4_hc.hc_attn_norm.weight")
    hc_attn_down = _load_bf16_f32(sf, f"model.layer.{layer}.qwen4_hc.hc_attn_down_inject.weight")
    hc_attn_up = sf.get_tensor(f"model.layer.{layer}.qwen4_hc.hc_attn_up.weight")
    cur_attn, inject_attn = hc_mix(res_hc, norm_w=hc_attn_norm, down_inject_w=hc_attn_down, up_w=hc_attn_up)
    assert inject_attn is not None

    is_full_attn = (layer % 4) == 3
    if is_full_attn:
        kv = kv_cache if kv_cache is not None else Qwen4KvCache()
        y_attn, attn_meta = run_full_attention_step(engine, sf, layer, cur_attn.astype(bfloat16), kv, pos=pos)
    else:
        dn = deltanet_state if deltanet_state is not None else Qwen4DeltaNetState()
        y_attn, attn_meta = run_gated_deltanet_step(engine, sf, layer, cur_attn.astype(bfloat16), dn)
    res_hc = hc_combine(res_hc, y_attn, inject_attn)

    hc_ffn_norm = _load_bf16_f32(sf, f"model.layer.{layer}.qwen4_hc.hc_ffn_norm.weight")
    hc_ffn_down = _load_bf16_f32(sf, f"model.layer.{layer}.qwen4_hc.hc_ffn_down_inject.weight")
    hc_ffn_up = _load_bf16_f32(sf, f"model.layer.{layer}.qwen4_hc.hc_ffn_up.weight")
    cur_ffn, inject_ffn = hc_mix(res_hc, norm_w=hc_ffn_norm, down_inject_w=hc_ffn_down, up_w=hc_ffn_up)
    assert inject_ffn is not None

    y_ffn, moe_meta = run_qwen4_moe_block(engine, sf, layer, cur_ffn.astype(bfloat16), verify_cpu_ref=False)
    res_hc = hc_combine(res_hc, y_ffn, inject_ffn)

    return res_hc, {"attention": attn_meta, "moe": moe_meta, "ple": ple_meta}


def verify_qwen4_moe_block(
    engine: NpuGemmEngine,
    *,
    model_dir: Path | str | None = None,
    layer: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Run and verify a full 256x8 + Shared Expert MoE block on real `Qwen4-35B-A3B-NPU2/model.q4nx`."""
    base = Path(model_dir) if model_dir else (DEFAULT_MODELS_DIR / "Qwen4-35B-A3B-NPU2")
    q4nx = base / "model.q4nx"
    if not q4nx.is_file():
        raise FileNotFoundError(f"Qwen4 model.q4nx not found at {q4nx}")
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.25, 0.25, size=(2048,)).astype(bfloat16)
    with safe_open(str(q4nx), framework="numpy", device="cpu") as sf:
        y_bf16, meta = run_qwen4_moe_block(engine, sf, layer, x, verify_cpu_ref=True)
    meta["device"] = engine.device_name
    meta["output_norm"] = round(float(np.linalg.norm(y_bf16.astype(np.float32))), 5)
    return meta


def run_qwen4_layer_step(
    engine: NpuGemmEngine,
    *,
    model_dir: Path | str | None = None,
    layer: int = 0,
    token_id: int = 151644,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute one COMPLETE Qwen4 (`qwen4exp`) transformer layer forward step on real NPU2 weights."""
    t0 = time.perf_counter()
    base = Path(model_dir) if model_dir else (DEFAULT_MODELS_DIR / "Qwen4-35B-A3B-NPU2")
    q4nx = base / "model.q4nx"
    if not q4nx.is_file():
        raise FileNotFoundError(f"Qwen4 model.q4nx not found at {q4nx}")

    ple_path = base / "ple_table.safetensors"
    ple_table = LazyPleTable(ple_path) if (layer == 1 and ple_path.is_file()) else None
    try:
        with safe_open(str(q4nx), framework="numpy", device="cpu") as sf:
            emb_sl = sf.get_slice("model.embed_tokens.weight")
            tid = int(token_id) % emb_sl.get_shape()[0]
            tok_emb = emb_sl[tid, :].astype(np.float32)
            res_hc = np.tile(tok_emb, (4, 1))                                # (4, 2048)

            res_hc, info = run_single_layer(
                engine,
                sf,
                layer,
                res_hc,
                pos=0,
                ple_table=ple_table,
                ple_state=Qwen4PleState() if ple_table else None,
                token_history=[tid],
            )
    finally:
        if ple_table is not None:
            ple_table.close()

    total_wall_ms = (time.perf_counter() - t0) * 1000.0
    attn_meta = info["attention"]
    moe_meta = info["moe"]
    ple_meta = info["ple"]
    ple_disp = int(ple_meta["npu_dispatches"]) if ple_meta else 0
    ple_kus = float(ple_meta["npu_kernel_us"]) if ple_meta else 0.0
    ple_tus = float(ple_meta["npu_total_us"]) if ple_meta else 0.0
    finite = bool(np.all(np.isfinite(res_hc)))
    return {
        "ok": finite,
        "device": engine.device_name,
        "layer": layer,
        "layer_type": "full_gqa_indexer" if (layer % 4) == 3 else "gated_deltanet",
        "token_id": tid,
        "stream_shape": [4, 2048],
        "stream_finite": finite,
        "stream_norm": round(float(np.linalg.norm(res_hc)), 5),
        "total_npu_dispatches": int(attn_meta["npu_dispatches"] + moe_meta["npu_dispatches"] + ple_disp),
        "total_npu_kernel_us": round(float(attn_meta["npu_kernel_us"] + moe_meta["npu_kernel_us"] + ple_kus), 2),
        "total_npu_us": round(float(attn_meta["npu_total_us"] + moe_meta["npu_total_us"] + ple_tus), 2),
        "total_wall_ms": round(total_wall_ms, 2),
        "attention": attn_meta,
        "moe": moe_meta,
        "ple": ple_meta,
    }
