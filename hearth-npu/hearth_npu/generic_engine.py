"""Generic AMD XDNA2 (AIE2P) + Zen 5 AVX-512 VNNI engine for converted GGUF models.

Supports:
  - `qwen35`: Hybrid 3:1 Gated DeltaNet + Full GQA dense transformers (e.g. Qwen3.8-2B, Ternary-Bonsai-2-27B)
  - `dense_transformer`: Standard RMSNorm + RoPE GQA + SwiGLU dense transformers (Llama, Qwen2/3, Mistral, Gemma, Phi, Granite, etc.)

Uses batched M=256 AVX-512 VNNI Q8NX GEMM (`hearth_q8nx_gemm_f32`) and head-outer OpenMP
DeltaNet recurrence (`hearth_deltanet_batch_f32`) from `libhearth_npu.so`, paired with an
8-slot LRU RAM + persistent disk prefix cache (`~/.cache/hearth-npu/prefix_cache/<model_id>/`)
and live `prompt_progress` streaming into Hearth Live Logs.
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Iterator

import numpy as np
from ml_dtypes import bfloat16
from safetensors import safe_open

from hearth_npu.qwen4_engine import (
    _MAX_RAM_PREFIX_SLOTS,
    _MIN_DISK_CACHE_TOKENS,
    _MIN_DISK_SAVE_DELTA,
    _PREFILL_PROGRESS_CHUNK,
    _PrefixDiskCache,
    _default_prefix_cache_max_bytes,
    _default_prefix_cache_root,
    _tokens_hash,
    sample_next_token,
)
from hearth_npu.runtime import NpuGemmEngine, _RunStats, dequant_flm_q8nx_matrix
from hearth_npu.tokenizer import Qwen4Tokenizer

_GENERIC_DISK_CHECKPOINT_STRIDE = 2048


def _rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps)) * w


def _silu(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return xc / (1.0 + np.exp(-xc))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -40.0, 20.0))))


def _l2_norm_rows(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    nrm = np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)
    return x / nrm


def _apply_rope_batch(x: np.ndarray, start_pos: int, rope_dim: int, theta: float) -> np.ndarray:
    """Apply rotary embeddings on the first `rope_dim` channels of `x` (`(M, n_heads, head_dim)`)."""
    half = rope_dim // 2
    if half <= 0:
        return x
    out = x.copy()
    m = x.shape[0]
    freqs = 1.0 / (theta ** (np.arange(0, rope_dim, 2, dtype=np.float32) / float(rope_dim)))
    positions = np.arange(start_pos, start_pos + m, dtype=np.float32)[:, None]
    angles = positions * freqs[None, :]  # (M, half)
    c = np.cos(angles)[:, None, :]
    s = np.sin(angles)[:, None, :]
    x0 = out[:, :, :half]
    x1 = out[:, :, half:rope_dim]
    out[:, :, :half] = x0 * c - x1 * s
    out[:, :, half:rope_dim] = x0 * s + x1 * c
    return out


def _kv_append(kv_entry: dict[str, Any], k_new: np.ndarray, v_new: np.ndarray) -> int:
    """Append `(M, n_kv, head_dim)` keys/values into a growable pre-allocated KV buffer."""
    m, n_kv, head_dim = k_new.shape
    cur_len = int(kv_entry["len"])
    new_len = cur_len + m
    k_buf = kv_entry["k"]
    v_buf = kv_entry["v"]
    if k_buf is None or k_buf.shape[0] < new_len:
        old_cap = 0 if k_buf is None else k_buf.shape[0]
        new_cap = max(256, old_cap * 2, new_len)
        new_k = np.empty((new_cap, n_kv, head_dim), dtype=np.float32)
        new_v = np.empty((new_cap, n_kv, head_dim), dtype=np.float32)
        if cur_len > 0 and k_buf is not None and v_buf is not None:
            new_k[:cur_len] = k_buf[:cur_len]
            new_v[:cur_len] = v_buf[:cur_len]
        kv_entry["k"] = new_k
        kv_entry["v"] = new_v
        k_buf = new_k
        v_buf = new_v
    k_buf[cur_len:new_len] = k_new
    v_buf[cur_len:new_len] = v_new
    kv_entry["len"] = new_len
    return new_len


def _clone_state(state: dict[str, Any]) -> dict[str, Any]:
    kv_copy: dict[int, dict[str, Any]] = {}
    for l, entry in state["kv"].items():
        n = int(entry["len"])
        if n > 0 and entry["k"] is not None:
            kv_copy[l] = {
                "k": entry["k"][:n].copy(),
                "v": entry["v"][:n].copy(),
                "len": n,
            }
        else:
            kv_copy[l] = {"k": None, "v": None, "len": 0}
    conv_copy = {l: arr.copy() for l, arr in state["conv"].items()}
    ssm_copy = {l: arr.copy() for l, arr in state["ssm"].items()}
    return {"kv": kv_copy, "conv": conv_copy, "ssm": ssm_copy}


def _save_state_file(state: dict[str, Any], path: Path) -> bool:
    arrays: dict[str, np.ndarray] = {}
    for l, entry in state["kv"].items():
        n = int(entry["len"])
        if n > 0 and entry["k"] is not None:
            arrays[f"kv_k_{l}"] = entry["k"][:n]
            arrays[f"kv_v_{l}"] = entry["v"][:n]
    for l, arr in state["conv"].items():
        arrays[f"conv_{l}"] = arr
    for l, arr in state["ssm"].items():
        arrays[f"ssm_{l}"] = arr
    tmp = path.parent / f"{path.name}.tmp"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, path)
        return True
    except OSError:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        return False


def _load_state_file(path: Path, template_state: dict[str, Any]) -> dict[str, Any] | None:
    try:
        with np.load(path, allow_pickle=False) as data:
            keys = set(data.files)
            kv_out: dict[int, dict[str, Any]] = {}
            for l in template_state["kv"]:
                kk = f"kv_k_{l}"
                vk = f"kv_v_{l}"
                if kk in keys and vk in keys:
                    k_arr = np.ascontiguousarray(data[kk], dtype=np.float32)
                    v_arr = np.ascontiguousarray(data[vk], dtype=np.float32)
                    kv_out[l] = {"k": k_arr, "v": v_arr, "len": int(k_arr.shape[0])}
                else:
                    kv_out[l] = {"k": None, "v": None, "len": 0}
            conv_out: dict[int, np.ndarray] = {}
            for l, tmpl in template_state["conv"].items():
                ck = f"conv_{l}"
                if ck not in keys:
                    return None
                arr = np.ascontiguousarray(data[ck], dtype=np.float32)
                if arr.shape != tmpl.shape:
                    return None
                conv_out[l] = arr
            ssm_out: dict[int, np.ndarray] = {}
            for l, tmpl in template_state["ssm"].items():
                sk = f"ssm_{l}"
                if sk not in keys:
                    return None
                arr = np.ascontiguousarray(data[sk], dtype=np.float32)
                if arr.shape != tmpl.shape:
                    return None
                ssm_out[l] = arr
            return {"kv": kv_out, "conv": conv_out, "ssm": ssm_out}
    except Exception:
        return None


def _gqa_attention_batch(
    q: np.ndarray,
    k_new: np.ndarray,
    v_new: np.ndarray,
    kv_entry: dict[str, Any],
    *,
    q_gate: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized causal GQA attention across M tokens (`q`: `(M, n_heads, head_dim)`)."""
    m, n_heads, head_dim = q.shape
    n_kv = k_new.shape[1]
    t_base = int(kv_entry["len"])
    t_end = _kv_append(kv_entry, k_new, v_new)
    K_all = kv_entry["k"][:t_end]  # (T, n_kv, head_dim)
    V_all = kv_entry["v"][:t_end]  # (T, n_kv, head_dim)

    rep = n_heads // max(1, n_kv)
    scale = np.float32(1.0 / np.sqrt(float(head_dim)))
    out_heads = np.empty((m, n_heads, head_dim), dtype=np.float32)

    causal_mask = None
    if m > 1:
        q_pos = np.arange(t_base, t_base + m, dtype=np.int32)[:, None]
        k_pos = np.arange(t_end, dtype=np.int32)[None, :]
        causal_mask = k_pos > q_pos  # (M, T)

    for kh in range(n_kv):
        h0 = kh * rep
        h1 = h0 + rep
        q_grp = np.ascontiguousarray(q[:, h0:h1, :].transpose(1, 0, 2))  # (rep, M, head_dim)
        K_kh = K_all[:, kh, :]  # (T, head_dim)
        V_kh = V_all[:, kh, :]  # (T, head_dim)
        # Single BLAS matmul per KV head group: (rep, M, head_dim) @ (head_dim, T) -> (rep, M, T)
        scores = np.matmul(q_grp, K_kh.T) * scale
        if causal_mask is not None:
            scores[:, causal_mask] = -1e30
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True) + 1e-12
        ctx = np.matmul(probs, V_kh)  # (rep, M, head_dim)
        out_heads[:, h0:h1, :] = ctx.transpose(1, 0, 2)

    if q_gate is not None:
        out_heads *= _sigmoid(q_gate)
    return out_heads.reshape(m, n_heads * head_dim)


class GenericNpuEngine:
    """Autoregressive XDNA2 + AVX-512 VNNI engine for `qwen35` and `dense_transformer` Q4NX models."""

    def __init__(
        self,
        npu_engine: NpuGemmEngine,
        *,
        model_dir: Path | str,
        prefix_cache_dir: Path | str | None = None,
        prefix_cache_max_bytes: int | None = None,
    ):
        self.npu = npu_engine
        self.model_dir = Path(model_dir)
        self.q4nx_path = self.model_dir / "model.q4nx"
        self.cfg_path = self.model_dir / "config.json"
        self.tok_path = (
            self.model_dir / "tokenizer.json"
            if (self.model_dir / "tokenizer.json").is_file()
            else self.model_dir / "qwen4_tokenizer.json"
        )
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._config: dict[str, Any] = {}
        self._tokenizer: Qwen4Tokenizer | None = None
        self._sf: Any = None
        self._loaded_context_length: int | None = None
        self._weights_cache: dict[str, np.ndarray] = {}
        self._f32_cache: dict[str, np.ndarray] = {}
        self._weights_cache_bytes: int = 0
        self._weights_cache_limit_bytes: int = 4 * 1024 * 1024 * 1024  # 4 GiB RAM cap; larger models stream from mmap
        self._true_shapes: dict[str, list[int]] = {}
        self._available_keys: set[str] = set()

        # 8-slot LRU RAM + persistent binary disk prefix cache
        self._prefix_tokens: dict[int, list[int]] = {}
        self._prefix_states: dict[int, dict[str, Any]] = {}
        self._prefix_atime: dict[int, float] = {}
        self._prefix_kind: dict[int, str] = {}
        disk_enabled = (os.environ.get("HEARTH_NPU_PREFIX_CACHE", "1").strip() != "0")
        cache_dir = (
            Path(prefix_cache_dir).expanduser()
            if prefix_cache_dir is not None
            else (_default_prefix_cache_root() / self.model_dir.name)
        )
        max_bytes = _default_prefix_cache_max_bytes() if prefix_cache_max_bytes is None else int(prefix_cache_max_bytes)
        self._disk_cache = _PrefixDiskCache(cache_dir, max_bytes=max_bytes, enabled=disk_enabled)

    @property
    def is_ready(self) -> bool:
        return self.q4nx_path.is_file() and self.cfg_path.is_file() and self.tok_path.is_file()

    @property
    def is_loaded(self) -> bool:
        return self._sf is not None

    def _read_config_meta(self) -> dict[str, Any]:
        if not self._config and self.cfg_path.is_file():
            try:
                self._config = json.loads(self.cfg_path.read_text(encoding="utf-8"))
            except ValueError:
                self._config = {}
        return self._config

    @property
    def max_context_length(self) -> int:
        cfg = self._read_config_meta()
        raw = cfg.get("max_position_embeddings") or cfg.get("max_context_length")
        if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 512:
            return int(raw)
        return 32768

    @property
    def recommended_context_length(self) -> int:
        cfg = self._read_config_meta()
        raw = cfg.get("recommended_context_length")
        rec = int(raw) if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 512 else 32768
        return min(rec, self.max_context_length)

    @property
    def loaded_context_length(self) -> int | None:
        return self._loaded_context_length if self.is_loaded else None

    def load(self, *, context_length: int | None = None) -> dict[str, Any]:
        with self._lock:
            t0 = time.perf_counter()
            cfg = self._read_config_meta()
            max_ctx = self.max_context_length
            if context_length is not None:
                if isinstance(context_length, bool):
                    raise ValueError("context_length must be an integer")
                target_ctx = int(context_length)
                if target_ctx < 512:
                    raise ValueError("context_length must be at least 512 tokens.")
                if target_ctx > max_ctx:
                    raise ValueError(f"context_length ({target_ctx:,}) exceeds model maximum ({max_ctx:,} tokens).")
            elif self.is_loaded and self._loaded_context_length is not None:
                target_ctx = self._loaded_context_length
            else:
                target_ctx = self.recommended_context_length

            if self._tokenizer is None:
                self._tokenizer = Qwen4Tokenizer(self.tok_path)
            if self._sf is None:
                self._sf = safe_open(str(self.q4nx_path), framework="numpy", device="cpu")
                self._available_keys = set(self._sf.keys())
                self._true_shapes = cfg.get("true_shapes") or {}
                self._weights_cache.clear()
                self._f32_cache.clear()
                self._weights_cache_bytes = 0
                try:
                    self.npu.ensure_pool()
                    self.npu.ensure_slot("q8nx_1024_m7")
                    self.npu.ensure_slot("q8nx_gemm_m16_m7")
                except Exception:
                    pass
            self._loaded_context_length = target_ctx
            return {
                "loaded": True,
                "backend": f"generic_npu_{cfg.get('model_type', 'dense')}",
                "load_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "loaded_context_length": target_ctx,
                "max_context_length": max_ctx,
            }

    def request_cancel(self) -> None:
        """Signal any active generation or prefill on this runner to stop cleanly."""
        self._cancel_event.set()

    def close(self) -> None:
        self._cancel_event.set()
        with self._lock:
            self._sf = None
            self._weights_cache.clear()
            self._f32_cache.clear()
            self._weights_cache_bytes = 0
            self._available_keys.clear()
            self._prefix_tokens.clear()
            self._prefix_states.clear()
            self._prefix_atime.clear()
            self._prefix_kind.clear()
            self._loaded_context_length = None

    def _get_tensor(self, key: str) -> np.ndarray:
        cached = self._weights_cache.get(key)
        if cached is not None:
            return cached
        assert self._sf is not None
        arr = np.ascontiguousarray(self._sf.get_tensor(key))
        if (
            key != "model.embed_tokens.weight"
            and self._weights_cache_bytes + arr.nbytes <= self._weights_cache_limit_bytes
        ):
            self._weights_cache[key] = arr
            self._weights_cache_bytes += arr.nbytes
        return arr

    def _get_f32(self, key: str) -> np.ndarray:
        cached = self._f32_cache.get(key)
        if cached is not None:
            return cached
        arr = np.ascontiguousarray(self._get_tensor(key), dtype=np.float32)
        if arr.nbytes <= 8 * 1024 * 1024:
            self._f32_cache[key] = arr
        return arr

    def _linear_batch(self, x_f32: np.ndarray, key: str, stats_acc: dict[str, float]) -> np.ndarray:
        """Batched linear projection `(M, in_dim) -> (M, out_dim)` using C++ AVX-512 VNNI Q8NX GEMM."""
        w = self._get_tensor(key)
        true_shape = self._true_shapes.get(key)
        out_dim = int(true_shape[0]) if true_shape else None
        m = x_f32.shape[0]

        if w.ndim == 3 and w.shape[2] == 8704:
            rb, kc, _ = w.shape
            k_pad = kc * 256
            if x_f32.shape[1] < k_pad:
                x_pad = np.ascontiguousarray(
                    np.pad(x_f32, ((0, 0), (0, k_pad - x_f32.shape[1]))), dtype=np.float32
                )
            elif x_f32.shape[1] > k_pad:
                x_pad = np.ascontiguousarray(x_f32[:, :k_pad], dtype=np.float32)
            else:
                x_pad = np.ascontiguousarray(x_f32, dtype=np.float32)

            lib = self.npu._lib
            if lib is not None and hasattr(lib, "hearth_q8nx_gemm_hetero_f32") and self.npu._pool is not None:
                y_pad = np.empty((m, rb * 32), dtype=np.float32)
                st = _RunStats()
                rc = lib.hearth_q8nx_gemm_hetero_f32(
                    self.npu._pool,
                    w.ctypes.data,
                    int(rb),
                    int(kc),
                    x_pad.ctypes.data,
                    int(k_pad),
                    int(m),
                    y_pad.ctypes.data,
                    int(rb * 32),
                    ctypes.byref(st),
                )
                if rc == 0:
                    if st.kernel_us > 0:
                        stats_acc["npu_kernel_us"] += float(st.kernel_us)
                        stats_acc["npu_total_us"] += float(st.total_us)
                        stats_acc["npu_dispatches"] += float(st.tiles)
                    return y_pad[:, :out_dim] if (out_dim is not None and out_dim < rb * 32) else y_pad
            if lib is not None and hasattr(lib, "hearth_q8nx_gemm_f32"):
                y_pad = np.empty((m, rb * 32), dtype=np.float32)
                rc = lib.hearth_q8nx_gemm_f32(
                    w.ctypes.data,
                    int(rb),
                    int(kc),
                    x_pad.ctypes.data,
                    int(k_pad),
                    int(m),
                    y_pad.ctypes.data,
                    int(rb * 32),
                )
                if rc == 0:
                    return y_pad[:, :out_dim] if (out_dim is not None and out_dim < rb * 32) else y_pad

            # Fallback if C++ VNNI GEMM symbol is unavailable
            w_f32 = dequant_flm_q8nx_matrix(w)
            y = x_pad @ w_f32.T
            return y[:, :out_dim] if (out_dim is not None and out_dim < y.shape[1]) else y

        # Plain 2D F32 weight (e.g. tiny ssm_alpha / ssm_beta projections)
        w_f32 = self._get_f32(key)
        return np.ascontiguousarray(x_f32, dtype=np.float32) @ w_f32.T

    def _step_qwen35_layer_batch(
        self,
        layer: int,
        x: np.ndarray,
        start_pos: int,
        state: dict[str, Any],
        stats_acc: dict[str, float],
    ) -> np.ndarray:
        cfg = self._config
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        p = f"model.layers.{layer}"
        interval = int(cfg.get("full_attention_interval", 4))
        is_full_attn = ((layer + 1) % interval) == 0
        m = x.shape[0]

        xn = _rms_norm(x, self._get_f32(f"{p}.attn_norm.weight"), eps)

        if not is_full_attn:
            qkv = self._linear_batch(xn, f"{p}.attn_qkv.weight", stats_acc)  # (M, qkv_dim)
            z = self._linear_batch(xn, f"{p}.attn_gate.weight", stats_acc)  # (M, n_vh * v_dim)
            conv_w = self._get_f32(f"{p}.ssm_conv1d.weight")
            conv_k = int(cfg.get("linear_conv_kernel_dim", 4))
            if conv_w.shape[0] != conv_k and conv_w.shape[1] == conv_k:
                conv_w = conv_w.T  # (conv_k, qkv_dim)

            buf = state["conv"][layer]  # (conv_k, qkv_dim)
            padded = np.concatenate([buf[1:], qkv], axis=0)  # (conv_k - 1 + M, qkv_dim)
            conv_acc = np.zeros_like(qkv)
            for k_idx in range(conv_k):
                conv_acc += padded[k_idx : k_idx + m] * conv_w[k_idx]
            if m >= conv_k:
                buf[:] = qkv[-conv_k:]
            else:
                buf[:-m] = buf[m:]
                buf[-m:] = qkv
            qkv_conv = _silu(conv_acc)

            n_kh = int(cfg.get("linear_num_key_heads", 16))
            k_dim = int(cfg.get("linear_key_head_dim", 128))
            n_vh = int(cfg.get("linear_num_value_heads", 16))
            v_dim = int(cfg.get("linear_value_head_dim", 128))
            qk_size = n_kh * k_dim
            q = qkv_conv[:, 0:qk_size].reshape(m, n_kh, k_dim)
            k = qkv_conv[:, qk_size : 2 * qk_size].reshape(m, n_kh, k_dim)
            v = np.ascontiguousarray(
                qkv_conv[:, 2 * qk_size : 2 * qk_size + n_vh * v_dim].reshape(m, n_vh, v_dim),
                dtype=np.float32,
            )

            q = _l2_norm_rows(q) * np.float32(1.0 / np.sqrt(float(k_dim)))
            k = _l2_norm_rows(k)
            if n_vh > n_kh and (n_vh % n_kh) == 0:
                rep = n_vh // n_kh
                q = np.repeat(q, rep, axis=1)
                k = np.repeat(k, rep, axis=1)
            q = np.ascontiguousarray(q, dtype=np.float32)
            k = np.ascontiguousarray(k, dtype=np.float32)

            alpha_raw = self._linear_batch(xn, f"{p}.ssm_alpha.weight", stats_acc)  # (M, n_vh)
            beta_raw = self._linear_batch(xn, f"{p}.ssm_beta.weight", stats_acc)  # (M, n_vh)
            ssm_a = self._get_f32(f"{p}.ssm_a")
            dt_bias = self._get_f32(f"{p}.ssm_dt.bias")
            decay = np.ascontiguousarray(
                np.exp(np.clip(ssm_a[None, :] * _softplus(alpha_raw + dt_bias[None, :]), -50.0, 0.0)),
                dtype=np.float32,
            )
            beta = np.ascontiguousarray(_sigmoid(beta_raw), dtype=np.float32)

            S = state["ssm"][layer]  # (n_vh, k_dim, v_dim)
            y_heads = np.empty((m, n_vh, v_dim), dtype=np.float32)
            lib = self.npu._lib
            if lib is not None and hasattr(lib, "hearth_deltanet_batch_f32"):
                rc = lib.hearth_deltanet_batch_f32(
                    S.ctypes.data,
                    q.ctypes.data,
                    k.ctypes.data,
                    v.ctypes.data,
                    decay.ctypes.data,
                    beta.ctypes.data,
                    y_heads.ctypes.data,
                    int(m),
                    int(n_vh),
                    int(k_dim),
                    int(v_dim),
                )
                if rc != 0:
                    raise RuntimeError(f"hearth_deltanet_batch_f32 failed rc={rc}")
            else:
                for t in range(m):
                    S *= decay[t][:, None, None]
                    v_pred = np.einsum("hkv,hk->hv", S, k[t])
                    delta = (v[t] - v_pred) * beta[t][:, None]
                    S += k[t][:, :, None] * delta[:, None, :]
                    y_heads[t] = np.einsum("hkv,hk->hv", S, q[t])

            y_heads = _rms_norm(y_heads, self._get_f32(f"{p}.ssm_norm.weight"), eps)
            z_heads = z.reshape(m, n_vh, v_dim)
            y_gated = (y_heads * _silu(z_heads)).reshape(m, -1)
            attn_out = self._linear_batch(y_gated, f"{p}.ssm_out.weight", stats_acc)
        else:
            n_heads = int(cfg["num_attention_heads"])
            n_kv = int(cfg["num_key_value_heads"])
            head_dim = int(cfg["head_dim"])
            rope_dim = int(cfg.get("rope_dim", 64))
            rope_theta = float(cfg.get("rope_theta", 10000000.0))

            q_proj = self._linear_batch(xn, f"{p}.attn_q.weight", stats_acc)
            k_proj = self._linear_batch(xn, f"{p}.attn_k.weight", stats_acc)
            v_proj = self._linear_batch(xn, f"{p}.attn_v.weight", stats_acc)

            has_q_gate = q_proj.shape[1] == (2 * n_heads * head_dim)
            if has_q_gate:
                qg = q_proj.reshape(m, n_heads, 2, head_dim)
                q = qg[:, :, 0, :]
                q_gate = qg[:, :, 1, :]
            else:
                q = q_proj.reshape(m, n_heads, head_dim)
                q_gate = None
            k = k_proj.reshape(m, n_kv, head_dim)
            v = v_proj.reshape(m, n_kv, head_dim)

            if f"{p}.attn_q_norm.weight" in self._available_keys:
                q = _rms_norm(q, self._get_f32(f"{p}.attn_q_norm.weight"), eps)
            if f"{p}.attn_k_norm.weight" in self._available_keys:
                k = _rms_norm(k, self._get_f32(f"{p}.attn_k_norm.weight"), eps)

            q = _apply_rope_batch(q, start_pos, rope_dim, rope_theta)
            k = _apply_rope_batch(k, start_pos, rope_dim, rope_theta)

            attn_flat = _gqa_attention_batch(q, k, v, state["kv"][layer], q_gate=q_gate)
            attn_out = self._linear_batch(attn_flat, f"{p}.attn_output.weight", stats_acc)

        x = x + attn_out
        norm_key = f"{p}.post_attention_norm.weight" if f"{p}.post_attention_norm.weight" in self._available_keys else f"{p}.ffn_norm.weight"
        xf = _rms_norm(x, self._get_f32(norm_key), eps)
        gate = self._linear_batch(xf, f"{p}.ffn_gate.weight", stats_acc)
        up = self._linear_batch(xf, f"{p}.ffn_up.weight", stats_acc)
        down = self._linear_batch(_silu(gate) * up, f"{p}.ffn_down.weight", stats_acc)
        return x + down

    def _step_dense_layer_batch(
        self,
        layer: int,
        x: np.ndarray,
        start_pos: int,
        state: dict[str, Any],
        stats_acc: dict[str, float],
    ) -> np.ndarray:
        cfg = self._config
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        p = f"model.layers.{layer}"
        n_heads = int(cfg["num_attention_heads"])
        n_kv = int(cfg["num_key_value_heads"])
        head_dim = int(cfg["head_dim"])
        rope_dim = int(cfg.get("rope_dim", head_dim))
        rope_theta = float(cfg.get("rope_theta", 10000.0))
        m = x.shape[0]

        xn = _rms_norm(x, self._get_f32(f"{p}.attn_norm.weight"), eps)
        q = self._linear_batch(xn, f"{p}.attn_q.weight", stats_acc)
        k = self._linear_batch(xn, f"{p}.attn_k.weight", stats_acc)
        v = self._linear_batch(xn, f"{p}.attn_v.weight", stats_acc)
        if f"{p}.attn_q.bias" in self._available_keys:
            q = q + self._get_f32(f"{p}.attn_q.bias")[None, :]
        if f"{p}.attn_k.bias" in self._available_keys:
            k = k + self._get_f32(f"{p}.attn_k.bias")[None, :]
        if f"{p}.attn_v.bias" in self._available_keys:
            v = v + self._get_f32(f"{p}.attn_v.bias")[None, :]

        q = q.reshape(m, n_heads, head_dim)
        k = k.reshape(m, n_kv, head_dim)
        v = v.reshape(m, n_kv, head_dim)
        if f"{p}.attn_q_norm.weight" in self._available_keys:
            q = _rms_norm(q, self._get_f32(f"{p}.attn_q_norm.weight"), eps)
        if f"{p}.attn_k_norm.weight" in self._available_keys:
            k = _rms_norm(k, self._get_f32(f"{p}.attn_k_norm.weight"), eps)

        q = _apply_rope_batch(q, start_pos, rope_dim, rope_theta)
        k = _apply_rope_batch(k, start_pos, rope_dim, rope_theta)

        attn_flat = _gqa_attention_batch(q, k, v, state["kv"][layer], q_gate=None)
        attn_out = self._linear_batch(attn_flat, f"{p}.attn_output.weight", stats_acc)
        x = x + attn_out

        norm_key = f"{p}.ffn_norm.weight" if f"{p}.ffn_norm.weight" in self._available_keys else f"{p}.post_attention_norm.weight"
        xf = _rms_norm(x, self._get_f32(norm_key), eps)
        gate = self._linear_batch(xf, f"{p}.ffn_gate.weight", stats_acc)
        up = self._linear_batch(xf, f"{p}.ffn_up.weight", stats_acc)
        down = self._linear_batch(_silu(gate) * up, f"{p}.ffn_down.weight", stats_acc)
        return x + down

    def _new_state(self) -> dict[str, Any]:
        cfg = self._config
        n_layers = int(cfg["num_hidden_layers"])
        model_type = cfg.get("model_type", "dense_transformer")
        kv = {l: {"k": None, "v": None, "len": 0} for l in range(n_layers)}
        conv = {}
        ssm = {}
        if model_type == "qwen35":
            interval = int(cfg.get("full_attention_interval", 4))
            conv_k = int(cfg.get("linear_conv_kernel_dim", 4))
            n_kh = int(cfg.get("linear_num_key_heads", 16))
            k_dim = int(cfg.get("linear_key_head_dim", 128))
            n_vh = int(cfg.get("linear_num_value_heads", 16))
            v_dim = int(cfg.get("linear_value_head_dim", 128))
            qkv_dim = 2 * n_kh * k_dim + n_vh * v_dim
            for l in range(n_layers):
                if ((l + 1) % interval) != 0:
                    conv[l] = np.zeros((conv_k, qkv_dim), dtype=np.float32)
                    ssm[l] = np.zeros((n_vh, k_dim, v_dim), dtype=np.float32)
        return {"kv": kv, "conv": conv, "ssm": ssm}

    def _forward_tokens_batch(
        self,
        token_ids: list[int],
        start_pos: int,
        state: dict[str, Any],
        *,
        compute_logits: bool,
    ) -> tuple[np.ndarray | None, dict[str, float]]:
        assert self._sf is not None
        cfg = self._config
        emb_sl = self._sf.get_slice("model.embed_tokens.weight")
        vocab_n = emb_sl.get_shape()[0]
        m = len(token_ids)
        if m == 1:
            tid = int(token_ids[0]) % vocab_n
            x = np.ascontiguousarray(emb_sl[tid, :], dtype=np.float32)[None, :]
        else:
            x = np.empty((m, emb_sl.get_shape()[1]), dtype=np.float32)
            for i, raw_tid in enumerate(token_ids):
                x[i] = emb_sl[int(raw_tid) % vocab_n, :]

        stats_acc = {"npu_kernel_us": 0.0, "npu_total_us": 0.0, "npu_dispatches": 0.0}
        n_layers = int(cfg["num_hidden_layers"])
        is_qwen35 = cfg.get("model_type") == "qwen35"
        for l in range(n_layers):
            if is_qwen35:
                x = self._step_qwen35_layer_batch(l, x, start_pos, state, stats_acc)
            else:
                x = self._step_dense_layer_batch(l, x, start_pos, state, stats_acc)
        logits = None
        if compute_logits:
            eps = float(cfg.get("rms_norm_eps", 1e-6))
            x_last = _rms_norm(x[-1:, :], self._get_f32("model.norm.weight"), eps)
            logits = self._linear_batch(x_last, "lm_head.weight", stats_acc)[0]
        return logits, stats_acc

    def _choose_ram_prefix_slot(
        self,
        tokens: list[int],
        *,
        kind: str,
        preferred_slot: int | None = None,
    ) -> int:
        for slot, existing in self._prefix_tokens.items():
            if existing == tokens:
                return slot
        if (
            kind == "session"
            and preferred_slot is not None
            and 0 <= preferred_slot < _MAX_RAM_PREFIX_SLOTS
            and self._prefix_kind.get(preferred_slot) == "session"
        ):
            return preferred_slot
        for slot in range(_MAX_RAM_PREFIX_SLOTS):
            if slot not in self._prefix_tokens:
                return slot
        return min(
            range(_MAX_RAM_PREFIX_SLOTS),
            key=lambda s: (1 if self._prefix_kind.get(s) == "system" else 0, self._prefix_atime.get(s, 0.0)),
        )

    def _save_prefix_checkpoint(
        self,
        state: dict[str, Any],
        tokens: list[int],
        *,
        kind: str,
        preferred_ram_slot: int | None = None,
        save_disk: bool = True,
        supersede_disk_key: str | None = None,
    ) -> tuple[int | None, str | None]:
        tok_len = len(tokens)
        if tok_len <= 0:
            return preferred_ram_slot, supersede_disk_key
        slot = self._choose_ram_prefix_slot(tokens, kind=kind, preferred_slot=preferred_ram_slot)
        self._prefix_tokens[slot] = list(tokens)
        self._prefix_states[slot] = _clone_state(state)
        self._prefix_atime[slot] = time.time()
        self._prefix_kind[slot] = "system" if kind == "system" else "session"
        saved_disk_key = supersede_disk_key
        if save_disk and tok_len >= _MIN_DISK_CACHE_TOKENS and self._disk_cache.enabled:
            key = _tokens_hash(tokens)
            if self._disk_cache.has_key(key):
                self._disk_cache.touch(key)
                saved_disk_key = key
            else:
                cfile = self._disk_cache.cache_file(key)
                if _save_state_file(state, cfile) and self._disk_cache.record_saved(
                    key, tokens, kind=kind, supersede_key=supersede_disk_key
                ):
                    saved_disk_key = key
        return slot, saved_disk_key

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        repetition_penalty: float = 1.05,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        enable_thinking: bool = False,
        seed: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> Iterator[dict[str, Any]]:
        with self._lock:
            self._cancel_event.clear()
            if not self.is_loaded:
                self._sf = safe_open(str(self.q4nx_path), framework="numpy", device="cpu")
                self._available_keys = set(self._sf.keys())
                self._config = self._read_config_meta()
                self._true_shapes = self._config.get("true_shapes") or {}
                if self._tokenizer is None:
                    self._tokenizer = Qwen4Tokenizer(self.tok_path)
                try:
                    self.npu.ensure_pool()
                    self.npu.ensure_slot("q8nx_1024_m7")
                    self.npu.ensure_slot("q8nx_gemm_m16_m7")
                except Exception:
                    pass
                self._loaded_context_length = self.recommended_context_length

            assert self._tokenizer is not None
            tok = self._tokenizer
            prompt_ids = tok.format_chat(
                messages,
                enable_thinking=enable_thinking,
                tools=tools,
                tool_choice=tool_choice,
            )
            if not prompt_ids:
                prompt_ids = [tok.im_start_id]

            ctx_limit = self._loaded_context_length or self.recommended_context_length
            if len(prompt_ids) >= ctx_limit:
                raise ValueError(
                    f"Prompt length ({len(prompt_ids):,} tokens) exceeds loaded context window ({ctx_limit:,} tokens)."
                )
            effective_max_tokens = min(max(1, int(max_tokens)), max(1, ctx_limit - len(prompt_ids)))
            rng = np.random.default_rng(seed)

            t_prefill0 = time.perf_counter()
            prefill_npu_ms = 0.0
            logits = None
            cancelled = False
            cached_tokens = 0
            cache_source = "none"
            start_pos = 0
            active_session_ram_slot: int | None = None
            active_session_disk_key: str | None = None
            last_disk_pos = 0
            state = self._new_state()

            # 1) Lookup longest exact prefix across 8 RAM slots and persistent disk cache
            if len(prompt_ids) > 1:
                best_ram_slot: int | None = None
                best_ram_len = 0
                for slot, cached_ids in self._prefix_tokens.items():
                    clen = len(cached_ids)
                    if 0 < clen < len(prompt_ids) and clen > best_ram_len and prompt_ids[:clen] == cached_ids:
                        best_ram_slot = slot
                        best_ram_len = clen

                restored_from_disk = False
                if self._disk_cache.enabled:
                    for dkey, dlen, dpath, dkind in self._disk_cache.find_candidates(prompt_ids, min_len=best_ram_len):
                        loaded_state = _load_state_file(dpath, state)
                        if loaded_state is not None:
                            state = loaded_state
                            start_pos = dlen
                            cached_tokens = dlen
                            cache_source = "disk"
                            last_disk_pos = dlen
                            self._disk_cache.touch(dkey)
                            if dkind == "session":
                                active_session_disk_key = dkey
                            mirrored_slot, _ = self._save_prefix_checkpoint(
                                state, prompt_ids[:dlen], kind=dkind, save_disk=False
                            )
                            if dkind == "session":
                                active_session_ram_slot = mirrored_slot
                            restored_from_disk = True
                            break
                        self._disk_cache.remove(dkey)

                if not restored_from_disk and best_ram_slot is not None:
                    state = _clone_state(self._prefix_states[best_ram_slot])
                    start_pos = best_ram_len
                    cached_tokens = best_ram_len
                    cache_source = "ram"
                    self._prefix_atime[best_ram_slot] = time.time()
                    ram_kind = self._prefix_kind.get(best_ram_slot, "session")
                    if ram_kind == "session":
                        active_session_ram_slot = best_ram_slot
                    if self._disk_cache.enabled:
                        dkey = _tokens_hash(prompt_ids[:best_ram_len])
                        if self._disk_cache.has_key(dkey):
                            last_disk_pos = best_ram_len
                            self._disk_cache.touch(dkey)
                            if ram_kind == "session":
                                active_session_disk_key = dkey

            # 2) Locate static `</tools>` and `sys_end` boundaries for cross-session system caching
            tools_end = 0
            sys_end = 0
            total_prompt = len(prompt_ids)
            if tok.im_start_id is not None and total_prompt >= 256:
                user_marker = [tok.im_start_id, *tok.encode("user\n", allow_special=False)]
                mlen = len(user_marker)
                for i in range(256, total_prompt - mlen):
                    if prompt_ids[i : i + mlen] == user_marker:
                        sys_end = i
                        break
                tools_marker = tok.encode("</tools>", allow_special=False)
                if tools_marker:
                    tmlen = len(tools_marker)
                    search_hi = (sys_end - tmlen) if sys_end > 256 else (total_prompt - tmlen)
                    for i in range(256, max(256, search_hi)):
                        if prompt_ids[i : i + tmlen] == tools_marker:
                            cand = i + tmlen
                            if sys_end == 0 or (sys_end - cand) >= 256:
                                tools_end = cand
                            break

            if total_prompt >= 64:
                yield {
                    "type": "progress",
                    "processed": start_pos,
                    "cache": cached_tokens,
                    "total": total_prompt,
                }

            # 3) Batched M=256 prefill with live progress and incremental checkpoints
            if total_prompt > 1:
                target_pre = total_prompt - 1
                cur_pos = start_pos
                while not cancelled and cur_pos < target_pre:
                    if self._cancel_event.is_set():
                        if cur_pos >= _MIN_DISK_CACHE_TOKENS and (cur_pos - last_disk_pos) >= _MIN_DISK_SAVE_DELTA:
                            active_session_ram_slot, active_session_disk_key = self._save_prefix_checkpoint(
                                state,
                                prompt_ids[:cur_pos],
                                kind="session",
                                preferred_ram_slot=active_session_ram_slot,
                                save_disk=True,
                                supersede_disk_key=active_session_disk_key,
                            )
                            last_disk_pos = cur_pos
                        cancelled = True
                        break
                    next_pos = min(target_pre, cur_pos + _PREFILL_PROGRESS_CHUNK)
                    if 256 <= tools_end < target_pre and cur_pos < tools_end < next_pos:
                        next_pos = tools_end
                    elif 256 <= sys_end < target_pre and cur_pos < sys_end < next_pos:
                        next_pos = sys_end
                    _, st = self._forward_tokens_batch(
                        prompt_ids[cur_pos:next_pos], cur_pos, state, compute_logits=False
                    )
                    prefill_npu_ms += st["npu_kernel_us"] / 1000.0
                    cur_pos = next_pos
                    if total_prompt >= 64:
                        yield {
                            "type": "progress",
                            "processed": cur_pos,
                            "cache": cached_tokens,
                            "total": total_prompt,
                        }
                    if (cur_pos == tools_end and 256 <= tools_end < target_pre) or (
                        cur_pos == sys_end and 256 <= sys_end < target_pre
                    ):
                        _, sys_dkey = self._save_prefix_checkpoint(
                            state, prompt_ids[:cur_pos], kind="system", save_disk=True
                        )
                        if sys_dkey is not None:
                            last_disk_pos = max(last_disk_pos, cur_pos)
                    elif cur_pos < target_pre and (cur_pos - last_disk_pos) >= _GENERIC_DISK_CHECKPOINT_STRIDE:
                        active_session_ram_slot, active_session_disk_key = self._save_prefix_checkpoint(
                            state,
                            prompt_ids[:cur_pos],
                            kind="session",
                            preferred_ram_slot=active_session_ram_slot,
                            save_disk=True,
                            supersede_disk_key=active_session_disk_key,
                        )
                        last_disk_pos = cur_pos

                if not cancelled and cur_pos == target_pre:
                    should_save_disk = (
                        target_pre >= _MIN_DISK_CACHE_TOKENS
                        and (last_disk_pos == 0 or (target_pre - last_disk_pos) >= _MIN_DISK_SAVE_DELTA)
                    )
                    active_session_ram_slot, active_session_disk_key = self._save_prefix_checkpoint(
                        state,
                        prompt_ids[:target_pre],
                        kind="session",
                        preferred_ram_slot=active_session_ram_slot,
                        save_disk=should_save_disk,
                        supersede_disk_key=active_session_disk_key,
                    )
                    if not self._cancel_event.is_set():
                        logits, st = self._forward_tokens_batch(
                            [prompt_ids[-1]], target_pre, state, compute_logits=True
                        )
                        prefill_npu_ms += st["npu_kernel_us"] / 1000.0
                        if total_prompt >= 64:
                            yield {
                                "type": "progress",
                                "processed": total_prompt,
                                "cache": cached_tokens,
                                "total": total_prompt,
                            }
                    else:
                        cancelled = True
            else:
                logits, st = self._forward_tokens_batch(prompt_ids, 0, state, compute_logits=True)
                prefill_npu_ms += st["npu_kernel_us"] / 1000.0

            prefill_ms = (time.perf_counter() - t_prefill0) * 1000.0

            generated_ids: list[int] = []
            prev_text = ""
            finish_reason = "cancelled" if cancelled else "length"
            t_decode0 = time.perf_counter()
            decode_npu_ms = 0.0
            pos = total_prompt

            if not cancelled:
                for step in range(effective_max_tokens):
                    if self._cancel_event.is_set():
                        finish_reason = "cancelled"
                        break
                    assert logits is not None
                    next_id = sample_next_token(
                        logits,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        frequency_penalty=frequency_penalty,
                        presence_penalty=presence_penalty,
                        recent_tokens=generated_ids,
                        rng=rng,
                    )
                    if next_id in tok.stop_token_ids:
                        finish_reason = "stop"
                        break
                    generated_ids.append(next_id)
                    full_text = tok.decode(
                        generated_ids,
                        skip_special=True,
                        keep_special=frozenset({"<tool_call>", "</tool_call>", "<think>", "</think>"}),
                    )
                    delta = full_text[len(prev_text):]
                    prev_text = full_text
                    yield {"type": "token", "step": step, "token_id": next_id, "text": delta}
                    if self._cancel_event.is_set():
                        finish_reason = "cancelled"
                        break
                    if step + 1 >= effective_max_tokens:
                        break
                    logits, st = self._forward_tokens_batch([next_id], pos, state, compute_logits=True)
                    decode_npu_ms += st["npu_kernel_us"] / 1000.0
                    pos += 1

            decode_ms = (time.perf_counter() - t_decode0) * 1000.0
            gen_count = len(generated_ids)
            yield {
                "type": "done",
                "finish_reason": finish_reason,
                "text": prev_text,
                "generated_ids": generated_ids,
                "usage": {
                    "prompt_tokens": total_prompt,
                    "completion_tokens": gen_count,
                    "total_tokens": total_prompt + gen_count,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                },
                "timings": {
                    "backend": f"generic_npu_{self._config.get('model_type', 'dense')}",
                    "prefill_ms": round(prefill_ms, 2),
                    "prefill_cached_tokens": cached_tokens,
                    "prefill_cache_source": cache_source,
                    "prefill_eval_tokens": max(0, total_prompt - cached_tokens),
                    "prefill_tok_per_s": round(max(1, total_prompt - cached_tokens) / max(prefill_ms / 1000.0, 1e-6), 3),
                    "prefill_npu_kernel_ms": round(prefill_npu_ms, 2),
                    "decode_ms": round(decode_ms, 2),
                    "decode_tok_per_s": round(gen_count / max(decode_ms / 1000.0, 1e-6), 3),
                    "decode_npu_kernel_ms": round(decode_npu_ms, 2),
                },
            }
