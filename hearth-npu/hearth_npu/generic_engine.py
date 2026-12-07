"""Generic AMD XDNA2 (AIE2P) NPU autoregressive engine for converted GGUF models.

Supports:
  - `qwen35`: Hybrid 3:1 Gated DeltaNet + Full GQA dense transformers (e.g. Qwen3.8-2B, Ternary-Bonsai-2-27B)
  - `dense_transformer`: Standard RMSNorm + RoPE GQA + SwiGLU dense transformers (Llama, Qwen2/3, Mistral, Gemma, Phi, Granite, etc.)

All 2D projection weights stored in `model.q4nx` (`Q8NX` 32x256 tiles) execute on
`/dev/accel/accel0` via `NpuGemmEngine.npu_q8nx_matvec` whenever dimensions align with
the AIE2P kernel tiles (e.g. K multiple of 2048, M multiple of 512), with transparent
vectorized fallback for narrow/unaligned projections.
"""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any, Iterator

import numpy as np
from ml_dtypes import bfloat16
from safetensors import safe_open

from hearth_npu.qwen4_engine import sample_next_token
from hearth_npu.runtime import NpuGemmEngine, dequant_flm_q8nx_matrix
from hearth_npu.tokenizer import Qwen4Tokenizer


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


def _apply_rope(x: np.ndarray, pos: int, rope_dim: int, theta: float) -> np.ndarray:
    """Apply rotary embeddings on the first `rope_dim` channels of `x` (`(n_heads, head_dim)`)."""
    out = x.copy()
    half = rope_dim // 2
    if half <= 0:
        return out
    freqs = 1.0 / (theta ** (np.arange(0, rope_dim, 2, dtype=np.float32) / float(rope_dim)))
    angles = float(pos) * freqs
    c = np.cos(angles)[None, :]
    s = np.sin(angles)[None, :]
    x0 = out[:, :half]
    x1 = out[:, half:rope_dim]
    out[:, :half] = x0 * c - x1 * s
    out[:, half:rope_dim] = x0 * s + x1 * c
    return out


class GenericNpuEngine:
    """Autoregressive XDNA2 NPU inference engine for `qwen35` and `dense_transformer` Q4NX models."""

    def __init__(self, npu_engine: NpuGemmEngine, *, model_dir: Path | str):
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
        self._weights_cache_bytes: int = 0
        self._weights_cache_limit_bytes: int = 4 * 1024 * 1024 * 1024  # 4 GiB RAM cap; larger models stream from mmap
        self._true_shapes: dict[str, list[int]] = {}
        self._available_keys: set[str] = set()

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
                self._weights_cache_bytes = 0
                # Warm the XRT NPU pool so first token runs immediately on AIE2P.
                try:
                    self.npu.ensure_pool()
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
        """Signal any active generation on this runner to stop cleanly at the next step."""
        self._cancel_event.set()

    def close(self) -> None:
        self._cancel_event.set()
        with self._lock:
            self._sf = None
            self._weights_cache.clear()
            self._weights_cache_bytes = 0
            self._available_keys.clear()
            self._loaded_context_length = None

    def _get_tensor(self, key: str) -> np.ndarray:
        cached = self._weights_cache.get(key)
        if cached is not None:
            return cached
        assert self._sf is not None
        arr = np.ascontiguousarray(self._sf.get_tensor(key))
        # Cache small models / 1D norms in RAM up to 4 GiB; larger models stream cleanly from safetensors mmap.
        if (
            key not in ("model.embed_tokens.weight", "lm_head.weight")
            and self._weights_cache_bytes + arr.nbytes <= self._weights_cache_limit_bytes
        ):
            self._weights_cache[key] = arr
            self._weights_cache_bytes += arr.nbytes
        return arr

    def _linear(self, x_f32: np.ndarray, key: str, stats_acc: dict[str, float]) -> np.ndarray:
        w = self._get_tensor(key)
        true_shape = self._true_shapes.get(key)
        out_dim = int(true_shape[0]) if true_shape else None
        if w.ndim == 3 and w.shape[2] == 8704:
            rb, kc, _ = w.shape
            k_pad = kc * 256
            if x_f32.shape[0] < k_pad:
                x_pad = np.pad(x_f32, (0, k_pad - x_f32.shape[0]))
            else:
                x_pad = x_f32[:k_pad]
            # Dispatch onto AMD XDNA2 AIE2P NPU (`q8nx_gemv_8col`, 8 cols = K=2048 chunks)
            if self.npu._pool is not None and kc >= 8:
                rem_rb = rb % 16
                rb_pad = rb + (16 - rem_rb if rem_rb else 0)
                y_acc = np.zeros((rb_pad * 32,), dtype=np.float32)
                full_kc = (kc // 8) * 8
                for c0 in range(0, full_kc, 8):
                    w_chunk = np.ascontiguousarray(w[:, c0 : c0 + 8, :])
                    if rem_rb:
                        w_chunk = np.pad(w_chunk, ((0, 16 - rem_rb), (0, 0), (0, 0)), mode="constant", constant_values=0)
                    yc, st = self.npu.npu_q8nx_matvec(x_pad[c0 * 256 : (c0 + 8) * 256].astype(bfloat16), w_chunk)
                    y_acc += yc.astype(np.float32)
                    stats_acc["npu_kernel_us"] += float(st["kernel_us"])
                    stats_acc["npu_total_us"] += float(st["total_us"])
                    stats_acc["npu_dispatches"] += float(st["dispatches"])
                if full_kc < kc:
                    rem_kc = kc - full_kc
                    w_tail = np.pad(
                        w[:, full_kc:kc, :],
                        ((0, 16 - rem_rb if rem_rb else 0), (0, 8 - rem_kc), (0, 0)),
                        mode="constant",
                        constant_values=0,
                    )
                    x_tail = np.pad(x_pad[full_kc * 256 : kc * 256], (0, (8 - rem_kc) * 256))
                    yc, st = self.npu.npu_q8nx_matvec(x_tail.astype(bfloat16), np.ascontiguousarray(w_tail))
                    y_acc += yc.astype(np.float32)
                    stats_acc["npu_kernel_us"] += float(st["kernel_us"])
                    stats_acc["npu_total_us"] += float(st["total_us"])
                    stats_acc["npu_dispatches"] += float(st["dispatches"])
                y = y_acc
            else:
                w_f32 = dequant_flm_q8nx_matrix(w)
                y = w_f32 @ x_pad
            return y[:out_dim] if out_dim is not None else y
        # Plain F32 weight
        return w.astype(np.float32) @ x_f32

    def _step_qwen35_layer(
        self,
        layer: int,
        x: np.ndarray,
        pos: int,
        state: dict[str, Any],
        stats_acc: dict[str, float],
    ) -> np.ndarray:
        cfg = self._config
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        p = f"model.layers.{layer}"
        interval = int(cfg.get("full_attention_interval", 4))
        is_full_attn = ((layer + 1) % interval) == 0

        xn = _rms_norm(x, self._get_tensor(f"{p}.attn_norm.weight").astype(np.float32), eps)

        if not is_full_attn:
            # Gated DeltaNet linear attention layer
            qkv = self._linear(xn, f"{p}.attn_qkv.weight", stats_acc)
            z = self._linear(xn, f"{p}.attn_gate.weight", stats_acc)
            conv_w = self._get_tensor(f"{p}.ssm_conv1d.weight").astype(np.float32)  # (K, D) or (D, K)
            conv_k = int(cfg.get("linear_conv_kernel_dim", 4))
            if conv_w.shape[0] != conv_k and conv_w.shape[1] == conv_k:
                conv_w = conv_w.T  # -> (conv_k, qkv_dim)
            buf = state["conv"][layer]
            buf[:-1] = buf[1:]
            buf[-1] = qkv
            qkv_conv = _silu(np.sum(buf * conv_w, axis=0))

            n_kh = int(cfg.get("linear_num_key_heads", 16))
            k_dim = int(cfg.get("linear_key_head_dim", 128))
            n_vh = int(cfg.get("linear_num_value_heads", 16))
            v_dim = int(cfg.get("linear_value_head_dim", 128))
            qk_size = n_kh * k_dim
            q = qkv_conv[0:qk_size].reshape(n_kh, k_dim)
            k = qkv_conv[qk_size : 2 * qk_size].reshape(n_kh, k_dim)
            v = qkv_conv[2 * qk_size : 2 * qk_size + n_vh * v_dim].reshape(n_vh, v_dim)

            q = _l2_norm_rows(q) * (1.0 / np.sqrt(float(k_dim)))
            k = _l2_norm_rows(k)
            if n_vh > n_kh and (n_vh % n_kh) == 0:
                rep = n_vh // n_kh
                q = np.repeat(q, rep, axis=0)
                k = np.repeat(k, rep, axis=0)

            alpha_raw = self._linear(xn, f"{p}.ssm_alpha.weight", stats_acc)
            beta_raw = self._linear(xn, f"{p}.ssm_beta.weight", stats_acc)
            ssm_a = self._get_tensor(f"{p}.ssm_a").astype(np.float32)
            dt_bias = self._get_tensor(f"{p}.ssm_dt.bias").astype(np.float32)
            decay = np.exp(ssm_a * _softplus(alpha_raw + dt_bias))  # (n_vh,)
            beta = _sigmoid(beta_raw)  # (n_vh,)

            S = state["ssm"][layer]  # (n_vh, k_dim, v_dim)
            S *= decay[:, None, None]
            v_pred = np.einsum("hkv,hk->hv", S, k)
            delta = (v - v_pred) * beta[:, None]
            S += k[:, :, None] * delta[:, None, :]
            y_heads = np.einsum("hkv,hk->hv", S, q)

            ssm_norm_w = self._get_tensor(f"{p}.ssm_norm.weight").astype(np.float32)
            y_heads = _rms_norm(y_heads, ssm_norm_w, eps)
            z_heads = z.reshape(n_vh, v_dim)
            y_gated = (y_heads * _silu(z_heads)).reshape(-1)
            attn_out = self._linear(y_gated, f"{p}.ssm_out.weight", stats_acc)
        else:
            # Full GQA attention layer with Q/K RMSNorm + partial RoPE + Q-gate
            n_heads = int(cfg["num_attention_heads"])
            n_kv = int(cfg["num_key_value_heads"])
            head_dim = int(cfg["head_dim"])
            rope_dim = int(cfg.get("rope_dim", 64))
            rope_theta = float(cfg.get("rope_theta", 10000000.0))

            q_proj = self._linear(xn, f"{p}.attn_q.weight", stats_acc)
            k_proj = self._linear(xn, f"{p}.attn_k.weight", stats_acc)
            v_proj = self._linear(xn, f"{p}.attn_v.weight", stats_acc)

            has_q_gate = q_proj.shape[0] == (2 * n_heads * head_dim)
            if has_q_gate:
                qg = q_proj.reshape(n_heads, 2, head_dim)
                q = qg[:, 0, :]
                q_gate = qg[:, 1, :]
            else:
                q = q_proj.reshape(n_heads, head_dim)
                q_gate = None
            k = k_proj.reshape(n_kv, head_dim)
            v = v_proj.reshape(n_kv, head_dim)

            if f"{p}.attn_q_norm.weight" in self._available_keys:
                q = _rms_norm(q, self._get_tensor(f"{p}.attn_q_norm.weight").astype(np.float32), eps)
            if f"{p}.attn_k_norm.weight" in self._available_keys:
                k = _rms_norm(k, self._get_tensor(f"{p}.attn_k_norm.weight").astype(np.float32), eps)

            q = _apply_rope(q, pos, rope_dim, rope_theta)
            k = _apply_rope(k, pos, rope_dim, rope_theta)

            kv = state["kv"][layer]
            kv["k"].append(k)
            kv["v"].append(v)
            K = np.stack(kv["k"], axis=0)  # (T, n_kv, head_dim)
            V = np.stack(kv["v"], axis=0)

            rep = n_heads // max(1, n_kv)
            scale = 1.0 / np.sqrt(float(head_dim))
            out_heads = np.empty((n_heads, head_dim), dtype=np.float32)
            for h in range(n_heads):
                kh = h // rep
                scores = (K[:, kh, :] @ q[h]) * scale
                scores -= np.max(scores)
                probs = np.exp(scores)
                probs /= np.sum(probs) + 1e-12
                out_heads[h] = probs @ V[:, kh, :]
            if q_gate is not None:
                out_heads = out_heads * _sigmoid(q_gate)
            attn_out = self._linear(out_heads.reshape(-1), f"{p}.attn_output.weight", stats_acc)

        x = x + attn_out
        norm_key = f"{p}.post_attention_norm.weight" if f"{p}.post_attention_norm.weight" in self._available_keys else f"{p}.ffn_norm.weight"
        xf = _rms_norm(x, self._get_tensor(norm_key).astype(np.float32), eps)
        gate = self._linear(xf, f"{p}.ffn_gate.weight", stats_acc)
        up = self._linear(xf, f"{p}.ffn_up.weight", stats_acc)
        down = self._linear(_silu(gate) * up, f"{p}.ffn_down.weight", stats_acc)
        return x + down

    def _step_dense_layer(
        self,
        layer: int,
        x: np.ndarray,
        pos: int,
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

        xn = _rms_norm(x, self._get_tensor(f"{p}.attn_norm.weight").astype(np.float32), eps)
        q = self._linear(xn, f"{p}.attn_q.weight", stats_acc)
        k = self._linear(xn, f"{p}.attn_k.weight", stats_acc)
        v = self._linear(xn, f"{p}.attn_v.weight", stats_acc)
        if f"{p}.attn_q.bias" in self._available_keys:
            q = q + self._get_tensor(f"{p}.attn_q.bias").astype(np.float32)
        if f"{p}.attn_k.bias" in self._available_keys:
            k = k + self._get_tensor(f"{p}.attn_k.bias").astype(np.float32)
        if f"{p}.attn_v.bias" in self._available_keys:
            v = v + self._get_tensor(f"{p}.attn_v.bias").astype(np.float32)

        q = q.reshape(n_heads, head_dim)
        k = k.reshape(n_kv, head_dim)
        v = v.reshape(n_kv, head_dim)
        if f"{p}.attn_q_norm.weight" in self._available_keys:
            q = _rms_norm(q, self._get_tensor(f"{p}.attn_q_norm.weight").astype(np.float32), eps)
        if f"{p}.attn_k_norm.weight" in self._available_keys:
            k = _rms_norm(k, self._get_tensor(f"{p}.attn_k_norm.weight").astype(np.float32), eps)

        q = _apply_rope(q, pos, rope_dim, rope_theta)
        k = _apply_rope(k, pos, rope_dim, rope_theta)

        kv = state["kv"][layer]
        kv["k"].append(k)
        kv["v"].append(v)
        K = np.stack(kv["k"], axis=0)
        V = np.stack(kv["v"], axis=0)
        rep = n_heads // max(1, n_kv)
        scale = 1.0 / np.sqrt(float(head_dim))
        out_heads = np.empty((n_heads, head_dim), dtype=np.float32)
        for h in range(n_heads):
            kh = h // rep
            scores = (K[:, kh, :] @ q[h]) * scale
            scores -= np.max(scores)
            probs = np.exp(scores)
            probs /= np.sum(probs) + 1e-12
            out_heads[h] = probs @ V[:, kh, :]
        attn_out = self._linear(out_heads.reshape(-1), f"{p}.attn_output.weight", stats_acc)
        x = x + attn_out

        norm_key = f"{p}.ffn_norm.weight" if f"{p}.ffn_norm.weight" in self._available_keys else f"{p}.post_attention_norm.weight"
        xf = _rms_norm(x, self._get_tensor(norm_key).astype(np.float32), eps)
        gate = self._linear(xf, f"{p}.ffn_gate.weight", stats_acc)
        up = self._linear(xf, f"{p}.ffn_up.weight", stats_acc)
        down = self._linear(_silu(gate) * up, f"{p}.ffn_down.weight", stats_acc)
        return x + down

    def _new_state(self) -> dict[str, Any]:
        cfg = self._config
        n_layers = int(cfg["num_hidden_layers"])
        model_type = cfg.get("model_type", "dense_transformer")
        kv = {l: {"k": [], "v": []} for l in range(n_layers)}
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

    def _forward_token(self, token_id: int, pos: int, state: dict[str, Any], *, compute_logits: bool) -> tuple[np.ndarray | None, dict[str, float]]:
        assert self._sf is not None
        cfg = self._config
        emb_sl = self._sf.get_slice("model.embed_tokens.weight")
        tid = int(token_id) % emb_sl.get_shape()[0]
        x = emb_sl[tid, :].astype(np.float32)
        stats_acc = {"npu_kernel_us": 0.0, "npu_total_us": 0.0, "npu_dispatches": 0.0}
        n_layers = int(cfg["num_hidden_layers"])
        is_qwen35 = cfg.get("model_type") == "qwen35"
        for l in range(n_layers):
            if is_qwen35:
                x = self._step_qwen35_layer(l, x, pos, state, stats_acc)
            else:
                x = self._step_dense_layer(l, x, pos, state, stats_acc)
        logits = None
        if compute_logits:
            eps = float(cfg.get("rms_norm_eps", 1e-6))
            x = _rms_norm(x, self._get_tensor("model.norm.weight").astype(np.float32), eps)
            logits = self._linear(x, "lm_head.weight", stats_acc)
        return logits, stats_acc

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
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
            state = self._new_state()
            rng = np.random.default_rng(seed)

            t_prefill0 = time.perf_counter()
            prefill_npu_ms = 0.0
            logits = None
            cancelled = False
            for idx, tid in enumerate(prompt_ids):
                if self._cancel_event.is_set():
                    cancelled = True
                    break
                logits, st = self._forward_token(tid, idx, state, compute_logits=(idx == len(prompt_ids) - 1))
                prefill_npu_ms += st["npu_kernel_us"] / 1000.0
            prefill_ms = (time.perf_counter() - t_prefill0) * 1000.0

            generated_ids: list[int] = []
            prev_text = ""
            finish_reason = "cancelled" if cancelled else "length"
            t_decode0 = time.perf_counter()
            decode_npu_ms = 0.0
            pos = len(prompt_ids)

            if not cancelled:
                for step in range(effective_max_tokens):
                    if self._cancel_event.is_set():
                        finish_reason = "cancelled"
                        break
                    assert logits is not None
                    next_id = sample_next_token(logits, temperature=temperature, top_k=top_k, top_p=top_p, rng=rng)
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
                    logits, st = self._forward_token(next_id, pos, state, compute_logits=True)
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
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": gen_count,
                    "total_tokens": len(prompt_ids) + gen_count,
                },
                "timings": {
                    "backend": f"generic_npu_{self._config.get('model_type', 'dense')}",
                    "prefill_ms": round(prefill_ms, 2),
                    "prefill_tok_per_s": round(len(prompt_ids) / max(prefill_ms / 1000.0, 1e-6), 3),
                    "prefill_npu_kernel_ms": round(prefill_npu_ms, 2),
                    "decode_ms": round(decode_ms, 2),
                    "decode_tok_per_s": round(gen_count / max(decode_ms / 1000.0, 1e-6), 3),
                    "decode_npu_kernel_ms": round(decode_npu_ms, 2),
                },
            }
