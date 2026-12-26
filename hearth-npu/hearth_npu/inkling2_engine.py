"""Inkling-2 (`inkling2` / `inkling2_loop`) engine for Hearth-NPU.

Implements the exact looped MoE + Attention-Residuals + ShortConv + Relative-Position
Bias + SiTU architecture from `llama.cpp` (`inkling2.cpp` / `inkling2-loop.cpp`):
  - Zero-copy `_MmapSafetensors` weights (`model.q4nx`)
  - C++ AVX-512 VNNI Q8NX GEMM (`hearth_q8nx_gemm_f32`) for dense projections & `lm_head`
  - On-the-fly NVFP4 / Q5_K dequantization for ONLY the active top-K MoE experts per token
  - Native Jinja chat template rendering & streaming SSE output
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from hearth_npu.generic_engine import _MmapSafetensors, _kv_append, _rms_norm, _sigmoid
from hearth_npu.gguf_direct import DirectGgufStore, inspect_gguf_model
from hearth_npu.qwen4_engine import sample_next_token
from hearth_npu.runtime import NpuGemmEngine
from hearth_npu.tokenizer import Qwen4Tokenizer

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


def _dequant_expert_2d(raw_u8: np.ndarray, out_dim: int, in_dim: int, ggml_type: int) -> np.ndarray:
    """Dequantize a single MoE expert `(out_dim, row_bytes)` U8 slice to `(out_dim, in_dim)` F32."""
    nelems = out_dim * in_dim
    if ggml_type == 40:  # NVFP4: 64 elems / 36 bytes
        nb = nelems // 64
        b = raw_u8.reshape(nb, 36)
        d = _UE4M3_LUT[b[:, 0:4]]  # (nb, 4)
        qs = b[:, 4:36].reshape(nb, 4, 8)
        out = np.empty((nb, 4, 16), dtype=np.float32)
        out[:, :, :8] = _FP4_KVALUES[qs & 0x0F] * d[:, :, None]
        out[:, :, 8:] = _FP4_KVALUES[qs >> 4] * d[:, :, None]
        return out.reshape(out_dim, in_dim)
    if ggml_type == 13:  # Q5_K: 256 elems / 176 bytes
        nb = nelems // 256
        b = raw_u8.reshape(nb, 176)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        dmin = b[:, 2:4].copy().view("<f2").astype(np.float32)
        sc = b[:, 4:16]
        qh = b[:, 16:48]
        qs = b[:, 48:176]
        scales = np.empty((nb, 8), dtype=np.float32)
        mins = np.empty((nb, 8), dtype=np.float32)
        for j in range(4):
            scales[:, j] = sc[:, j] & 63
            mins[:, j] = sc[:, j + 4] & 63
        for j in range(4, 8):
            scales[:, j] = (sc[:, j + 4] & 0x0F) | ((sc[:, j - 4] >> 6) << 4)
            mins[:, j] = (sc[:, j + 4] >> 4) | ((sc[:, j] >> 6) << 4)
        scales *= d
        mins *= dmin
        out = np.empty((nb, 8, 32), dtype=np.float32)
        u1, u2 = 1, 2
        for j in range(4):
            q_chunk = qs[:, j * 32 : (j + 1) * 32]
            h1 = np.where((qh & u1) != 0, 16.0, 0.0).astype(np.float32)
            h2 = np.where((qh & u2) != 0, 16.0, 0.0).astype(np.float32)
            out[:, j * 2, :] = ((q_chunk & 0x0F).astype(np.float32) + h1) * scales[:, j * 2 : j * 2 + 1] - mins[:, j * 2 : j * 2 + 1]
            out[:, j * 2 + 1, :] = ((q_chunk >> 4).astype(np.float32) + h2) * scales[:, j * 2 + 1 : j * 2 + 2] - mins[:, j * 2 + 1 : j * 2 + 2]
            u1 <<= 2
            u2 <<= 2
        return out.reshape(out_dim, in_dim)
    if ggml_type == 8:  # Q8_0: 32 elems / 34 bytes
        nb = nelems // 32
        b = raw_u8.reshape(nb, 34)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        q = b[:, 2:34].view(np.int8).astype(np.float32)
        return (q * d).reshape(out_dim, in_dim)
    raise ValueError(f"Unsupported Inkling-2 expert GGML type: {ggml_type}")


def _l2_clip(x: np.ndarray, scale: np.ndarray | None, threshold: float) -> np.ndarray:
    if scale is not None:
        x = x * scale
    norm = np.sqrt(np.sum(x * x, axis=-1, keepdims=True))
    denom = np.maximum(norm, np.float32(threshold))
    return x * (np.float32(threshold) / denom)


class Inkling2NpuEngine:
    """Autoregressive Hearth-NPU engine for `inkling2` / `inkling2_loop` models
    (loads both direct `.gguf` files and pre-converted `.q4nx` packages)."""

    def __init__(
        self,
        npu_engine: NpuGemmEngine,
        *,
        model_dir: Path | str | None = None,
        gguf_path: Path | str | None = None,
    ):
        self.npu = npu_engine
        self.gguf_path: Path | None = Path(gguf_path).expanduser().resolve() if gguf_path is not None else None
        if self.gguf_path is not None:
            self.model_dir = Path(model_dir) if model_dir is not None else self.gguf_path.parent
        else:
            assert model_dir is not None, "Either model_dir or gguf_path must be provided"
            self.model_dir = Path(model_dir)
        self.q4nx_path = self.model_dir / "model.q4nx"
        self.cfg_path = self.model_dir / "config.json"
        self.tok_path = self.model_dir / "tokenizer.json"
        self._lock = threading.RLock()
        self._cancel_event = threading.Event()
        self._config: dict[str, Any] = {}
        self._tokenizer: Qwen4Tokenizer | None = None
        self._sf: Any = None
        self._loaded_context_length: int | None = None
        self._available_keys: set[str] = set()
        self._true_shapes: dict[str, list[int]] = {}
        self._expert_types: dict[str, int] = {}
        self._gpu_ctx: ctypes.c_void_p | None = None
        self._gpu_logits_buf: np.ndarray | None = None
        self._gpu_vocab_unpadded: int = 0

    @property
    def is_ready(self) -> bool:
        if self.gguf_path is not None:
            return self.gguf_path.is_file()
        return self.q4nx_path.is_file() and self.cfg_path.is_file() and self.tok_path.is_file()

    @property
    def is_loaded(self) -> bool:
        return self._sf is not None

    def _read_config_meta(self) -> dict[str, Any]:
        if not self._config:
            if self.gguf_path is not None:
                info = inspect_gguf_model(self.gguf_path) or {}
                self._config = {
                    "model_type": "inkling2_loop",
                    "source_architecture": info.get("source_architecture") or "inkling2_loop",
                    "max_position_embeddings": info.get("max_context_length"),
                    "recommended_context_length": info.get("recommended_context_length"),
                }
            elif self.cfg_path.is_file():
                try:
                    self._config = json.loads(self.cfg_path.read_text(encoding="utf-8"))
                except ValueError:
                    self._config = {}
        return self._config

    @property
    def max_context_length(self) -> int:
        cfg = self._read_config_meta()
        raw = cfg.get("max_position_embeddings") or cfg.get("max_context_length")
        return int(raw) if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 512 else 65536

    @property
    def recommended_context_length(self) -> int:
        cfg = self._read_config_meta()
        raw = cfg.get("recommended_context_length")
        rec = int(raw) if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 512 else 65536
        return min(rec, self.max_context_length)

    @property
    def loaded_context_length(self) -> int | None:
        return self._loaded_context_length if self.is_loaded else None

    def load(self, *, context_length: int | None = None) -> dict[str, Any]:
        with self._lock:
            t0 = time.perf_counter()
            cfg = self._read_config_meta()
            max_ctx = self.max_context_length
            target_ctx = int(context_length) if context_length is not None else self.recommended_context_length
            target_ctx = max(512, min(target_ctx, max_ctx))
            if self._sf is None:
                if self.gguf_path is not None:
                    store = DirectGgufStore(self.gguf_path, target_arch="inkling2_loop")
                    self._sf = store
                    self._config = store.config
                    self._true_shapes = store.true_shapes
                    self._expert_types = {k: int(v) for k, v in store.expert_ggml_types.items()}
                    if self._tokenizer is None:
                        self._tokenizer = Qwen4Tokenizer(store.tokenizer_data)
                else:
                    if self._tokenizer is None:
                        self._tokenizer = Qwen4Tokenizer(self.tok_path)
                    self._sf = _MmapSafetensors(self.q4nx_path)
                    self._true_shapes = cfg.get("true_shapes") or {}
                    self._expert_types = {k: int(v) for k, v in (cfg.get("expert_ggml_types") or {}).items()}
                self._available_keys = set(self._sf.keys())
            elif self._tokenizer is None and self.gguf_path is None:
                self._tokenizer = Qwen4Tokenizer(self.tok_path)
            self._loaded_context_length = target_ctx
            if os.environ.get("HEARTH_NPU_GPU_DECODE", "1") != "0":
                self._init_gpu_runner(min(target_ctx, 32768))
            return {
                "loaded": True,
                "backend": "inkling2_vulkan_gpu" if self._gpu_ctx else "inkling2_loop_npu",
                "load_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "loaded_context_length": target_ctx,
                "max_context_length": max_ctx,
            }

    def _init_gpu_runner(self, max_ctx: int) -> None:
        lib = self.npu._lib
        if lib is None or not hasattr(lib, "hearth_inkling2_create"):
            return
        if self._gpu_ctx is not None:
            lib.hearth_inkling2_destroy(self._gpu_ctx)
            self._gpu_ctx = None
        cfg = self._config
        n_phys = int(cfg["num_hidden_layers"])
        swa_arr = (ctypes.c_int * n_phys)(*[1 if b else 0 for b in cfg["sliding_window_pattern"]])

        lib.hearth_inkling2_create.restype = ctypes.c_void_p
        lib.hearth_inkling2_create.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.hearth_inkling2_destroy.argtypes = [ctypes.c_void_p]
        lib.hearth_inkling2_destroy.restype = None
        lib.hearth_inkling2_set_global_weights.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ]
        lib.hearth_inkling2_set_global_weights.restype = ctypes.c_int
        lib.hearth_inkling2_set_layer_weights.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int,
        ]
        lib.hearth_inkling2_set_layer_weights.restype = ctypes.c_int
        lib.hearth_inkling2_finalize.argtypes = [ctypes.c_void_p]
        lib.hearth_inkling2_finalize.restype = ctypes.c_int
        lib.hearth_inkling2_reset_state.argtypes = [ctypes.c_void_p]
        lib.hearth_inkling2_reset_state.restype = None
        lib.hearth_inkling2_step.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.hearth_inkling2_step.restype = ctypes.c_int
        lib.hearth_inkling2_step_topk.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.hearth_inkling2_step_topk.restype = ctypes.c_int

        vocab_unpadded = int(cfg.get("vocab_size_unpadded") or cfg["vocab_size"])
        vocab_size = vocab_unpadded
        ctx = lib.hearth_inkling2_create(
            int(cfg["hidden_size"]), n_phys, int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"]),
            int(cfg["head_dim"]), vocab_size, int(max_ctx), int(cfg.get("n_relative", 16)), int(cfg.get("n_relative_extent", 1024)),
            int(cfg.get("sliding_window", 1024)), int(cfg.get("shortconv_l_cache", 4)), int(cfg.get("attn_res_block_size", 6)),
            int(cfg.get("expert_count", 128)), int(cfg.get("expert_used_count", 8)), int(cfg.get("expert_feed_forward_length", 1152)),
            int(cfg.get("loop_start", 0)), int(cfg.get("loop_end", 0)), int(cfg.get("loop_count", 1)), int(cfg.get("loop_gate_rank", 64)),
            float(cfg.get("rms_norm_eps", 1e-6)), float(cfg.get("qk_clip", 22.6274166)), float(cfg.get("relative_clip", 8.0)),
            float(cfg.get("log_scale_floor", 8192.0)), float(cfg.get("log_scale_alpha", 0.1)),
            float(cfg.get("situ_beta", 4.0)), float(cfg.get("situ_linear_beta", 25.0)), float(cfg.get("expert_weights_scale", 8.0)),
            float(cfg.get("final_logit_softcapping", 30.0) or 0.0),
            swa_arr,
        )
        if not ctx:
            return

        def _f32(key: str) -> tuple[np.ndarray | None, int]:
            if key not in self._available_keys:
                return None, 0
            arr = np.ascontiguousarray(self._t(key), dtype=np.float32)
            return arr, int(arr.ctypes.data)

        def _conv_f32(key: str, n_ch: int, n_conv: int) -> tuple[np.ndarray, int]:
            w = np.asarray(self._t(key), dtype=np.float32)
            if w.shape != (n_ch, n_conv):
                w = w.T
            arr = np.ascontiguousarray(w, dtype=np.float32)
            return arr, int(arr.ctypes.data)

        def _q8(key: str) -> tuple[np.ndarray, int, int, int]:
            w = np.ascontiguousarray(self._t(key))
            return w, int(w.ctypes.data), int(w.shape[0]), int(w.shape[1])

        try:
            en_a, en_p = _f32("model.embed_norm.weight")
            or_a, or_p = _f32("model.output_res_query.weight")
            fn_a, fn_p = _f32("model.norm.weight")
            lm_a, lm_p, lm_rb, lm_kc = _q8("lm_head.weight")
            if lib.hearth_inkling2_set_global_weights(ctx, en_p, or_p, fn_p, lm_p, lm_rb, lm_kc) != 0:
                raise RuntimeError("set_global_weights failed")

            n_ch_e = int(cfg["hidden_size"])
            n_ch_k = int(cfg["num_key_value_heads"]) * int(cfg["head_dim"])
            n_conv = int(cfg.get("shortconv_l_cache", 4))

            for ip in range(n_phys):
                p = f"model.layers.{ip}"
                keep: list[Any] = []
                aq = _q8(f"{p}.attn_q.weight"); keep.append(aq[0])
                ak = _q8(f"{p}.attn_k.weight"); keep.append(ak[0])
                av = _q8(f"{p}.attn_v.weight"); keep.append(av[0])
                ar = _q8(f"{p}.attn_rel.weight"); keep.append(ar[0])
                ag = _q8(f"{p}.attn_gate.weight"); keep.append(ag[0])
                ao = _q8(f"{p}.attn_output.weight"); keep.append(ao[0])

                arq_a, arq_p = _f32(f"{p}.attn_res_query.weight"); keep.append(arq_a)
                arq_rows = (1 if arq_a.ndim == 1 else int(arq_a.shape[0])) if arq_a is not None else 0
                an_a, an_p = _f32(f"{p}.attn_norm.weight"); keep.append(an_a)
                aqn_a, aqn_p = _f32(f"{p}.attn_q_inp_norm.weight"); keep.append(aqn_a)
                akn_a, akn_p = _f32(f"{p}.attn_k_inp_norm.weight"); keep.append(akn_a)
                avn_a, avn_p = _f32(f"{p}.attn_v_inp_norm.weight"); keep.append(avn_a)

                kc_a, kc_p = _conv_f32(f"{p}.attn_k_conv.weight", n_ch_k, n_conv); keep.append(kc_a)
                vc_a, vc_p = _conv_f32(f"{p}.attn_v_conv.weight", n_ch_k, n_conv); keep.append(vc_a)
                kcp_a, kcp_p = _f32(f"{p}.attn_k_conv_proj.weight"); keep.append(kcp_a)
                vcp_a, vcp_p = _f32(f"{p}.attn_v_conv_proj.weight"); keep.append(vcp_a)
                qc_a, qc_p = _f32(f"{p}.attn_q_clip.weight"); keep.append(qc_a)
                rc_a, rc_p = _f32(f"{p}.attn_rel_clip.weight"); keep.append(rc_a)
                sp_a, sp_p = _f32(f"{p}.attn_sink_proj.weight"); keep.append(sp_a)
                rb_a, rb_p = _f32(f"{p}.attn_rel_bias.weight"); keep.append(rb_a)
                apc_a, apc_p = _conv_f32(f"{p}.attn_post_conv.weight", n_ch_e, n_conv); keep.append(apc_a)

                frq_a, frq_p = _f32(f"{p}.ffn_res_query.weight"); keep.append(frq_a)
                fnm_a, fnm_p = _f32(f"{p}.ffn_norm.weight"); keep.append(fnm_a)
                fgi_a, fgi_p = _f32(f"{p}.ffn_gate_inp.weight"); keep.append(fgi_a)
                epb_a, epb_p = _f32(f"{p}.exp_probs_b.bias"); keep.append(epb_a)

                gu_k = f"{p}.ffn_gate_up_exps.weight"
                dn_k = f"{p}.ffn_down_exps.weight"
                gu_raw = np.ascontiguousarray(self._t(gu_k)); keep.append(gu_raw)
                dn_raw = np.ascontiguousarray(self._t(dn_k)); keep.append(dn_raw)
                gus_a, gus_p = _f32(f"{p}.ffn_gate_up_exps.scale"); keep.append(gus_a)
                dns_a, dns_p = _f32(f"{p}.ffn_down_exps.scale"); keep.append(dns_a)
                fpc_a, fpc_p = _conv_f32(f"{p}.ffn_post_conv.weight", n_ch_e, n_conv); keep.append(fpc_a)

                ctrl_ptrs: list[int] = []
                for cname in ("q", "k", "v", "ffn"):
                    cp = f"{p}.loop_{cname}_ctrl"
                    da, dp = _f32(f"{cp}_down.weight"); keep.append(da)
                    ga, gp = _f32(f"{cp}_gain.weight"); keep.append(ga)
                    fa, fp = _f32(f"{cp}_forget.weight"); keep.append(fa)
                    ctrl_ptrs.extend([dp, gp, fp])
                lmq_a, lmq_p = _f32(f"{p}.loop_msg_query.weight"); keep.append(lmq_a)
                lmq_rows = (1 if lmq_a.ndim == 1 else int(lmq_a.shape[0])) if lmq_a is not None else 0

                rc = lib.hearth_inkling2_set_layer_weights(
                    ctx, ip,
                    aq[1], aq[2], aq[3], ak[1], ak[2], ak[3], av[1], av[2], av[3],
                    ar[1], ar[2], ar[3], ag[1], ag[2], ag[3], ao[1], ao[2], ao[3],
                    arq_p, arq_rows, an_p, aqn_p, akn_p, avn_p,
                    kc_p, vc_p, kcp_p, vcp_p, qc_p, rc_p, sp_p, rb_p, apc_p,
                    frq_p, fnm_p, fgi_p, epb_p,
                    int(gu_raw.ctypes.data), int(self._expert_types[gu_k]), int(gu_raw.shape[-1]), gus_p,
                    int(dn_raw.ctypes.data), int(self._expert_types[dn_k]), int(dn_raw.shape[-1]), dns_p,
                    fpc_p,
                    *ctrl_ptrs, lmq_p, lmq_rows,
                )
                if rc != 0:
                    raise RuntimeError(f"set_layer_weights({ip}) failed")

            if lib.hearth_inkling2_finalize(ctx) != 0:
                raise RuntimeError("finalize failed")
            self._gpu_ctx = ctx
            self._gpu_logits_buf = np.empty((vocab_size,), dtype=np.float32)
            self._gpu_vocab_unpadded = int(cfg.get("vocab_size_unpadded") or vocab_size)
        except Exception:
            lib.hearth_inkling2_destroy(ctx)
            self._gpu_ctx = None

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def close(self) -> None:
        self._cancel_event.set()
        with self._lock:
            if self._gpu_ctx is not None and self.npu._lib is not None:
                self.npu._lib.hearth_inkling2_destroy(self._gpu_ctx)
                self._gpu_ctx = None
            sf = self._sf
            self._sf = None
            if sf is not None:
                sf.close()
            self._available_keys.clear()
            self._loaded_context_length = None

    def _t(self, key: str) -> np.ndarray:
        assert self._sf is not None
        return self._sf.get_tensor(key)

    def _linear(self, x_f32: np.ndarray, key: str) -> np.ndarray:
        w = self._t(key)
        true_shape = self._true_shapes.get(key)
        out_dim = int(true_shape[0]) if true_shape else None
        m = x_f32.shape[0]
        if w.ndim == 3 and w.shape[2] == 8704:
            rb, kc, _ = w.shape
            k_pad = kc * 256
            if x_f32.shape[1] < k_pad:
                x_pad = np.ascontiguousarray(np.pad(x_f32, ((0, 0), (0, k_pad - x_f32.shape[1]))), dtype=np.float32)
            else:
                x_pad = np.ascontiguousarray(x_f32[:, :k_pad], dtype=np.float32)
            lib = self.npu._lib
            if lib is not None and hasattr(lib, "hearth_q8nx_gemm_f32"):
                y_pad = np.empty((m, rb * 32), dtype=np.float32)
                rc = lib.hearth_q8nx_gemm_f32(
                    w.ctypes.data, int(rb), int(kc), x_pad.ctypes.data, int(k_pad), int(m), y_pad.ctypes.data, int(rb * 32)
                )
                if rc == 0:
                    return y_pad[:, :out_dim] if (out_dim is not None and out_dim < rb * 32) else y_pad
        return np.ascontiguousarray(x_f32, dtype=np.float32) @ np.ascontiguousarray(w, dtype=np.float32).T

    def _mix(self, blocks: list[np.ndarray], cur: np.ndarray, query: np.ndarray) -> np.ndarray:
        # states: [norm(b_{n-1}), ..., norm(b_0), norm(cur)] -> (M, S, E)
        n_embd = cur.shape[-1]
        normed = [_rms_norm(b, None, 1e-6) for b in reversed(blocks)] + [_rms_norm(cur, None, 1e-6)]
        states = np.stack(normed, axis=1)  # (M, S, E)
        q = query[None, :] if query.ndim == 1 else query  # (Q, E)
        scores = np.einsum("mse,qe->mqs", states, q) * np.float32(1.0 / math.sqrt(float(n_embd)))
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True) + 1e-12
        return np.einsum("mqs,mse->mqe", probs, states)  # (M, Q, E)

    def _control(self, cur: np.ndarray, message: np.ndarray, ip: int, ctrl_name: str) -> np.ndarray:
        p = f"model.layers.{ip}.loop_{ctrl_name}_ctrl"
        gate_in = np.concatenate([_rms_norm(cur, None, 1e-6), _rms_norm(message, None, 1e-6)], axis=-1)
        h = gate_in @ self._t(f"{p}_down.weight").T
        gain = np.tanh(h @ self._t(f"{p}_gain.weight").T)
        forget = np.tanh(h @ self._t(f"{p}_forget.weight").T)
        return (1.0 - forget) * cur + gain * message

    def _convolve(
        self,
        cur: np.ndarray,
        weight: np.ndarray,
        dynamic: np.ndarray | None,
        conv_buf: np.ndarray,
        n_conv: int,
    ) -> np.ndarray:
        m, n_ch = cur.shape
        x = np.concatenate([conv_buf, cur], axis=0)  # (n_conv - 1 + M, n_ch)
        conv_buf[:] = x[-(n_conv - 1) :]
        w = weight if weight.shape == (n_ch, n_conv) else weight.T
        out = np.zeros_like(cur)
        for lag in range(n_conv):
            out += x[lag : lag + m] * w[:, lag][None, :]
        if dynamic is not None:
            n_heads = dynamic.shape[1] // n_conv
            head_dim = n_ch // n_heads
            dyn = dynamic.reshape(m, n_heads, n_conv)
            for lag in range(n_conv):
                win = x[n_conv - 1 - lag : n_conv - 1 - lag + m].reshape(m, n_heads, head_dim)
                out += (win * dyn[:, :, lag : lag + 1]).reshape(m, n_ch)
        scale = np.float32(1.0 / math.sqrt(float((2 if dynamic is not None else 1) * n_conv + 1)))
        return (cur + out) * scale

    def _new_state(self) -> dict[str, Any]:
        cfg = self._config
        n_phys = int(cfg["num_hidden_layers"])
        core_start = int(cfg.get("loop_start", 0))
        core_end = int(cfg.get("loop_end", 0))
        n_passes = int(cfg.get("loop_count", 1))
        n_slots = n_phys + max(0, n_passes - 1) * max(0, core_end - core_start)
        n_conv = int(cfg.get("shortconv_l_cache", 4))
        n_embd = int(cfg["hidden_size"])
        head_dim = int(cfg["head_dim"])
        kv_counts = cfg.get("kv_head_counts") or [int(cfg["num_key_value_heads"])] * n_phys

        def _phys(il: int) -> int:
            return il if il < n_phys else core_start + (il - n_phys) % (core_end - core_start)

        kv = {il: {"k": None, "v": None, "len": 0} for il in range(n_slots)}
        conv = {}
        for il in range(n_slots):
            ip = _phys(il)
            k_gqa = int(kv_counts[ip]) * head_dim
            conv[il] = {
                "k": np.zeros((n_conv - 1, k_gqa), dtype=np.float32),
                "v": np.zeros((n_conv - 1, k_gqa), dtype=np.float32),
                "attn": np.zeros((n_conv - 1, n_embd), dtype=np.float32),
                "ffn": np.zeros((n_conv - 1, n_embd), dtype=np.float32),
            }
        return {"kv": kv, "conv": conv}

    def _run_layer(
        self,
        il: int,
        ip: int,
        cur: np.ndarray,
        blocks: list[np.ndarray],
        state: dict[str, Any],
        tau: np.ndarray,
        messages: np.ndarray | None = None,
    ) -> np.ndarray:
        cfg = self._config
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        p = f"model.layers.{ip}"
        is_swa = bool(cfg["sliding_window_pattern"][ip])
        n_head = int(cfg["head_counts"][ip])
        n_kv = int(cfg["kv_head_counts"][ip])
        head_dim = int(cfg["head_dim"])
        n_conv = int(cfg.get("shortconv_l_cache", 4))
        n_rel = int(cfg.get("n_relative", 16))
        qk_clip = float(cfg.get("qk_clip", 22.6274166))
        rel_clip = float(cfg.get("relative_clip", 8.0))
        swa_win = int(cfg.get("sliding_window", 1024))
        n_extent = swa_win if is_swa else int(cfg.get("n_relative_extent", 1024))
        m = cur.shape[0]

        inp_sa = cur
        inputs = [cur, cur, cur]
        if f"{p}.attn_res_query.weight" in self._available_keys:
            mixed = self._mix(blocks, cur, self._t(f"{p}.attn_res_query.weight"))
            for j in range(3):
                inputs[j] = mixed[:, 0 if is_swa else j, :]

        if messages is not None:
            for j, cname in enumerate(("q", "k", "v")):
                inputs[j] = self._control(inputs[j], messages[:, j, :], ip, cname)

        if is_swa and messages is not None:
            w_n = self._t(f"{p}.attn_norm.weight")
            inputs = [_rms_norm(inp, w_n, eps) for inp in inputs]
        elif is_swa:
            n0 = _rms_norm(inputs[0], self._t(f"{p}.attn_norm.weight"), eps)
            inputs = [n0, n0, n0]
        else:
            inputs[0] = _rms_norm(inputs[0], self._t(f"{p}.attn_q_inp_norm.weight"), eps)
            inputs[1] = _rms_norm(inputs[1], self._t(f"{p}.attn_k_inp_norm.weight"), eps)
            inputs[2] = _rms_norm(inputs[2], self._t(f"{p}.attn_v_inp_norm.weight"), eps)

        # Self-attention with ShortConv on K/V, L2 clipping, relative-position bias, and sink logit
        q = self._linear(inputs[0], f"{p}.attn_q.weight")
        k_raw = self._linear(inputs[1], f"{p}.attn_k.weight")
        v_raw = self._linear(inputs[2], f"{p}.attn_v.weight")
        k_dyn = None if is_swa else self._linear(inputs[1], f"{p}.attn_k_conv_proj.weight")
        v_dyn = None if is_swa else self._linear(inputs[2], f"{p}.attn_v_conv_proj.weight")
        k = self._convolve(k_raw, self._t(f"{p}.attn_k_conv.weight"), k_dyn, state["conv"][il]["k"], n_conv)
        v = self._convolve(v_raw, self._t(f"{p}.attn_v_conv.weight"), v_dyn, state["conv"][il]["v"], n_conv)
        r = self._linear(inputs[0], f"{p}.attn_rel.weight")

        q = _l2_clip(q.reshape(m, n_head, head_dim), self._t(f"{p}.attn_q_clip.weight")[None, :, :], qk_clip)
        k = _l2_clip(k.reshape(m, n_kv, head_dim), None, qk_clip)
        v = _rms_norm(v.reshape(m, n_kv, head_dim), None, eps)
        r = _l2_clip(r.reshape(m, n_head, n_rel), self._t(f"{p}.attn_rel_clip.weight")[None, :, :], rel_clip)
        if not is_swa:
            q = q * tau[:, None, None]
            r = r * tau[:, None, None]

        sinks = self._linear(inputs[0], f"{p}.attn_sink_proj.weight")  # (M, n_head)
        rel_bias_w = self._t(f"{p}.attn_rel_bias.weight")  # (n_extent, n_rel)
        rel_bias_pad = np.pad(rel_bias_w, ((0, 1), (0, 0)), mode="constant")  # (n_extent + 1, n_rel)
        bias_tbl = np.einsum("mhr,er->mhe", r, rel_bias_pad) - sinks[:, :, None]  # (M, n_head, n_extent + 1)

        kv_entry = state["kv"][il]
        t_base = int(kv_entry["len"])
        t_end = _kv_append(kv_entry, k, v)
        k_all = kv_entry["k"][:t_end]
        v_all = kv_entry["v"][:t_end]

        rep = n_head // max(1, n_kv)
        scale = np.float32(1.0 / math.sqrt(float(head_dim)))
        q_pos = np.arange(t_base, t_base + m, dtype=np.int32)[:, None]
        k_pos = np.arange(t_end, dtype=np.int32)[None, :]
        dist = q_pos - k_pos  # (M, T)
        invalid = dist < 0
        if is_swa:
            invalid = invalid | (dist >= swa_win)
        dist_idx = np.clip(dist, 0, n_extent)  # (M, T)

        out_heads = np.empty((m, n_head, head_dim), dtype=np.float32)
        for kh in range(n_kv):
            h0, h1 = kh * rep, (kh + 1) * rep
            q_grp = np.ascontiguousarray(q[:, h0:h1, :].transpose(1, 0, 2))  # (rep, M, D)
            scores = np.matmul(q_grp, k_all[:, kh, :].T) * scale  # (rep, M, T)
            # Gather relative bias: bias_tbl[:, h0:h1, :] -> (rep, M, n_extent+1)
            bt = bias_tbl[:, h0:h1, :].transpose(1, 0, 2)
            rel_b = np.take_along_axis(bt, dist_idx[None, :, :], axis=-1)
            scores = scores + rel_b
            scores[:, invalid] = -1e30
            # Softmax with zero sink logit: exp(s) / (1 + sum(exp(s)))
            max_s = np.maximum(np.max(scores, axis=-1, keepdims=True), np.float32(0.0))
            exp_s = np.exp(scores - max_s)
            denom = np.sum(exp_s, axis=-1, keepdims=True) + np.exp(-max_s)
            probs = exp_s / (denom + 1e-12)
            out_heads[:, h0:h1, :] = np.matmul(probs, v_all[:, kh, :]).transpose(1, 0, 2)

        attn_flat = out_heads.reshape(m, n_head * head_dim) * _sigmoid(self._linear(inputs[0], f"{p}.attn_gate.weight"))
        attn_out = self._convolve(
            self._linear(attn_flat, f"{p}.attn_output.weight"),
            self._t(f"{p}.attn_post_conv.weight"),
            None,
            state["conv"][il]["attn"],
            n_conv,
        )

        block_size = int(cfg.get("attn_res_block_size", 6))
        if ip % block_size == 0:
            blocks.append(inp_sa)
            ffn_inp = attn_out
        else:
            ffn_inp = inp_sa + attn_out

        # MoE FFN with SiTU activation and sigmoid router
        ffn_x = self._mix(blocks, ffn_inp, self._t(f"{p}.ffn_res_query.weight"))[:, 0, :]
        if messages is not None:
            ffn_x = self._control(ffn_x, messages[:, 3, :], ip, "ffn")
        ffn_x = _rms_norm(ffn_x, self._t(f"{p}.ffn_norm.weight"), eps)

        n_exp_used = int(cfg.get("expert_used_count", 8))
        exp_scale = float(cfg.get("expert_weights_scale", 8.0))
        situ_beta = np.float32(cfg.get("situ_beta", 4.0))
        situ_lb = np.float32(cfg.get("situ_linear_beta", 25.0))
        router_logits = ffn_x @ self._t(f"{p}.ffn_gate_inp.weight").T  # (M, n_exp)
        router_probs = _sigmoid(router_logits)
        sel_scores = router_probs + self._t(f"{p}.exp_probs_b.bias")[None, :] if f"{p}.exp_probs_b.bias" in self._available_keys else router_probs

        gu_key = f"{p}.ffn_gate_up_exps.weight"
        dn_key = f"{p}.ffn_down_exps.weight"
        gu_raw = self._t(gu_key)
        dn_raw = self._t(dn_key)
        gu_shape = self._true_shapes[gu_key]  # [n_exp, 2*n_ff, n_embd]
        dn_shape = self._true_shapes[dn_key]  # [n_exp, n_embd, n_ff]
        gu_type = self._expert_types[gu_key]
        dn_type = self._expert_types[dn_key]
        gu_sc = self._t(f"{p}.ffn_gate_up_exps.scale") if f"{p}.ffn_gate_up_exps.scale" in self._available_keys else None
        dn_sc = self._t(f"{p}.ffn_down_exps.scale") if f"{p}.ffn_down_exps.scale" in self._available_keys else None
        n_ff = dn_shape[2]

        # Group tokens by active expert to dequantize each needed expert once per chunk
        top_idx = np.argpartition(sel_scores, -n_exp_used, axis=-1)[:, -n_exp_used:]
        top_probs = np.take_along_axis(router_probs, top_idx, axis=-1)
        top_w = (top_probs / (np.sum(top_probs, axis=-1, keepdims=True) + 1e-20)) * np.float32(exp_scale)

        moe_out = np.zeros_like(ffn_x)
        exp_to_toks: dict[int, list[tuple[int, float]]] = {}
        for ti in range(m):
            for k_i in range(n_exp_used):
                eid = int(top_idx[ti, k_i])
                exp_to_toks.setdefault(eid, []).append((ti, float(top_w[ti, k_i])))

        lib = self.npu._lib
        has_cpp_nvfp4 = lib is not None and hasattr(lib, "hearth_nvfp4_gemm_f32")
        for eid, pairs in exp_to_toks.items():
            tok_indices = [ti for ti, _ in pairs]
            w_vals = np.array([wv for _, wv in pairs], dtype=np.float32)[:, None]
            x_e = np.ascontiguousarray(ffn_x[tok_indices], dtype=np.float32)
            ne_m = x_e.shape[0]
            sc_gu = float(gu_sc[eid]) if gu_sc is not None else 1.0
            if gu_type == 40 and has_cpp_nvfp4:
                gu = np.empty((ne_m, gu_shape[1]), dtype=np.float32)
                rc = lib.hearth_nvfp4_gemm_f32(gu_raw[eid].ctypes.data, int(gu_shape[1]), int(gu_shape[2]), x_e.ctypes.data, int(ne_m), ctypes.c_float(sc_gu), gu.ctypes.data)
                if rc != 0:
                    raise RuntimeError(f"hearth_nvfp4_gemm_f32 failed rc={rc}")
            else:
                w_gu = _dequant_expert_2d(gu_raw[eid], gu_shape[1], gu_shape[2], gu_type)
                if sc_gu != 1.0:
                    w_gu = w_gu * sc_gu
                gu = x_e @ w_gu.T
            gate = gu[:, :n_ff]
            up = gu[:, n_ff:]
            act = np.ascontiguousarray((situ_beta * np.tanh(gate / situ_beta) * _sigmoid(gate)) * (situ_lb * np.tanh(up / situ_lb)), dtype=np.float32)
            sc_dn = float(dn_sc[eid]) if dn_sc is not None else 1.0
            if dn_type == 40 and has_cpp_nvfp4:
                y_raw = np.empty((ne_m, dn_shape[1]), dtype=np.float32)
                rc = lib.hearth_nvfp4_gemm_f32(dn_raw[eid].ctypes.data, int(dn_shape[1]), int(dn_shape[2]), act.ctypes.data, int(ne_m), ctypes.c_float(sc_dn), y_raw.ctypes.data)
                if rc != 0:
                    raise RuntimeError(f"hearth_nvfp4_gemm_f32 failed rc={rc}")
                y_e = y_raw * w_vals
            else:
                w_dn = _dequant_expert_2d(dn_raw[eid], dn_shape[1], dn_shape[2], dn_type)
                if sc_dn != 1.0:
                    w_dn = w_dn * sc_dn
                y_e = (act @ w_dn.T) * w_vals
            for idx_i, ti in enumerate(tok_indices):
                moe_out[ti] += y_e[idx_i]

        ffn_out = self._convolve(moe_out, self._t(f"{p}.ffn_post_conv.weight"), None, state["conv"][il]["ffn"], n_conv)
        return ffn_inp + ffn_out

    def _forward_tokens(self, token_ids: list[int], start_pos: int, state: dict[str, Any], *, compute_logits: bool) -> np.ndarray | None:
        cfg = self._config
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        if hasattr(self._sf, "get_embedding_rows"):
            cur = self._sf.get_embedding_rows(token_ids)
        else:
            emb_tbl = self._t("model.embed_tokens.weight")
            vocab_n = emb_tbl.shape[0]
            m = len(token_ids)
            idx = np.fromiter((int(t) % vocab_n for t in token_ids), dtype=np.int64, count=m)
            cur = np.ascontiguousarray(emb_tbl[idx, :], dtype=np.float32)
        m = len(token_ids)
        cur = _rms_norm(cur, self._t("model.embed_norm.weight"), eps)

        positions = np.arange(start_pos, start_pos + m, dtype=np.float32)
        log_floor = float(cfg.get("log_scale_floor", 8192))
        log_alpha = float(cfg.get("log_scale_alpha", 0.1))
        tau = (1.0 + log_alpha * np.log(np.maximum(1.0, (positions + 1.0) / log_floor))).astype(np.float32)

        n_phys = int(cfg["num_hidden_layers"])
        core_start = int(cfg.get("loop_start", 0))
        core_end = int(cfg.get("loop_end", 0))
        n_passes = int(cfg.get("loop_count", 1))

        blocks: list[np.ndarray] = []
        if core_end > core_start and n_passes >= 2:
            for il in range(core_start):
                cur = self._run_layer(il, il, cur, blocks, state, tau)
            prelude = cur
            prelude_blocks = list(blocks)
            for p_idx in range(n_passes):
                bank: list[np.ndarray] = []
                bank_out: np.ndarray | None = None
                if p_idx > 0:
                    bank = list(blocks[len(prelude_blocks) + 1 :])
                    bank_out = cur
                    cur = prelude
                    blocks = list(prelude_blocks)
                for ip in range(core_start, core_end):
                    il = ip if p_idx == 0 else (n_phys + (p_idx - 1) * (core_end - core_start) + (ip - core_start))
                    if p_idx == 0:
                        cur = self._run_layer(il, ip, cur, blocks, state, tau)
                    else:
                        assert bank_out is not None
                        msgs = self._mix(bank, bank_out, self._t(f"model.layers.{ip}.loop_msg_query.weight"))
                        cur = self._run_layer(il, ip, cur, blocks, state, tau, messages=msgs)
            for il in range(core_end, n_phys):
                cur = self._run_layer(il, il, cur, blocks, state, tau)
        else:
            for il in range(n_phys):
                cur = self._run_layer(il, il, cur, blocks, state, tau)

        if not compute_logits:
            return None
        cur_out = self._mix(blocks, cur, self._t("model.output_res_query.weight"))[-1:, 0, :]
        cur_out = _rms_norm(cur_out, self._t("model.norm.weight"), eps)
        logits = self._linear(cur_out, "lm_head.weight")[0]
        cap = float(cfg.get("final_logit_softcapping", 0.0) or 0.0)
        if cap > 0:
            logits = np.float32(cap) * np.tanh(logits / np.float32(cap))
        unpadded = int(cfg.get("vocab_size_unpadded") or logits.shape[0])
        return logits[:unpadded]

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
                self.load()
            assert self._tokenizer is not None
            tok = self._tokenizer
            prompt_ids = tok.render_native_chat(
                messages, tools=tools if (tools and tool_choice != "none") else None,
                tool_choice=tool_choice, enable_thinking=enable_thinking,
            )
            if not prompt_ids:
                prompt_ids = tok.format_chat(messages, enable_thinking=enable_thinking, tools=tools, tool_choice=tool_choice)
            if not prompt_ids:
                prompt_ids = [tok.eos_token_id]

            ctx_limit = self._loaded_context_length or self.recommended_context_length
            if len(prompt_ids) >= ctx_limit:
                raise ValueError(f"Prompt length ({len(prompt_ids):,}) exceeds context ({ctx_limit:,}).")
            effective_max_tokens = min(max(1, int(max_tokens)), max(1, ctx_limit - len(prompt_ids)))
            rng = np.random.default_rng(seed)

            t_pre0 = time.perf_counter()
            use_gpu = self._gpu_ctx is not None and self.npu._lib is not None and self._gpu_logits_buf is not None
            if use_gpu:
                lib = self.npu._lib
                assert lib is not None
                lib.hearth_inkling2_reset_state(self._gpu_ctx)
                topk_vals = np.empty((256,), dtype=np.float32)
                topk_ids = np.empty((256,), dtype=np.uint32)
                emb_rows = (
                    self._sf.get_embedding_rows(prompt_ids)
                    if hasattr(self._sf, "get_embedding_rows")
                    else np.ascontiguousarray(self._t("model.embed_tokens.weight")[prompt_ids], dtype=np.float32)
                )
                n_p = len(prompt_ids)
                for idx_p in range(n_p):
                    row_f32 = np.ascontiguousarray(emb_rows[idx_p], dtype=np.float32)
                    want_log = 1 if idx_p == n_p - 1 else 0
                    rc = lib.hearth_inkling2_step_topk(
                        self._gpu_ctx, int(row_f32.ctypes.data), idx_p, want_log,
                        int(topk_vals.ctypes.data) if want_log else 0,
                        int(topk_ids.ctypes.data) if want_log else 0,
                    )
                    if rc != 0:
                        raise RuntimeError(f"hearth_inkling2_step_topk prefill failed at pos={idx_p}")
                logits = None
            else:
                state = self._new_state()
                logits = self._forward_tokens(prompt_ids, 0, state, compute_logits=True)
            prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

            generated_ids: list[int] = []
            prev_text = ""
            finish_reason = "length"
            t_dec0 = time.perf_counter()
            pos = len(prompt_ids)
            emb_tbl = None if (not use_gpu or hasattr(self._sf, "get_embedding_rows")) else self._t("model.embed_tokens.weight")
            for step in range(effective_max_tokens):
                if self._cancel_event.is_set():
                    finish_reason = "cancelled"
                    break
                if use_gpu:
                    vals = topk_vals.copy()
                    if repetition_penalty != 1.0 and generated_ids:
                        recent_set = set(generated_ids[-64:])
                        for ci in range(256):
                            if int(topk_ids[ci]) in recent_set:
                                vals[ci] = vals[ci] / repetition_penalty if vals[ci] > 0 else vals[ci] * repetition_penalty
                    if temperature <= 0.0:
                        next_id = int(topk_ids[int(np.argmax(vals))])
                    else:
                        idx_sel = sample_next_token(
                            vals, temperature=temperature, top_k=min(top_k, 256), top_p=top_p,
                            repetition_penalty=1.0, frequency_penalty=0.0, presence_penalty=0.0,
                            recent_tokens=[], rng=rng,
                        )
                        next_id = int(topk_ids[idx_sel])
                else:
                    assert logits is not None
                    next_id = sample_next_token(
                        logits, temperature=temperature, top_k=top_k, top_p=top_p,
                        repetition_penalty=repetition_penalty, frequency_penalty=frequency_penalty,
                        presence_penalty=presence_penalty, recent_tokens=generated_ids, rng=rng,
                    )
                if next_id in tok.stop_token_ids:
                    finish_reason = "stop"
                    break
                generated_ids.append(next_id)
                full_text = tok.decode(generated_ids, skip_special=True)
                delta = full_text[len(prev_text):]
                prev_text = full_text
                if delta:
                    yield {"type": "token", "step": step, "token_id": next_id, "text": delta}
                if step + 1 >= effective_max_tokens or self._cancel_event.is_set():
                    break
                if use_gpu:
                    assert self.npu._lib is not None
                    row_f32 = (
                        np.ascontiguousarray(self._sf.get_embedding_rows([next_id])[0], dtype=np.float32)
                        if emb_tbl is None
                        else np.ascontiguousarray(emb_tbl[int(next_id) % emb_tbl.shape[0]], dtype=np.float32)
                    )
                    rc = self.npu._lib.hearth_inkling2_step_topk(
                        self._gpu_ctx, int(row_f32.ctypes.data), pos, 1,
                        int(topk_vals.ctypes.data), int(topk_ids.ctypes.data),
                    )
                    if rc != 0:
                        raise RuntimeError(f"hearth_inkling2_step_topk decode failed at pos={pos}")
                else:
                    logits = self._forward_tokens([next_id], pos, state, compute_logits=True)
                pos += 1

            decode_ms = (time.perf_counter() - t_dec0) * 1000.0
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
                    "backend": "inkling2_vulkan_gpu" if use_gpu else "inkling2_loop_npu",
                    "prefill_ms": round(prefill_ms, 2),
                    "prefill_tok_per_s": round(len(prompt_ids) / max(prefill_ms / 1000.0, 1e-6), 3),
                    "decode_ms": round(decode_ms, 2),
                    "decode_tok_per_s": round(gen_count / max(decode_ms / 1000.0, 1e-6), 3),
                },
            }
