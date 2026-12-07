"""Milestone 4 & 5: Full 40-layer autoregressive Qwen4-35B-A3B (`qwen4exp`) NPU2 inference engine.

Uses the pure C++20 OpenMP + 16/32-core SIMD ping-pong NPU runner (`hearth_qwen4_*` in
`libhearth_npu.so`) when available, with automatic fallback to the Python reference runner.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import json
from pathlib import Path
import threading
import time
from typing import Any, Iterator

import numpy as np
from ml_dtypes import bfloat16
from safetensors import safe_open

from hearth_npu.qwen4_layer import (
    LazyPleTable,
    Qwen4DeltaNetState,
    Qwen4KvCache,
    Qwen4PleState,
    _load_bf16_f32,
    hc_mix,
    run_single_layer,
)
from hearth_npu.runtime import (
    DEFAULT_MODELS_DIR,
    DEFAULT_Q8NX_2048_XCLBIN,
    ROOT,
    NpuGemmEngine,
    _Qwen4StepStats,
)
from hearth_npu.tokenizer import Qwen4Tokenizer


@dataclass
class Qwen4SessionState:
    num_layers: int = 40
    deltanet_states: dict[int, Qwen4DeltaNetState] = field(default_factory=dict)
    kv_caches: dict[int, Qwen4KvCache] = field(default_factory=dict)
    ple_state: Qwen4PleState = field(default_factory=Qwen4PleState)
    token_history: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        for layer in range(self.num_layers):
            if (layer % 4) == 3:
                self.kv_caches.setdefault(layer, Qwen4KvCache())
            else:
                self.deltanet_states.setdefault(layer, Qwen4DeltaNetState())


def sample_next_token(
    logits: np.ndarray,
    *,
    temperature: float = 0.0,
    top_k: int = 20,
    top_p: float = 0.95,
    rng: np.random.Generator | None = None,
) -> int:
    lf = logits.astype(np.float32)
    if temperature <= 1e-5:
        return int(np.argmax(lf))
    scaled = lf / float(temperature)
    if top_k > 0 and top_k < scaled.shape[0]:
        idx = np.argpartition(scaled, -top_k)[-top_k:]
        vals = scaled[idx]
    else:
        idx = np.arange(scaled.shape[0])
        vals = scaled
    order = np.argsort(vals)[::-1]
    idx = idx[order]
    vals = vals[order]
    vals = vals - vals[0]
    probs = np.exp(vals)
    probs /= np.sum(probs)
    if 0.0 < top_p < 1.0:
        cdf = np.cumsum(probs)
        cutoff = int(np.searchsorted(cdf, top_p)) + 1
        idx = idx[:cutoff]
        probs = probs[:cutoff]
        probs /= np.sum(probs)
    gen = rng if rng is not None else np.random.default_rng()
    return int(gen.choice(idx, p=probs))


class Qwen4AutoregressiveEngine:
    """Stateful 40-layer Qwen4-35B-A3B runner backed by Hearth-NPU's 32-core AIE2P XRT pool."""

    def __init__(
        self,
        npu_engine: NpuGemmEngine,
        *,
        model_dir: Path | str | None = None,
        prefer_cpp: bool = True,
    ):
        self.npu = npu_engine
        self.model_dir = Path(model_dir) if model_dir else (DEFAULT_MODELS_DIR / "Qwen4-35B-A3B-NPU2")
        self.q4nx_path = self.model_dir / "model.q4nx"
        self.ple_path = self.model_dir / "ple_table.safetensors"
        self.tok_path = self.model_dir / "qwen4_tokenizer.json"
        self.cfg_path = self.model_dir / "config.json"
        self.prefer_cpp = prefer_cpp

        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._tokenizer: Qwen4Tokenizer | None = None
        self._config: dict[str, Any] = {}
        self._loaded_context_length: int | None = None

        # C++20 fast runner state
        self._cpp_ctx: ctypes.c_void_p | None = None
        self._cpp_logits_buf: np.ndarray | None = None
        self._prefix_tokens: dict[int, list[int]] = {}

        # Python fallback state
        self._sf: Any = None
        self._ple: LazyPleTable | None = None
        self._output_hc_norm: np.ndarray | None = None
        self._output_hc_down: np.ndarray | None = None
        self._output_hc_up: np.ndarray | None = None
        self._lm_head_w: np.ndarray | None = None

    @property
    def is_ready(self) -> bool:
        return self.q4nx_path.is_file() and self.tok_path.is_file()

    @property
    def is_loaded(self) -> bool:
        return self._cpp_ctx is not None or self._sf is not None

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
        """Eagerly load tokenizer, model mmap, and XDNA2 NPU runner with optional context_length."""
        with self._lock:
            t0 = time.perf_counter()
            self._ensure_tokenizer_and_config()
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
            used_cpp = self._ensure_cpp_loaded()
            if not used_cpp:
                self._ensure_python_loaded()
            self._loaded_context_length = target_ctx
            return {
                "loaded": True,
                "backend": "cpp_32core_npu" if used_cpp else "python_ref",
                "load_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "loaded_context_length": target_ctx,
                "max_context_length": max_ctx,
            }

    def _can_use_cpp(self) -> bool:
        return bool(
            self.prefer_cpp
            and self.npu._lib is not None
            and hasattr(self.npu._lib, "hearth_qwen4_open")
            and DEFAULT_Q8NX_2048_XCLBIN.is_file()
        )

    def _ensure_tokenizer_and_config(self) -> None:
        if self._tokenizer is not None:
            return
        if not self.q4nx_path.is_file():
            raise FileNotFoundError(f"Qwen4 model.q4nx not found at {self.q4nx_path}")
        if not self.tok_path.is_file():
            raise FileNotFoundError(f"Qwen4 tokenizer not found at {self.tok_path}")
        self._config = json.loads(self.cfg_path.read_text(encoding="utf-8")) if self.cfg_path.is_file() else {}
        self._tokenizer = Qwen4Tokenizer(self.tok_path)

    def _ensure_cpp_loaded(self) -> bool:
        if not self._can_use_cpp():
            return False
        if self._cpp_ctx is not None:
            return True
        pool = self.npu.ensure_pool()
        assert self.npu._lib is not None
        err = ctypes.create_string_buffer(512)
        ctx = self.npu._lib.hearth_qwen4_open(
            pool,
            str(self.model_dir).encode("utf-8"),
            str(ROOT / "build").encode("utf-8"),
            err,
            len(err),
        )
        if not ctx:
            raise RuntimeError(err.value.decode("utf-8", errors="replace") or "Failed to open C++ Qwen4 runner")
        self._cpp_ctx = ctypes.c_void_p(ctx)
        self._cpp_logits_buf = np.empty((248320,), dtype=np.float32)
        return True

    def _ensure_python_loaded(self) -> None:
        if self._sf is not None:
            return
        self._sf = safe_open(str(self.q4nx_path), framework="numpy", device="cpu")
        if self.ple_path.is_file():
            self._ple = LazyPleTable(self.ple_path)
        self._output_hc_norm = _load_bf16_f32(self._sf, "model.qwen4_hc.output_hc_norm.weight")
        self._output_hc_down = _load_bf16_f32(self._sf, "model.qwen4_hc.output_hc_down.weight")
        self._output_hc_up = _load_bf16_f32(self._sf, "model.qwen4_hc.output_hc_up.weight")

    @property
    def tokenizer(self) -> Qwen4Tokenizer:
        self._ensure_tokenizer_and_config()
        assert self._tokenizer is not None
        return self._tokenizer

    @property
    def num_layers(self) -> int:
        self._ensure_tokenizer_and_config()
        return int(self._config.get("num_hidden_layers", 40))

    def request_cancel(self) -> None:
        """Signal any active generation or prefill on this runner to stop cleanly."""
        self._cancel_event.set()
        ctx = self._cpp_ctx
        lib = self.npu._lib
        if ctx is not None and lib is not None and hasattr(lib, "hearth_qwen4_set_cancel"):
            try:
                lib.hearth_qwen4_set_cancel(ctx, 1)
            except Exception:
                pass

    def close(self) -> None:
        self.request_cancel()
        with self._lock:
            if self._cpp_ctx is not None and self.npu._lib is not None:
                self.npu._lib.hearth_qwen4_close(self._cpp_ctx)
                self._cpp_ctx = None
            self._prefix_tokens.clear()
            if self._ple is not None:
                self._ple.close()
                self._ple = None
            self._sf = None
            self._lm_head_w = None
            self._loaded_context_length = None

    def _forward_token_cpp(self, token_id: int, pos: int, *, compute_logits: bool) -> tuple[np.ndarray | None, dict[str, Any]]:
        assert self.npu._lib is not None and self._cpp_ctx is not None and self._cpp_logits_buf is not None
        stats = _Qwen4StepStats()
        err = ctypes.create_string_buffer(512)
        logits_ptr = self._cpp_logits_buf.ctypes.data if compute_logits else 0
        rc = self.npu._lib.hearth_qwen4_forward_token(
            self._cpp_ctx,
            int(token_id),
            int(pos),
            1 if compute_logits else 0,
            logits_ptr,
            ctypes.byref(stats),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(err.value.decode("utf-8", errors="replace") or f"C++ Qwen4 forward error rc={rc}")
        return (self._cpp_logits_buf if compute_logits else None), {
            "pos": pos,
            "token_id": int(token_id),
            "npu_dispatches": int(stats.npu_dispatches),
            "npu_evicts": int(stats.npu_evicts),
            "npu_kernel_ms": float(stats.npu_kernel_ms),
            "npu_total_ms": float(stats.npu_total_ms),
            "cpu_ops_ms": float(stats.cpu_ops_ms),
            "lm_head_ms": float(stats.lm_head_ms),
            "wall_ms": float(stats.wall_ms),
        }

    def _forward_token_python(
        self,
        token_id: int,
        pos: int,
        state: Qwen4SessionState,
        *,
        compute_logits: bool = True,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        self._ensure_python_loaded()
        assert self._sf is not None
        t0 = time.perf_counter()

        emb_sl = self._sf.get_slice("model.embed_tokens.weight")
        tid = int(token_id) % emb_sl.get_shape()[0]
        tok_emb = emb_sl[tid, :].astype(np.float32)
        res_hc = np.tile(tok_emb, (4, 1))
        state.token_history.append(tid)

        total_npu_kernel_us = 0.0
        total_npu_us = 0.0
        total_dispatches = 0

        for layer in range(state.num_layers):
            res_hc, info = run_single_layer(
                self.npu,
                self._sf,
                layer,
                res_hc,
                pos=pos,
                deltanet_state=state.deltanet_states.get(layer),
                kv_cache=state.kv_caches.get(layer),
                ple_table=self._ple if layer == 1 else None,
                ple_state=state.ple_state if layer == 1 else None,
                token_history=state.token_history if layer == 1 else None,
            )
            attn_m = info["attention"]
            moe_m = info["moe"]
            ple_m = info["ple"]
            total_npu_kernel_us += float(attn_m["npu_kernel_us"]) + float(moe_m["npu_kernel_us"])
            total_npu_us += float(attn_m["npu_total_us"]) + float(moe_m["npu_total_us"])
            total_dispatches += int(attn_m["npu_dispatches"]) + int(moe_m["npu_dispatches"])
            if ple_m:
                total_npu_kernel_us += float(ple_m["npu_kernel_us"])
                total_npu_us += float(ple_m["npu_total_us"])
                total_dispatches += int(ple_m["npu_dispatches"])

        logits: np.ndarray | None = None
        lm_head_ms = 0.0
        if compute_logits:
            t_lm0 = time.perf_counter()
            assert self._output_hc_norm is not None and self._output_hc_down is not None and self._output_hc_up is not None
            head_cur, _ = hc_mix(
                res_hc,
                norm_w=self._output_hc_norm,
                down_inject_w=None,
                up_w=self._output_hc_up,
                down_w=self._output_hc_down,
            )
            if self._lm_head_w is None:
                self._lm_head_w = np.ascontiguousarray(self._sf.get_tensor("lm_head.weight"))
            logits_bf16, lm_st = self.npu.npu_q8nx_matvec(head_cur.astype(bfloat16), self._lm_head_w)
            logits = logits_bf16.astype(np.float32)
            total_npu_kernel_us += float(lm_st["kernel_us"])
            total_npu_us += float(lm_st["total_us"])
            total_dispatches += int(lm_st["dispatches"])
            lm_head_ms = (time.perf_counter() - t_lm0) * 1000.0

        wall_ms = (time.perf_counter() - t0) * 1000.0
        return logits, {
            "pos": pos,
            "token_id": tid,
            "npu_dispatches": total_dispatches,
            "npu_kernel_ms": total_npu_kernel_us / 1000.0,
            "npu_total_ms": total_npu_us / 1000.0,
            "cpu_ops_ms": max(0.0, wall_ms - total_npu_us / 1000.0),
            "lm_head_ms": lm_head_ms,
            "wall_ms": wall_ms,
        }

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        enable_thinking: bool = False,
        seed: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> Iterator[dict[str, Any]]:
        """Run prompt prefill + autoregressive decode on NPU2, yielding token events."""
        with self._lock:
            self._cancel_event.clear()
            self._ensure_tokenizer_and_config()
            tok = self.tokenizer
            prompt_ids = tok.format_chat(
                messages,
                enable_thinking=enable_thinking,
                tools=tools,
                tool_choice=tool_choice,
            )
            if not prompt_ids:
                prompt_ids = [tok.im_start_id]

            use_cpp = self._ensure_cpp_loaded()
            if not use_cpp:
                self._ensure_python_loaded()
            if self._loaded_context_length is None:
                self._loaded_context_length = self.recommended_context_length
            ctx_limit = self._loaded_context_length
            if len(prompt_ids) >= ctx_limit:
                raise ValueError(
                    f"Prompt length ({len(prompt_ids):,} tokens) exceeds loaded context window ({ctx_limit:,} tokens)."
                )
            effective_max_tokens = min(max(1, int(max_tokens)), max(1, ctx_limit - len(prompt_ids)))
            backend_name = "cpp_32core_npu" if use_cpp else "python_npu"
            rng = np.random.default_rng(seed)
            t_prefill0 = time.perf_counter()
            prefill_npu_ms = 0.0
            prefill_cpu_ms = 0.0
            logits: np.ndarray | None = None
            cancelled = False
            cached_tokens = 0

            if use_cpp:
                assert self.npu._lib is not None and self._cpp_ctx is not None and self._cpp_logits_buf is not None
                lib = self.npu._lib
                if hasattr(lib, "hearth_qwen4_set_cancel"):
                    lib.hearth_qwen4_set_cancel(self._cpp_ctx, 0)
                has_prefix_api = hasattr(lib, "hearth_qwen4_save_prefix") and hasattr(lib, "hearth_qwen4_restore_prefix")
                start_pos = 0
                if has_prefix_api and len(prompt_ids) > 1:
                    best_slot = None
                    best_len = 0
                    for slot, cached_ids in self._prefix_tokens.items():
                        clen = len(cached_ids)
                        if 0 < clen < len(prompt_ids) and clen > best_len and prompt_ids[:clen] == cached_ids:
                            best_slot = slot
                            best_len = clen
                    if best_slot is not None:
                        restored = lib.hearth_qwen4_restore_prefix(self._cpp_ctx, int(best_slot))
                        if restored == best_len:
                            start_pos = best_len
                            cached_tokens = best_len
                if start_pos == 0:
                    lib.hearth_qwen4_reset(self._cpp_ctx)
                py_state = None

                # Locate the static system+tools prefix boundary (just before the first user turn)
                # so even a brand-new OpenCode Build session hits Slot 0 (~6.8K tokens cached).
                sys_end = 0
                if has_prefix_api and tok.im_start_id is not None and len(prompt_ids) >= 256:
                    user_marker = [tok.im_start_id, *tok.encode("user\n", allow_special=False)]
                    mlen = len(user_marker)
                    for i in range(256, len(prompt_ids) - mlen):
                        if prompt_ids[i : i + mlen] == user_marker:
                            sys_end = i
                            break

                def _prefill_cpp_segment(seg_ids: list[int], seg_start: int, *, compute_logits: bool) -> bool:
                    nonlocal logits, prefill_npu_ms, prefill_cpu_ms, cancelled
                    if not seg_ids or cancelled:
                        return not cancelled
                    if hasattr(lib, "hearth_qwen4_prefill_tokens") and len(seg_ids) >= 4:
                        ids_arr = np.ascontiguousarray(seg_ids, dtype=np.int32)
                        pstats = _Qwen4StepStats()
                        err = ctypes.create_string_buffer(512)
                        logits_ptr = self._cpp_logits_buf.ctypes.data if compute_logits else 0
                        rc = lib.hearth_qwen4_prefill_tokens(
                            self._cpp_ctx,
                            ids_arr.ctypes.data,
                            len(seg_ids),
                            int(seg_start),
                            logits_ptr,
                            ctypes.byref(pstats),
                            err,
                            len(err),
                        )
                        if rc == 2 or self._cancel_event.is_set():
                            cancelled = True
                            return False
                        if rc != 0:
                            raise RuntimeError(err.value.decode("utf-8", errors="replace") or f"C++ prefill error rc={rc}")
                        if compute_logits:
                            logits = self._cpp_logits_buf
                        prefill_npu_ms += float(pstats.npu_kernel_ms)
                        prefill_cpu_ms += float(pstats.cpu_ops_ms)
                        return True
                    for i, tid in enumerate(seg_ids):
                        if self._cancel_event.is_set():
                            cancelled = True
                            return False
                        is_last = compute_logits and (i == len(seg_ids) - 1)
                        out_l, st = self._forward_token_cpp(tid, seg_start + i, compute_logits=is_last)
                        if is_last:
                            logits = out_l
                        prefill_npu_ms += float(st["npu_kernel_ms"])
                        prefill_cpu_ms += float(st["cpu_ops_ms"])
                    return True

                if has_prefix_api and len(prompt_ids) > 1:
                    if 256 <= sys_end < len(prompt_ids) - 1 and start_pos < sys_end:
                        if _prefill_cpp_segment(prompt_ids[start_pos:sys_end], start_pos, compute_logits=False):
                            if lib.hearth_qwen4_save_prefix(self._cpp_ctx, 0) == sys_end:
                                self._prefix_tokens[0] = list(prompt_ids[:sys_end])
                            start_pos = sys_end
                    if not cancelled and start_pos < len(prompt_ids) - 1:
                        if _prefill_cpp_segment(prompt_ids[start_pos : len(prompt_ids) - 1], start_pos, compute_logits=False):
                            if lib.hearth_qwen4_save_prefix(self._cpp_ctx, 1) == len(prompt_ids) - 1:
                                self._prefix_tokens[1] = list(prompt_ids[:-1])
                            start_pos = len(prompt_ids) - 1
                    if not cancelled:
                        _prefill_cpp_segment([prompt_ids[-1]], len(prompt_ids) - 1, compute_logits=True)
                else:
                    _prefill_cpp_segment(prompt_ids[start_pos:], start_pos, compute_logits=True)
            else:
                py_state = Qwen4SessionState(num_layers=self.num_layers)
                for idx, tid in enumerate(prompt_ids):
                    if self._cancel_event.is_set():
                        cancelled = True
                        break
                    is_last = idx == (len(prompt_ids) - 1)
                    logits, st = self._forward_token_python(tid, idx, py_state, compute_logits=is_last)
                    prefill_npu_ms += float(st["npu_kernel_ms"])
                    prefill_cpu_ms += float(st["cpu_ops_ms"])
            prefill_ms = (time.perf_counter() - t_prefill0) * 1000.0

            generated_ids: list[int] = []
            prev_text = ""
            finish_reason = "cancelled" if cancelled else "length"
            t_decode0 = time.perf_counter()
            decode_npu_ms = 0.0
            decode_cpu_ms = 0.0
            decode_lm_ms = 0.0
            total_evicts = 0
            pos = len(prompt_ids)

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

                    yield {
                        "type": "token",
                        "step": step,
                        "token_id": next_id,
                        "text": delta,
                    }

                    if self._cancel_event.is_set():
                        finish_reason = "cancelled"
                        break
                    if step + 1 >= effective_max_tokens:
                        break
                    if use_cpp:
                        logits, st = self._forward_token_cpp(next_id, pos, compute_logits=True)
                    else:
                        assert py_state is not None
                        logits, st = self._forward_token_python(next_id, pos, py_state, compute_logits=True)
                    decode_npu_ms += float(st["npu_kernel_ms"])
                    decode_cpu_ms += float(st["cpu_ops_ms"])
                    decode_lm_ms += float(st["lm_head_ms"])
                    total_evicts += int(st.get("npu_evicts", 0))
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
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                },
                "timings": {
                    "backend": backend_name,
                    "prefill_ms": round(prefill_ms, 2),
                    "prefill_cached_tokens": cached_tokens,
                    "prefill_eval_tokens": max(0, len(prompt_ids) - cached_tokens),
                    "prefill_tok_per_s": round(max(1, len(prompt_ids) - cached_tokens) / max(prefill_ms / 1000.0, 1e-6), 3),
                    "prefill_npu_kernel_ms": round(prefill_npu_ms, 2),
                    "prefill_cpu_ops_ms": round(prefill_cpu_ms, 2),
                    "decode_ms": round(decode_ms, 2),
                    "decode_tok_per_s": round(gen_count / max(decode_ms / 1000.0, 1e-6), 3),
                    "decode_npu_kernel_ms": round(decode_npu_ms, 2),
                    "decode_cpu_ops_ms": round(decode_cpu_ms, 2),
                    "decode_lm_head_ms": round(decode_lm_ms, 2),
                    "decode_npu_evicts": total_evicts,
                },
            }
