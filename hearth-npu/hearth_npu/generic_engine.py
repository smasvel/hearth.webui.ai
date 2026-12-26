"""Generic AMD XDNA2 (AIE2P) + Zen 5 AVX-512 VNNI engine for converted GGUF models.

Supports:
  - `qwen35`: Hybrid 3:1 Gated DeltaNet + Full GQA dense transformers (e.g. Qwen3.8-2B, Ternary-Bonsai-2-27B)
  - `dense_transformer`: Standard RMSNorm + RoPE GQA + SwiGLU dense transformers (Llama, Qwen2/3, Mistral, Gemma, Phi, Granite, etc.), including per-head sigmoid gated attention (`attn_gate`, e.g. Muse-Glimmer)

Uses batched M=256 AVX-512 VNNI Q8NX GEMM (`hearth_q8nx_gemm_f32`) and head-outer OpenMP
DeltaNet recurrence (`hearth_deltanet_batch_f32`) from `libhearth_npu.so`, paired with an
8-slot LRU RAM + persistent disk prefix cache (`~/.cache/hearth-npu/prefix_cache/<model_id>/`)
and live `prompt_progress` streaming into Hearth Live Logs.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import json
import mmap
import os
from pathlib import Path
import queue
import struct
import threading
import time
from typing import Any, Iterator

import numpy as np
from ml_dtypes import bfloat16

from hearth_npu.gguf_direct import DirectGgufStore, inspect_gguf_model, strip_shard_suffix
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

_ST_DTYPE_MAP: dict[str, np.dtype] = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype(bfloat16),
    "I8": np.dtype("i1"),
    "U8": np.dtype("u1"),
    "I16": np.dtype("<i2"),
    "U16": np.dtype("<u2"),
    "I32": np.dtype("<i4"),
    "I64": np.dtype("<i8"),
}

_NORM_ROPE_ARCHES = frozenset({
    "muse-glimmer",
    "muse-spark",
    "llama",
    "mistral",
    "mistral3",
    "mistral4",
    "deepseek",
    "deepseek2",
    "deepseek32",
    "granite",
    "granite_moe",
    "granite_hybrid",
    "cohere2",
    "command-r",
    "baichuan",
    "internlm2",
    "minicpm",
    "olmo",
    "chatglm",
    "smollm3",
})


class _MmapSafetensors:
    """True zero-copy read-only mmap view over a safetensors/Q4NX archive.

    Rust `safetensors.safe_open(..., framework="numpy").get_tensor()` copies every
    tensor into a new Python `bytes` object on every call (200 ms+ per 140 MB tensor,
    triggering multi-GB/token copies once any RAM cache cap is exceeded). Memory-mapping
    the file directly and slicing with `np.frombuffer(..., offset=...)` yields C-contiguous
    views in <1 us with zero heap copies and lets the OS page cache stream weights directly
    into C++ AVX-512 VNNI / XDNA2 kernels.
    """

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._fh = open(self.path, "rb")
        try:
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
            if len(self._mm) < 8:
                raise ValueError(f"Safetensors archive too small: {self.path}")
            header_len = struct.unpack_from("<Q", self._mm, 0)[0]
            if 8 + header_len > len(self._mm):
                raise ValueError(f"Invalid safetensors header length in {self.path}")
            raw_hdr = json.loads(self._mm[8 : 8 + header_len].decode("utf-8"))
            self._data_base = 8 + header_len
            self._entries: dict[str, tuple[np.dtype, tuple[int, ...], int, int]] = {}
            self._views: dict[str, np.ndarray] = {}
            for key, meta in raw_hdr.items():
                if key == "__metadata__" or not isinstance(meta, dict):
                    continue
                dt_name = str(meta.get("dtype", ""))
                np_dt = _ST_DTYPE_MAP.get(dt_name)
                if np_dt is None:
                    raise ValueError(f"Unsupported safetensors dtype {dt_name!r} for tensor {key!r}")
                shape = tuple(int(s) for s in meta["shape"])
                start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                self._entries[key] = (np_dt, shape, self._data_base + start, end - start)
        except Exception:
            self.close()
            raise

    def keys(self) -> list[str]:
        return list(self._entries.keys())

    def get_tensor(self, key: str) -> np.ndarray:
        view = self._views.get(key)
        if view is not None:
            return view
        np_dt, shape, offset, nbytes = self._entries[key]
        count = nbytes // np_dt.itemsize
        arr = np.frombuffer(self._mm, dtype=np_dt, count=count, offset=offset).reshape(shape)
        self._views[key] = arr
        return arr

    def close(self) -> None:
        self._views.clear()
        mm = getattr(self, "_mm", None)
        if mm is not None:
            self._mm = None
            try:
                mm.close()
            except BufferError:
                pass
        fh = getattr(self, "_fh", None)
        if fh is not None:
            self._fh = None
            fh.close()


def _rms_norm(x: np.ndarray, w: np.ndarray | None, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    y = x / np.sqrt(ms + eps)
    return y * w if w is not None else y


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


def _infer_rope_type(cfg: dict[str, Any]) -> str:
    explicit = str(cfg.get("rope_type") or "").strip().lower()
    if explicit in ("norm", "neox"):
        return explicit
    src = str(cfg.get("source_architecture") or cfg.get("model_type") or "").strip().lower()
    if src in _NORM_ROPE_ARCHES:
        return "norm"
    return "neox"


def _apply_rope_batch(
    x: np.ndarray,
    start_pos: int,
    rope_dim: int,
    theta: float,
    *,
    rope_type: str = "neox",
) -> np.ndarray:
    """Apply rotary embeddings on the first `rope_dim` channels of `x` (`(M, n_heads, head_dim)`).

    `rope_type="neox"`: split-half pairs `(i, i + rope_dim/2)` (Qwen, Gemma, Phi).
    `rope_type="norm"`: interleaved consecutive pairs `(2i, 2i + 1)` (Llama, Mistral, Muse-Glimmer, DeepSeek).
    """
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
    if rope_type == "norm":
        x0 = x[:, :, 0:rope_dim:2]
        x1 = x[:, :, 1:rope_dim:2]
        out[:, :, 0:rope_dim:2] = x0 * c - x1 * s
        out[:, :, 1:rope_dim:2] = x0 * s + x1 * c
    else:
        x0 = x[:, :, :half]
        x1 = x[:, :, half:rope_dim]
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
    window: int | None = None,
) -> np.ndarray:
    """Vectorized causal GQA attention across M tokens (`q`: `(M, n_heads, head_dim)`).

    `window`: sliding-window size for local layers (Gemma-style); keys older than
    `query_pos - window + 1` are masked out in addition to the causal mask.
    """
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
    k_pos = np.arange(t_end, dtype=np.int32)[None, :]
    if m > 1:
        q_pos = np.arange(t_base, t_base + m, dtype=np.int32)[:, None]
        causal_mask = k_pos > q_pos  # (M, T)
    if window is not None and window > 0:
        q_pos_abs = np.arange(t_base, t_base + m, dtype=np.int32)[:, None]
        too_old = k_pos < (q_pos_abs - window + 1)
        causal_mask = too_old if causal_mask is None else (causal_mask | too_old)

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
    """Autoregressive XDNA2 + AVX-512 VNNI engine for `qwen35` and `dense_transformer` models
    (loads both direct `.gguf` files and pre-converted `.q4nx` packages)."""

    def __init__(
        self,
        npu_engine: NpuGemmEngine,
        *,
        model_dir: Path | str | None = None,
        gguf_path: Path | str | None = None,
        prefix_cache_dir: Path | str | None = None,
        prefix_cache_max_bytes: int | None = None,
    ):
        self.npu = npu_engine
        self.gguf_path: Path | None = Path(gguf_path).expanduser().resolve() if gguf_path is not None else None
        if self.gguf_path is not None:
            self.model_dir = Path(model_dir) if model_dir is not None else self.gguf_path.parent
            model_cache_name = strip_shard_suffix(self.gguf_path.name)
        else:
            assert model_dir is not None, "Either model_dir or gguf_path must be provided"
            self.model_dir = Path(model_dir)
            model_cache_name = self.model_dir.name
        self.q4nx_path = self.model_dir / "model.q4nx"
        self.cfg_path = self.model_dir / "config.json"
        self.tok_path = (
            self.model_dir / "tokenizer.json"
            if (self.model_dir / "tokenizer.json").is_file()
            else self.model_dir / "qwen4_tokenizer.json"
        )
        self._lock = threading.Lock()
        self._step_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._max_parallel = max(1, min(8, int(os.environ.get("HEARTH_NPU_PARALLEL", "2") or "2")))
        self._mtp_enabled = os.environ.get("HEARTH_NPU_MTP", "1").strip() != "0"
        self._parallel_cond = threading.Condition()
        self._parallel_slots: list[dict[str, Any]] = []
        self._parallel_worker: threading.Thread | None = None
        self._config: dict[str, Any] = {}
        self._tokenizer: Qwen4Tokenizer | None = None
        self._sf: Any = None
        self._loaded_context_length: int | None = None
        self._dense_gpu_ctx: ctypes.c_void_p | None = None
        self._qwen35_gpu_ctx: ctypes.c_void_p | None = None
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
            else (_default_prefix_cache_root() / model_cache_name)
        )
        max_bytes = _default_prefix_cache_max_bytes() if prefix_cache_max_bytes is None else int(prefix_cache_max_bytes)
        self._disk_cache = _PrefixDiskCache(cache_dir, max_bytes=max_bytes, enabled=disk_enabled)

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
                    "model_type": info.get("architecture") or "dense_transformer",
                    "source_architecture": info.get("source_architecture") or "",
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
        if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 512:
            return int(raw)
        return 32768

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

            if self._sf is None:
                if self.gguf_path is not None:
                    store = DirectGgufStore(self.gguf_path)
                    self._sf = store
                    self._config = store.config
                    cfg = self._config
                    self._true_shapes = store.true_shapes
                    if self._tokenizer is None:
                        self._tokenizer = Qwen4Tokenizer(store.tokenizer_data)
                else:
                    if self._tokenizer is None:
                        self._tokenizer = Qwen4Tokenizer(self.tok_path)
                    self._sf = _MmapSafetensors(self.q4nx_path)
                    self._true_shapes = cfg.get("true_shapes") or {}
                self._available_keys = set(self._sf.keys())
                self._weights_cache.clear()
                self._f32_cache.clear()
                self._weights_cache_bytes = 0
                try:
                    self.npu.ensure_pool()
                    self.npu.ensure_slot("q8nx_1024_m7")
                    self.npu.ensure_slot("q8nx_gemm_m16_m7")
                except Exception:
                    pass
            elif self._tokenizer is None and self.gguf_path is None:
                self._tokenizer = Qwen4Tokenizer(self.tok_path)
            self._loaded_context_length = target_ctx
            if os.environ.get("HEARTH_NPU_GPU_DECODE", "1") != "0":
                if cfg.get("model_type") == "dense_transformer":
                    self._init_dense_gpu_runner(min(target_ctx, 32768))
                elif cfg.get("model_type") == "qwen35":
                    self._init_qwen35_gpu_runner(min(target_ctx, 32768))
            backend_name = (
                "dense_vulkan_gpu" if self._dense_gpu_ctx else
                ("qwen35_vulkan_gpu" if self._qwen35_gpu_ctx else f"generic_npu_{cfg.get('model_type', 'dense')}")
            )
            return {
                "loaded": True,
                "backend": backend_name,
                "load_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "loaded_context_length": target_ctx,
                "max_context_length": max_ctx,
            }

    def _init_qwen35_gpu_runner(self, max_ctx: int) -> None:
        lib = self.npu._lib
        if lib is None or not hasattr(lib, "hearth_qwen35_create"):
            return
        if self._qwen35_gpu_ctx is not None:
            lib.hearth_qwen35_destroy(self._qwen35_gpu_ctx)
            self._qwen35_gpu_ctx = None
        cfg = self._config
        n_layers = int(cfg["num_hidden_layers"])
        head_dim = int(cfg["head_dim"])
        k_dim = int(cfg.get("linear_key_head_dim", 128))
        v_dim = int(cfg.get("linear_value_head_dim", 128))
        if head_dim > 256 or k_dim != 128 or v_dim != 128:
            return
        lib.hearth_qwen35_create.restype = ctypes.c_void_p
        lib.hearth_qwen35_create.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float,
        ]
        lib.hearth_qwen35_destroy.argtypes = [ctypes.c_void_p]
        lib.hearth_qwen35_destroy.restype = None
        lib.hearth_qwen35_set_global_weights.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ]
        lib.hearth_qwen35_set_global_weights.restype = ctypes.c_int
        lib.hearth_qwen35_set_layer_weights.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ]
        lib.hearth_qwen35_set_layer_weights.restype = ctypes.c_int
        lib.hearth_qwen35_finalize.argtypes = [ctypes.c_void_p]
        lib.hearth_qwen35_finalize.restype = ctypes.c_int
        lib.hearth_qwen35_reset_state.argtypes = [ctypes.c_void_p]
        lib.hearth_qwen35_reset_state.restype = None
        lib.hearth_qwen35_step_topk.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.hearth_qwen35_step_topk.restype = ctypes.c_int
        lib.hearth_qwen35_prefill_topk.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.hearth_qwen35_prefill_topk.restype = ctypes.c_int

        eps = float(cfg.get("rms_norm_eps", 1e-6))
        rope_theta = float(cfg.get("rope_theta", 10000000.0))
        rope_dim = int(cfg.get("rope_dim", 64))
        rope_type_int = 2 if _infer_rope_type(cfg) == "neox" else 0
        interval = int(cfg.get("full_attention_interval", 4))
        n_kh = int(cfg.get("linear_num_key_heads", 16))
        n_vh = int(cfg.get("linear_num_value_heads", 16))
        vocab_size = int(cfg.get("vocab_size_unpadded") or cfg["vocab_size"])

        ctx = lib.hearth_qwen35_create(
            int(cfg["hidden_size"]), n_layers, int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"]),
            head_dim, int(cfg["intermediate_size"]), vocab_size, int(max_ctx),
            rope_dim, rope_type_int, interval, n_kh, n_vh, k_dim, v_dim,
            eps, rope_theta,
        )
        if not ctx:
            return

        def _f32(key: str) -> tuple[np.ndarray | None, int]:
            if key not in self._available_keys:
                return None, 0
            arr = np.ascontiguousarray(self._get_f32(key), dtype=np.float32)
            return arr, int(arr.ctypes.data)

        def _q8(key: str) -> tuple[np.ndarray | None, int, int, int]:
            if key not in self._available_keys:
                return None, 0, 0, 0
            w = self._get_tensor(key)
            if w.ndim != 3 or w.shape[2] != 8704:
                raise RuntimeError(f"Non-Q8NX weight {key} shape={w.shape}")
            wc = np.ascontiguousarray(w)
            return wc, int(wc.ctypes.data), int(wc.shape[0]), int(wc.shape[1])

        try:
            fn_a, fn_p = _f32("model.norm.weight")
            lm_key = "lm_head.weight" if "lm_head.weight" in self._available_keys else "model.embed_tokens.weight"
            lm_a, lm_p, lm_rb, lm_kc = _q8(lm_key)
            if lib.hearth_qwen35_set_global_weights(ctx, fn_p, lm_p, lm_rb, lm_kc) != 0:
                raise RuntimeError("set_global_weights failed")

            n_heads = int(cfg["num_attention_heads"])
            for il in range(n_layers):
                p = f"model.layers.{il}"
                is_full = ((il + 1) % interval) == 0
                keep: list[Any] = []
                an_a, an_p = _f32(f"{p}.attn_norm.weight"); keep.append(an_a)
                ffn_n_k = f"{p}.post_attention_norm.weight" if f"{p}.post_attention_norm.weight" in self._available_keys else f"{p}.ffn_norm.weight"
                fnm_a, fnm_p = _f32(ffn_n_k); keep.append(fnm_a)

                if not is_full:
                    qkv = _q8(f"{p}.attn_qkv.weight"); keep.append(qkv[0])
                    ag = _q8(f"{p}.attn_gate.weight"); keep.append(ag[0])
                    so = _q8(f"{p}.ssm_out.weight"); keep.append(so[0])
                    cw = np.asarray(self._get_f32(f"{p}.ssm_conv1d.weight"), dtype=np.float32)
                    if cw.shape[0] != 4 and cw.shape[1] == 4:
                        cw = cw.T
                    cw_a = np.ascontiguousarray(cw, dtype=np.float32); keep.append(cw_a)
                    al_a, al_p = _f32(f"{p}.ssm_alpha.weight"); keep.append(al_a)
                    be_a, be_p = _f32(f"{p}.ssm_beta.weight"); keep.append(be_a)
                    sa_a, sa_p = _f32(f"{p}.ssm_a"); keep.append(sa_a)
                    dt_a, dt_p = _f32(f"{p}.ssm_dt.bias"); keep.append(dt_a)
                    sn_a, sn_p = _f32(f"{p}.ssm_norm.weight"); keep.append(sn_a)
                    aq = ak = av = ao = (None, 0, 0, 0)
                    has_qg = 0
                    qn_p = kn_p = 0
                else:
                    qkv = ag = so = (None, 0, 0, 0)
                    cw_a = None
                    al_p = be_p = sa_p = dt_p = sn_p = 0
                    aq = _q8(f"{p}.attn_q.weight"); keep.append(aq[0])
                    true_q = self._true_shapes.get(f"{p}.attn_q.weight")
                    q_out_dim = int(true_q[0]) if true_q else (aq[2] * 32)
                    has_qg = 1 if q_out_dim == (2 * n_heads * head_dim) else 0
                    ak = _q8(f"{p}.attn_k.weight"); keep.append(ak[0])
                    av = _q8(f"{p}.attn_v.weight"); keep.append(av[0])
                    ao = _q8(f"{p}.attn_output.weight"); keep.append(ao[0])
                    qn_a, qn_p = _f32(f"{p}.attn_q_norm.weight"); keep.append(qn_a)
                    kn_a, kn_p = _f32(f"{p}.attn_k_norm.weight"); keep.append(kn_a)

                fg = _q8(f"{p}.ffn_gate.weight"); keep.append(fg[0])
                fu = _q8(f"{p}.ffn_up.weight"); keep.append(fu[0])
                fd = _q8(f"{p}.ffn_down.weight"); keep.append(fd[0])

                rc = lib.hearth_qwen35_set_layer_weights(
                    ctx, il, 1 if is_full else 0,
                    an_p, fnm_p,
                    qkv[1], qkv[2], qkv[3], ag[1], ag[2], ag[3], so[1], so[2], so[3],
                    int(cw_a.ctypes.data) if cw_a is not None else 0, al_p, be_p, sa_p, dt_p, sn_p,
                    aq[1], aq[2], aq[3], has_qg, ak[1], ak[2], ak[3], av[1], av[2], av[3], ao[1], ao[2], ao[3],
                    qn_p, kn_p,
                    fg[1], fg[2], fg[3], fu[1], fu[2], fu[3], fd[1], fd[2], fd[3],
                )
                if rc != 0:
                    raise RuntimeError(f"set_layer_weights({il}) failed")

            if lib.hearth_qwen35_finalize(ctx) != 0:
                raise RuntimeError("finalize failed")
            self._qwen35_gpu_ctx = ctx
        except Exception:
            lib.hearth_qwen35_destroy(ctx)
            self._qwen35_gpu_ctx = None

    def _init_dense_gpu_runner(self, max_ctx: int) -> None:
        lib = self.npu._lib
        if lib is None or not hasattr(lib, "hearth_dense_create"):
            return
        if self._dense_gpu_ctx is not None:
            lib.hearth_dense_destroy(self._dense_gpu_ctx)
            self._dense_gpu_ctx = None
        cfg = self._config
        n_layers = int(cfg["num_hidden_layers"])
        head_dim = int(cfg["head_dim"])
        if head_dim > 256 or (head_dim % 2) != 0:
            return
        lib.hearth_dense_create.restype = ctypes.c_void_p
        lib.hearth_dense_create.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ]
        lib.hearth_dense_destroy.argtypes = [ctypes.c_void_p]
        lib.hearth_dense_destroy.restype = None
        lib.hearth_dense_set_global_weights.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ]
        lib.hearth_dense_set_global_weights.restype = ctypes.c_int
        lib.hearth_dense_set_layer_weights.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
        ]
        lib.hearth_dense_set_layer_weights.restype = ctypes.c_int
        lib.hearth_dense_finalize.argtypes = [ctypes.c_void_p]
        lib.hearth_dense_finalize.restype = ctypes.c_int
        lib.hearth_dense_step_topk.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.hearth_dense_step_topk.restype = ctypes.c_int
        lib.hearth_dense_prefill_topk.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.hearth_dense_prefill_topk.restype = ctypes.c_int

        source_arch = str(cfg.get("source_architecture") or "").strip().lower()
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        post_eps = float(cfg.get("post_norm_eps") or (1e-8 if source_arch == "muse-glimmer" else eps))
        rope_theta = float(cfg.get("rope_theta", 10000.0))
        rope_type_str = _infer_rope_type(cfg)
        rope_type_int = 2 if rope_type_str == "neox" else 0
        vocab_size = int(cfg.get("vocab_size_unpadded") or cfg["vocab_size"])

        ctx = lib.hearth_dense_create(
            int(cfg["hidden_size"]), n_layers, int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"]),
            head_dim, int(cfg["intermediate_size"]), vocab_size, int(max_ctx),
            rope_type_int, eps, post_eps, rope_theta,
        )
        if not ctx:
            return

        def _f32(key: str) -> tuple[np.ndarray | None, int]:
            if key not in self._available_keys:
                return None, 0
            arr = np.ascontiguousarray(self._get_f32(key), dtype=np.float32)
            return arr, int(arr.ctypes.data)

        def _q8(key: str) -> tuple[np.ndarray | None, int, int, int]:
            if key not in self._available_keys:
                return None, 0, 0, 0
            w = self._get_tensor(key)
            if w.ndim != 3 or w.shape[2] != 8704:
                raise RuntimeError(f"Non-Q8NX weight {key} shape={w.shape}")
            wc = np.ascontiguousarray(w)
            return wc, int(wc.ctypes.data), int(wc.shape[0]), int(wc.shape[1])

        try:
            fn_a, fn_p = _f32("model.norm.weight")
            lm_key = "lm_head.weight" if "lm_head.weight" in self._available_keys else "model.embed_tokens.weight"
            lm_a, lm_p, lm_rb, lm_kc = _q8(lm_key)
            if lib.hearth_dense_set_global_weights(ctx, fn_p, lm_p, lm_rb, lm_kc) != 0:
                raise RuntimeError("set_global_weights failed")

            sw = int(cfg.get("sliding_window", 0) or 0)
            pattern = int(cfg.get("sliding_window_pattern", 0) or 0)
            nope_global = bool(cfg.get("nope_global_layers", source_arch == "muse-glimmer"))
            base_rope_dim = int(cfg.get("rope_dim", head_dim))

            for il in range(n_layers):
                p = f"model.layers.{il}"
                keep: list[Any] = []
                an_a, an_p = _f32(f"{p}.attn_norm.weight"); keep.append(an_a)
                ffn_n_k = f"{p}.ffn_norm.weight" if f"{p}.ffn_norm.weight" in self._available_keys else f"{p}.post_attention_norm.weight"
                fnm_a, fnm_p = _f32(ffn_n_k); keep.append(fnm_a)
                pan_a, pan_p = _f32(f"{p}.post_attention_norm.weight"); keep.append(pan_a)
                pfn_a, pfn_p = _f32(f"{p}.post_ffw_norm.weight"); keep.append(pfn_a)

                aq = _q8(f"{p}.attn_q.weight"); keep.append(aq[0])
                ak = _q8(f"{p}.attn_k.weight"); keep.append(ak[0])
                av = _q8(f"{p}.attn_v.weight"); keep.append(av[0])
                ag = _q8(f"{p}.attn_gate.weight"); keep.append(ag[0])
                ao = _q8(f"{p}.attn_output.weight"); keep.append(ao[0])

                qb_a, qb_p = _f32(f"{p}.attn_q.bias"); keep.append(qb_a)
                kb_a, kb_p = _f32(f"{p}.attn_k.bias"); keep.append(kb_a)
                vb_a, vb_p = _f32(f"{p}.attn_v.bias"); keep.append(vb_a)
                qn_a, qn_p = _f32(f"{p}.attn_q_norm.weight"); keep.append(qn_a)
                kn_a, kn_p = _f32(f"{p}.attn_k_norm.weight"); keep.append(kn_a)

                fg = _q8(f"{p}.ffn_gate.weight"); keep.append(fg[0])
                fu = _q8(f"{p}.ffn_up.weight"); keep.append(fu[0])
                fd = _q8(f"{p}.ffn_down.weight"); keep.append(fd[0])

                is_global = sw > 0 and pattern > 0 and ((il + 1) % pattern) == 0
                swa_w = sw if (sw > 0 and pattern > 0 and not is_global) else 0
                rdim = 0 if (nope_global and is_global) else base_rope_dim

                rc = lib.hearth_dense_set_layer_weights(
                    ctx, il,
                    an_p, fnm_p, pan_p, pfn_p,
                    aq[1], aq[2], aq[3], ak[1], ak[2], ak[3], av[1], av[2], av[3],
                    ag[1], ag[2], ag[3], ao[1], ao[2], ao[3],
                    qb_p, kb_p, vb_p, qn_p, kn_p,
                    fg[1], fg[2], fg[3], fu[1], fu[2], fu[3], fd[1], fd[2], fd[3],
                    swa_w, rdim,
                )
                if rc != 0:
                    raise RuntimeError(f"set_layer_weights({il}) failed")

            if lib.hearth_dense_finalize(ctx) != 0:
                raise RuntimeError("finalize failed")
            self._dense_gpu_ctx = ctx
        except Exception:
            lib.hearth_dense_destroy(ctx)
            self._dense_gpu_ctx = None

    def request_cancel(self) -> None:
        """Signal any active generation or prefill on this runner to stop cleanly."""
        self._cancel_event.set()

    def close(self) -> None:
        self._cancel_event.set()
        with self._lock:
            if self._dense_gpu_ctx is not None and self.npu._lib is not None:
                self.npu._lib.hearth_dense_destroy(self._dense_gpu_ctx)
                self._dense_gpu_ctx = None
            if self._qwen35_gpu_ctx is not None and self.npu._lib is not None:
                self.npu._lib.hearth_qwen35_destroy(self._qwen35_gpu_ctx)
                self._qwen35_gpu_ctx = None
            self._weights_cache.clear()
            self._f32_cache.clear()
            self._weights_cache_bytes = 0
            sf = self._sf
            self._sf = None
            if sf is not None:
                sf.close()
            self._available_keys.clear()
            self._prefix_tokens.clear()
            self._prefix_states.clear()
            self._prefix_atime.clear()
            self._prefix_kind.clear()
            self._loaded_context_length = None

    def _get_tensor(self, key: str) -> np.ndarray:
        assert self._sf is not None
        return self._sf.get_tensor(key)

    def _get_f32(self, key: str) -> np.ndarray:
        cached = self._f32_cache.get(key)
        if cached is not None:
            return cached
        raw = self._get_tensor(key)
        if raw.dtype == np.float32 and raw.flags.c_contiguous:
            arr = raw
        else:
            arr = np.ascontiguousarray(raw, dtype=np.float32)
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
                # GGUF qwen35 / ggml_gated_delta_net indexes q/k via `iv1 % n_kh`
                # (tiled `[0..n_kh-1, 0..n_kh-1]`), NOT interleaved `[0,0, 1,1, ...]`.
                rep = n_vh // n_kh
                q = np.tile(q, (1, rep, 1))
                k = np.tile(k, (1, rep, 1))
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

        # Sliding-window pattern (Gemma / Muse-Glimmer): every `pattern`-th layer is global,
        # the rest use local SWA. Muse-Glimmer also drops RoPE (NoPE) on global layers.
        source_arch = str(cfg.get("source_architecture") or "").strip().lower()
        sw = int(cfg.get("sliding_window", 0) or 0)
        pattern = int(cfg.get("sliding_window_pattern", 0) or 0)
        is_global_layer = sw > 0 and pattern > 0 and ((layer + 1) % pattern) == 0
        window = sw if (sw > 0 and pattern > 0 and not is_global_layer) else None
        nope_global = bool(cfg.get("nope_global_layers", source_arch == "muse-glimmer"))
        if not (nope_global and is_global_layer):
            rope_type = _infer_rope_type(cfg)
            q = _apply_rope_batch(q, start_pos, rope_dim, rope_theta, rope_type=rope_type)
            k = _apply_rope_batch(k, start_pos, rope_dim, rope_theta, rope_type=rope_type)

        # Gated attention (e.g. muse-glimmer): a per-head sigmoid gate projected from
        # the same normalized input as Q/K/V, applied to the attention output before
        # o_proj. Without it the residual stream is wrong and decode degenerates.
        q_gate = None
        if f"{p}.attn_gate.weight" in self._available_keys:
            gate = self._linear_batch(xn, f"{p}.attn_gate.weight", stats_acc)
            q_gate = gate.reshape(m, n_heads, head_dim)
        attn_flat = _gqa_attention_batch(q, k, v, state["kv"][layer], q_gate=q_gate, window=window)
        attn_out = self._linear_batch(attn_flat, f"{p}.attn_output.weight", stats_acc)
        post_eps = float(cfg.get("post_norm_eps") or (1e-8 if source_arch == "muse-glimmer" else eps))
        # Sandwich norm on the attention branch before the residual add.
        if f"{p}.post_attention_norm.weight" in self._available_keys:
            attn_out = _rms_norm(attn_out, self._get_f32(f"{p}.post_attention_norm.weight"), post_eps)
        x = x + attn_out

        norm_key = f"{p}.ffn_norm.weight" if f"{p}.ffn_norm.weight" in self._available_keys else f"{p}.post_attention_norm.weight"
        xf = _rms_norm(x, self._get_f32(norm_key), eps)
        gate = self._linear_batch(xf, f"{p}.ffn_gate.weight", stats_acc)
        up = self._linear_batch(xf, f"{p}.ffn_up.weight", stats_acc)
        down = self._linear_batch(_silu(gate) * up, f"{p}.ffn_down.weight", stats_acc)
        # Sandwich norm on the FFN branch before the residual add.
        if f"{p}.post_ffw_norm.weight" in self._available_keys:
            down = _rms_norm(down, self._get_f32(f"{p}.post_ffw_norm.weight"), post_eps)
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

    @property
    def _has_mtp(self) -> bool:
        return (
            self._mtp_enabled
            and int(self._config.get("mtp_num_hidden_layers", 0) or 0) > 0
            and "model.mtp.0.nextn.eh_proj.weight" in self._available_keys
            and "model.mtp.0.nextn.enorm.weight" in self._available_keys
            and "model.mtp.0.nextn.hnorm.weight" in self._available_keys
        )

    def _embed_tokens(self, token_ids: list[int]) -> np.ndarray:
        assert self._sf is not None
        cfg = self._config
        if hasattr(self._sf, "get_embedding_rows"):
            x = self._sf.get_embedding_rows(token_ids)
        else:
            emb_tbl = self._sf.get_tensor("model.embed_tokens.weight")
            vocab_n = emb_tbl.shape[0]
            m = len(token_ids)
            if m == 1:
                tid = int(token_ids[0]) % vocab_n
                x = np.ascontiguousarray(emb_tbl[tid, :], dtype=np.float32)[None, :]
            else:
                idx = np.fromiter((int(raw_tid) % vocab_n for raw_tid in token_ids), dtype=np.int64, count=m)
                x = np.ascontiguousarray(emb_tbl[idx, :], dtype=np.float32)
        source_arch = str(cfg.get("source_architecture") or "").strip().lower()
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        if bool(cfg.get("embed_rms_norm", source_arch == "muse-glimmer")):
            x = _rms_norm(x, None, eps)
        else:
            emb_scale = float(cfg.get("embedding_scale", 1.0) or 1.0)
            if emb_scale != 1.0:
                x = x * np.float32(emb_scale)
        return x

    def _apply_lm_head(self, x_rows: np.ndarray, stats_acc: dict[str, float]) -> np.ndarray:
        cfg = self._config
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        x_norm = _rms_norm(x_rows, self._get_f32("model.norm.weight"), eps)
        logits = self._linear_batch(x_norm, "lm_head.weight", stats_acc)
        logit_scale = float(cfg.get("logit_scale", 1.0) or 1.0)
        if logit_scale != 1.0:
            logits = logits * np.float32(logit_scale)
        softcap = float(cfg.get("final_logit_softcapping", 0.0) or 0.0)
        if softcap > 0:
            logits = np.float32(softcap) * np.tanh(logits / np.float32(softcap))
        return logits

    def _mtp_draft_token(
        self,
        prev_hidden: np.ndarray,
        next_token_id: int,
        pos: int,
        mtp_kv: dict[str, Any],
        stats_acc: dict[str, float],
    ) -> int:
        """Predict 1 speculative lookahead token via the Qwen3.5 MTP (NextN) decoder block."""
        cfg = self._config
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        p = "model.mtp.0"
        e = self._embed_tokens([next_token_id])  # (1, hidden)
        e_norm = _rms_norm(e, self._get_f32(f"{p}.nextn.enorm.weight"), eps)
        h_norm = _rms_norm(prev_hidden, self._get_f32(f"{p}.nextn.hnorm.weight"), eps)
        eh = np.concatenate([e_norm, h_norm], axis=-1)
        x = self._linear_batch(eh, f"{p}.nextn.eh_proj.weight", stats_acc)

        # Single full-attention Qwen3.5 MTP decoder block
        xn = _rms_norm(x, self._get_f32(f"{p}.attn_norm.weight"), eps)
        n_heads = int(cfg["num_attention_heads"])
        n_kv = int(cfg["num_key_value_heads"])
        head_dim = int(cfg["head_dim"])
        rope_dim = int(cfg.get("rope_dim", 64))
        rope_theta = float(cfg.get("rope_theta", 10000000.0))

        q_proj = self._linear_batch(xn, f"{p}.attn_q.weight", stats_acc)
        k_proj = self._linear_batch(xn, f"{p}.attn_k.weight", stats_acc)
        v_proj = self._linear_batch(xn, f"{p}.attn_v.weight", stats_acc)
        if q_proj.shape[1] == (2 * n_heads * head_dim):
            qg = q_proj.reshape(1, n_heads, 2, head_dim)
            q, q_gate = qg[:, :, 0, :], qg[:, :, 1, :]
        else:
            q, q_gate = q_proj.reshape(1, n_heads, head_dim), None
        k = k_proj.reshape(1, n_kv, head_dim)
        v = v_proj.reshape(1, n_kv, head_dim)
        if f"{p}.attn_q_norm.weight" in self._available_keys:
            q = _rms_norm(q, self._get_f32(f"{p}.attn_q_norm.weight"), eps)
        if f"{p}.attn_k_norm.weight" in self._available_keys:
            k = _rms_norm(k, self._get_f32(f"{p}.attn_k_norm.weight"), eps)
        q = _apply_rope_batch(q, pos, rope_dim, rope_theta, rope_type=_infer_rope_type(cfg))
        k = _apply_rope_batch(k, pos, rope_dim, rope_theta, rope_type=_infer_rope_type(cfg))
        attn_flat = _gqa_attention_batch(q, k, v, mtp_kv, q_gate=q_gate)
        x = x + self._linear_batch(attn_flat, f"{p}.attn_output.weight", stats_acc)

        norm_key = f"{p}.post_attention_norm.weight" if f"{p}.post_attention_norm.weight" in self._available_keys else f"{p}.ffn_norm.weight"
        xf = _rms_norm(x, self._get_f32(norm_key), eps)
        gate = self._linear_batch(xf, f"{p}.ffn_gate.weight", stats_acc)
        up = self._linear_batch(xf, f"{p}.ffn_up.weight", stats_acc)
        x = x + self._linear_batch(_silu(gate) * up, f"{p}.ffn_down.weight", stats_acc)

        head_norm_key = f"{p}.nextn.shared_head_norm.weight" if f"{p}.nextn.shared_head_norm.weight" in self._available_keys else "model.norm.weight"
        head_w_key = f"{p}.nextn.shared_head_head.weight" if f"{p}.nextn.shared_head_head.weight" in self._available_keys else "lm_head.weight"
        x_head = _rms_norm(x, self._get_f32(head_norm_key), eps)
        draft_logits = self._linear_batch(x_head, head_w_key, stats_acc)[0]
        return int(np.argmax(draft_logits))

    def _forward_tokens_batch(
        self,
        token_ids: list[int],
        start_pos: int,
        state: dict[str, Any],
        *,
        compute_logits: bool,
        return_all_logits: bool = False,
        return_hidden: bool = False,
    ) -> tuple[Any, dict[str, float]]:
        cfg = self._config
        x = self._embed_tokens(token_ids)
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
            if return_all_logits:
                logits = self._apply_lm_head(x, stats_acc)  # (M, vocab)
            else:
                logits = self._apply_lm_head(x[-1:, :], stats_acc)[0]  # (vocab,)
        if return_hidden:
            return (logits, x[-1:, :].copy()), stats_acc
        return logits, stats_acc

    def _forward_parallel_slots(
        self,
        token_ids: list[int],
        positions: list[int],
        states: list[dict[str, Any]],
    ) -> tuple[np.ndarray, dict[str, float]]:
        """True weight-sharing batched decode across `B` concurrent requests!

        All linear projections (`Q/K/V/O`, `FFN`, `lm_head`) execute as a single `(B, hidden)`
        batched GEMM reading model weights ONCE for all `B` active requests, while each slot
        updates its own KV cache / DeltaNet state at its own sequence position.
        """
        cfg = self._config
        b = len(token_ids)
        x = self._embed_tokens(token_ids)  # (B, hidden)
        stats_acc = {"npu_kernel_us": 0.0, "npu_total_us": 0.0, "npu_dispatches": 0.0}
        n_layers = int(cfg["num_hidden_layers"])
        is_qwen35 = cfg.get("model_type") == "qwen35"
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        source_arch = str(cfg.get("source_architecture") or "").strip().lower()
        rope_type = _infer_rope_type(cfg)

        for l in range(n_layers):
            p = f"model.layers.{l}"
            xn = _rms_norm(x, self._get_f32(f"{p}.attn_norm.weight"), eps)
            if is_qwen35:
                interval = int(cfg.get("full_attention_interval", 4))
                is_full_attn = ((l + 1) % interval) == 0
                if not is_full_attn:
                    qkv_all = self._linear_batch(xn, f"{p}.attn_qkv.weight", stats_acc)
                    z_all = self._linear_batch(xn, f"{p}.attn_gate.weight", stats_acc)
                    alpha_all = self._linear_batch(xn, f"{p}.ssm_alpha.weight", stats_acc)
                    beta_all = self._linear_batch(xn, f"{p}.ssm_beta.weight", stats_acc)
                    conv_w = self._get_f32(f"{p}.ssm_conv1d.weight")
                    conv_k = int(cfg.get("linear_conv_kernel_dim", 4))
                    if conv_w.shape[0] != conv_k and conv_w.shape[1] == conv_k:
                        conv_w = conv_w.T
                    n_kh = int(cfg.get("linear_num_key_heads", 16))
                    k_dim = int(cfg.get("linear_key_head_dim", 128))
                    n_vh = int(cfg.get("linear_num_value_heads", 16))
                    v_dim = int(cfg.get("linear_value_head_dim", 128))
                    qk_size = n_kh * k_dim
                    ssm_a = self._get_f32(f"{p}.ssm_a")
                    dt_bias = self._get_f32(f"{p}.ssm_dt.bias")
                    ssm_norm_w = self._get_f32(f"{p}.ssm_norm.weight")
                    y_gated_all = np.empty((b, n_vh * v_dim), dtype=np.float32)
                    lib = self.npu._lib
                    for i in range(b):
                        buf = states[i]["conv"][l]
                        qkv_i = qkv_all[i : i + 1]
                        padded = np.concatenate([buf[1:], qkv_i], axis=0)
                        conv_acc = np.zeros_like(qkv_i)
                        for k_idx in range(conv_k):
                            conv_acc += padded[k_idx : k_idx + 1] * conv_w[k_idx]
                        buf[:-1] = buf[1:]
                        buf[-1:] = qkv_i
                        qkv_conv = _silu(conv_acc)
                        q = _l2_norm_rows(qkv_conv[:, 0:qk_size].reshape(1, n_kh, k_dim)) * np.float32(1.0 / np.sqrt(float(k_dim)))
                        k = _l2_norm_rows(qkv_conv[:, qk_size : 2 * qk_size].reshape(1, n_kh, k_dim))
                        v = np.ascontiguousarray(qkv_conv[:, 2 * qk_size : 2 * qk_size + n_vh * v_dim].reshape(1, n_vh, v_dim), dtype=np.float32)
                        if n_vh > n_kh and (n_vh % n_kh) == 0:
                            rep = n_vh // n_kh
                            q = np.tile(q, (1, rep, 1))
                            k = np.tile(k, (1, rep, 1))
                        q = np.ascontiguousarray(q, dtype=np.float32)
                        k = np.ascontiguousarray(k, dtype=np.float32)
                        decay = np.ascontiguousarray(np.exp(np.clip(ssm_a[None, :] * _softplus(alpha_all[i : i + 1] + dt_bias[None, :]), -50.0, 0.0)), dtype=np.float32)
                        beta = np.ascontiguousarray(_sigmoid(beta_all[i : i + 1]), dtype=np.float32)
                        S = states[i]["ssm"][l]
                        y_h = np.empty((1, n_vh, v_dim), dtype=np.float32)
                        if lib is not None and hasattr(lib, "hearth_deltanet_batch_f32"):
                            rc = lib.hearth_deltanet_batch_f32(
                                S.ctypes.data, q.ctypes.data, k.ctypes.data, v.ctypes.data,
                                decay.ctypes.data, beta.ctypes.data, y_h.ctypes.data,
                                1, int(n_vh), int(k_dim), int(v_dim),
                            )
                            if rc != 0:
                                raise RuntimeError(f"hearth_deltanet_batch_f32 failed rc={rc}")
                        else:
                            S *= decay[0][:, None, None]
                            v_pred = np.einsum("hkv,hk->hv", S, k[0])
                            delta = (v[0] - v_pred) * beta[0][:, None]
                            S += k[0][:, :, None] * delta[:, None, :]
                            y_h[0] = np.einsum("hkv,hk->hv", S, q[0])
                        y_h = _rms_norm(y_h, ssm_norm_w, eps)
                        y_gated_all[i] = (y_h * _silu(z_all[i : i + 1].reshape(1, n_vh, v_dim))).reshape(-1)
                    attn_out = self._linear_batch(y_gated_all, f"{p}.ssm_out.weight", stats_acc)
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
                        qg = q_proj.reshape(b, n_heads, 2, head_dim)
                        q_all, qg_all = qg[:, :, 0, :], qg[:, :, 1, :]
                    else:
                        q_all, qg_all = q_proj.reshape(b, n_heads, head_dim), None
                    k_all = k_proj.reshape(b, n_kv, head_dim)
                    v_all = v_proj.reshape(b, n_kv, head_dim)
                    if f"{p}.attn_q_norm.weight" in self._available_keys:
                        q_all = _rms_norm(q_all, self._get_f32(f"{p}.attn_q_norm.weight"), eps)
                    if f"{p}.attn_k_norm.weight" in self._available_keys:
                        k_all = _rms_norm(k_all, self._get_f32(f"{p}.attn_k_norm.weight"), eps)
                    attn_flat_all = np.empty((b, n_heads * head_dim), dtype=np.float32)
                    for i in range(b):
                        qi = _apply_rope_batch(q_all[i : i + 1], positions[i], rope_dim, rope_theta, rope_type=rope_type)
                        ki = _apply_rope_batch(k_all[i : i + 1], positions[i], rope_dim, rope_theta, rope_type=rope_type)
                        qgi = qg_all[i : i + 1] if qg_all is not None else None
                        attn_flat_all[i] = _gqa_attention_batch(qi, ki, v_all[i : i + 1], states[i]["kv"][l], q_gate=qgi)[0]
                    attn_out = self._linear_batch(attn_flat_all, f"{p}.attn_output.weight", stats_acc)
                x = x + attn_out
                norm_key = f"{p}.post_attention_norm.weight" if f"{p}.post_attention_norm.weight" in self._available_keys else f"{p}.ffn_norm.weight"
                xf = _rms_norm(x, self._get_f32(norm_key), eps)
                gate = self._linear_batch(xf, f"{p}.ffn_gate.weight", stats_acc)
                up = self._linear_batch(xf, f"{p}.ffn_up.weight", stats_acc)
                x = x + self._linear_batch(_silu(gate) * up, f"{p}.ffn_down.weight", stats_acc)
            else:
                n_heads = int(cfg["num_attention_heads"])
                n_kv = int(cfg["num_key_value_heads"])
                head_dim = int(cfg["head_dim"])
                rope_dim = int(cfg.get("rope_dim", head_dim))
                rope_theta = float(cfg.get("rope_theta", 10000.0))
                q_all = self._linear_batch(xn, f"{p}.attn_q.weight", stats_acc)
                k_all = self._linear_batch(xn, f"{p}.attn_k.weight", stats_acc)
                v_all = self._linear_batch(xn, f"{p}.attn_v.weight", stats_acc)
                if f"{p}.attn_q.bias" in self._available_keys:
                    q_all = q_all + self._get_f32(f"{p}.attn_q.bias")[None, :]
                if f"{p}.attn_k.bias" in self._available_keys:
                    k_all = k_all + self._get_f32(f"{p}.attn_k.bias")[None, :]
                if f"{p}.attn_v.bias" in self._available_keys:
                    v_all = v_all + self._get_f32(f"{p}.attn_v.bias")[None, :]
                q_all = q_all.reshape(b, n_heads, head_dim)
                k_all = k_all.reshape(b, n_kv, head_dim)
                v_all = v_all.reshape(b, n_kv, head_dim)
                if f"{p}.attn_q_norm.weight" in self._available_keys:
                    q_all = _rms_norm(q_all, self._get_f32(f"{p}.attn_q_norm.weight"), eps)
                if f"{p}.attn_k_norm.weight" in self._available_keys:
                    k_all = _rms_norm(k_all, self._get_f32(f"{p}.attn_k_norm.weight"), eps)
                sw = int(cfg.get("sliding_window", 0) or 0)
                pattern = int(cfg.get("sliding_window_pattern", 0) or 0)
                is_global_layer = sw > 0 and pattern > 0 and ((l + 1) % pattern) == 0
                window = sw if (sw > 0 and pattern > 0 and not is_global_layer) else None
                nope_global = bool(cfg.get("nope_global_layers", source_arch == "muse-glimmer"))
                qg_all = None
                if f"{p}.attn_gate.weight" in self._available_keys:
                    qg_all = self._linear_batch(xn, f"{p}.attn_gate.weight", stats_acc).reshape(b, n_heads, head_dim)
                attn_flat_all = np.empty((b, n_heads * head_dim), dtype=np.float32)
                for i in range(b):
                    qi = q_all[i : i + 1]
                    ki = k_all[i : i + 1]
                    if not (nope_global and is_global_layer):
                        qi = _apply_rope_batch(qi, positions[i], rope_dim, rope_theta, rope_type=rope_type)
                        ki = _apply_rope_batch(ki, positions[i], rope_dim, rope_theta, rope_type=rope_type)
                    qgi = qg_all[i : i + 1] if qg_all is not None else None
                    attn_flat_all[i] = _gqa_attention_batch(qi, ki, v_all[i : i + 1], states[i]["kv"][l], q_gate=qgi, window=window)[0]
                attn_out = self._linear_batch(attn_flat_all, f"{p}.attn_output.weight", stats_acc)
                post_eps = float(cfg.get("post_norm_eps") or (1e-8 if source_arch == "muse-glimmer" else eps))
                if f"{p}.post_attention_norm.weight" in self._available_keys:
                    attn_out = _rms_norm(attn_out, self._get_f32(f"{p}.post_attention_norm.weight"), post_eps)
                x = x + attn_out
                norm_key = f"{p}.ffn_norm.weight" if f"{p}.ffn_norm.weight" in self._available_keys else f"{p}.post_attention_norm.weight"
                xf = _rms_norm(x, self._get_f32(norm_key), eps)
                gate = self._linear_batch(xf, f"{p}.ffn_gate.weight", stats_acc)
                up = self._linear_batch(xf, f"{p}.ffn_up.weight", stats_acc)
                down = self._linear_batch(_silu(gate) * up, f"{p}.ffn_down.weight", stats_acc)
                if f"{p}.post_ffw_norm.weight" in self._available_keys:
                    down = _rms_norm(down, self._get_f32(f"{p}.post_ffw_norm.weight"), post_eps)
                x = x + down

        logits_all = self._apply_lm_head(x, stats_acc)  # (B, vocab)
        return logits_all, stats_acc

    def _ensure_parallel_worker(self) -> None:
        with self._parallel_cond:
            if self._parallel_worker is None or not self._parallel_worker.is_alive():
                t = threading.Thread(target=self._parallel_decode_loop, name="hearth-npu-parallel-decode", daemon=True)
                t.start()
                self._parallel_worker = t

    def _parallel_decode_loop(self) -> None:
        """Background lockstep scheduler for batched multi-slot parallel decode."""
        while True:
            with self._parallel_cond:
                while not self._parallel_slots:
                    self._parallel_cond.wait(timeout=5.0)
                    if not self._parallel_slots and not self.is_loaded:
                        return
                # Brief 2 ms coalescing window so sibling decode threads join the same
                # weight-sharing batched forward pass instead of running 1-by-1.
                if len(self._parallel_slots) < self._max_parallel:
                    self._parallel_cond.wait(timeout=0.002)
                batch = list(self._parallel_slots[: self._max_parallel])

            # Execute one lockstep batched decode step for all active slots
            try:
                with self._step_lock:
                    if not self.is_loaded:
                        for slot in batch:
                            slot["q"].put(("error", RuntimeError("Model unloaded during parallel decode.")))
                        with self._parallel_cond:
                            for slot in batch:
                                if slot in self._parallel_slots:
                                    self._parallel_slots.remove(slot)
                        continue
                    tids = [int(s["next_id"]) for s in batch]
                    positions = [int(s["pos"]) for s in batch]
                    states = [s["state"] for s in batch]
                    if len(batch) == 1:
                        logits_1, st = self._forward_tokens_batch(tids, positions[0], states[0], compute_logits=True)
                        logits_rows = [logits_1]
                    else:
                        logits_mat, st = self._forward_parallel_slots(tids, positions, states)
                        logits_rows = [logits_mat[i] for i in range(len(batch))]
                for i, slot in enumerate(batch):
                    slot["q"].put(("logits", logits_rows[i], st, len(batch)))
            except Exception as exc:
                for slot in batch:
                    slot["q"].put(("error", exc))
            finally:
                with self._parallel_cond:
                    for slot in batch:
                        if slot in self._parallel_slots:
                            self._parallel_slots.remove(slot)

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
                if self.gguf_path is not None:
                    store = DirectGgufStore(self.gguf_path)
                    self._sf = store
                    self._config = store.config
                    self._true_shapes = store.true_shapes
                    if self._tokenizer is None:
                        self._tokenizer = Qwen4Tokenizer(store.tokenizer_data)
                else:
                    self._sf = _MmapSafetensors(self.q4nx_path)
                    self._config = self._read_config_meta()
                    self._true_shapes = self._config.get("true_shapes") or {}
                    if self._tokenizer is None:
                        self._tokenizer = Qwen4Tokenizer(self.tok_path)
                self._available_keys = set(self._sf.keys())
                try:
                    self.npu.ensure_pool()
                    self.npu.ensure_slot("q8nx_1024_m7")
                    self.npu.ensure_slot("q8nx_gemm_m16_m7")
                except Exception:
                    pass
                self._loaded_context_length = self.recommended_context_length
        # Release `self._lock` after init so concurrent requests can interleave prefill
        # chunks and coalesce into batched parallel decode (`self._max_parallel > 1`).
        if True:

            assert self._tokenizer is not None
            tok = self._tokenizer
            prompt_ids = None
            if tok.im_start_id is None and tok.chat_template:
                # Non-ChatML model: render its native template (correct turn markers,
                # system preamble, and generation prompt) instead of Qwen4's format.
                native_tools = tools if (tools and tool_choice != "none") else None
                prompt_ids = tok.render_native_chat(
                    messages,
                    tools=native_tools,
                    tool_choice=tool_choice,
                    enable_thinking=enable_thinking,
                )
            if not prompt_ids:
                prompt_ids = tok.format_chat(
                    messages,
                    enable_thinking=enable_thinking,
                    tools=tools,
                    tool_choice=tool_choice,
                )
            if not prompt_ids:
                prompt_ids = [tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id]

            ctx_limit = self._loaded_context_length or self.recommended_context_length
            if len(prompt_ids) >= ctx_limit:
                raise ValueError(
                    f"Prompt length ({len(prompt_ids):,} tokens) exceeds loaded context window ({ctx_limit:,} tokens)."
                )
            effective_max_tokens = min(max(1, int(max_tokens)), max(1, ctx_limit - len(prompt_ids)))
            rng = np.random.default_rng(seed)

            gpu_ctx = self._dense_gpu_ctx or self._qwen35_gpu_ctx
            if gpu_ctx is not None and self.npu._lib is not None:
                lib = self.npu._lib
                is_q35 = self._qwen35_gpu_ctx is not None
                step_fn = lib.hearth_qwen35_step_topk if is_q35 else lib.hearth_dense_step_topk
                if is_q35:
                    lib.hearth_qwen35_reset_state(gpu_ctx)
                topk_vals = np.empty((256,), dtype=np.float32)
                topk_ids = np.empty((256,), dtype=np.uint32)
                t_pre0 = time.perf_counter()
                prefill_fn = lib.hearth_qwen35_prefill_topk if is_q35 else lib.hearth_dense_prefill_topk
                emb_rows = np.ascontiguousarray(
                    self._sf.get_embedding_rows(prompt_ids)
                    if hasattr(self._sf, "get_embedding_rows")
                    else self._get_tensor("model.embed_tokens.weight")[prompt_ids],
                    dtype=np.float32,
                )
                n_p = len(prompt_ids)
                rc = prefill_fn(
                    gpu_ctx, int(emb_rows.ctypes.data), n_p, 0,
                    int(topk_vals.ctypes.data), int(topk_ids.ctypes.data),
                )
                if rc != 0:
                    raise RuntimeError(f"GPU prefill_topk failed rc={rc}")
                prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

                generated_ids: list[int] = []
                prev_text = ""
                finish_reason = "length"
                t_dec0 = time.perf_counter()
                pos = n_p
                emb_tbl = None if hasattr(self._sf, "get_embedding_rows") else self._get_tensor("model.embed_tokens.weight")
                for step in range(effective_max_tokens):
                    if self._cancel_event.is_set():
                        finish_reason = "cancelled"
                        break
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
                    row_f32 = (
                        np.ascontiguousarray(self._sf.get_embedding_rows([next_id])[0], dtype=np.float32)
                        if emb_tbl is None
                        else np.ascontiguousarray(emb_tbl[int(next_id) % emb_tbl.shape[0]], dtype=np.float32)
                    )
                    rc = step_fn(
                        gpu_ctx, int(row_f32.ctypes.data), pos, 1,
                        int(topk_vals.ctypes.data), int(topk_ids.ctypes.data),
                    )
                    if rc != 0:
                        raise RuntimeError(f"GPU decode step failed at pos={pos}")
                    pos += 1

                decode_ms = (time.perf_counter() - t_dec0) * 1000.0
                gen_count = len(generated_ids)
                yield {
                    "type": "done",
                    "finish_reason": finish_reason,
                    "text": prev_text,
                    "generated_ids": generated_ids,
                    "usage": {
                        "prompt_tokens": n_p,
                        "completion_tokens": gen_count,
                        "total_tokens": n_p + gen_count,
                    },
                    "timings": {
                        "backend": "qwen35_vulkan_gpu" if is_q35 else "dense_vulkan_gpu",
                        "prefill_ms": round(prefill_ms, 2),
                        "prefill_tok_per_s": round(n_p / max(prefill_ms / 1000.0, 1e-6), 3),
                        "decode_ms": round(decode_ms, 2),
                        "decode_tok_per_s": round(gen_count / max(decode_ms / 1000.0, 1e-6), 3),
                    },
                }
                return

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
                    with self._step_lock:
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
                        with self._step_lock:
                            if self._has_mtp:
                                (logits, last_hidden), st = self._forward_tokens_batch(
                                    [prompt_ids[-1]], target_pre, state, compute_logits=True, return_hidden=True
                                )
                            else:
                                logits, st = self._forward_tokens_batch(
                                    [prompt_ids[-1]], target_pre, state, compute_logits=True
                                )
                                last_hidden = None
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
                with self._step_lock:
                    if self._has_mtp:
                        (logits, last_hidden), st = self._forward_tokens_batch(
                            prompt_ids, 0, state, compute_logits=True, return_hidden=True
                        )
                    else:
                        logits, st = self._forward_tokens_batch(prompt_ids, 0, state, compute_logits=True)
                        last_hidden = None
                prefill_npu_ms += st["npu_kernel_us"] / 1000.0

            prefill_ms = (time.perf_counter() - t_prefill0) * 1000.0

            generated_ids: list[int] = []
            prev_text = ""
            finish_reason = "cancelled" if cancelled else "length"
            t_decode0 = time.perf_counter()
            decode_npu_ms = 0.0
            pos = total_prompt

            is_muse_protocol = (
                str(self._config.get("source_architecture") or "").strip().lower() == "muse-glimmer"
                or ("<|message|>" in tok.encoder and "<|eom|>" in tok.encoder)
            )
            keep_special_tokens = (
                frozenset({"<tool_call>", "</tool_call>", "<think>", "</think>", "<|start|>", "<|message|>", "<|eom|>"})
                if is_muse_protocol
                else frozenset({"<tool_call>", "</tool_call>", "<think>", "</think>"})
            )

            def _normalize_muse_stream(raw: str) -> str:
                # Convert Muse-Glimmer's ` to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...`
                # into standard `<think>...</think>` + visible response text so Hearth's UI and
                # OpenAI streaming parser display reasoning and final answers cleanly.
                out = raw
                if out.startswith(" to=self<|message|>"):
                    out = "<think>" + out[len(" to=self<|message|>"):]
                elif out.startswith("to=self<|message|>"):
                    out = "<think>" + out[len("to=self<|message|>"):]
                elif out.startswith(" to=user<|message|>"):
                    out = out[len(" to=user<|message|>"):]
                elif out.startswith("to=user<|message|>"):
                    out = out[len("to=user<|message|>"):]
                elif out in (" ", " to", " to=", " to=self", " to=user", "to", "to=", "to=self", "to=user"):
                    return ""
                out = out.replace("<|eom|><|start|>assistant to=user<|message|>", "</think>")
                out = out.replace("<|eom|><|start|>assistant to=self<|message|>", "\n")
                out = out.replace("<|eom|><|start|>assistant", "</think>")
                out = out.replace("<|eom|>", "</think>")
                # Hide incomplete trailing Muse transition prefixes until resolved.
                for partial in (
                    "<|start|>assistant to=user<|message|>",
                    "<|start|>assistant to=user",
                    "<|start|>assistant to=",
                    "<|start|>assistant to",
                    "<|start|>assistant",
                    "<|start|>",
                ):
                    if out.endswith(partial):
                        out = out[: -len(partial)]
                        break
                out = out.replace("<|start|>assistant to=user<|message|>", "")
                out = out.replace("<|message|>", "")
                out = out.replace("<|start|>", "")
                return out

            parallel_max_batch = 1
            mtp_drafted = 0
            mtp_accepted = 0
            mtp_kv: dict[str, Any] = {"k": None, "v": None, "len": 0}
            use_parallel = self._max_parallel > 1
            if use_parallel:
                self._ensure_parallel_worker()
            slot_q: queue.Queue = queue.Queue(maxsize=1)

            def _emit_token(tid: int, step_idx: int) -> dict[str, Any] | None:
                nonlocal prev_text
                generated_ids.append(tid)
                full_text = tok.decode(
                    generated_ids,
                    skip_special=True,
                    keep_special=keep_special_tokens,
                )
                if is_muse_protocol:
                    full_text = _normalize_muse_stream(full_text)
                delta = full_text[len(prev_text):] if len(full_text) >= len(prev_text) else ""
                if len(full_text) >= len(prev_text):
                    prev_text = full_text
                return {"type": "token", "step": step_idx, "token_id": tid, "text": delta} if delta else None

            if not cancelled:
                step = 0
                while step < effective_max_tokens:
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
                    ev = _emit_token(next_id, step)
                    if ev is not None:
                        yield ev
                    step += 1
                    if self._cancel_event.is_set():
                        finish_reason = "cancelled"
                        break
                    if step >= effective_max_tokens:
                        break

                    # Path A: MTP speculative draft + batched M=2 trunk verification (greedy, single-slot)
                    if (
                        self._has_mtp
                        and last_hidden is not None
                        and temperature <= 1e-5
                        and (step + 1) < effective_max_tokens
                        and not self._parallel_slots
                    ):
                        with self._step_lock:
                            draft_stats = {"npu_kernel_us": 0.0, "npu_total_us": 0.0, "npu_dispatches": 0.0}
                            draft_id = self._mtp_draft_token(last_hidden, next_id, pos, mtp_kv, draft_stats)
                            mtp_drafted += 1
                            snap = _clone_state(state)
                            (logits_pair, h_pair_last), st = self._forward_tokens_batch(
                                [next_id, draft_id], pos, state,
                                compute_logits=True, return_all_logits=True, return_hidden=True,
                            )
                            decode_npu_ms += (st["npu_kernel_us"] + draft_stats["npu_kernel_us"]) / 1000.0
                            verify_id = sample_next_token(
                                logits_pair[0],
                                temperature=temperature,
                                top_k=top_k,
                                top_p=top_p,
                                repetition_penalty=repetition_penalty,
                                frequency_penalty=frequency_penalty,
                                presence_penalty=presence_penalty,
                                recent_tokens=generated_ids,
                                rng=rng,
                            )
                            if verify_id == draft_id and draft_id not in tok.stop_token_ids:
                                mtp_accepted += 1
                                ev2 = _emit_token(draft_id, step)
                                if ev2 is not None:
                                    yield ev2
                                step += 1
                                pos += 2
                                logits = logits_pair[1]
                                last_hidden = h_pair_last
                                continue
                            # Mismatch (or draft was stop): restore snapshot and commit only next_id
                            state = snap
                            (logits, last_hidden), st2 = self._forward_tokens_batch(
                                [next_id], pos, state, compute_logits=True, return_hidden=True
                            )
                            decode_npu_ms += st2["npu_kernel_us"] / 1000.0
                            pos += 1
                            continue

                    # Path B: Multi-slot batched parallel decode (coalesces concurrent requests into 1 weight pass)
                    if use_parallel:
                        slot_entry = {"next_id": next_id, "pos": pos, "state": state, "q": slot_q}
                        with self._parallel_cond:
                            self._parallel_slots.append(slot_entry)
                            self._parallel_cond.notify()
                        res = slot_q.get()
                        if res[0] == "error":
                            raise res[1]
                        _, logits, st, bsz = res
                        parallel_max_batch = max(parallel_max_batch, int(bsz))
                        decode_npu_ms += st["npu_kernel_us"] / 1000.0
                        pos += 1
                    else:
                        with self._step_lock:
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
                    "parallel_max_batch": parallel_max_batch,
                    "mtp_drafted": mtp_drafted,
                    "mtp_accepted": mtp_accepted,
                },
            }
