"""Milestone 4 & 5: Full 40-layer autoregressive Qwen4-35B-A3B (`qwen4exp`) NPU2 inference engine.

Uses the pure C++20 OpenMP + 16/32-core SIMD ping-pong NPU runner (`hearth_qwen4_*` in
`libhearth_npu.so`) when available, with automatic fallback to the Python reference runner.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Iterator

import numpy as np
from ml_dtypes import bfloat16
from safetensors import safe_open

from hearth_npu.gguf_direct import DirectGgufStore, inspect_gguf_model, strip_shard_suffix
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

_MAX_RAM_PREFIX_SLOTS = 8
_PREFILL_PROGRESS_CHUNK = 256
_DISK_CHECKPOINT_STRIDE = 2048
_MIN_DISK_CACHE_TOKENS = 256
_MIN_DISK_SAVE_DELTA = 256
_HEAD_HASH_TOKENS = 256
_DEFAULT_DISK_CACHE_MAX_BYTES = 6 * 1024 * 1024 * 1024  # 6 GiB LRU cap


def _default_prefix_cache_root() -> Path:
    override = (os.environ.get("HEARTH_NPU_CACHE_DIR") or "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "hearth-npu" / "prefix_cache"


def _default_prefix_cache_max_bytes() -> int:
    raw = (os.environ.get("HEARTH_NPU_PREFIX_CACHE_MAX_GB") or "").strip()
    if raw:
        try:
            gb = float(raw)
            if gb > 0:
                return int(gb * (1024 ** 3))
        except ValueError:
            pass
    return _DEFAULT_DISK_CACHE_MAX_BYTES


def _tokens_hash(token_ids: list[int]) -> str:
    arr = np.asarray(token_ids, dtype="<i4")
    return hashlib.sha256(arr.tobytes()).hexdigest()[:24]


def _prefix_head_hash(token_ids: list[int]) -> str:
    if len(token_ids) < _HEAD_HASH_TOKENS:
        return ""
    return _tokens_hash(token_ids[:_HEAD_HASH_TOKENS])


class _PrefixDiskCache:
    """Persistent binary KV/DeltaNet/PLE prefix cache with atomic writes and LRU eviction."""

    def __init__(self, cache_dir: Path, *, max_bytes: int = _DEFAULT_DISK_CACHE_MAX_BYTES, enabled: bool = True):
        self.cache_dir = Path(cache_dir)
        self.max_bytes = max(0, int(max_bytes))
        self.enabled = bool(enabled and self.max_bytes > 0)
        self.index_path = self.cache_dir / "index.json"
        self._entries: dict[str, dict[str, Any]] = {}
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded or not self.enabled:
            return
        self._loaded = True
        if not self.index_path.is_file():
            return
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._entries = {}
            return
        if not isinstance(raw, dict):
            self._entries = {}
            return
        cleaned: dict[str, dict[str, Any]] = {}
        for key, meta in raw.items():
            if not isinstance(key, str) or not isinstance(meta, dict):
                continue
            length = meta.get("len")
            if not isinstance(length, int) or length <= 0:
                continue
            cfile = self.cache_file(key)
            tfile = self.tokens_file(key)
            if not cfile.is_file() or not tfile.is_file():
                continue
            try:
                size = cfile.stat().st_size + tfile.stat().st_size
            except OSError:
                continue
            cleaned[key] = {
                "len": int(length),
                "size": int(size),
                "atime": float(meta.get("atime") or 0.0),
                "kind": "system" if meta.get("kind") == "system" else "session",
                "head_hash": str(meta.get("head_hash") or ""),
            }
        self._entries = cleaned

    def _save_index(self) -> None:
        if not self.enabled:
            return
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_dir / "index.json.tmp"
            tmp.write_text(json.dumps(self._entries, sort_keys=True), encoding="utf-8")
            os.replace(tmp, self.index_path)
        except OSError:
            pass

    def cache_file(self, key: str) -> Path:
        return self.cache_dir / f"{key}.hnpucache"

    def tokens_file(self, key: str) -> Path:
        return self.cache_dir / f"{key}.tokens.bin"

    def has_key(self, key: str) -> bool:
        if not self.enabled:
            return False
        self._ensure_loaded()
        return key in self._entries and self.cache_file(key).is_file() and self.tokens_file(key).is_file()

    def touch(self, key: str) -> None:
        if not self.enabled:
            return
        self._ensure_loaded()
        if key in self._entries:
            self._entries[key]["atime"] = time.time()
            self._save_index()

    def remove(self, key: str) -> None:
        self._ensure_loaded()
        self._entries.pop(key, None)
        for path in (self.cache_file(key), self.tokens_file(key)):
            try:
                if path.exists():
                    path.unlink()
            except OSError:
                pass
        self._save_index()

    def find_candidates(self, prompt_ids: list[int], *, min_len: int = 0) -> list[tuple[str, int, Path, str]]:
        """Return matching disk checkpoints sorted longest-first after exact token verification."""
        if not self.enabled or len(prompt_ids) <= 1:
            return []
        self._ensure_loaded()
        if not self._entries:
            return []
        prompt_len = len(prompt_ids)
        incoming_head = _prefix_head_hash(prompt_ids)
        candidates: list[tuple[int, str, dict[str, Any]]] = []
        for key, meta in self._entries.items():
            clen = int(meta.get("len") or 0)
            if clen <= min_len or clen >= prompt_len:
                continue
            head_h = str(meta.get("head_hash") or "")
            if clen >= _HEAD_HASH_TOKENS and head_h and incoming_head and head_h != incoming_head:
                continue
            candidates.append((clen, key, meta))
        if not candidates:
            return []
        candidates.sort(key=lambda item: item[0], reverse=True)
        prompt_arr = np.asarray(prompt_ids, dtype="<i4")
        matched: list[tuple[str, int, Path, str]] = []
        for clen, key, meta in candidates:
            tfile = self.tokens_file(key)
            cfile = self.cache_file(key)
            if not tfile.is_file() or not cfile.is_file():
                continue
            try:
                saved_arr = np.fromfile(tfile, dtype="<i4")
            except OSError:
                continue
            if saved_arr.shape[0] == clen and np.array_equal(saved_arr, prompt_arr[:clen]):
                matched.append((key, clen, cfile, str(meta.get("kind") or "session")))
        return matched

    def record_saved(
        self,
        key: str,
        token_ids: list[int],
        *,
        kind: str,
        supersede_key: str | None = None,
    ) -> bool:
        if not self.enabled:
            return False
        self._ensure_loaded()
        cfile = self.cache_file(key)
        if not cfile.is_file():
            return False
        tfile = self.tokens_file(key)
        tmp_tfile = self.cache_dir / f"{key}.tokens.bin.tmp"
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.asarray(token_ids, dtype="<i4").tofile(tmp_tfile)
            os.replace(tmp_tfile, tfile)
            size = cfile.stat().st_size + tfile.stat().st_size
        except OSError:
            try:
                if tmp_tfile.exists():
                    tmp_tfile.unlink()
            except OSError:
                pass
            return False
        self._entries[key] = {
            "len": len(token_ids),
            "size": int(size),
            "atime": time.time(),
            "kind": "system" if kind == "system" else "session",
            "head_hash": _prefix_head_hash(token_ids),
        }
        if (
            supersede_key
            and supersede_key != key
            and kind == "session"
            and supersede_key in self._entries
            and self._entries[supersede_key].get("kind") == "session"
        ):
            self._entries.pop(supersede_key, None)
            for path in (self.cache_file(supersede_key), self.tokens_file(supersede_key)):
                try:
                    if path.exists():
                        path.unlink()
                except OSError:
                    pass
        self._evict_if_needed(keep_key=key)
        self._save_index()
        return True

    def _evict_if_needed(self, *, keep_key: str | None = None) -> None:
        total = sum(int(m.get("size") or 0) for m in self._entries.values())
        if total <= self.max_bytes:
            return
        # Prefer evicting oldest "session" checkpoints first; only evict "system" if needed.
        order = sorted(
            (k for k in self._entries if k != keep_key),
            key=lambda k: (1 if self._entries[k].get("kind") == "system" else 0, float(self._entries[k].get("atime") or 0.0)),
        )
        for key in order:
            if total <= self.max_bytes:
                break
            meta = self._entries.pop(key, None)
            if meta:
                total -= int(meta.get("size") or 0)
            for path in (self.cache_file(key), self.tokens_file(key)):
                try:
                    if path.exists():
                        path.unlink()
                except OSError:
                    pass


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


def _ngram_propose(seq: list[int], max_k: int, n: int = 3) -> list[int]:
    """Prompt-lookup speculative draft: find the most recent earlier occurrence of the
    trailing `n`-gram in `seq` and propose up to `max_k` tokens that followed it. Free
    (no draft model); effective for repetitive/structured output (code, JSON, lists)."""
    if max_k <= 0 or n < 1 or len(seq) < n + 1:
        return []
    key = tuple(seq[-n:])
    for i in range(len(seq) - n - 1, -1, -1):
        if tuple(seq[i:i + n]) == key:
            return list(seq[i + n: i + n + max_k])
    return []


def sample_next_token(
    logits: np.ndarray,
    *,
    temperature: float = 0.0,
    top_k: int = 20,
    top_p: float = 0.95,
    repetition_penalty: float = 1.0,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    recent_tokens: list[int] | None = None,
    rng: np.random.Generator | None = None,
) -> int:
    lf = logits.astype(np.float32, copy=True)
    if recent_tokens and (repetition_penalty > 1.0 or frequency_penalty != 0.0 or presence_penalty != 0.0):
        window = recent_tokens[-128:]
        counts: dict[int, int] = {}
        vocab_n = lf.shape[0]
        for tid in window:
            if 0 <= tid < vocab_n:
                counts[tid] = counts.get(tid, 0) + 1
        if repetition_penalty > 1.0:
            rp = float(repetition_penalty)
            for tid in counts:
                v = lf[tid]
                lf[tid] = (v / rp) if v > 0.0 else (v * rp)
        if frequency_penalty != 0.0 or presence_penalty != 0.0:
            fp = float(frequency_penalty)
            pp = float(presence_penalty)
            for tid, cnt in counts.items():
                lf[tid] -= fp * cnt + pp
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
        gguf_path: Path | str | None = None,
        prefer_cpp: bool = True,
        prefix_cache_dir: Path | str | None = None,
        prefix_cache_max_bytes: int | None = None,
    ):
        self.npu = npu_engine
        self.gguf_path: Path | None = Path(gguf_path).expanduser().resolve() if gguf_path is not None else None
        if self.gguf_path is not None:
            self.model_dir = Path(model_dir) if model_dir is not None else self.gguf_path.parent
            model_cache_name = strip_shard_suffix(self.gguf_path.name)
        else:
            self.model_dir = Path(model_dir) if model_dir else (DEFAULT_MODELS_DIR / "Qwen4-35B-A3B-NPU2")
            model_cache_name = self.model_dir.name
        self.q4nx_path = self.model_dir / "model.q4nx"
        self.ple_path = self.model_dir / "ple_table.safetensors"
        self.tok_path = self.model_dir / "qwen4_tokenizer.json"
        self.cfg_path = self.model_dir / "config.json"
        self.prefer_cpp = prefer_cpp and self.gguf_path is None

        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._tokenizer: Qwen4Tokenizer | None = None
        self._config: dict[str, Any] = {}
        self._loaded_context_length: int | None = None

        # N-gram speculative decoding: free prompt-lookup drafts verified in one batched
        # target pass (hearth_qwen4_verify_tokens). Every emitted token is sampled from the
        # target's own verified logits. Greedy matches sequential decode except at near-tied
        # top-2 margins (batched M>1 verify kernels are not bit-identical to M=1 decode;
        # see README known limitation); sampling uses one RNG draw per emitted token.
        self.spec_enabled = os.environ.get("HEARTH_NPU_SPECULATIVE", "0").strip() != "0"
        self.spec_k = max(4, min(16, int(os.environ.get("HEARTH_NPU_SPEC_K", "16"))))
        self.spec_ngram_n = max(2, min(8, int(os.environ.get("HEARTH_NPU_SPEC_NGRAM_N", "3"))))

        # C++20 fast runner state (8-slot LRU RAM + persistent binary disk prefix cache)
        self._cpp_ctx: ctypes.c_void_p | None = None
        self._cpp_logits_buf: np.ndarray | None = None
        self._prefix_tokens: dict[int, list[int]] = {}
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

        # Python fallback state
        self._sf: Any = None
        self._ple: LazyPleTable | None = None
        self._output_hc_norm: np.ndarray | None = None
        self._output_hc_down: np.ndarray | None = None
        self._output_hc_up: np.ndarray | None = None
        self._lm_head_w: np.ndarray | None = None

    @property
    def is_ready(self) -> bool:
        if self.gguf_path is not None:
            return self.gguf_path.is_file()
        return self.q4nx_path.is_file() and self.tok_path.is_file()

    @property
    def is_loaded(self) -> bool:
        return self._cpp_ctx is not None or self._sf is not None

    def _read_config_meta(self) -> dict[str, Any]:
        if not self._config:
            if self.gguf_path is not None:
                info = inspect_gguf_model(self.gguf_path) or {}
                self._config = {
                    "model_type": "qwen4exp",
                    "num_hidden_layers": info.get("num_hidden_layers") or 40,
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
        rec = int(raw) if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 512 else 32768
        return min(rec, self.max_context_length)

    @property
    def loaded_context_length(self) -> int | None:
        return self._loaded_context_length if self.is_loaded else None

    def _gpu_decode(self) -> bool:
        lib = self.npu._lib
        return bool(
            self._cpp_ctx and hasattr(lib, "hearth_qwen4_gpu_decode")
            and lib.hearth_qwen4_gpu_decode(self._cpp_ctx)
        )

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
            used_cpp = self._ensure_cpp_loaded(target_ctx)
            if not used_cpp:
                self._ensure_python_loaded()
            self._loaded_context_length = target_ctx
            return {
                "loaded": True,
                "backend": "cpp_vulkan_gpu" if self._gpu_decode() else ("cpp_32core_npu" if used_cpp else "python_ref"),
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
        if self.gguf_path is not None:
            if self._sf is None:
                self._sf = DirectGgufStore(self.gguf_path, target_arch="qwen4exp")
            self._config = self._sf.config
            self._tokenizer = Qwen4Tokenizer(self._sf.tokenizer_data)
            return
        if not self.q4nx_path.is_file():
            raise FileNotFoundError(f"Qwen4 model.q4nx not found at {self.q4nx_path}")
        if not self.tok_path.is_file():
            raise FileNotFoundError(f"Qwen4 tokenizer not found at {self.tok_path}")
        self._config = json.loads(self.cfg_path.read_text(encoding="utf-8")) if self.cfg_path.is_file() else {}
        self._tokenizer = Qwen4Tokenizer(self.tok_path)

    def _ensure_cpp_loaded(self, context_length: int | None = None) -> bool:
        if not self._can_use_cpp():
            return False
        if self._cpp_ctx is not None:
            return True
        pool = self.npu.ensure_pool()
        assert self.npu._lib is not None
        err = ctypes.create_string_buffer(512)
        args = (pool, os.fsencode(self.model_dir), os.fsencode(ROOT / "build"))
        lib = self.npu._lib
        if hasattr(lib, "hearth_qwen4_open_with_context"):
            ctx = lib.hearth_qwen4_open_with_context(
                *args, context_length or self.recommended_context_length, err, len(err)
            )
        else:
            ctx = lib.hearth_qwen4_open(*args, err, len(err))
        if not ctx:
            raise RuntimeError(err.value.decode("utf-8", errors="replace") or "Failed to open C++ Qwen4 runner")
        self._cpp_ctx = ctypes.c_void_p(ctx)
        self._cpp_logits_buf = np.empty((248320,), dtype=np.float32)
        return True

    def _ensure_python_loaded(self) -> None:
        if self.gguf_path is not None:
            if self._sf is None:
                self._sf = DirectGgufStore(self.gguf_path, target_arch="qwen4exp")
            if self._ple is None:
                ple_loc = self._sf.ple_location()
                if ple_loc is not None:
                    self._ple = LazyPleTable.from_gguf(
                        ple_loc["path"],
                        data_start=ple_loc["data_start"],
                        data_nbytes=ple_loc["data_nbytes"],
                        embed_dim=ple_loc["embed_dim"],
                        num_buckets=ple_loc["num_buckets"],
                        ple_cfg=ple_loc["ple_cfg"],
                    )
        else:
            if self._sf is not None:
                return
            self._sf = safe_open(str(self.q4nx_path), framework="numpy", device="cpu")
            if self.ple_path.is_file():
                self._ple = LazyPleTable(self.ple_path)
        if self._output_hc_norm is None:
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
            self._prefix_atime.clear()
            self._prefix_kind.clear()
            if self._ple is not None:
                self._ple.close()
                self._ple = None
            if self._sf is not None and hasattr(self._sf, "close"):
                self._sf.close()
            self._sf = None
            self._output_hc_norm = None
            self._output_hc_down = None
            self._output_hc_up = None
            self._lm_head_w = None
            self._loaded_context_length = None

    def _choose_ram_prefix_slot(
        self,
        tokens: list[int],
        *,
        kind: str,
        preferred_slot: int | None = None,
    ) -> int:
        # 1) Reuse slot if identical tokens are already cached.
        for slot, existing in self._prefix_tokens.items():
            if existing == tokens:
                return slot
        # 2) Supersede the active session's previous RAM slot so one multi-turn chat does not
        #    evict other concurrent projects from the 8-slot cache.
        if (
            kind == "session"
            and preferred_slot is not None
            and 0 <= preferred_slot < _MAX_RAM_PREFIX_SLOTS
            and self._prefix_kind.get(preferred_slot) == "session"
        ):
            return preferred_slot
        # 3) Pick the first unused slot.
        for slot in range(_MAX_RAM_PREFIX_SLOTS):
            if slot not in self._prefix_tokens:
                return slot
        # 4) Evict the least-recently-used "session" slot first; only evict "system" if all slots are "system".
        return min(
            range(_MAX_RAM_PREFIX_SLOTS),
            key=lambda s: (1 if self._prefix_kind.get(s) == "system" else 0, self._prefix_atime.get(s, 0.0)),
        )

    def _save_prefix_checkpoint(
        self,
        tokens: list[int],
        *,
        kind: str,
        preferred_ram_slot: int | None = None,
        save_disk: bool = True,
        supersede_disk_key: str | None = None,
    ) -> tuple[int | None, str | None]:
        assert self.npu._lib is not None and self._cpp_ctx is not None
        lib = self.npu._lib
        tok_len = len(tokens)
        if tok_len <= 0:
            return preferred_ram_slot, supersede_disk_key

        saved_slot: int | None = preferred_ram_slot
        if hasattr(lib, "hearth_qwen4_save_prefix"):
            slot = self._choose_ram_prefix_slot(tokens, kind=kind, preferred_slot=preferred_ram_slot)
            if lib.hearth_qwen4_save_prefix(self._cpp_ctx, int(slot)) == tok_len:
                self._prefix_tokens[slot] = list(tokens)
                self._prefix_atime[slot] = time.time()
                self._prefix_kind[slot] = "system" if kind == "system" else "session"
                saved_slot = slot

        saved_disk_key: str | None = supersede_disk_key
        if (
            save_disk
            and tok_len >= _MIN_DISK_CACHE_TOKENS
            and self._disk_cache.enabled
            and hasattr(lib, "hearth_qwen4_save_prefix_file")
        ):
            key = _tokens_hash(tokens)
            if self._disk_cache.has_key(key):
                self._disk_cache.touch(key)
                saved_disk_key = key
            else:
                try:
                    self._disk_cache.cache_dir.mkdir(parents=True, exist_ok=True)
                    cfile = self._disk_cache.cache_file(key)
                    rc = lib.hearth_qwen4_save_prefix_file(self._cpp_ctx, str(cfile).encode("utf-8"))
                    if rc == tok_len and self._disk_cache.record_saved(
                        key, tokens, kind=kind, supersede_key=supersede_disk_key
                    ):
                        saved_disk_key = key
                except OSError:
                    pass
        return saved_slot, saved_disk_key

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
            "igpu_ms": float(stats.igpu_ms),
            "igpu_dispatches": int(stats.igpu_dispatches),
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
        repetition_penalty: float = 1.05,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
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
            prefill_igpu_ms = 0.0
            prefill_igpu_dispatches = 0
            logits: np.ndarray | None = None
            cancelled = False
            cached_tokens = 0
            cache_source = "none"

            if use_cpp:
                assert self.npu._lib is not None and self._cpp_ctx is not None and self._cpp_logits_buf is not None
                lib = self.npu._lib
                if hasattr(lib, "hearth_qwen4_set_cancel"):
                    lib.hearth_qwen4_set_cancel(self._cpp_ctx, 0)
                has_prefix_api = hasattr(lib, "hearth_qwen4_save_prefix") and hasattr(lib, "hearth_qwen4_restore_prefix")
                has_disk_api = (
                    self._disk_cache.enabled
                    and hasattr(lib, "hearth_qwen4_save_prefix_file")
                    and hasattr(lib, "hearth_qwen4_load_prefix_file")
                )
                start_pos = 0
                active_session_ram_slot: int | None = None
                active_session_disk_key: str | None = None
                last_disk_pos = 0

                if (has_prefix_api or has_disk_api) and len(prompt_ids) > 1:
                    best_ram_slot: int | None = None
                    best_ram_len = 0
                    if has_prefix_api:
                        for slot, cached_ids in self._prefix_tokens.items():
                            clen = len(cached_ids)
                            if 0 < clen < len(prompt_ids) and clen > best_ram_len and prompt_ids[:clen] == cached_ids:
                                best_ram_slot = slot
                                best_ram_len = clen

                    restored_from_disk = False
                    if has_disk_api:
                        for dkey, dlen, dpath, dkind in self._disk_cache.find_candidates(prompt_ids, min_len=best_ram_len):
                            restored = lib.hearth_qwen4_load_prefix_file(self._cpp_ctx, str(dpath).encode("utf-8"))
                            if restored == dlen:
                                start_pos = dlen
                                cached_tokens = dlen
                                cache_source = "disk"
                                last_disk_pos = dlen
                                self._disk_cache.touch(dkey)
                                if dkind == "session":
                                    active_session_disk_key = dkey
                                if has_prefix_api:
                                    mirrored_slot, _ = self._save_prefix_checkpoint(
                                        prompt_ids[:dlen], kind=dkind, save_disk=False
                                    )
                                    if dkind == "session":
                                        active_session_ram_slot = mirrored_slot
                                restored_from_disk = True
                                break
                            # Remove stale/corrupt/incompatible-version cache entry.
                            self._disk_cache.remove(dkey)

                    if not restored_from_disk and best_ram_slot is not None:
                        restored = lib.hearth_qwen4_restore_prefix(self._cpp_ctx, int(best_ram_slot))
                        if restored == best_ram_len:
                            start_pos = best_ram_len
                            cached_tokens = best_ram_len
                            cache_source = "ram"
                            self._prefix_atime[best_ram_slot] = time.time()
                            ram_kind = self._prefix_kind.get(best_ram_slot, "session")
                            if ram_kind == "session":
                                active_session_ram_slot = best_ram_slot
                            if has_disk_api:
                                dkey = _tokens_hash(prompt_ids[:best_ram_len])
                                if self._disk_cache.has_key(dkey):
                                    last_disk_pos = best_ram_len
                                    self._disk_cache.touch(dkey)
                                    if ram_kind == "session":
                                        active_session_disk_key = dkey
                if start_pos == 0:
                    lib.hearth_qwen4_reset(self._cpp_ctx)
                py_state = None

                # Locate both the repo-independent `</tools>` boundary (~5.5K tokens) and the
                # full static system+tools boundary (`sys_end`, ~6.9K tokens before first user turn)
                # so even switching repos/directories in OpenCode hits the cached tools preamble.
                tools_end = 0
                sys_end = 0
                if (has_prefix_api or has_disk_api) and tok.im_start_id is not None and len(prompt_ids) >= 256:
                    user_marker = [tok.im_start_id, *tok.encode("user\n", allow_special=False)]
                    mlen = len(user_marker)
                    for i in range(256, len(prompt_ids) - mlen):
                        if prompt_ids[i : i + mlen] == user_marker:
                            sys_end = i
                            break
                    tools_marker = tok.encode("</tools>", allow_special=False)
                    if tools_marker:
                        tmlen = len(tools_marker)
                        search_hi = (sys_end - tmlen) if sys_end > 256 else (len(prompt_ids) - tmlen)
                        for i in range(256, max(256, search_hi)):
                            if prompt_ids[i : i + tmlen] == tools_marker:
                                cand = i + tmlen
                                if sys_end == 0 or (sys_end - cand) >= 256:
                                    tools_end = cand
                                break

                def _prefill_cpp_segment(seg_ids: list[int], seg_start: int, *, compute_logits: bool) -> bool:
                    nonlocal logits, prefill_npu_ms, prefill_cpu_ms, prefill_igpu_ms, prefill_igpu_dispatches, cancelled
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
                        prefill_igpu_ms += float(pstats.igpu_ms)
                        prefill_igpu_dispatches += int(pstats.igpu_dispatches)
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
                        prefill_igpu_ms += float(st.get("igpu_ms", 0.0))
                        prefill_igpu_dispatches += int(st.get("igpu_dispatches", 0))
                    return True

                total_prompt = len(prompt_ids)
                if total_prompt >= 64:
                    yield {
                        "type": "progress",
                        "processed": start_pos,
                        "cache": cached_tokens,
                        "total": total_prompt,
                    }

                if (has_prefix_api or has_disk_api) and total_prompt > 1:
                    target_pre = total_prompt - 1
                    cur_pos = start_pos
                    while not cancelled and cur_pos < target_pre:
                        if self._cancel_event.is_set():
                            # Clean boundary before next segment: persist progress if substantial.
                            if cur_pos >= _MIN_DISK_CACHE_TOKENS and (cur_pos - last_disk_pos) >= _MIN_DISK_SAVE_DELTA:
                                active_session_ram_slot, active_session_disk_key = self._save_prefix_checkpoint(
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
                        if not _prefill_cpp_segment(prompt_ids[cur_pos:next_pos], cur_pos, compute_logits=False):
                            break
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
                                prompt_ids[:cur_pos], kind="system", save_disk=True
                            )
                            if sys_dkey is not None:
                                last_disk_pos = max(last_disk_pos, cur_pos)
                        elif cur_pos < target_pre and (cur_pos - last_disk_pos) >= _DISK_CHECKPOINT_STRIDE:
                            active_session_ram_slot, active_session_disk_key = self._save_prefix_checkpoint(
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
                            prompt_ids[:target_pre],
                            kind="session",
                            preferred_ram_slot=active_session_ram_slot,
                            save_disk=should_save_disk,
                            supersede_disk_key=active_session_disk_key,
                        )
                        if should_save_disk and active_session_disk_key is not None:
                            last_disk_pos = target_pre
                        if _prefill_cpp_segment([prompt_ids[-1]], target_pre, compute_logits=True):
                            if total_prompt >= 64:
                                yield {
                                    "type": "progress",
                                    "processed": total_prompt,
                                    "cache": cached_tokens,
                                    "total": total_prompt,
                                }
                else:
                    _prefill_cpp_segment(prompt_ids[start_pos:], start_pos, compute_logits=True)
                    if not cancelled and total_prompt >= 64:
                        yield {
                            "type": "progress",
                            "processed": total_prompt,
                            "cache": cached_tokens,
                            "total": total_prompt,
                        }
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
            decode_igpu_ms = 0.0
            decode_igpu_dispatches = 0
            decode_lm_ms = 0.0
            total_evicts = 0
            pos = len(prompt_ids)
            spec_rounds = 0
            spec_proposed = 0
            spec_accepted = 0
            spec_rejected = 0

            if not cancelled:
                # --- N-gram speculative decoding (opt-in via HEARTH_NPU_SPECULATIVE) ---
                # Drafts come from a free prompt-lookup n-gram match; the target verifies
                # them in one batched pass and every emitted token is sampled from the
                # target's own verified logits. Rejected/early-stopped rounds roll back via
                # the dedicated spec snapshot and re-commit only the emitted tokens.
                # The batched verifier runs on the host and would require a full
                # device cache readback and re-upload for each draft.
                gpu_decode = self._gpu_decode()
                if gpu_decode:
                    backend_name = "cpp_vulkan_gpu"
                spec_active = (
                    self.spec_enabled
                    and not gpu_decode
                    and use_cpp
                    and hasattr(lib, "hearth_qwen4_verify_tokens")
                    and hasattr(lib, "hearth_qwen4_save_spec")
                )
                spec_buf = np.empty((self.spec_k * 248320,), dtype=np.float32) if spec_active else None
                spec_paused = False
                spec_bad_streak = 0

                def _sample(lg: np.ndarray) -> int:
                    return sample_next_token(
                        lg,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        frequency_penalty=frequency_penalty,
                        presence_penalty=presence_penalty,
                        recent_tokens=generated_ids,
                        rng=rng,
                    )

                def _acc_stats(st: Any) -> None:
                    nonlocal decode_npu_ms, decode_cpu_ms, decode_lm_ms, decode_igpu_ms, decode_igpu_dispatches, total_evicts
                    if isinstance(st, dict):
                        decode_npu_ms += float(st["npu_kernel_ms"])
                        decode_cpu_ms += float(st["cpu_ops_ms"])
                        decode_lm_ms += float(st["lm_head_ms"])
                        decode_igpu_ms += float(st.get("igpu_ms", 0.0))
                        decode_igpu_dispatches += int(st.get("igpu_dispatches", 0))
                        total_evicts += int(st.get("npu_evicts", 0))
                    else:
                        decode_npu_ms += float(st.npu_kernel_ms)
                        decode_cpu_ms += float(st.cpu_ops_ms)
                        decode_lm_ms += float(st.lm_head_ms)
                        decode_igpu_ms += float(st.igpu_ms)
                        decode_igpu_dispatches += int(st.igpu_dispatches)
                        total_evicts += int(st.npu_evicts)

                step = 0
                while step < effective_max_tokens:
                    if self._cancel_event.is_set():
                        finish_reason = "cancelled"
                        break
                    assert logits is not None
                    next_id = _sample(logits)
                    if next_id in tok.stop_token_ids:
                        finish_reason = "stop"
                        break

                    draft: list[int] = []
                    if spec_buf is not None and not spec_paused and step + 4 <= effective_max_tokens:
                        draft = _ngram_propose(
                            prompt_ids + generated_ids + [next_id],
                            self.spec_k - 1,
                            n=self.spec_ngram_n,
                        )
                        if len(draft) < 3:
                            draft = []  # batched verify needs >=4 tokens to beat sequential decode

                    if not draft:
                        generated_ids.append(next_id)
                        full_text = tok.decode(
                            generated_ids,
                            skip_special=True,
                            keep_special=frozenset({"<tool_call>", "</tool_call>", "<think>", "</think>"}),
                        )
                        delta = full_text[len(prev_text):]
                        prev_text = full_text
                        yield {"type": "token", "step": step, "token_id": next_id, "text": delta}
                        step += 1
                        if self._cancel_event.is_set():
                            finish_reason = "cancelled"
                            break
                        if step >= effective_max_tokens:
                            break
                        if use_cpp:
                            logits, st = self._forward_token_cpp(next_id, pos, compute_logits=True)
                        else:
                            assert py_state is not None
                            logits, st = self._forward_token_python(next_id, pos, py_state, compute_logits=True)
                        _acc_stats(st)
                        pos += 1
                        continue

                    # --- speculative round: verify [next_id] + draft in one batched pass ---
                    full_draft = [next_id] + draft
                    k = len(full_draft)
                    spec_rounds += 1
                    spec_proposed += len(draft)
                    old_gen_len = len(generated_ids)
                    lib.hearth_qwen4_save_spec(self._cpp_ctx)
                    ids_arr = np.ascontiguousarray(full_draft, dtype=np.int32)
                    vstats = _Qwen4StepStats()
                    err = ctypes.create_string_buffer(512)
                    rc = lib.hearth_qwen4_verify_tokens(
                        self._cpp_ctx,
                        ids_arr.ctypes.data,
                        k,
                        int(pos),
                        spec_buf.ctypes.data,
                        ctypes.byref(vstats),
                        err,
                        len(err),
                    )
                    if rc != 0:
                        raise RuntimeError(err.value.decode("utf-8", errors="replace") or f"C++ verify error rc={rc}")
                    _acc_stats(vstats)

                    generated_ids.append(next_id)
                    round_emitted = [next_id]
                    accepted_here = 0
                    rejected = False
                    early_stop = False
                    i = 1
                    while i < k:
                        if self._cancel_event.is_set() or step + len(round_emitted) >= effective_max_tokens:
                            early_stop = True
                            break
                        pick = _sample(spec_buf[(i - 1) * 248320: i * 248320])
                        if pick in tok.stop_token_ids:
                            finish_reason = "stop"
                            early_stop = True
                            break
                        generated_ids.append(pick)
                        round_emitted.append(pick)
                        if pick != full_draft[i]:
                            rejected = True
                            break
                        accepted_here += 1
                        i += 1

                    bonus_id: int | None = None
                    all_accepted = not rejected and not early_stop
                    if all_accepted and step + len(round_emitted) < effective_max_tokens:
                        bonus_id = _sample(spec_buf[(k - 1) * 248320: k * 248320])
                        if bonus_id in tok.stop_token_ids:
                            finish_reason = "stop"
                            bonus_id = None
                        else:
                            generated_ids.append(bonus_id)
                            round_emitted.append(bonus_id)

                    running = generated_ids[:old_gen_len]
                    for tid in round_emitted:
                        running.append(tid)
                        full_text = tok.decode(
                            running,
                            skip_special=True,
                            keep_special=frozenset({"<tool_call>", "</tool_call>", "<think>", "</think>"}),
                        )
                        delta = full_text[len(prev_text):]
                        prev_text = full_text
                        yield {"type": "token", "step": step, "token_id": tid, "text": delta}
                        step += 1

                    spec_accepted += accepted_here
                    if rejected:
                        spec_rejected += 1
                        if accepted_here < 2:
                            spec_bad_streak += 1
                            # Two consecutive near-zero-acceptance rounds: drafts aren't
                            # paying off for this request; fall back to plain decode.
                            if spec_bad_streak >= 2:
                                spec_paused = True
                        else:
                            spec_bad_streak = 0
                    else:
                        spec_bad_streak = 0

                    if all_accepted:
                        if bonus_id is None:
                            break  # stop token or length limit; state matches emitted tokens
                        if step >= effective_max_tokens:
                            break  # length finish; last token unforwarded (same as normal path)
                        logits, st = self._forward_token_cpp(bonus_id, pos + k, compute_logits=True)
                        _acc_stats(st)
                        pos += k + 1
                        continue

                    # Rejected or early-stopped: C++ state holds uncommitted draft tokens.
                    # Roll back to the round-start snapshot, re-commit only emitted tokens.
                    lib.hearth_qwen4_restore_spec(self._cpp_ctx)
                    new_tokens = generated_ids[old_gen_len:]
                    terminal = early_stop
                    if new_tokens:
                        if len(new_tokens) >= 4 and hasattr(lib, "hearth_qwen4_prefill_tokens"):
                            ids_arr2 = np.ascontiguousarray(new_tokens, dtype=np.int32)
                            pstats = _Qwen4StepStats()
                            err2 = ctypes.create_string_buffer(512)
                            logits_ptr = self._cpp_logits_buf.ctypes.data if not terminal else 0
                            rc = lib.hearth_qwen4_prefill_tokens(
                                self._cpp_ctx,
                                ids_arr2.ctypes.data,
                                len(new_tokens),
                                int(pos),
                                logits_ptr,
                                ctypes.byref(pstats),
                                err2,
                                len(err2),
                            )
                            if rc != 0:
                                raise RuntimeError(err2.value.decode("utf-8", errors="replace") or f"C++ recommit error rc={rc}")
                            _acc_stats(pstats)
                            if not terminal:
                                logits = self._cpp_logits_buf
                        else:
                            for j, tid2 in enumerate(new_tokens):
                                want_logits = (not terminal) and (j == len(new_tokens) - 1)
                                logits, st = self._forward_token_cpp(tid2, pos + j, compute_logits=want_logits)
                                _acc_stats(st)
                        pos += len(new_tokens)
                    if terminal:
                        if self._cancel_event.is_set():
                            finish_reason = "cancelled"
                        break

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
                    "prefill_cache_source": cache_source,
                    "prefill_eval_tokens": max(0, len(prompt_ids) - cached_tokens),
                    "prefill_tok_per_s": round(max(1, len(prompt_ids) - cached_tokens) / max(prefill_ms / 1000.0, 1e-6), 3),
                    "prefill_npu_kernel_ms": round(prefill_npu_ms, 2),
                    "prefill_cpu_ops_ms": round(prefill_cpu_ms, 2),
                    "prefill_igpu_ms": round(prefill_igpu_ms, 2),
                    "prefill_igpu_dispatches": prefill_igpu_dispatches,
                    "decode_ms": round(decode_ms, 2),
                    "decode_tok_per_s": round(gen_count / max(decode_ms / 1000.0, 1e-6), 3),
                    "decode_npu_kernel_ms": round(decode_npu_ms, 2),
                    "decode_cpu_ops_ms": round(decode_cpu_ms, 2),
                    "decode_lm_head_ms": round(decode_lm_ms, 2),
                    "decode_igpu_ms": round(decode_igpu_ms, 2),
                    "decode_igpu_dispatches": decode_igpu_dispatches,
                    "decode_npu_evicts": total_evicts,
                    "spec_rounds": spec_rounds,
                    "spec_draft_tokens": spec_proposed,
                    "spec_accepted_tokens": spec_accepted,
                    "spec_rejected_rounds": spec_rejected,
                },
            }
