"""Request-local, single-command-buffer decode for dense Qwen3.5."""

import ctypes as ct
import weakref

import numpy as np

from packed import Matrix

Ptr = ct.c_void_p

OP_BARRIER = 1 << 0
OP_IF_SHORT = 1 << 1
OP_IF_LONG = 1 << 2
OP_SET_TOKEN = 1 << 3
FLASH_SPLITS = 8


def _w(*indices):
    mask = 0
    for idx in indices:
        mask |= 1 << (4 + idx)
    return mask


class Operation(ct.Structure):
    _fields_ = [
        ("pipeline", Ptr),
        ("buffers", Ptr * 8),
        ("groups", ct.c_uint32),
        ("threads", ct.c_uint32),
        ("width", ct.c_uint32),
        ("param", ct.c_uint32),
        ("stride", ct.c_uint32),
        ("flags", ct.c_uint32),
    ]


class Unsupported(Exception):
    pass


def prepare(model, cache, pos, limit, ngram):
    if (
        model.backend.device != "metal"
        or model.mtp
        or ngram
        or model.arch != "qwen35"
        or model.dim != 256
        or model.rot != 64
        or abs(model.eps - 1e-6) > 1e-12
        or model.kv <= 0
        or model.heads % model.kv
        or not model.p.get("feed_forward_length")
        or not model.p.get("ssm.time_step_rank")
        or model.p.get("ssm.state_size") != 128
        or model.p.get("ssm.group_count") != model.p.get("ssm.time_step_rank")
    ):
        return None
    try:
        return Plan(model, cache, pos, limit)
    except Unsupported:
        return None


def _static_tensor(model, lib, a, shape):
    """Upload constant FP32 model weights once and cache them on the Model."""
    if not isinstance(a, np.ndarray) or a.shape != shape:
        raise Unsupported
    cache = getattr(model, "_metal_static", None)
    if cache is None:
        cache = {}
        model._metal_static = cache
    key = id(a)
    entry = cache.get(key)
    if entry is not None and entry[0] is a:
        return entry[1]
    arr = np.ascontiguousarray(a, dtype="f")
    ptr = lib.metal_alloc(arr.nbytes, arr.ctypes.data, arr.nbytes)
    if not ptr:
        raise MemoryError("Metal static weight allocation failed")
    weakref.finalize(model, lib.metal_release, ptr)
    cache[key] = (a, ptr)
    return ptr


def _interleaved_pair(model, lib, wg, wu):
    """Interleave two Q4_K weight matrices row-by-row [gate_r, up_r] once on the Model."""
    cache = getattr(model, "_metal_static", None)
    if cache is None:
        cache = {}
        model._metal_static = cache
    key = (id(wg), id(wu))
    entry = cache.get(key)
    if entry is not None and entry[0] is wg and entry[1] is wu:
        return entry[2]
    rows = wg.shape[0]
    g_rows = wg.raw.reshape(rows, -1)
    u_rows = wu.raw.reshape(rows, -1)
    combined = np.ascontiguousarray(np.stack((g_rows, u_rows), axis=1).reshape(-1))
    ptr = lib.metal_upload(combined.ctypes.data, combined.nbytes)
    if not ptr:
        raise MemoryError("Metal interleaved weight allocation failed")
    weakref.finalize(model, lib.metal_release, ptr)
    cache[key] = (wg, wu, ptr)
    return ptr


class Plan:
    def __init__(self, m, cache, pos, limit):
        lib = self.lib = m.backend.lib
        lib.metal_pipeline.argtypes = [ct.c_char_p]
        lib.metal_pipeline.restype = Ptr
        lib.metal_alloc.argtypes = [ct.c_size_t, Ptr, ct.c_size_t]
        lib.metal_alloc.restype = Ptr
        lib.metal_contents.argtypes = [Ptr]
        lib.metal_contents.restype = Ptr
        lib.metal_decode.argtypes = [
            ct.POINTER(Operation),
            ct.c_int,
            ct.c_uint32,
            ct.c_uint32,
            Ptr,
            Ptr,
        ]
        lib.metal_decode.restype = ct.c_int
        lib.metal_submit.argtypes = [
            ct.POINTER(Operation),
            ct.c_int,
            ct.c_uint32,
            ct.c_uint32,
            Ptr,
            Ptr,
        ]
        lib.metal_submit.restype = Ptr
        lib.metal_wait.argtypes = [Ptr]
        lib.metal_wait.restype = ct.c_int
        lib.metal_prefill_tokens.argtypes = [
            ct.POINTER(Operation),
            ct.c_int,
            ct.POINTER(ct.c_uint32),
            ct.c_uint32,
            ct.c_int,
        ]
        lib.metal_prefill_tokens.restype = ct.c_int

        self.model = m
        self.end = pos + limit
        self.width = d = m.p["embedding_length"]
        self.vocab = m.output.shape[0]
        self.emb_rows = m.embedding.shape[0]
        ff = m.p["feed_forward_length"]
        h = m.heads
        kv = m.kv * 256
        heads = m.p["ssm.time_step_rank"]
        inner = heads * 128
        if (
            min(d, ff, h, kv, heads) < 1
            or d % 32
            or ff % 32
            or max(d, ff, h, kv, inner, self.end) > 2**30
            or self.end * max(h, kv) >= 2**31
        ):
            raise Unsupported

        def alloc(count, initial=None):
            a = None if initial is None else np.ascontiguousarray(initial, dtype="f")
            ptr = lib.metal_alloc(
                count * 4,
                None if a is None else a.ctypes.data,
                0 if a is None else a.nbytes,
            )
            if not ptr:
                raise MemoryError("Metal decode buffer allocation failed")
            weakref.finalize(self, lib.metal_release, ptr)
            return ptr

        def tensor(a, shape):
            return _static_tensor(m, lib, a, shape)

        ops = []

        def op(
            name,
            groups,
            *buffers,
            threads=32,
            width=0,
            param=0,
            stride=0,
            flags=OP_BARRIER,
        ):
            pipeline = lib.metal_pipeline(name.encode())
            if not pipeline:
                raise Unsupported
            ops.append(
                Operation(
                    pipeline,
                    (Ptr * 8)(*buffers),
                    groups,
                    threads,
                    width,
                    param,
                    stride,
                    flags,
                )
            )

        def project(w, x, y, rows, cols, *, nsg=2, stride=0, flags=OP_BARRIER):
            if (
                not isinstance(w, Matrix)
                or w.kind not in (12, 13, 14)
                or w.shape != (rows, cols)
                or w.raw.nbytes >= 2**32
            ):
                raise Unsupported
            groups = (rows + 2 * nsg - 1) // (2 * nsg)
            op(
                "proj" + str(w.kind),
                groups,
                w.upload(),
                x,
                y,
                threads=nsg * 32,
                width=cols,
                param=rows,
                stride=stride,
                flags=flags | _w(2),
            )

        self.input = res = alloc(d)
        norm, tmp = alloc(d), alloc(d)
        a = alloc(max(3 * inner, h * 512, ff))
        b = alloc(max(inner, h * 256, kv, ff))
        c = alloc(max(h * 256, inner))
        params = alloc(heads * 2)
        freq = tensor(m.freq, (32,))
        part_o = alloc(h * FLASH_SPLITS * 256)
        part_ml = alloc(h * FLASH_SPLITS * 2)

        self.gpu_embed = (
            isinstance(m.embedding, Matrix)
            and m.embedding.kind in (12, 13, 14)
            and m.embedding.shape[1] == d
            and m.embedding.raw.nbytes < 2**32
        )

        for i, w in enumerate(m.blocks[: m.depth]):
            old = cache[i]

            def weight(name, *shape, w=w):
                return tensor(w[name], shape)

            def state(name, shape, capacity, transpose=False, old=old):
                arr = old.get(name)
                if arr is not None:
                    if arr.shape != shape:
                        raise Unsupported
                    if transpose:
                        arr = arr.swapaxes(1, 2)
                elif pos:
                    raise Unsupported
                return alloc(capacity, arr)

            attn_norm = weight("attn_norm.weight", d)
            if i:
                op(
                    "residual_norm",
                    1,
                    res,
                    attn_norm,
                    norm,
                    tmp,
                    threads=256,
                    width=d,
                    flags=OP_BARRIER | _w(0, 2),
                )
            elif self.gpu_embed:
                op(
                    f"embed_rms_{m.embedding.kind}",
                    1,
                    m.embedding.upload(),
                    attn_norm,
                    res,
                    norm,
                    threads=256,
                    width=d,
                    flags=OP_SET_TOKEN | _w(2, 3),
                )
            else:
                op(
                    "rms",
                    1,
                    res,
                    attn_norm,
                    norm,
                    threads=256,
                    width=d,
                    flags=_w(2),
                )

            if "ssm_a" in w:
                hist = state("history", (3 * inner, 4), 12 * inner)
                memory = state("state", (heads, 128, 128), inner * 128, True)
                qkv_w = w["attn_qkv.weight"]
                qkv_nsg = 4 if isinstance(qkv_w, Matrix) and qkv_w.kind == 14 else 2
                # Concurrent group: attn_qkv, attn_gate, and delta_params read `norm` into disjoint buffers.
                project(qkv_w, norm, a, inner * 3, d, nsg=qkv_nsg, flags=OP_BARRIER)
                project(w["attn_gate.weight"], norm, b, inner, d, nsg=2, flags=0)
                op(
                    "delta_params",
                    heads,
                    norm,
                    weight("ssm_alpha.weight", heads, d),
                    weight("ssm_beta.weight", heads, d),
                    weight("ssm_dt.bias", heads),
                    weight("ssm_a", heads),
                    params,
                    threads=32,
                    width=d,
                    flags=_w(5),
                )
                op(
                    "ssm_step",
                    heads,
                    a,
                    weight("ssm_conv1d.weight", 3 * inner, 4),
                    hist,
                    params,
                    memory,
                    weight("ssm_norm.weight", 128),
                    b,
                    threads=256,
                    width=inner,
                    flags=OP_BARRIER | _w(6),
                )
                project(w["ssm_out.weight"], b, tmp, d, inner, nsg=2)
            else:
                if any("attn_" + k + ".bias" in w for k in "qkv"):
                    raise Unsupported
                keys, values = [
                    state(k, (pos, m.kv, 256), self.end * kv) for k in ("k", "v")
                ]
                # Concurrent group: attn_q, attn_k, and attn_v (writing directly to KV cache!).
                project(w["attn_q.weight"], norm, a, h * 512, d, nsg=2, flags=OP_BARRIER)
                project(w["attn_k.weight"], norm, b, kv, d, nsg=2, flags=0)
                project(
                    w["attn_v.weight"],
                    norm,
                    values,
                    kv,
                    d,
                    nsg=2,
                    stride=kv,
                    flags=0,
                )
                # Concurrent group: RoPE Q and RoPE K.
                op(
                    "rope_step",
                    h,
                    a,
                    weight("attn_q_norm.weight", 256),
                    freq,
                    c,
                    threads=32,
                    param=1,
                    stride=kv,
                    flags=OP_BARRIER | _w(3),
                )
                op(
                    "rope_step",
                    m.kv,
                    b,
                    weight("attn_k_norm.weight", 256),
                    freq,
                    keys,
                    threads=32,
                    param=0,
                    stride=kv,
                    flags=_w(3),
                )
                # Adaptive zero-barrier 1-SIMD Flash-Decoding: single-pass for pos < 32, split-K for pos >= 32.
                op(
                    "flash_attend",
                    h,
                    c,
                    keys,
                    values,
                    a,
                    b,
                    threads=32,
                    param=h // m.kv,
                    stride=kv,
                    flags=OP_BARRIER | OP_IF_SHORT | _w(4),
                )
                op(
                    "flash_attend_split",
                    h * FLASH_SPLITS,
                    c,
                    keys,
                    values,
                    part_o,
                    part_ml,
                    threads=32,
                    param=h // m.kv,
                    stride=kv,
                    flags=OP_BARRIER | OP_IF_LONG | _w(3, 4),
                )
                op(
                    "flash_attend_merge",
                    h,
                    part_o,
                    part_ml,
                    a,
                    b,
                    threads=32,
                    flags=OP_BARRIER | OP_IF_LONG | _w(3),
                )
                project(w["attn_output.weight"], b, tmp, d, h * 256, nsg=2)

            op(
                "residual_norm",
                1,
                res,
                tensor(
                    w.get("ffn_norm.weight", w.get("post_attention_norm.weight")), (d,)
                ),
                norm,
                tmp,
                threads=256,
                width=d,
                flags=OP_BARRIER | _w(0, 2),
            )
            wg, wu = w["ffn_gate.weight"], w["ffn_up.weight"]
            if (
                isinstance(wg, Matrix)
                and isinstance(wu, Matrix)
                and wg.kind == 12
                and wu.kind == 12
                and wg.shape == (ff, d)
                and wu.shape == (ff, d)
                and wg.raw.nbytes + wu.raw.nbytes < 2**32
            ):
                nsg = 4
                op(
                    "proj12_pair",
                    (ff + 2 * nsg - 1) // (2 * nsg),
                    _interleaved_pair(m, lib, wg, wu),
                    norm,
                    a,
                    threads=nsg * 32,
                    width=d,
                    param=ff,
                    flags=OP_BARRIER | _w(2),
                )
            else:
                project(wg, norm, a, ff, d, nsg=2, flags=OP_BARRIER)
                project(wu, norm, b, ff, d, nsg=2, flags=0)
                op(
                    "swiglu",
                    (ff // 4 + 31) // 32,
                    a,
                    b,
                    threads=32,
                    width=ff,
                    flags=OP_BARRIER | _w(0),
                )
            project(w["ffn_down.weight"], a, tmp, d, ff, nsg=2)

        self.prefill_len = len(ops)
        op(
            "residual_norm",
            1,
            res,
            tensor(m.w["output_norm.weight"], (d,)),
            norm,
            tmp,
            threads=256,
            width=d,
            flags=OP_BARRIER | _w(0, 2),
        )

        # Build logits-returning graph (zero-copy view over shared Metal output buffer).
        self.output = alloc(self.vocab)
        out_ptr = lib.metal_contents(self.output)
        self.logits = np.ctypeslib.as_array(
            (ct.c_float * self.vocab).from_address(out_ptr)
        ).reshape(1, self.vocab)

        trunk_len = len(ops)
        project(m.output, norm, self.output, self.vocab, d, nsg=4)
        self.ops = (Operation * len(ops))(*ops)

        # Build greedy GPU-argmax graph (no 1MB logits write or CPU argmax).
        greedy_ops = ops[:trunk_len]
        self.argmax_buf = alloc(1)
        arg_ptr = lib.metal_contents(self.argmax_buf)
        self._argmax_view = (ct.c_uint32 * 1).from_address(arg_ptr)

        if (
            isinstance(m.output, Matrix)
            and m.output.kind == 14
            and m.output.shape == (self.vocab, d)
            and m.output.raw.nbytes < 2**32
        ):
            nsg = 4
            num_tgs = (self.vocab + 4 * nsg - 1) // (4 * nsg)
            arg_vals = alloc(num_tgs)
            arg_idxs = alloc(num_tgs)
            p_am = lib.metal_pipeline(b"proj14_argmax")
            p_fin = lib.metal_pipeline(b"argmax_final")
            if not p_am or not p_fin:
                raise Unsupported
            greedy_ops.append(
                Operation(
                    p_am,
                    (Ptr * 8)(m.output.upload(), norm, arg_vals, arg_idxs),
                    num_tgs,
                    nsg * 32,
                    d,
                    self.vocab,
                    0,
                    OP_BARRIER | _w(2, 3),
                )
            )
            greedy_ops.append(
                Operation(
                    p_fin,
                    (Ptr * 8)(arg_vals, arg_idxs, self.argmax_buf),
                    1,
                    256,
                    num_tgs,
                    0,
                    0,
                    OP_BARRIER | _w(2),
                )
            )
        else:
            p_vec = lib.metal_pipeline(b"argmax_vec")
            if not p_vec:
                raise Unsupported
            greedy_ops.append(ops[-1])
            greedy_ops.append(
                Operation(
                    p_vec,
                    (Ptr * 8)(self.output, self.argmax_buf),
                    1,
                    256,
                    self.vocab,
                    0,
                    0,
                    OP_BARRIER | _w(1),
                )
            )
        self.greedy_ops = (Operation * len(greedy_ops))(*greedy_ops)

    def _prepare_input(self, token, pos):
        if not 0 <= pos < self.end or not 0 <= token < self.emb_rows:
            raise ValueError("Invalid Metal decode position or embedding")
        if self.gpu_embed:
            return None, None
        x = np.ascontiguousarray(self.model.embedding[token], dtype="f")
        if x.size != self.width:
            raise ValueError("Invalid Metal decode position or embedding")
        return x, x.ctypes.data

    def prefill_tokens(self, tokens, pos0):
        if not self.gpu_embed or not tokens:
            return
        if pos0 < 0 or pos0 + len(tokens) > self.end:
            raise ValueError("Invalid Metal prefill range")
        arr = (ct.c_uint32 * len(tokens))(*tokens)
        if any(not 0 <= t < self.emb_rows for t in tokens):
            raise ValueError("Invalid Metal prefill token")
        if self.lib.metal_prefill_tokens(
            self.ops, self.prefill_len, arr, pos0, len(tokens)
        ):
            raise RuntimeError("Metal prefill failed")

    def run(self, token, pos):
        _keep, x_ptr = self._prepare_input(token, pos)
        if self.lib.metal_decode(
            self.ops,
            len(self.ops),
            pos,
            token,
            self.input,
            x_ptr,
        ):
            raise RuntimeError("Metal decode failed")
        return self.logits

    def submit_greedy(self, token, pos):
        _keep, x_ptr = self._prepare_input(token, pos)
        handle = self.lib.metal_submit(
            self.greedy_ops,
            len(self.greedy_ops),
            pos,
            token,
            self.input,
            x_ptr,
        )
        if not handle:
            raise RuntimeError("Metal decode submission failed")
        return handle

    def wait_greedy(self, handle):
        if self.lib.metal_wait(handle):
            raise RuntimeError("Metal decode failed")
        return int(self._argmax_view[0])

    def run_greedy(self, token, pos):
        return self.wait_greedy(self.submit_greedy(token, pos))
