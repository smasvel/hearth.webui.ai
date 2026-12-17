"""Single-sequence decoder. Weights are shared, state belongs to a request."""

import time

import numpy as np

from codec_mlx import Codec
from gguf import weights
from packed import Backend, linear


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


def silu(x):
    return x * sigmoid(x)


class Model:
    def __init__(self, path, mtp="auto", mtp_model=None, device="auto"):
        self.backend = Backend(device)
        self.meta, self.w = weights(path, backend=self.backend)
        self.arch = self.meta["general.architecture"]
        self.codec = Codec(self.meta)
        p = {
            k.split(".", 1)[1]: v
            for k, v in self.meta.items()
            if k.startswith(self.arch + ".")
        }
        self.p = p
        self.eps = p["attention.layer_norm_rms_epsilon"]
        self.heads = p["attention.head_count"]
        self.kv = p.get("attention.head_count_kv", self.heads)
        self.dim = p.get("attention.key_length", p["embedding_length"] // self.heads)
        self.rot = p.get("rope.dimension_count", self.dim)
        self.freq = p.get("rope.freq_base", 10000.0) ** (
            -np.arange(0, self.rot, 2, dtype="f") / self.rot
        )
        extra = p.get("nextn_predict_layers", 0)
        self.depth = p["block_count"] - extra
        if mtp_model:
            if mtp == "off" or extra > 1:
                raise ValueError("A separate MTP head requires enabled MTP")
            meta, head = weights(mtp_model, backend=self.backend)
            prefix = f"blk.{self.depth}."
            if (
                meta.get("general.architecture") != self.arch
                or meta.get(self.arch + ".embedding_length") != p["embedding_length"]
                or prefix + "nextn.eh_proj.weight" not in head
                or any(not k.startswith(prefix) for k in head)
                or head.keys() & self.w.keys()
            ):
                raise ValueError(
                    "Expected a matching head-only NextN block with original layer indices"
                )
            self.w.update(head)
            extra = 1
        if not 0 < self.depth <= len(self.w) or extra > len(self.w):
            raise ValueError("Invalid layer count")
        self.blocks = [
            {k[len(prefix) :]: v for k, v in self.w.items() if k.startswith(prefix)}
            for prefix in (f"blk.{i}." for i in range(self.depth + extra))
        ]
        self.mtp = (
            mtp != "off"
            and extra >= 1
            and "nextn.eh_proj.weight" in self.blocks[-1]
        )
        if mtp == "on" and not self.mtp:
            raise ValueError("Expected an embedded NextN/MTP head")
        self.embedding = self.w["token_embd.weight"]
        self.output = self.w.get("output.weight", self.embedding)
        if (
            self.depth < 1
            or self.embedding.shape[1] != p["embedding_length"]
            or "output_norm.weight" not in self.w
        ):
            raise ValueError("Missing or invalid trunk weights")
        for i, w in enumerate(self.blocks[: self.depth + int(self.mtp)]):
            required = {"attn_norm.weight"}
            if "ffn_gate_inp.weight" in w:
                count = p["expert_count"]
                if not 0 < p["expert_used_count"] <= count:
                    raise ValueError("Invalid expert selection count")
                if w["ffn_gate_inp.weight"].shape != (count, p["embedding_length"]):
                    raise ValueError("Invalid expert router dimensions")
                for key in (
                    "ffn_gate_exps.weight",
                    "ffn_up_exps.weight",
                    "ffn_down_exps.weight",
                ):
                    if (
                        key not in w
                        or len(w[key].shape) != 3
                        or w[key].shape[0] != count
                    ):
                        raise ValueError(f"Invalid expert tensor {key} at layer {i}")
                if "ffn_gate_shexp.weight" in w:
                    required.update(("ffn_up_shexp.weight", "ffn_down_shexp.weight"))
            else:
                required.update(("ffn_down.weight", "ffn_gate.weight", "ffn_up.weight"))
            if not ("post_attention_norm.weight" in w or "ffn_norm.weight" in w):
                raise ValueError(f"Missing FFN norm at layer {i}")
            if "ssm_a" in w:
                if self.arch == "bailingmoe3":
                    required.update(
                        (
                            "attn_q.weight",
                            "attn_k.weight",
                            "attn_v.weight",
                            "attn_output.weight",
                            "ssm_conv1d_q.weight",
                            "ssm_conv1d_k.weight",
                            "ssm_conv1d_v.weight",
                            "ssm_beta.weight",
                            "ssm_f_a.weight",
                            "ssm_g_a.weight",
                            "ssm_dt.bias",
                            "ssm_norm.weight",
                        )
                    )
                else:
                    required.update(
                        (
                            "ssm_dt.bias",
                            "ssm_out.weight",
                            "attn_qkv.weight",
                            "ssm_conv1d.weight",
                            "ssm_beta.weight",
                            "ssm_alpha.weight",
                            "attn_gate.weight",
                            "ssm_norm.weight",
                        )
                    )
            elif self.arch == "bailingmoe3":
                required.update(
                    (
                        "attn_q_a.weight",
                        "attn_q_a_norm.weight",
                        "attn_q_b.weight",
                        "attn_kv_a_mqa.weight",
                        "attn_kv_a_norm.weight",
                        "attn_k_b.weight",
                        "attn_v_b.weight",
                        "attn_output.weight",
                    )
                )
            else:
                required.update(
                    (
                        "attn_q.weight",
                        "attn_k.weight",
                        "attn_v.weight",
                        "attn_output.weight",
                    )
                )
                if self.arch in ("qwen35", "qwen35moe"):
                    required.update(("attn_q_norm.weight", "attn_k_norm.weight"))
            if i == self.depth:
                required.update(
                    (
                        "nextn.enorm.weight",
                        "nextn.hnorm.weight",
                        "nextn.shared_head_norm.weight",
                    )
                )
            if required - w.keys():
                raise ValueError(f"Incomplete layer {i}: {sorted(required - w.keys())}")

    def norm(self, x, w):
        return x * (w / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.eps))

    def rotate(self, x, pos):
        angles = self.freq * pos
        c, s = np.cos(angles), np.sin(angles)
        if self.arch == "llama":
            a, b = x[:, : self.rot : 2], x[:, 1 : self.rot : 2]
        else:
            a, b = np.split(x[:, : self.rot], 2, axis=1)
        a[:], b[:] = a * c - b * s, a * s + b * c
        return x

    def attention(self, x, w, cache, pos):
        steps = 1 if x.ndim == 1 else len(x)

        def project(name):
            key = "attn_" + name
            v = linear(w[key + ".weight"], x)
            if key + ".bias" in w:
                v += w[key + ".bias"]
            v = v.reshape(steps, -1, self.dim)
            if key + "_norm.weight" in w:
                v = self.norm(v, w[key + "_norm.weight"])
            return v

        gate = None
        if self.arch in ("qwen35", "qwen35moe"):
            q, gate = np.split(
                linear(w["attn_q.weight"], x).reshape(steps, self.heads, -1), 2, axis=-1
            )
            q = self.norm(q, w["attn_q_norm.weight"])
        else:
            q = project("q")
        k, v = project("k"), project("v")
        end = pos + steps
        # Keep a view of the valid prefix so snapshots exclude unused capacity.
        for name in ("k", "v"):
            old = cache.get(name)
            buf = old.base if old is not None else None
            if buf is None or len(buf) < end:
                buf = np.empty((max(64, 2 * pos, end), self.kv, self.dim), "f")
                if pos:
                    buf[:pos] = old
            cache[name] = buf[:end]
        cache["v"][pos:] = v
        # Batch the causal attention products, bounding temporary score memory.
        for t in range(steps):
            self.rotate(q[t], pos + t)
            cache["k"][pos + t] = self.rotate(k[t], pos + t)
        if steps == 1:
            query = q.reshape(self.kv, -1, self.dim)
            scores = np.einsum("hgd,thd->hgt", query, cache["k"]) / self.dim**0.5
            probs = np.exp(scores - scores.max(-1, keepdims=True))
            probs /= probs.sum(-1, keepdims=True)
            y = np.einsum("hgt,thd->hgd", probs, cache["v"]).reshape(1, -1)
        else:
            groups = self.heads // self.kv
            query = q.reshape(steps, self.kv, groups, self.dim)
            dst = np.empty_like(query)
            chunk = max(1, 2**22 // (groups * end))
            for head in range(self.kv):
                for start in range(0, steps, chunk):
                    stop = min(start + chunk, steps)
                    length = pos + stop
                    part = query[start:stop, head].reshape(-1, self.dim)
                    scores = part @ cache["k"][:length, head].T
                    scores /= self.dim**0.5
                    for t in range(stop - start - 1):
                        scores[
                            t * groups : (t + 1) * groups, pos + start + t + 1 :
                        ] = -np.inf
                    scores -= scores.max(axis=-1, keepdims=True)
                    np.exp(scores, out=scores)
                    scores /= scores.sum(axis=-1, keepdims=True)
                    dst[start:stop, head] = (
                        scores @ cache["v"][:length, head]
                    ).reshape(-1, groups, self.dim)
            y = dst.reshape(steps, -1)
        if gate is not None:
            y *= sigmoid(gate.reshape(y.shape))
        return linear(w["attn_output.weight"], y if x.ndim == 2 else y[0])

    def recurrent(self, x, w, cache):
        kernel = w["ssm_conv1d.weight"]
        if not cache:
            cache["history"] = np.zeros_like(kernel)
        history = cache["history"]
        steps = 1 if x.ndim == 1 else len(x)
        conv = linear(w["attn_qkv.weight"], x).reshape(steps, -1)
        joined = np.concatenate((history.T, conv))
        history[:] = joined[-len(kernel.T) :].T
        mixed = np.zeros_like(conv)
        for j, coeff in enumerate(kernel.T):
            mixed += joined[j + 1 : j + 1 + steps] * coeff
        dim = self.p["ssm.state_size"]
        groups = self.p["ssm.group_count"]
        heads = self.p["ssm.time_step_rank"]
        if min(dim, groups, heads) <= 0 or heads % groups:
            raise ValueError("Invalid recurrent head dimensions")
        q, k, v = np.split(silu(mixed), [groups * dim, 2 * groups * dim], axis=-1)

        def unit(z):
            z = z.reshape(steps, groups, dim)
            z = z / np.sqrt(np.sum(z * z, axis=-1, keepdims=True) + 1e-6)
            return np.repeat(z, heads // groups, axis=1)

        q, k = unit(q) / dim**0.5, unit(k)
        v = v.reshape(steps, heads, -1)
        beta = sigmoid(linear(w["ssm_beta.weight"], x)).reshape(steps, heads)
        dt = np.logaddexp(0, linear(w["ssm_alpha.weight"], x) + w["ssm_dt.bias"])
        decay = np.exp(w["ssm_a"] * dt).reshape(steps, heads)
        if "state" not in cache:
            cache["state"] = np.zeros((heads, dim, v.shape[-1]), "f")
        state = cache["state"]
        y = np.empty(v.shape, "f")
        if self.backend.device != "numpy":
            if (
                q.shape != (steps, heads, dim)
                or k.shape != q.shape
                or state.shape != (heads, dim, v.shape[-1])
                or state.dtype != np.float32
                or not state.flags.c_contiguous
            ):
                raise ValueError("Invalid recurrent state")
            inputs = [
                np.ascontiguousarray(a, dtype="f") for a in (q, k, v, beta, decay)
            ]
            self.backend.lib.cpu_delta(
                state.ctypes.data,
                *(a.ctypes.data for a in inputs),
                y.ctypes.data,
                steps,
                heads,
                dim,
                v.shape[-1],
            )
        else:
            for t in range(steps):
                state *= decay[t, :, None, None]
                delta = beta[t, :, None] * (v[t] - np.einsum("hi,hij->hj", k[t], state))
                state += k[t, :, :, None] * delta[:, None, :]
                y[t] = np.einsum("hi,hij->hj", q[t], state)
        gate = silu(linear(w["attn_gate.weight"], x))
        return linear(
            w["ssm_out.weight"],
            self.norm(y, w["ssm_norm.weight"]).reshape(gate.shape) * gate,
        )

    def kda(self, x, w, cache):
        steps = 1 if x.ndim == 1 else len(x)
        heads = self.heads
        dim = self.p.get("kda.head_dim", 128)

        def conv_branch(name, proj_key, conv_key):
            kernel = w[conv_key].reshape(-1, w[conv_key].shape[-1])
            hist_key = "history_" + name
            if hist_key not in cache:
                cache[hist_key] = np.zeros_like(kernel)
            history = cache[hist_key]
            conv = linear(w[proj_key], x).reshape(steps, -1)
            joined = np.concatenate((history.T, conv))
            history[:] = joined[-len(kernel.T) :].T
            mixed = np.zeros_like(conv)
            for j, coeff in enumerate(kernel.T):
                mixed += joined[j + 1 : j + 1 + steps] * coeff
            return silu(mixed).reshape(steps, heads, dim)

        q = conv_branch("q", "attn_q.weight", "ssm_conv1d_q.weight")
        k = conv_branch("k", "attn_k.weight", "ssm_conv1d_k.weight")
        v = conv_branch("v", "attn_v.weight", "ssm_conv1d_v.weight")
        q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + 1e-6) / (dim**0.5)
        k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-6)
        beta = sigmoid(linear(w["ssm_beta.weight"], x)).reshape(steps, heads)
        f = (
            linear(w["ssm_f_a.weight"], x).reshape(steps, heads, dim)
            + w["ssm_dt.bias"].reshape(1, heads, dim)
        )
        ssm_a = w["ssm_a"].reshape(1, heads, 1)
        if self.p.get("kda.safe_gate", False):
            lower = float(self.p.get("kda.gate_lower_bound", -5.0))
            log_decay = lower * sigmoid(ssm_a * f)
        else:
            log_decay = -ssm_a * np.logaddexp(0.0, f)
        decay = np.exp(log_decay)
        if "state" not in cache:
            cache["state"] = np.zeros((heads, dim, dim), "f")
        state = cache["state"]
        y = np.empty((steps, heads, dim), "f")
        for t in range(steps):
            state *= decay[t, :, :, None]
            delta = beta[t, :, None] * (v[t] - np.einsum("hi,hij->hj", k[t], state))
            state += k[t, :, :, None] * delta[:, None, :]
            y[t] = np.einsum("hi,hij->hj", q[t], state)
        gate = sigmoid(linear(w["ssm_g_a.weight"], x)).reshape(steps, heads * dim)
        y = self.norm(y, w["ssm_norm.weight"]).reshape(steps, heads * dim) * gate
        return linear(w["attn_output.weight"], y if x.ndim == 2 else y[0])

    def mla(self, x, w, cache, pos):
        steps = 1 if x.ndim == 1 else len(x)
        heads = self.heads
        kv_lora = self.p["attention.kv_lora_rank"]
        qk_nope = self.p["attention.key_length_mla"] - self.rot
        qk_rope = self.rot
        v_dim = self.p["attention.value_length_mla"]

        q_a = self.norm(
            linear(w["attn_q_a.weight"], x).reshape(steps, -1),
            w["attn_q_a_norm.weight"],
        )
        q = linear(w["attn_q_b.weight"], q_a).reshape(steps, heads, qk_nope + qk_rope)
        q_nope, q_pe = q[:, :, :qk_nope], q[:, :, qk_nope:].copy()

        kv_mqa = linear(w["attn_kv_a_mqa.weight"], x).reshape(steps, kv_lora + qk_rope)
        kv_a = self.norm(kv_mqa[:, :kv_lora], w["attn_kv_a_norm.weight"])
        k_pe = kv_mqa[:, kv_lora : kv_lora + qk_rope].reshape(steps, 1, qk_rope).copy()

        for t in range(steps):
            self.rotate(q_pe[t], pos + t)
            self.rotate(k_pe[t], pos + t)

        end = pos + steps
        for name, width in (("kv_a", kv_lora), ("k_pe", qk_rope)):
            old = cache.get(name)
            buf = old.base if old is not None else None
            if buf is None or len(buf) < end:
                buf = np.empty((max(64, 2 * pos, end), width), "f")
                if pos:
                    buf[:pos] = old
            cache[name] = buf[:end]
        cache["kv_a"][pos:] = kv_a
        cache["k_pe"][pos:] = k_pe[:, 0, :]

        k_b = w["attn_k_b.weight"]
        v_b = w["attn_v_b.weight"]
        q_abs = np.empty((steps, heads, kv_lora), "f")
        for h in range(heads):
            q_abs[:, h, :] = linear(k_b[h], q_nope[:, h, :])

        scale = (qk_nope + qk_rope) ** -0.5
        scores = (
            np.einsum("shl,tl->sht", q_abs, cache["kv_a"])
            + np.einsum("shr,tr->sht", q_pe, cache["k_pe"])
        ) * scale
        if steps > 1:
            for t in range(steps - 1):
                scores[t, :, pos + t + 1 :] = -np.inf
        scores -= scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=-1, keepdims=True)
        o_latent = np.einsum("sht,tl->shl", probs, cache["kv_a"])
        y = np.empty((steps, heads, v_dim), "f")
        for h in range(heads):
            y[:, h, :] = linear(v_b[h], o_latent[:, h, :])
        if "attn_gate.weight" in w:
            gate = sigmoid(linear(w["attn_gate.weight"], x)).reshape(steps, heads, 1)
            y *= gate
        y = y.reshape(steps, heads * v_dim)
        return linear(w["attn_output.weight"], y if x.ndim == 2 else y[0])

    def mix(self, h, w, cache, pos):
        x = self.norm(h, w["attn_norm.weight"])
        if self.arch == "bailingmoe3":
            if "ssm_a" in w:
                return h + self.kda(x, w, cache)
            return h + self.mla(x, w, cache, pos)
        if "ssm_a" in w:
            return h + self.recurrent(x, w, cache)
        return h + self.attention(x, w, cache, pos)

    def route(self, x, w):
        # Apply the router to each position separately, including speculative pairs.
        logits = w["ffn_gate_inp.weight"] @ x
        k = self.p["expert_used_count"]
        if self.p.get("expert_gating_func") == 2:
            probs = sigmoid(logits)
            biased = probs + w["exp_probs_b.bias"] if "exp_probs_b.bias" in w else probs
            groups = self.p.get("expert_group_count", 0)
            used_groups = self.p.get("expert_group_used_count", 0)
            if groups > 1 and 0 < used_groups < groups:
                per_group = len(biased) // groups
                grouped = biased.reshape(groups, per_group)
                top2 = np.partition(grouped, -2, axis=1)[:, -2:].sum(axis=1)
                chosen_groups = np.argsort(-top2, kind="stable")[:used_groups]
                mask = np.full_like(biased, -np.inf)
                for g in chosen_groups:
                    mask[g * per_group : (g + 1) * per_group] = biased[
                        g * per_group : (g + 1) * per_group
                    ]
                selected = np.argsort(-mask, kind="stable")[:k]
            else:
                selected = np.argsort(-biased, kind="stable")[:k]
            scores = probs[selected]
            if self.p.get("expert_weights_norm", False):
                scores = scores / (scores.sum() + 1e-20)
            scale = float(self.p.get("expert_weights_scale", 1.0))
            if scale != 1.0:
                scores = scores * scale
        else:
            selected = np.argsort(-logits, kind="stable")[:k]
            scores = np.exp(logits[selected] - logits[selected[0]])
            scores /= scores.sum()
        result = np.zeros_like(x)
        for expert, score in zip(selected, scores):
            gate = w["ffn_gate_exps.weight"][expert] @ x
            up = w["ffn_up_exps.weight"][expert] @ x
            result += score * (w["ffn_down_exps.weight"][expert] @ (silu(gate) * up))
        if "ffn_gate_shexp.weight" in w:
            shared = w["ffn_down_shexp.weight"] @ (
                silu(w["ffn_gate_shexp.weight"] @ x) * (w["ffn_up_shexp.weight"] @ x)
            )
            if "ffn_gate_inp_shexp.weight" in w:
                shared *= sigmoid(w["ffn_gate_inp_shexp.weight"] @ x)
            result += shared
        return result

    def ffn(self, h, w):
        x = self.norm(h, w.get("ffn_norm.weight", w.get("post_attention_norm.weight")))
        if "ffn_gate_inp.weight" in w:
            routed = (
                self.route(x, w)
                if x.ndim == 1
                else np.stack([self.route(row, w) for row in x])
            )
            return h + routed
        return h + linear(
            w["ffn_down.weight"],
            silu(linear(w["ffn_gate.weight"], x)) * linear(w["ffn_up.weight"], x),
        )

    def predict(self, h, token, cache, pos, logits=True):
        w = self.blocks[-1]
        pair = np.concatenate(
            (
                self.norm(self.embedding[token], w["nextn.enorm.weight"]),
                self.norm(h, w["nextn.hnorm.weight"]),
            ),
            axis=-1,
        )
        z = self.ffn(
            self.mix(linear(w["nextn.eh_proj.weight"], pair), w, cache, pos), w
        )
        if logits:
            return int(
                np.argmax(
                    self.output @ self.norm(z, w["nextn.shared_head_norm.weight"])
                )
            )

    def generate(
        self,
        ids,
        limit,
        stats,
        *,
        sampler=None,
        cancel=None,
        prefix=None,
        progress=False,
        checkpoints=(),
        ngram=0,
    ):
        if not ids or limit <= 0 or len(ids) + limit > self.p["context_length"]:
            raise ValueError("Empty prompt or context exceeded")
        cache = [{} for _ in self.blocks]
        stats.update(drafted=0, accepted=0)
        started = time.monotonic()
        pos = prefix.restore(ids, cache) if prefix else 0
        stats.update(cached=pos, processed=pos)
        history = list(ids)
        if progress:
            yield None
        from metal_graph import prepare

        graph = None
        remaining_prompt = len(ids) - 1 - pos
        if (
            0 < remaining_prompt <= 24
            and not (prefix and prefix.slots)
            and self.backend.device == "metal"
            and not self.mtp
            and not ngram
        ):
            graph = prepare(self, cache, pos, remaining_prompt + limit, ngram)
            if graph is not None and graph.gpu_embed:
                if cancel and cancel.is_set():
                    raise InterruptedError("Generation cancelled")
                graph.prefill_tokens(ids[pos:-1], pos)
                pos = len(ids) - 1
                stats["processed"] = pos
            else:
                graph = None
        # Prime both caches. The head sees the trunk state and the NEXT embedding.
        while pos < len(ids) - 1:
            end = min(len(ids) - 1, pos + 128, (pos // 2048 + 1) * 2048)
            if prefix:
                end = min(
                    (c - 1 for c in checkpoints if pos < c - 1 < end), default=end
                )
            h = self.embedding[list(ids[pos:end])]
            for i, w in enumerate(self.blocks[: self.depth]):
                if cancel and cancel.is_set():
                    raise InterruptedError("Generation cancelled")
                h = self.ffn(self.mix(h, w, cache[i], pos), w)
            if self.mtp:
                self.predict(h, list(ids[pos + 1 : end + 1]), cache[-1], pos, False)
            pos = end
            stats["processed"] = pos
            if prefix and (
                pos % 2048 == 0 or pos + 1 in checkpoints or pos + 1 == len(ids)
            ):
                prefix.save(ids[: pos + 1], cache)
            if progress and pos % 8 == 0:
                yield None
        if graph is None:
            graph = prepare(self, cache, pos, limit, ngram)
        stats["prefill_ms"] = (time.monotonic() - started) * 1000
        stats["processed"] = len(ids)
        if progress:
            yield None
        token, draft = ids[-1], None
        if graph is not None and (
            sampler is None or (not sampler.temp and not sampler.penalize)
        ):
            pending = None
            try:
                if cancel and cancel.is_set():
                    raise InterruptedError("Generation cancelled")
                pending = graph.submit_greedy(token, pos)
                while limit:
                    if cancel and cancel.is_set():
                        raise InterruptedError("Generation cancelled")
                    token = graph.wait_greedy(pending)
                    pending = None
                    if sampler is not None:
                        sampler.seen[token] += 1
                    if token == self.codec.eos:
                        return
                    limit -= 1
                    pos += 1
                    if limit and not (cancel and cancel.is_set()):
                        pending = graph.submit_greedy(token, pos)
                    yield token
            finally:
                if pending is not None:
                    graph.wait_greedy(pending)
            return
        while limit:
            if cancel and cancel.is_set():
                raise InterruptedError("Generation cancelled")
            # Verify a proposed second position with one batched FFN and output
            # projection per layer. Keep recurrent checkpoints after position one.
            pair = draft is not None
            if graph is not None:
                logits = graph.run(token, pos)
            else:
                h = self.embedding[[token, draft] if pair else [token]]
                rollback = {}
                for i, w in enumerate(self.blocks[: self.depth]):
                    first = self.mix(h[0], w, cache[i], pos)
                    if pair:
                        if "ssm_a" in w:
                            rollback[i] = {k: v.copy() for k, v in cache[i].items()}
                        second = self.mix(h[1], w, cache[i], pos + 1)
                        h = self.ffn(np.stack((first, second)), w)
                    else:
                        h = self.ffn(first, w)[None, :]
                logits = linear(self.output, self.norm(h, self.w["output_norm.weight"]))
            if sampler is None:
                choices = np.argmax(logits, axis=1)
            else:
                first = sampler.choose(logits[0])
                sampler.seen[first] += 1
                choices = [first]
                if pair and first == draft and first != self.codec.eos:
                    choices.append(sampler.choose(logits[1]))
                    sampler.seen[choices[1]] += 1
            if pair:
                stats["drafted"] += 1
                if choices[0] == draft:
                    stats["accepted"] += 1
                else:
                    for i in range(self.depth):
                        if i in rollback:
                            cache[i] = rollback[i]
                        else:
                            cache[i]["k"] = cache[i]["k"][:-1]
                            cache[i]["v"] = cache[i]["v"][:-1]
                    choices = choices[:1]
            for index, choice in enumerate(choices):
                token = int(choice)
                if token == self.codec.eos:
                    return
                history.append(token)
                yield token
                limit -= 1
                if not limit:
                    return
                if self.mtp:
                    draft = self.predict(
                        h[index],
                        token,
                        cache[-1],
                        pos,
                        index == len(choices) - 1 and limit > 1,
                    )
                elif ngram and index == len(choices) - 1 and limit > 1:
                    draft = None
                    suffix = history[-ngram:]
                    for start in range(len(history) - ngram - 1, -1, -1):
                        if history[start : start + ngram] == suffix:
                            draft = history[start + ngram]
                            break
                pos += 1
