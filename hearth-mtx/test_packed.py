"""Packed kernel and routed expert checks."""

import sys
import unittest

import numpy as np

from engine import Model, silu
from gguf import BLOCKS, decode
from packed import KINDS, LIB, ROOT, Backend, Matrix


class ProjectionTests(unittest.TestCase):
    def compare(self, device):
        backend = Backend(device)
        for kind in KINDS:
            with self.subTest(kind=kind):
                width, size = BLOCKS[kind]
                rng = np.random.default_rng(kind)
                raw = rng.integers(256, size=(24, size), dtype="B")
                scales = (
                    [208] if kind == 14 else [0, 2] if kind in (3, 7, 12, 13) else [0]
                )
                scales = {10: [80, 82], 11: [108]}.get(kind, scales)
                for offset in scales:
                    raw[:, offset : offset + 2] = [0, 48]
                if kind in (1, 30):
                    raw = rng.integers(256, size=(6 * 128, 2), dtype="B")
                    raw[:, 1] = 60 if kind == 1 else 63
                    width = 32
                matrix = Matrix(backend, (6, 4 * width), kind, raw)
                expected = decode(raw, kind).reshape(matrix.shape)
                x = rng.standard_normal((2, 4 * width), dtype=np.float32)
                for batch in [x[0], x, np.tile(x, (5, 1))]:
                    reference = batch @ expected.T
                    np.testing.assert_allclose(
                        matrix.project(batch),
                        reference,
                        atol=np.abs(reference).max() * 3e-6,
                        rtol=1e-5,
                    )
                np.testing.assert_array_equal(matrix[[4, 1]], expected[[4, 1]])
                with self.assertRaises(ValueError):
                    matrix.project(x[:, 1:])

    @unittest.skipUnless(LIB.exists(), "compile packed kernels first")
    def test_cpp(self):
        self.compare("cpu")

    @unittest.skipUnless(
        sys.platform == "darwin" and LIB.exists(), "Metal requires a macOS build"
    )
    def test_metal(self):
        self.compare("metal")

    @unittest.skipUnless(
        (ROOT / "build" / "mixtral.gguf").exists(), "optional tiny Mixtral"
    )
    def test_mixtral(self):
        model = Model(ROOT / "build" / "mixtral.gguf")
        ids = model.codec.encode("One day")
        self.assertEqual(
            list(model.generate(ids, 6, {})), [29327, 26462, 19270, 4253, 25815, 19497]
        )

    @unittest.skipUnless(LIB.exists(), "compile packed kernels first")
    def test_batched_recurrence(self):
        model = Model.__new__(Model)
        model.eps = 1e-6
        model.p = {"ssm.state_size": 8, "ssm.group_count": 2, "ssm.time_step_rank": 4}
        rng = np.random.default_rng(42)

        def random(*shape):
            return rng.standard_normal(shape, dtype="f") * 0.2

        # Value width 35 exercises both whole and partial SIMD stripes.
        w = {
            "ssm_conv1d.weight": random(172, 4),
            "attn_qkv.weight": random(172, 16),
            "ssm_beta.weight": random(4, 16),
            "ssm_alpha.weight": random(4, 16),
            "ssm_dt.bias": random(4),
            "ssm_a": -np.ones(4, "f"),
            "ssm_norm.weight": random(35),
            "attn_gate.weight": random(140, 16),
            "ssm_out.weight": random(16, 140),
        }
        x = random(137, 16)
        model.backend = Backend("numpy")
        reference = {}
        expected = np.stack([model.recurrent(row, w, reference) for row in x])
        model.backend = Backend("cpu")
        actual = {}
        y = np.concatenate(
            [model.recurrent(chunk, w, actual) for chunk in (x[:128], x[128:])]
        )
        np.testing.assert_allclose(y, expected, atol=1e-5)
        for key, value in reference.items():
            np.testing.assert_allclose(actual[key], value, atol=1e-5)

    @unittest.skipUnless(
        sys.platform == "darwin"
        and LIB.exists()
        and (ROOT / "build" / "qwen.gguf").exists(),
        "Metal Qwen fixture required",
    )
    def test_graph_logits(self):
        from metal_graph import prepare

        model = Model(ROOT / "build" / "qwen.gguf", device="metal", mtp="off")
        ids = model.codec.encode("Read example.txt with the read tool.")
        state = [{} for _ in model.blocks]
        self.assertIsNone(prepare(model, state, 0, len(ids), 3))
        model.mtp = True
        self.assertIsNone(prepare(model, state, 0, len(ids), 0))
        model.mtp = False
        graph = prepare(model, state, 0, len(ids), 0)
        self.assertIsNotNone(graph)
        for pos, token in enumerate(ids):
            if pos == 3:
                # Recreate the plan from a populated prompt checkpoint.
                graph = prepare(model, state, pos, len(ids) - pos, 0)
            result = graph.run(token, pos)[0]
            h = model.embedding[token]
            for i, w in enumerate(model.blocks[: model.depth]):
                h = model.ffn(model.mix(h, w, state[i], pos), w)
            ref = model.output @ model.norm(h, model.w["output_norm.weight"])
            np.testing.assert_allclose(result, ref, atol=1e-4, rtol=1e-5)
        with self.assertRaises(ValueError):
            graph.run(ids[-1], len(ids))

    def test_expert_selection(self):
        model = Model.__new__(Model)
        model.p = {"expert_used_count": 2}
        w = {
            "ffn_gate_inp.weight": np.array([[0.0], [-2.0], [1.0]], dtype="f"),
            "ffn_up_exps.weight": np.ones((3, 1, 1), "f"),
            "ffn_gate_exps.weight": np.ones((3, 1, 1), "f"),
            "ffn_down_exps.weight": np.array([[[2.0]], [[np.nan]], [[3.0]]], dtype="f"),
        }
        x = np.ones(1, "f")
        expected = silu(x) * (2 + 3 * np.e) / (1 + np.e)
        np.testing.assert_allclose(model.route(x, w), expected, rtol=1e-6)
        for key in ["gate", "up", "down"]:
            w[f"ffn_{key}_shexp.weight"] = np.ones((1, 1), "f")
        w["ffn_gate_inp_shexp.weight"] = np.zeros((1, 1), "f")
        np.testing.assert_allclose(
            model.route(x, w), expected + 0.5 * silu(x), rtol=1e-6
        )

    @unittest.skipUnless(
        (ROOT / "build" / "moe.gguf").exists(), "optional Qwen3 MoE weights"
    )
    def test_qwen_moe(self):
        model = Model(ROOT / "build" / "moe.gguf")
        self.assertEqual(model.arch, "qwen3moe")
        ids = model.codec.encode("1, 2, 3, 4, 5,")
        output = b"".join(model.codec.piece(t) for t in model.generate(ids, 12, {}))
        self.assertEqual(output, b" 6, 7, 8, 9,")


if __name__ == "__main__":
    unittest.main()
