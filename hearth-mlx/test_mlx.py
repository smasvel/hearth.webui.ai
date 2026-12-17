"""Offline GGUF and inference tests, plus optional real-weight checks."""

import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from engine import Model
from gguf import decode, weights
from server import create_app

BUILD = Path(__file__).resolve().parent / "build"


def string(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def fixture(path, tensors, **fields):
    """Write a minimal GGUF with F32 tensors for integration tests."""
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(fields))
    for key, value in fields.items():
        header += string(key)
        if isinstance(value, str):
            header += struct.pack("<I", 8) + string(value)
        elif isinstance(value, list):
            header += struct.pack("<IIQ", 9, 8, len(value)) + b"".join(
                map(string, value)
            )
        elif isinstance(value, float):
            header += struct.pack("<If", 6, value)
        else:
            header += struct.pack("<II", 4, value)
    payload = bytearray()
    for name, values in tensors.items():
        header += string(name) + struct.pack("<I", values.ndim)
        header += struct.pack("<" + "Q" * values.ndim, *values.shape[::-1])
        header += struct.pack("<IQ", 0, len(payload))
        payload.extend(values.astype("<f").tobytes())
        payload.extend(bytes(-len(payload) % 32))
    path.write_bytes(header + bytes(-len(header) % 32) + payload)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "test.gguf"

    def test_shards(self):
        paths = [self.path.with_name(f"m-{i:05}-of-00002.gguf") for i in (1, 2)]
        for i, path in enumerate(paths):
            fixture(
                path,
                {str(i): np.ones(4)},
                **{
                    "general.architecture": "llama",
                    "split.no": i,
                    "split.count": 2,
                    "split.tensors.count": 2,
                },
            )
        self.assertEqual(set(weights(paths[0])[1]), {"0", "1"})
        with self.assertRaises(ValueError):
            weights(paths[1])
        paths[1].write_bytes(paths[1].read_bytes()[:-31])
        with self.assertRaises(ValueError):
            weights(paths[0])

    def test_quantized_blocks(self):
        for kind, size, expected in [
            (2, 18, -8),
            (3, 20, 0),
            (6, 22, -16),
            (7, 24, 0),
            (8, 34, 0),
            (12, 144, 1),
            (13, 176, 17),
            (14, 210, -32),
        ]:
            raw = np.zeros((1, size), "B")
            raw[0, (208 if kind == 14 else 0) + 1] = 60  # FP16 one
            if kind == 14:
                raw[0, 192:208] = 1
            if kind in (12, 13):
                raw[0, 4:8] = raw[0, 12:16] = 1
                raw[0, -128:] = 17
                if kind == 13:
                    raw[0, 16:48] = 255
            np.testing.assert_array_equal(decode(raw, kind), expected)

    def test_api(self):
        tensors = {"token_embd.weight": np.eye(3, 4), "output_norm.weight": np.ones(4)}
        for name in (
            "attn_norm",
            "ffn_norm",
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        ):
            tensors[f"blk.0.{name}.weight"] = (
                np.ones(4) if "norm" in name else np.eye(4)
            )
        fixture(
            self.path,
            tensors,
            **{
                "general.architecture": "qwen2",
                "qwen2.embedding_length": 4,
                "qwen2.attention.head_count": 1,
                "qwen2.attention.layer_norm_rms_epsilon": 1e-6,
                "qwen2.block_count": 1,
                "qwen2.context_length": 32,
                "tokenizer.ggml.model": "gpt2",
                "tokenizer.ggml.tokens": ["a", "b", "!"],
                "tokenizer.ggml.merges": [],
                "tokenizer.ggml.eos_token_id": 2,
            },
        )
        with self.assertRaises(ValueError):
            Model(self.path, "on")
        client = create_app(Model(self.path), "fixture", 32).test_client()
        self.assertEqual(client.get("/v1/models").json["data"][0]["id"], "fixture")
        url = "/v1/completions"
        result = client.post(url, json={"prompt": "a", "max_tokens": 3})
        self.assertEqual(result.json["choices"][0]["text"], "aaa")
        self.assertEqual(
            client.post(url, json={"prompt": "a", "max_tokens": 32}).status_code, 400
        )
        stream = client.post(url, json={"prompt": "b", "max_tokens": 2, "stream": True})
        self.assertTrue(stream.data.endswith(b"data: [DONE]\n\n"))

    @unittest.skipUnless(
        (BUILD / "stories.gguf").exists(), "optional TinyStories weights"
    )
    def test_tiny(self):
        model = Model(BUILD / "stories.gguf")
        ids = model.codec.encode("Once upon a time")
        output = b"".join(model.codec.piece(t) for t in model.generate(ids, 14, {}))
        self.assertIn(b"there was a little girl", output)

    @unittest.skipUnless((BUILD / "qwen.gguf").exists(), "optional Qwen3.5 MTP weights")
    def test_mtp(self):
        model = Model(BUILD / "qwen.gguf", "on")
        ids = model.codec.encode("1, 2, 3, 4, 5,")
        stats = {}
        actual = list(model.generate(ids, 16, stats))
        self.assertGreater(stats["accepted"], 0)
        self.assertGreater(stats["drafted"], stats["accepted"])
        model.mtp = False
        self.assertEqual(actual, list(model.generate(ids, 16, {})))
        prefix = f"blk.{model.depth}."
        head = {k: v for k, v in model.w.items() if k.startswith(prefix)}
        trunk = {k: v for k, v in model.w.items() if not k.startswith(prefix)}
        with patch(
            "engine.weights", side_effect=[(model.meta, trunk), (model.meta, head)]
        ):
            separate = Model("trunk", "on", "head")
        self.assertTrue(separate.mtp)


if __name__ == "__main__":
    unittest.main()
