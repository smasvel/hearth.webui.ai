"""Tests for direct zero-conversion GGUF loading in Hearth-NPU."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NPU_ROOT = ROOT / "hearth-npu"
for p in (str(ROOT), str(NPU_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from hearth_npu.generic_engine import GenericNpuEngine
from hearth_npu.gguf_direct import (
    DirectGgufStore,
    dequant_ggml_to_f32,
    inspect_gguf_model,
    pack_q4k_flm_from_raw,
    pack_q8nx_np,
)
from hearth_npu.runtime import (
    NpuGemmEngine,
    dequant_flm_q4k_matrix,
    dequant_flm_q8nx_matrix,
    discover_models,
)
from hearth_npu.server import create_app


def _write_gguf_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf += struct.pack("<Q", len(b)) + b


def _write_gguf_kv(buf: bytearray, key: str, kind: int, val) -> None:
    _write_gguf_str(buf, key)
    buf += struct.pack("<I", kind)
    if kind == 4:  # UINT32
        buf += struct.pack("<I", int(val))
    elif kind == 6:  # FLOAT32
        buf += struct.pack("<f", float(val))
    elif kind == 8:  # STRING
        _write_gguf_str(buf, str(val))
    elif kind == 9:  # ARRAY (elem_kind, items)
        elem_kind, items = val
        buf += struct.pack("<IQ", elem_kind, len(items))
        for item in items:
            if elem_kind == 8:
                _write_gguf_str(buf, str(item))
            elif elem_kind == 5:
                buf += struct.pack("<i", int(item))
            elif elem_kind == 4:
                buf += struct.pack("<I", int(item))
            else:
                raise ValueError(f"Unsupported array elem_kind {elem_kind}")
    else:
        raise ValueError(f"Unsupported kv kind {kind}")


def _encode_q8_0(arr_f32: np.ndarray) -> bytes:
    flat = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1, 32)
    nb = flat.shape[0]
    out = np.zeros((nb, 34), dtype=np.uint8)
    amax = np.max(np.abs(flat), axis=1, keepdims=True)
    scales = (amax / 127.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    inv = np.where(scales_f32 > 0, 1.0 / scales_f32, 0.0)
    qs = np.clip(np.rint(flat * inv), -127, 127).astype(np.int8)
    out[:, :2] = scales.view(np.uint8).reshape(nb, 2)
    out[:, 2:34] = qs.view(np.uint8)
    return out.tobytes()


def _build_tiny_dense_gguf(path: Path, *, seed: int = 7) -> None:
    """Write a complete valid 1-layer tiny `llama` GGUF with Q8_0 + F32 weights and BPE tokenizer."""
    rng = np.random.default_rng(seed)
    hidden = 64
    inter = 64
    vocab = 32
    n_heads = 2
    n_kv = 2
    head_dim = 32

    tokens = [f"tok{i}" for i in range(vocab)]
    tokens[0] = "<|im_start|>"
    tokens[1] = "<|im_end|>"
    tokens[2] = "<|endoftext|>"
    tokens[3] = "hello"
    tokens[4] = " world"
    token_types = [3, 3, 3] + [1] * (vocab - 3)

    kv_items = [
        ("general.architecture", 8, "llama"),
        ("general.alignment", 4, 32),
        ("llama.block_count", 4, 1),
        ("llama.embedding_length", 4, hidden),
        ("llama.feed_forward_length", 4, inter),
        ("llama.context_length", 4, 2048),
        ("llama.attention.head_count", 4, n_heads),
        ("llama.attention.head_count_kv", 4, n_kv),
        ("llama.attention.key_length", 4, head_dim),
        ("llama.attention.layer_norm_rms_epsilon", 6, 1e-5),
        ("llama.rope.freq_base", 6, 10000.0),
        ("tokenizer.ggml.model", 8, "gpt2"),
        ("tokenizer.ggml.tokens", 9, (8, tokens)),
        ("tokenizer.ggml.merges", 9, (8, [])),
        ("tokenizer.ggml.token_type", 9, (5, token_types)),
        ("tokenizer.ggml.eos_token_id", 4, 2),
        ("tokenizer.ggml.bos_token_id", 4, 0),
    ]

    def rand_w(out_d, in_d):
        return (rng.standard_normal((out_d, in_d)) * 0.05).astype(np.float32)

    # Note GGUF shape order is (in_dim, out_dim)
    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
        ("token_embd.weight", (hidden, vocab), 8, _encode_q8_0(rand_w(vocab, hidden))),
        ("output.weight", (hidden, vocab), 8, _encode_q8_0(rand_w(vocab, hidden))),
        ("output_norm.weight", (hidden,), 0, np.ones(hidden, dtype="<f4").tobytes()),
        ("blk.0.attn_norm.weight", (hidden,), 0, np.ones(hidden, dtype="<f4").tobytes()),
        ("blk.0.ffn_norm.weight", (hidden,), 0, np.ones(hidden, dtype="<f4").tobytes()),
        ("blk.0.attn_q.weight", (hidden, n_heads * head_dim), 8, _encode_q8_0(rand_w(n_heads * head_dim, hidden))),
        ("blk.0.attn_k.weight", (hidden, n_kv * head_dim), 8, _encode_q8_0(rand_w(n_kv * head_dim, hidden))),
        ("blk.0.attn_v.weight", (hidden, n_kv * head_dim), 8, _encode_q8_0(rand_w(n_kv * head_dim, hidden))),
        ("blk.0.attn_output.weight", (n_heads * head_dim, hidden), 8, _encode_q8_0(rand_w(hidden, n_heads * head_dim))),
        ("blk.0.ffn_gate.weight", (hidden, inter), 8, _encode_q8_0(rand_w(inter, hidden))),
        ("blk.0.ffn_up.weight", (hidden, inter), 8, _encode_q8_0(rand_w(inter, hidden))),
        ("blk.0.ffn_down.weight", (inter, hidden), 8, _encode_q8_0(rand_w(hidden, inter))),
    ]

    hdr = bytearray()
    hdr += b"GGUF"
    hdr += struct.pack("<I", 3)
    hdr += struct.pack("<QQ", len(tensors), len(kv_items))
    for k, kind, val in kv_items:
        _write_gguf_kv(hdr, k, kind, val)

    align = 32
    payload = bytearray()
    for name, shape, gtype, raw in tensors:
        pad = (-len(payload)) % align
        payload += b"\x00" * pad
        rel_off = len(payload)
        payload += raw
        _write_gguf_str(hdr, name)
        hdr += struct.pack("<I", len(shape))
        hdr += struct.pack(f"<{len(shape)}Q", *shape)
        hdr += struct.pack("<IQ", gtype, rel_off)

    hdr_pad = (-len(hdr)) % align
    hdr += b"\x00" * hdr_pad
    path.write_bytes(bytes(hdr) + bytes(payload))


class HearthNpuDirectGgufTests(unittest.TestCase):
    def test_q8nx_and_q4k_packing_roundtrip_matches_npu_dequantizers(self):
        rng = np.random.default_rng(123)
        w = (rng.standard_normal((32, 256)) * 0.25).astype(np.float32)
        q8 = pack_q8nx_np(w)
        self.assertEqual(q8.shape, (1, 1, 8704))
        w_rec = dequant_flm_q8nx_matrix(q8)
        self.assertLess(float(np.max(np.abs(w - w_rec))), 0.02)

        # Synthetic Q4_K block (32 rows x 256 cols = 32 blocks x 144 bytes)
        raw_q4k = bytearray()
        for r in range(32):
            block = bytearray(144)
            block[0:2] = np.float16(0.25).tobytes()
            block[2:4] = np.float16(0.125).tobytes()
            for j in range(4):
                block[4 + j] = (r + j + 1) & 0x3F
                block[8 + j] = (j + 2) & 0x3F
            for j in range(128):
                block[16 + j] = ((j * 7 + r) & 0xFF)
            raw_q4k += block
        ref_f32 = dequant_ggml_to_f32(bytes(raw_q4k), 12, 32 * 256).reshape(32, 256)
        packed_q4k = pack_q4k_flm_from_raw(bytes(raw_q4k), 32, 256)
        self.assertEqual(packed_q4k.shape, (1, 1, 4736))
        flm_f32 = dequant_flm_q4k_matrix(packed_q4k)
        self.assertLess(float(np.max(np.abs(ref_f32 - flm_f32))), 0.05)

    def test_discover_inspect_and_direct_gguf_store(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gguf = root / "TinyLlama-Test-Q8_0.gguf"
            _build_tiny_dense_gguf(gguf)
            # Auxiliary draft/mmproj files must be skipped.
            (root / "dflash-TinyLlama-Q4_K_M.gguf").write_bytes(b"GGUF")
            (root / "mmproj-TinyLlama-F16.gguf").write_bytes(b"GGUF")

            info = inspect_gguf_model(gguf)
            self.assertIsNotNone(info)
            self.assertEqual(info["id"], "TinyLlama-Test-Q8_0")
            self.assertEqual(info["architecture"], "dense_transformer")
            self.assertEqual(info["format"], "gguf")
            self.assertEqual(info["max_context_length"], 2048)

            found = discover_models(models_dir=root)
            self.assertEqual([m["id"] for m in found], ["TinyLlama-Test-Q8_0"])

            store = DirectGgufStore(gguf)
            try:
                self.assertIn("lm_head.weight", store.keys())
                self.assertIn("model.layers.0.attn_q.weight", store.keys())
                q_packed = store.get_tensor("model.layers.0.attn_q.weight")
                self.assertEqual(q_packed.shape, (2, 1, 8704))
                # Zero-RAM embedding row lookup matches full embedding matrix.
                rows = store.get_embedding_rows([3, 4])
                full = store.get_tensor("model.embed_tokens.weight").astype(np.float32)
                self.assertEqual(rows.shape, (2, 64))
                self.assertLess(float(np.max(np.abs(rows - full[[3, 4]]))), 0.01)
            finally:
                store.close()

    def test_generic_engine_and_server_run_direct_gguf_without_conversion(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gguf = root / "TinyLlama-Direct-Q8_0.gguf"
            _build_tiny_dense_gguf(gguf)

            fake_npu = NpuGemmEngine(lib_path=root / "nonexistent.so")
            engine = GenericNpuEngine(
                fake_npu,
                gguf_path=gguf,
                prefix_cache_dir=root / "cache",
            )
            self.assertTrue(engine.is_ready)
            load_info = engine.load(context_length=1024)
            self.assertTrue(load_info["loaded"])
            self.assertEqual(load_info["loaded_context_length"], 1024)
            self.assertTrue(engine.is_loaded)

            events = list(
                engine.stream_chat(
                    [{"role": "user", "content": "hello"}],
                    max_tokens=4,
                    temperature=0.0,
                )
            )
            done = [e for e in events if e.get("type") == "done"]
            self.assertEqual(len(done), 1)
            self.assertGreaterEqual(done[0]["usage"]["completion_tokens"], 1)
            engine.close()
            self.assertFalse(engine.is_loaded)

            # Full Flask server lifecycle directly from the .gguf file!
            app = create_app(engine=fake_npu, models_dir=root, gguf_dirs=[root])
            client = app.test_client()

            resp = client.get("/v1/models")
            self.assertEqual(resp.status_code, 200)
            data = resp.get_json()["data"]
            self.assertEqual(len(data), 1)
            self.assertEqual(data[0]["id"], "TinyLlama-Direct-Q8_0")
            self.assertEqual(data[0]["hearth_npu"]["format"], "gguf")
            self.assertEqual(data[0]["state"], "not-loaded")

            resp_load = client.post("/v1/load", json={"model": "TinyLlama-Direct-Q8_0", "context_length": 1024})
            self.assertEqual(resp_load.status_code, 200, resp_load.get_data(as_text=True))
            self.assertTrue(resp_load.get_json()["ok"])

            resp_chat = client.post(
                "/v1/chat/completions",
                json={
                    "model": "TinyLlama-Direct-Q8_0",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 3,
                    "temperature": 0.0,
                    "stream": False,
                },
            )
            self.assertEqual(resp_chat.status_code, 200, resp_chat.get_data(as_text=True))
            chat_json = resp_chat.get_json()
            self.assertEqual(chat_json["model"], "TinyLlama-Direct-Q8_0")
            self.assertIn("content", chat_json["choices"][0]["message"])

            resp_stream = client.post(
                "/v1/chat/completions",
                json={
                    "model": "TinyLlama-Direct-Q8_0",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 3,
                    "temperature": 0.0,
                    "stream": True,
                },
            )
            self.assertEqual(resp_stream.status_code, 200)
            body = resp_stream.get_data(as_text=True)
            self.assertIn("data: [DONE]", body)

            resp_unload = client.post("/v1/unload", json={"model": "TinyLlama-Direct-Q8_0"})
            self.assertEqual(resp_unload.status_code, 200)
            self.assertEqual(resp_unload.get_json()["state"], "not-loaded")

    def test_hearth_npu_client_surfaces_direct_gguf_models(self):
        from hearth.backends import hearth_npu_client

        fake_resp = mock.Mock()
        fake_resp.raise_for_status.return_value = None
        fake_resp.json.return_value = {
            "object": "list",
            "data": [
                {
                    "id": "TinyLlama-Direct-Q8_0",
                    "state": "not-loaded",
                    "max_context_length": 2048,
                    "recommended_context_length": 2048,
                    "hearth_npu": {
                        "architecture": "dense_transformer",
                        "format": "gguf",
                        "size_gb": 1.2,
                        "npu_target": {"platform": "aie2p", "direct_gguf": True},
                    },
                }
            ],
        }
        with (
            mock.patch.object(hearth_npu_client, "base_url", return_value="http://127.0.0.1:52630"),
            mock.patch.object(hearth_npu_client, "_auth_headers", return_value={}),
            mock.patch.object(hearth_npu_client.requests, "get", return_value=fake_resp),
            mock.patch.object(hearth_npu_client, "_local_q4nx_entries", return_value=[]),
            mock.patch.object(hearth_npu_client, "_saved_context", return_value=None),
            mock.patch.object(hearth_npu_client, "_settings_fallback_context", return_value=None),
        ):
            models = hearth_npu_client.list_models()
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0]["id"], "hearth-npu/TinyLlama-Direct-Q8_0")
        self.assertEqual(models[0]["compatibility_type"], "gguf")
        self.assertFalse(models[0]["deletable"])


if __name__ == "__main__":
    unittest.main()
