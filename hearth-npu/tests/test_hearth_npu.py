from pathlib import Path
import unittest

import numpy as np
from safetensors import safe_open

from hearth_npu.qwen4_engine import sample_next_token
from hearth_npu.qwen4_layer import LazyPleTable, run_qwen4_layer_step, verify_qwen4_moe_block
from hearth_npu.tokenizer import Qwen4Tokenizer
from hearth_npu.runtime import (
    DEFAULT_GEMM8_INSTS,
    DEFAULT_GEMM8_XCLBIN,
    DEFAULT_INSTS,
    DEFAULT_LIB_PATH,
    DEFAULT_MODELS_DIR,
    DEFAULT_Q4K_DOWN_INSTS,
    DEFAULT_Q4K_DOWN_XCLBIN,
    DEFAULT_Q4K_INSTS,
    DEFAULT_Q4K_XCLBIN,
    DEFAULT_Q8NX_2048_INSTS,
    DEFAULT_Q8NX_2048_XCLBIN,
    DEFAULT_Q8NX_DOWN_INSTS,
    DEFAULT_Q8NX_DOWN_XCLBIN,
    DEFAULT_Q8NX_INSTS,
    DEFAULT_Q8NX_XCLBIN,
    DEFAULT_XCLBIN,
    NpuGemmEngine,
    dequant_flm_q4k_matrix,
    dequant_flm_q8nx_matrix,
    discover_q4nx_models,
    memlock_status,
)
from hearth_npu.server import create_app
from hearth_npu.tool_parser import StreamingToolCallParser, extract_tool_calls_and_reasoning


class HearthNpuTests(unittest.TestCase):
    def test_compiled_artifacts_exist(self):
        for p in (
            DEFAULT_XCLBIN,
            DEFAULT_INSTS,
            DEFAULT_GEMM8_XCLBIN,
            DEFAULT_GEMM8_INSTS,
            DEFAULT_Q4K_XCLBIN,
            DEFAULT_Q4K_INSTS,
            DEFAULT_Q4K_DOWN_XCLBIN,
            DEFAULT_Q4K_DOWN_INSTS,
            DEFAULT_Q8NX_XCLBIN,
            DEFAULT_Q8NX_INSTS,
            DEFAULT_Q8NX_DOWN_XCLBIN,
            DEFAULT_Q8NX_DOWN_INSTS,
            DEFAULT_Q8NX_2048_XCLBIN,
            DEFAULT_Q8NX_2048_INSTS,
            DEFAULT_LIB_PATH,
        ):
            self.assertTrue(p.is_file(), f"Missing {p}")
            self.assertGreater(p.stat().st_size, 0, f"Empty {p}")

    def test_ctypes_loads_libhearth_npu_and_reports_status(self):
        engine = NpuGemmEngine()
        st = engine.status()
        self.assertTrue(st["lib_exists"])
        self.assertTrue(st["xclbin_exists"])
        self.assertTrue(st["gemm_8col_ready"])
        self.assertTrue(st["q4k_gemv_8col_ready"])
        self.assertTrue(st["q4k_down_8col_ready"])
        self.assertTrue(st["q8nx_gemv_8col_ready"])
        self.assertTrue(st["q8nx_down_8col_ready"])
        self.assertTrue(st["q8nx_2048_32core_ready"])
        self.assertTrue(st["m6_fast_kernels_ready"])
        self.assertTrue(st["cpp_qwen4_runner_ready"])
        self.assertIn("memlock", st)

    def test_discovers_converted_qwen4_npu2_model(self):
        models = discover_q4nx_models()
        q4 = [m for m in models if "qwen4" in m["id"].lower()]
        if not q4:
            self.skipTest("No converted Qwen4 NPU2 model under ~/.config/flm/models")
        self.assertEqual(q4[0]["architecture"], "qwen4exp")
        self.assertEqual(q4[0]["num_hidden_layers"], 40)
        self.assertIsNotNone(q4[0]["ple_sidecar"])

    def test_dequant_q4k_and_q8nx_real_qwen4_slices(self):
        q4nx = DEFAULT_MODELS_DIR / "Qwen4-35B-A3B-NPU2" / "model.q4nx"
        if not q4nx.is_file():
            self.skipTest(f"Converted Qwen4 model.q4nx not present at {q4nx}")
        with safe_open(str(q4nx), framework="numpy", device="cpu") as sf:
            w_gate = np.ascontiguousarray(sf.get_slice("model.layer.0.mlp.gate_exps_proj.weight")[0:16, :, :])
            w_down = np.ascontiguousarray(sf.get_slice("model.layer.0.mlp.down_exps_proj.weight")[0:64, :, :])
            w_sg = np.ascontiguousarray(sf.get_tensor("model.layer.0.mlp.share_gate_exps_proj.weight"))
            w_sd = np.ascontiguousarray(sf.get_tensor("model.layer.0.mlp.share_down_exps_proj.weight"))

        g_f32 = dequant_flm_q4k_matrix(w_gate)
        d_f32 = dequant_flm_q4k_matrix(w_down)
        sg_f32 = dequant_flm_q8nx_matrix(w_sg)
        sd_f32 = dequant_flm_q8nx_matrix(w_sd)

        self.assertEqual(g_f32.shape, (512, 2048))
        self.assertEqual(d_f32.shape, (2048, 512))
        self.assertEqual(sg_f32.shape, (512, 2048))
        self.assertEqual(sd_f32.shape, (2048, 512))
        for arr in (g_f32, d_f32, sg_f32, sd_f32):
            self.assertTrue(np.all(np.isfinite(arr)))
            self.assertGreater(float(np.std(arr)), 1e-4)

    def test_lazy_ple_sidecar_iq4nl_lookup(self):
        ple_path = DEFAULT_MODELS_DIR / "Qwen4-35B-A3B-NPU2" / "ple_table.safetensors"
        if not ple_path.is_file():
            self.skipTest(f"PLE sidecar not present at {ple_path}")
        ple = LazyPleTable(ple_path)
        try:
            self.assertEqual(ple.embed_dim, 128)
            self.assertEqual(ple.num_buckets, 160003584)
            vec = ple.lookup(ple.hash_ngram([151644, 872, 198]))
            self.assertEqual(vec.shape, (128,))
            self.assertTrue(np.all(np.isfinite(vec)))
            emb2048, rows = ple.gather_token_embedding([151644, 872, 198])
            self.assertEqual(len(rows), 16)
            self.assertEqual(emb2048.shape, (2048,))
            self.assertTrue(np.all(np.isfinite(emb2048)))
        finally:
            ple.close()

    def test_qwen4_tokenizer_and_sampler(self):
        tok_path = DEFAULT_MODELS_DIR / "Qwen4-35B-A3B-NPU2" / "qwen4_tokenizer.json"
        if not tok_path.is_file():
            self.skipTest(f"qwen4_tokenizer.json not found at {tok_path}")
        tok = Qwen4Tokenizer(tok_path)
        sample = "Hello, AMD Ryzen AI NPU2! 2 + 2 = 4."
        ids = tok.encode(sample)
        self.assertGreater(len(ids), 4)
        self.assertEqual(tok.decode(ids), sample)
        chat_ids = tok.format_chat([{"role": "user", "content": "Say hello."}], enable_thinking=False)
        self.assertEqual(chat_ids[0], tok.im_start_id)
        self.assertIn(tok.im_end_id, chat_ids)
        logits = np.array([-2.0, 5.0, 1.0, 0.5], dtype=np.float32)
        self.assertEqual(sample_next_token(logits, temperature=0.0), 1)

    def test_openai_server_endpoints(self):
        app = create_app()
        client = app.test_client()

        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.get_json()["service"], "hearth-npu")

        status = client.get("/v1/npu/status")
        self.assertEqual(status.status_code, 200)
        npu_st = status.get_json()["npu"]
        self.assertTrue(npu_st["q4k_down_8col_ready"])
        self.assertTrue(npu_st["q8nx_gemv_8col_ready"])
        self.assertTrue(npu_st["q8nx_down_8col_ready"])

        models_resp = client.get("/v1/models")
        self.assertEqual(models_resp.status_code, 200)
        models_payload = models_resp.get_json()
        self.assertEqual(models_payload["object"], "list")
        q4_entries = [m for m in models_payload["data"] if "qwen4" in m["id"].lower()]
        if q4_entries:
            self.assertEqual(q4_entries[0]["max_context_length"], 1048576)
            self.assertIsNone(q4_entries[0]["loaded_context_length"])
            bad_ctx = client.post("/v1/load", json={"model": q4_entries[0]["id"], "context_length": 128})
            self.assertEqual(bad_ctx.status_code, 400)

        cancel_resp = client.post("/v1/cancel", json={})
        self.assertEqual(cancel_resp.status_code, 200)
        self.assertTrue(cancel_resp.get_json()["ok"])

        unload_resp = client.post("/v1/unload", json={})
        self.assertEqual(unload_resp.status_code, 200)
        self.assertTrue(unload_resp.get_json()["ok"])

        missing = client.post("/v1/chat/completions", json={"model": "nonexistent", "messages": []})
        self.assertEqual(missing.status_code, 404)

    def test_qwen4_tool_calling_formatting_and_streaming_parser(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filePath": {"type": "string"},
                            "offset": {"type": "integer"},
                            "limit": {"type": "integer"},
                        },
                        "required": ["filePath"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "edit",
                    "description": "Edit a file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filePath": {"type": "string"},
                            "oldString": {"type": "string"},
                            "newString": {"type": "string"},
                            "replaceAll": {"type": "boolean"},
                        },
                        "required": ["filePath", "oldString", "newString"],
                    },
                },
            },
        ]

        # Test streaming XML tool calls across arbitrary token chunk boundaries
        raw_stream = (
            "<think>Let me inspect README.md first.</think>"
            "I'll read the file now.\n"
            "<tool_call>\n"
            "<function=read>\n"
            "<parameter=filePath>\n"
            "README.md\n"
            "</parameter>\n"
            "<parameter=offset>\n"
            "1\n"
            "</parameter>\n"
            "<parameter=limit>\n"
            "50\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
            "<tool_call>\n"
            "<function=edit>\n"
            "<parameter=filePath>\n"
            "src/app.py\n"
            "</parameter>\n"
            "<parameter=oldString>\n"
            "a = 1\nb = 2\n"
            "</parameter>\n"
            "<parameter=newString>\n"
            "a = 1\nb = 3\n"
            "</parameter>\n"
            "<parameter=replaceAll>\n"
            "false\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        parser = StreamingToolCallParser(tools)
        events = []
        # Feed 3 chars at a time to stress-test tag boundary buffering
        for i in range(0, len(raw_stream), 3):
            events.extend(parser.feed(raw_stream[i : i + 3]))
        events.extend(parser.finalize())

        reasoning = "".join(e["text"] for e in events if e["kind"] == "reasoning")
        content = "".join(e["text"] for e in events if e["kind"] == "content")
        tool_events = [e for e in events if e["kind"] == "tool_call"]

        self.assertEqual(reasoning, "Let me inspect README.md first.")
        self.assertEqual(content.strip(), "I'll read the file now.")
        self.assertEqual(len(tool_events), 2)
        self.assertEqual(tool_events[0]["index"], 0)
        self.assertEqual(tool_events[0]["tool_call"]["function"]["name"], "read")
        import json as _json
        self.assertEqual(
            _json.loads(tool_events[0]["tool_call"]["function"]["arguments"]),
            {"filePath": "README.md", "offset": 1, "limit": 50},
        )
        self.assertEqual(tool_events[1]["index"], 1)
        self.assertEqual(tool_events[1]["tool_call"]["function"]["name"], "edit")
        self.assertEqual(
            _json.loads(tool_events[1]["tool_call"]["function"]["arguments"]),
            {"filePath": "src/app.py", "oldString": "a = 1\nb = 2", "newString": "a = 1\nb = 3", "replaceAll": False},
        )

        # Also test non-streaming extractor on JSON-style <tool_call>
        c2, r2, tc2 = extract_tool_calls_and_reasoning(
            '<tool_call>\n{"name": "read", "arguments": {"filePath": "notes.txt", "limit": "20"}}\n</tool_call>',
            tools,
        )
        self.assertEqual(c2, "")
        self.assertEqual(r2, "")
        self.assertEqual(len(tc2), 1)
        self.assertEqual(_json.loads(tc2[0]["function"]["arguments"]), {"filePath": "notes.txt", "limit": 20})

        # Verify tokenizer chat template renders tools + assistant tool_calls + tool results
        tok_path = DEFAULT_MODELS_DIR / "Qwen4-35B-A3B-NPU2" / "qwen4_tokenizer.json"
        if tok_path.is_file():
            tok = Qwen4Tokenizer(tok_path)
            ids = tok.format_chat(
                [
                    {"role": "user", "content": "Read README.md"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read", "arguments": '{"filePath":"README.md"}'},
                        }],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "# Hearth"},
                ],
                tools=tools,
                enable_thinking=False,
            )
            rendered = tok.decode(ids, skip_special=False)
            self.assertIn("<tools>", rendered)
            self.assertIn("<function=read>", rendered)
            self.assertIn("<tool_call>", rendered)
            self.assertIn("<|im_start|>tool\n# Hearth", rendered)

    def test_prefix_disk_cache_lookup_supersede_and_lru_eviction(self):
        import tempfile
        from hearth_npu.qwen4_engine import _PrefixDiskCache, _tokens_hash

        # Confirm rebuilt libhearth_npu.so exports the binary prefix file API
        engine = NpuGemmEngine()
        self.assertIsNotNone(engine._lib)
        self.assertTrue(hasattr(engine._lib, "hearth_qwen4_save_prefix_file"))
        self.assertTrue(hasattr(engine._lib, "hearth_qwen4_load_prefix_file"))

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "Qwen4-35B-A3B-NPU2"
            # Small max_bytes so we can deterministically trigger LRU eviction
            disk = _PrefixDiskCache(cache_dir, max_bytes=25_000, enabled=True)

            sys_tokens = list(range(100, 400))  # 300 tokens (system prefix)
            sys_key = _tokens_hash(sys_tokens)
            cache_dir.mkdir(parents=True, exist_ok=True)
            disk.cache_file(sys_key).write_bytes(b"HNPUPFX2" + b"\x00" * 6000)
            self.assertTrue(disk.record_saved(sys_key, sys_tokens, kind="system"))

            sess_a1 = sys_tokens + list(range(1000, 1200))  # 500 tokens
            key_a1 = _tokens_hash(sess_a1)
            disk.cache_file(key_a1).write_bytes(b"HNPUPFX2" + b"\x00" * 6000)
            self.assertTrue(disk.record_saved(key_a1, sess_a1, kind="session"))

            # Extend session A1 -> A2; should supersede A1 on disk while preserving system entry
            sess_a2 = sess_a1 + list(range(2000, 2150))  # 650 tokens
            key_a2 = _tokens_hash(sess_a2)
            disk.cache_file(key_a2).write_bytes(b"HNPUPFX2" + b"\x00" * 6000)
            self.assertTrue(disk.record_saved(key_a2, sess_a2, kind="session", supersede_key=key_a1))
            self.assertFalse(disk.has_key(key_a1))
            self.assertTrue(disk.has_key(key_a2))
            self.assertTrue(disk.has_key(sys_key))

            # Reload from disk (simulating service restart) and verify longest exact match
            disk2 = _PrefixDiskCache(cache_dir, max_bytes=25_000, enabled=True)
            prompt_resume = sess_a2 + [9999, 9998]
            matches = disk2.find_candidates(prompt_resume, min_len=0)
            self.assertEqual(len(matches), 2)
            self.assertEqual(matches[0][0], key_a2)
            self.assertEqual(matches[0][1], len(sess_a2))
            self.assertEqual(matches[1][0], sys_key)
            self.assertEqual(matches[1][1], len(sys_tokens))

            # Adding another large session triggers LRU eviction of older session, keeping system entry
            sess_b = sys_tokens + list(range(5000, 5200))
            key_b = _tokens_hash(sess_b)
            disk2.cache_file(key_b).write_bytes(b"HNPUPFX2" + b"\x00" * 12_000)
            self.assertTrue(disk2.record_saved(key_b, sess_b, kind="session"))
            self.assertTrue(disk2.has_key(sys_key))
            self.assertTrue(disk2.has_key(key_b))
            self.assertFalse(disk2.has_key(key_a2))

    def test_generic_engine_rope_norm_vs_neox_and_mmap_zero_copy(self):
        import json as _json
        import struct
        import tempfile
        from hearth_npu.generic_engine import _MmapSafetensors, _apply_rope_batch, _infer_rope_type

        self.assertEqual(_infer_rope_type({"source_architecture": "muse-glimmer"}), "norm")
        self.assertEqual(_infer_rope_type({"source_architecture": "llama"}), "norm")
        self.assertEqual(_infer_rope_type({"source_architecture": "qwen35"}), "neox")

        x = np.array([[[1.0, 2.0, 3.0, 4.0]]], dtype=np.float32)
        y_neox = _apply_rope_batch(x, start_pos=1, rope_dim=4, theta=10000.0, rope_type="neox")
        y_norm = _apply_rope_batch(x, start_pos=1, rope_dim=4, theta=10000.0, rope_type="norm")
        c0, s0 = float(np.cos(1.0)), float(np.sin(1.0))
        self.assertAlmostEqual(float(y_norm[0, 0, 0]), 1.0 * c0 - 2.0 * s0, places=5)
        self.assertAlmostEqual(float(y_norm[0, 0, 1]), 1.0 * s0 + 2.0 * c0, places=5)
        self.assertAlmostEqual(float(y_neox[0, 0, 0]), 1.0 * c0 - 3.0 * s0, places=5)
        self.assertAlmostEqual(float(y_neox[0, 0, 2]), 1.0 * s0 + 3.0 * c0, places=5)

        with tempfile.TemporaryDirectory() as tmp:
            st_path = Path(tmp) / "tiny.safetensors"
            arr = np.arange(12, dtype=np.float32).reshape(3, 4)
            raw = arr.tobytes()
            hdr = _json.dumps({"w": {"dtype": "F32", "shape": [3, 4], "data_offsets": [0, len(raw)]}}).encode("utf-8")
            st_path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + raw)
            mm = _MmapSafetensors(st_path)
            try:
                v = mm.get_tensor("w")
                self.assertFalse(v.flags.owndata)
                self.assertTrue(np.array_equal(v, arr))
            finally:
                mm.close()

    def test_live_npu_execution_when_memlock_permits(self):
        ml = memlock_status()
        if not ml["ok"]:
            self.skipTest(f"Shell RLIMIT_MEMLOCK ({ml['soft_bytes']} B) is below amdxdna's 64 MiB minimum; run with LimitMEMLOCK=infinity")
        engine = NpuGemmEngine()
        try:
            self.assertTrue(engine.run_q4k_qwen4_expert_verify(layer=0, expert=0, proj="down")["ok"])
            self.assertTrue(engine.run_q8nx_verify(layer=0, tensor="share_gate")["ok"])
            self.assertTrue(engine.run_q8nx_verify(layer=0, tensor="share_down")["ok"])
            self.assertTrue(verify_qwen4_moe_block(engine, layer=0)["ok"])
            self.assertTrue(run_qwen4_layer_step(engine, layer=0)["ok"])
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main()
