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

        missing = client.post("/v1/chat/completions", json={"model": "nonexistent", "messages": []})
        self.assertEqual(missing.status_code, 404)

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
