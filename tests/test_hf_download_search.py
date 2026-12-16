"""Tests for universal Hugging Face search, compatibility badges, and fixed download paths."""
import contextlib
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from hearth.backends import kobold_client as kobold
from hearth.backends import lemonade_client as lemonade
from hearth.backends import llamacpp_client as llamacpp
from hearth.core.host_profile import build_host_profile
from hearth.integrations import hf_search
from hearth.storage import database, settings_store


LINUX_AMD_IGPU = build_host_profile(
    os_name="linux", arch="x86_64", gpu_vendor="amd", has_npu=True, ram_gb=43.7, vram_gb=2.0, swap_gb=8.0,
)
LINUX_NVIDIA = build_host_profile(
    os_name="linux", arch="x86_64", gpu_vendor="nvidia", has_cuda=True, ram_gb=64.0, vram_gb=24.0,
)
MACOS_APPLE_SILICON = build_host_profile(
    os_name="macos", arch="arm64", gpu_vendor="apple", has_metal=True, ram_gb=32.0,
)
WINDOWS_NVIDIA = build_host_profile(
    os_name="windows", arch="x86_64", gpu_vendor="nvidia", has_cuda=True, ram_gb=32.0, vram_gb=16.0,
)


class HFCompatibilityTests(unittest.TestCase):
    def test_parse_hf_query_handles_urls_exact_repos_and_keywords(self):
        self.assertEqual(hf_search.parse_hf_query("qwen 3.8"), ("qwen 3.8", None))
        self.assertEqual(hf_search.parse_hf_query("unsloth/Qwen3.8-27B-GGUF"),
                         ("unsloth/Qwen3.8-27B-GGUF", "unsloth/Qwen3.8-27B-GGUF"))
        self.assertEqual(
            hf_search.parse_hf_query("https://huggingface.co/Qwen/Qwen3-8B/tree/main"),
            ("Qwen/Qwen3-8B", "Qwen/Qwen3-8B"),
        )
        self.assertEqual(
            hf_search.parse_hf_query("ggml-org/Qwen4-35B-A3B-GGUF::Qwen4-35B-A3B-Q4_K_M.gguf"),
            ("ggml-org/Qwen4-35B-A3B-GGUF", "ggml-org/Qwen4-35B-A3B-GGUF"),
        )

    def test_assess_compatibility_on_linux_amd_igpu(self):
        gguf = hf_search.assess_compatibility({
            "id": "unsloth/Qwen3.8-27B-GGUF",
            "tags": ["gguf", "qwen"],
            "gguf": {"total": 27_300_000_000, "context_length": 262144},
            "gated": False,
        }, profile=LINUX_AMD_IGPU)
        self.assertTrue(gguf["supported"])
        self.assertEqual(gguf["supported_backends"], ["llamacpp", "lemonade", "lmstudio", "kobold"])

        st_small = hf_search.assess_compatibility({
            "id": "Qwen/Qwen3-4B-Instruct-2507",
            "pipeline_tag": "text-generation",
            "library_name": "transformers",
            "tags": ["transformers", "safetensors", "text-generation"],
            "safetensors": {"parameters": {"BF16": 4_022_000_000}, "total": 4_022_000_000},
            "gated": False,
        }, profile=LINUX_AMD_IGPU)
        self.assertTrue(st_small["supported"])
        self.assertEqual(st_small["supported_backends"], ["vllm"])

        st_oversized = hf_search.assess_compatibility({
            "id": "Qwen/Qwen2.5-72B-Instruct",
            "pipeline_tag": "text-generation",
            "library_name": "transformers",
            "tags": ["transformers", "safetensors", "text-generation"],
            "safetensors": {"parameters": {"BF16": 72_000_000_000}, "total": 72_000_000_000},
            "gated": False,
        }, profile=LINUX_AMD_IGPU)
        self.assertFalse(st_oversized["supported"])
        self.assertIn("65% RAM", st_oversized["support_reason"])

        mlx = hf_search.assess_compatibility({
            "id": "mlx-community/Llama-3.2-3B-Instruct-4bit",
            "pipeline_tag": "text-generation",
            "tags": ["transformers", "safetensors", "mlx"],
            "gated": False,
        }, profile=LINUX_AMD_IGPU)
        self.assertFalse(mlx["supported"])
        self.assertIn("Apple Silicon", mlx["support_reason"])

        gated = hf_search.assess_compatibility({
            "id": "meta-llama/Llama-3.1-8B-Instruct",
            "pipeline_tag": "text-generation",
            "tags": ["transformers", "safetensors"],
            "gated": "manual",
        }, profile=LINUX_AMD_IGPU, has_hf_token=False)
        self.assertFalse(gated["supported"])

        multimodal = hf_search.assess_compatibility({
            "id": "Qwen/Qwen2.5-VL-7B-Instruct",
            "pipeline_tag": "image-text-to-text",
            "library_name": "transformers",
            "tags": ["transformers", "safetensors", "image-text-to-text"],
            "gated": False,
        }, profile=LINUX_AMD_IGPU)
        self.assertFalse(multimodal["supported"])

        awq = hf_search.assess_compatibility({
            "id": "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
            "pipeline_tag": "text-generation",
            "library_name": "transformers",
            "tags": ["transformers", "safetensors", "awq"],
            "gated": False,
        }, profile=LINUX_AMD_IGPU)
        self.assertFalse(awq["supported"])

    def test_assess_compatibility_varies_across_macos_windows_and_linux_cuda(self):
        mlx_raw = {
            "id": "mlx-community/Llama-3.2-3B-Instruct-4bit",
            "pipeline_tag": "text-generation",
            "tags": ["transformers", "safetensors", "mlx"],
            "gated": False,
        }
        st_raw = {
            "id": "Qwen/Qwen3-4B-Instruct-2507",
            "pipeline_tag": "text-generation",
            "library_name": "transformers",
            "tags": ["transformers", "safetensors", "text-generation"],
            "safetensors": {"parameters": {"BF16": 4_000_000_000}, "total": 4_000_000_000},
            "gated": False,
        }
        awq_raw = {
            "id": "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
            "pipeline_tag": "text-generation",
            "library_name": "transformers",
            "tags": ["transformers", "safetensors", "awq"],
            "gated": False,
        }
        vl_raw = {
            "id": "Qwen/Qwen2.5-VL-7B-Instruct",
            "pipeline_tag": "image-text-to-text",
            "library_name": "transformers",
            "tags": ["transformers", "safetensors", "image-text-to-text"],
            "gated": False,
        }
        gguf_raw = {
            "id": "unsloth/Qwen3.8-27B-GGUF",
            "tags": ["gguf"],
            "gated": False,
        }

        # macOS Apple Silicon: MLX & GGUF supported; Linux-only vLLM safetensors unsupported.
        mac_mlx = hf_search.assess_compatibility(mlx_raw, profile=MACOS_APPLE_SILICON)
        self.assertTrue(mac_mlx["supported"])
        self.assertEqual(mac_mlx["supported_backends"], ["lmstudio"])
        mac_gguf = hf_search.assess_compatibility(gguf_raw, profile=MACOS_APPLE_SILICON)
        self.assertTrue(mac_gguf["supported"])
        self.assertEqual(mac_gguf["supported_backends"], ["llamacpp", "lmstudio", "kobold"])
        self.assertFalse(hf_search.assess_compatibility(st_raw, profile=MACOS_APPLE_SILICON)["supported"])

        # Linux + NVIDIA CUDA: safetensors, AWQ, multimodal, and GGUF supported; MLX unsupported.
        self.assertTrue(hf_search.assess_compatibility(awq_raw, profile=LINUX_NVIDIA)["supported"])
        self.assertTrue(hf_search.assess_compatibility(vl_raw, profile=LINUX_NVIDIA)["supported"])
        self.assertFalse(hf_search.assess_compatibility(mlx_raw, profile=LINUX_NVIDIA)["supported"])

        # Windows + NVIDIA: GGUF supported; Linux-only vLLM safetensors & MLX unsupported.
        win_gguf = hf_search.assess_compatibility(gguf_raw, profile=WINDOWS_NVIDIA)
        self.assertTrue(win_gguf["supported"])
        self.assertFalse(hf_search.assess_compatibility(st_raw, profile=WINDOWS_NVIDIA)["supported"])
        self.assertFalse(hf_search.assess_compatibility(mlx_raw, profile=WINDOWS_NVIDIA)["supported"])

    def test_apply_host_size_limits_compares_against_device_max_load(self):
        cards = [
            {"id": "a/small-GGUF", "format": "GGUF", "supported": True, "size_gb": 12.0, "supported_backends": ["llamacpp"]},
            {"id": "b/mid-GGUF", "format": "GGUF", "supported": True, "size_gb": 36.1, "supported_backends": ["llamacpp"]},
            {"id": "c/tight-GGUF", "format": "GGUF", "supported": True, "size_gb": 49.1, "supported_backends": ["llamacpp"]},
            {"id": "d/huge-GGUF", "format": "GGUF", "supported": True, "size_gb": 66.4, "supported_backends": ["llamacpp"]},
        ]
        hf_search.apply_host_size_limits(cards, profile=LINUX_AMD_IGPU)
        self.assertTrue(cards[0]["supported"])
        self.assertTrue(cards[1]["supported"])
        self.assertTrue(cards[2]["supported"])
        self.assertIn("Tight fit", cards[2]["support_reason"])
        self.assertFalse(cards[3]["supported"])
        self.assertIn("max loading size", cards[3]["support_reason"])
        self.assertIn(f"({LINUX_AMD_IGPU.max_load_gb():.1f} GB", cards[3]["support_reason"])

        # Discrete NVIDIA GPU (24 GB VRAM + 64 GB RAM = 88 GB max load) supports 66.4 GB GGUF.
        nv_cards = [
            {"id": "d/huge-GGUF", "format": "GGUF", "supported": True, "size_gb": 66.4, "supported_backends": ["llamacpp"]},
        ]
        hf_search.apply_host_size_limits(nv_cards, profile=LINUX_NVIDIA)
        self.assertTrue(nv_cards[0]["supported"])

    def test_pick_gguf_group_chooses_fitting_quant_for_device_max_load(self):
        tree = [
            {"type": "file", "path": "model-Q4_K_M.gguf", "size": 65_000_000_000},
            {"type": "file", "path": "model-Q3_K_M.gguf", "size": 45_000_000_000},
            {"type": "file", "path": "model-Q2_K.gguf", "size": 30_000_000_000},
        ]
        resp = MagicMock()
        resp.json.return_value = tree
        with patch.object(lemonade.requests, "get", return_value=resp):
            grp = lemonade._pick_gguf_group("owner/70b-GGUF", max_load_gb=53.7)
        self.assertEqual(grp["path"], "model-Q3_K_M.gguf")
        self.assertEqual(grp["size"], 45_000_000_000)

    def test_detect_tool_calling_uses_chat_template_non_chat_and_families(self):
        # 1. GGUF Jinja chat_template with tools -> True.
        self.assertTrue(hf_search.detect_tool_calling({
            "id": "custom/MyModel-GGUF",
            "gguf": {"chat_template": "{% if tools %}<tool_call>{% endif %}"},
        }))
        # 2. Chat model whose template has NO tools -> False (even if text-generation).
        self.assertFalse(hf_search.detect_tool_calling({
            "id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "pipeline_tag": "text-generation",
            "config": {"tokenizer_config": {"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}},
        }))
        # 3. Non-chat models (embeddings, speech, TTS, image) -> False.
        self.assertFalse(hf_search.detect_tool_calling({
            "id": "nomic-ai/nomic-embed-text-v1.5-GGUF",
            "pipeline_tag": "sentence-similarity",
        }))
        self.assertFalse(hf_search.detect_tool_calling({"id": "whisper-v3-turbo-FLM"}))
        self.assertFalse(hf_search.detect_tool_calling({"id": "kokoro-v1"}))
        self.assertFalse(hf_search.detect_tool_calling({"id": "Anima-Turbo", "labels": ["image"]}))
        # 4. Catalog tool-calling labels / HF tags -> True.
        self.assertTrue(hf_search.detect_tool_calling({
            "id": "custom/AgentModel-GGUF",
            "labels": ["tool-calling"],
        }))
        # 5. Modern chat/instruct families without template field -> True; base-only -> False.
        self.assertTrue(hf_search.detect_tool_calling({"id": "unsloth/Qwen3.8-27B-GGUF"}))
        self.assertTrue(hf_search.detect_tool_calling({"id": "gemma4-it-12b-FLM"}))
        self.assertFalse(hf_search.detect_tool_calling({"id": "Qwen/Qwen3-8B-Base"}))
        # 6. Completely unfamiliar model with no template/tags -> None (unknown).
        self.assertIsNone(hf_search.detect_tool_calling({"id": "mystery-org/unfamiliar-model-v1"}))

    def test_lemonade_filter_is_single_tag_and_pick_gguf_skips_secondary_shards(self):
        self.assertNotIn(",", lemonade._hf_filter_string(["gguf"]))
        self.assertEqual(lemonade._hf_filter_string(["gguf"]), "gguf")

        tree = [
            {"type": "file", "path": "mmproj-F16.gguf", "size": 100},
            {"type": "file", "path": "Q4_K_M/model-Q4_K_M-00002-of-00002.gguf", "size": 200},
            {"type": "file", "path": "Q4_K_M/model-Q4_K_M-00001-of-00002.gguf", "size": 300},
        ]
        resp = MagicMock()
        resp.json.return_value = tree
        with patch.object(lemonade.requests, "get", return_value=resp):
            picked = lemonade._pick_gguf_file("owner/repo-GGUF")
            group = lemonade._pick_gguf_group("owner/repo-GGUF")
        self.assertEqual(picked, ("Q4_K_M/model-Q4_K_M-00001-of-00002.gguf", 500))
        self.assertEqual(group["part_count"], 2)
        self.assertEqual(group["size"], 500)
        self.assertEqual(
            group["files"],
            [
                "Q4_K_M/model-Q4_K_M-00001-of-00002.gguf",
                "Q4_K_M/model-Q4_K_M-00002-of-00002.gguf",
            ],
        )


class LlamaCppDownloadFixTests(unittest.TestCase):
    def test_llamacpp_download_auto_picks_gguf_for_bare_repo_and_handles_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            urls = []

            def fake_download_one(url, target, filename, cancelled=None, **kwargs):
                urls.append((url, target.name))
                yield {
                    "file": filename, "percent": 50.0,
                    "bytes_downloaded": 100, "bytes_total": 200, **kwargs,
                }
                yield {
                    "file": filename, "percent": 100.0,
                    "bytes_downloaded": 200, "bytes_total": 200, **kwargs,
                }

            with (
                patch.object(llamacpp, "_model_dirs", return_value=[root]),
                patch.object(lemonade, "_pick_gguf_file",
                             return_value=("Q4_K_M/Demo-Q4_K_M-00001-of-00002.gguf", 400)),
                patch.object(llamacpp, "_hf_file_sizes", return_value={
                    "Q4_K_M/Demo-Q4_K_M-00001-of-00002.gguf": 200,
                    "Q4_K_M/Demo-Q4_K_M-00002-of-00002.gguf": 200,
                }),
                patch.object(llamacpp, "_download_one", side_effect=fake_download_one),
            ):
                events = list(llamacpp.download_model("unsloth/Demo-GGUF"))

        self.assertEqual(len(events), 4)
        self.assertEqual(
            [u for u, _ in urls],
            [
                "https://huggingface.co/unsloth/Demo-GGUF/resolve/main/Q4_K_M/Demo-Q4_K_M-00001-of-00002.gguf",
                "https://huggingface.co/unsloth/Demo-GGUF/resolve/main/Q4_K_M/Demo-Q4_K_M-00002-of-00002.gguf",
            ],
        )
        # Aggregate progress spans monotonically across both file parts (25% -> 50% -> 75% -> 100%).
        self.assertEqual([e["percent"] for e in events], [25.0, 50.0, 75.0, 100.0])
        self.assertEqual([e["bytes_downloaded"] for e in events], [100, 200, 300, 400])
        self.assertEqual(events[-1]["bytes_total"], 400)
        self.assertEqual(events[-1]["model_name"], "Demo-Q4_K_M")
        self.assertEqual(events[-1]["total_files"], 2)

    def test_llamacpp_download_rejects_path_traversal(self):
        with self.assertRaises(llamacpp.LlamaCppError):
            next(llamacpp.download_model("owner/repo::../evil.gguf"))


class DownloadSearchApiTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(database.temporary_schema())
        settings_store.init_db()
        import app
        self.app = app
        self.stack.enter_context(patch.object(
            app.users_store, "get_user_by_id",
            side_effect=lambda uid: {"id": uid, "username": uid, "role": "admin"},
        ))
        self.client = app.app.test_client()
        with self.client.session_transaction() as session:
            session.update(
                logged_in=True, user_id="admin", username="admin", role="admin",
                login_csrf_token="token", last_activity=time.time(),
            )
        self.headers = {"X-CSRF-Token": "token"}

    def test_search_llamacpp_backend_succeeds_and_returns_supported_models(self):
        with (
            patch.object(self.app.lemonade, "search_huggingface", return_value=[
                {"id": "unsloth/Test-GGUF", "checkpoint": "unsloth/Test-GGUF", "source": "huggingface"},
            ]),
            patch.object(self.app.lemonade, "fill_result_sizes"),
        ):
            res = self.client.get("/api/models/search?backend=llamacpp&q=test")
        self.assertEqual(res.status_code, 200)
        rows = res.get_json()["results"]
        self.assertTrue(any(r["id"] == "unsloth/Test-GGUF" and r["supported"] is True for r in rows))

    def test_search_huggingface_returns_supported_and_unsupported_with_reasons(self):
        sample_api = [
            {
                "id": "unsloth/Qwen3.8-27B-GGUF",
                "tags": ["gguf"],
                "gguf": {"total": 27_000_000_000, "context_length": 262144},
                "gated": False,
                "downloads": 1000,
                "likes": 50,
            },
            {
                "id": "mlx-community/Llama-3.2-3B-Instruct-4bit",
                "pipeline_tag": "text-generation",
                "tags": ["mlx", "safetensors"],
                "gated": False,
                "downloads": 500,
                "likes": 20,
            },
        ]
        mock_resp = MagicMock()
        mock_resp.json.return_value = sample_api
        with (
            patch.object(hf_search, "_CACHE", {}),
            patch.object(hf_search.requests, "get", return_value=mock_resp),
            patch.object(self.app.lemonade, "fill_result_sizes"),
        ):
            res = self.client.get("/api/models/search?backend=huggingface&q=llama&format=all&sort=downloads")
        self.assertEqual(res.status_code, 200)
        rows = res.get_json()["results"]
        self.assertEqual(len(rows), 2)
        by_id = {r["id"]: r for r in rows}
        self.assertTrue(by_id["unsloth/Qwen3.8-27B-GGUF"]["supported"])
        self.assertIn("llamacpp", by_id["unsloth/Qwen3.8-27B-GGUF"]["supported_backends"])
        self.assertFalse(by_id["mlx-community/Llama-3.2-3B-Instruct-4bit"]["supported"])
        self.assertIn("MLX", by_id["mlx-community/Llama-3.2-3B-Instruct-4bit"]["support_reason"])

    def test_cancel_download_accepts_llamacpp(self):
        res = self.client.post(
            "/api/models/downloads/cancel",
            json={"backend": "llamacpp", "model_id": "unsloth/Demo-GGUF"},
            headers=self.headers,
        )
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.get_json()["ok"])

    def test_backend_compatibility_matrix_across_os_and_hardware(self):
        # Linux AMD iGPU + Ryzen AI NPU
        lin_amd = LINUX_AMD_IGPU.backend_compatibility()
        self.assertTrue(lin_amd["llamacpp"]["supported"])
        self.assertTrue(lin_amd["lemonade"]["supported"])
        self.assertTrue(lin_amd["vllm"]["supported"])
        self.assertTrue(lin_amd["fastflowlm"]["supported"])
        self.assertTrue(lin_amd["q38rocm"]["supported"])
        self.assertFalse(lin_amd["mlx"]["supported"])
        self.assertFalse(lin_amd["video"]["supported"])

        # Linux NVIDIA CUDA (24 GB VRAM): CUDA video + vLLM GPU supported; NPU + q38rocm + MLX unsupported.
        lin_nv = LINUX_NVIDIA.backend_compatibility()
        self.assertTrue(lin_nv["vllm"]["supported"])
        self.assertIn("NVIDIA CUDA", lin_nv["vllm"]["mode"])
        self.assertTrue(lin_nv["video"]["supported"])
        self.assertFalse(lin_nv["fastflowlm"]["supported"])
        self.assertFalse(lin_nv["q38rocm"]["supported"])
        self.assertFalse(lin_nv["mlx"]["supported"])

        # macOS Apple Silicon (32 GB): llama.cpp, LM Studio, KoboldCPP, MLX, and local video supported;
        # Linux/Windows-only Lemonade, vLLM, FastFlowLM NPU, and q38rocm unsupported.
        mac = MACOS_APPLE_SILICON.backend_compatibility()
        self.assertTrue(mac["llamacpp"]["supported"])
        self.assertTrue(mac["lmstudio"]["supported"])
        self.assertTrue(mac["kobold"]["supported"])
        self.assertTrue(mac["mlx"]["supported"])
        self.assertTrue(mac["video"]["supported"])
        self.assertFalse(mac["lemonade"]["supported"])
        self.assertFalse(mac["vllm"]["supported"])
        self.assertFalse(mac["fastflowlm"]["supported"])
        self.assertFalse(mac["q38rocm"]["supported"])

        # Windows NVIDIA (16 GB VRAM): GGUF backends + Lemonade + CUDA video supported;
        # vLLM (Linux-only), FastFlowLM (no NPU), q38rocm (Linux AMD), and MLX unsupported.
        win = WINDOWS_NVIDIA.backend_compatibility()
        self.assertTrue(win["llamacpp"]["supported"])
        self.assertTrue(win["lemonade"]["supported"])
        self.assertTrue(win["video"]["supported"])
        self.assertFalse(win["vllm"]["supported"])
        self.assertFalse(win["fastflowlm"]["supported"])
        self.assertFalse(win["q38rocm"]["supported"])
        self.assertFalse(win["mlx"]["supported"])

    def test_normalize_model_results_applies_os_and_memory_limits(self):
        vllm_rows = self.app._normalize_model_results(
            [{"id": "Qwen/Qwen2.5-3B-Instruct", "size_gb": 6.0}],
            "vllm",
            profile=MACOS_APPLE_SILICON,
        )
        self.assertFalse(vllm_rows[0]["supported"])
        self.assertIn("Linux", vllm_rows[0]["support_reason"])

        oversized_gguf = self.app._normalize_model_results(
            [{"id": "bartowski/Huge-GGUF", "checkpoint": "bartowski/Huge-GGUF", "size_gb": 70.0}],
            "llamacpp",
            profile=LINUX_AMD_IGPU,
        )
        self.assertFalse(oversized_gguf[0]["supported"])
        self.assertIn("max loading size", oversized_gguf[0]["support_reason"])
        self.assertIn(f"({LINUX_AMD_IGPU.max_load_gb():.1f} GB", oversized_gguf[0]["support_reason"])

    def test_downloads_page_renders_device_matrix_for_different_hosts(self):
        with patch.object(self.app.host_profile, "detect_host_profile", return_value=MACOS_APPLE_SILICON):
            res = self.client.get("/downloads")
        self.assertEqual(res.status_code, 200)
        html = res.get_data(as_text=True)
        self.assertIn("id=\"host-compatibility-card\"", html)
        self.assertIn("Apple Silicon (Metal)", html)
        self.assertIn("GGUF &amp; MLX", html)
        self.assertIn("vLLM requires Linux", html)

    def test_help_panel_keeps_only_opencode_and_removes_other_tools(self):
        with (
            patch.object(self.app.users_store, "get_chat_model", return_value=None),
            patch.object(self.app.help_data, "build", return_value={
            "flm_status": "",
            "lan_ip": "203.0.113.10",
            "tailscale_ip": "100.64.0.2",
            "tailscale_dns_name": None,
            "tailscale_app_url": None,
            "tailscale_links": {},
            "tailscale_continue_yaml": None,
            "tailscale_opencode_config": '{"provider": {}}',
            "tailscale_ca_trust_commands": {"linux": "l", "macos": "m", "windows": "w"},
            "lan_token": "tok",
            "ports": {"lmstudio": 8443, "lemonade": 8444, "vllm": 8445, "kobold": 8446, "fastflowlm": 8447, "llamacpp": 8448},
            "cert_filename": "hearth-ca.crt",
            "ca_cert": "CERT",
            "ca_cert_ok": True,
            "ca_trust_commands": {"linux": "l", "macos": "m", "windows": "w"},
            "continue_yaml": "",
            "opencode_config": '{"provider": {}}',
            }),
        ):
            res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        html = res.get_data(as_text=True)
        self.assertIn('id="help-opencode-config"', html)
        self.assertIn('id="help-tailscale-opencode-config"', html)
        self.assertNotIn("Continue (VS Code)", html)
        self.assertNotIn("help-config-yaml", html)
        self.assertNotIn("vscode_continue", html)
        self.assertNotIn("~/.continue/config.yaml", html)


class LMStudioDirectFallbackDownloadTests(unittest.TestCase):
    def test_mlx_detection_handles_quant_suffixes(self):
        from hearth.backends import lmstudio_client as lms

        self.assertTrue(lms._is_mlx_target("https://huggingface.co/exa-quants/Muse-Glimmer-30B-assistant-MLX-6bit"))
        self.assertTrue(lms._is_mlx_target("mlx-community/Llama-3.2-3B-Instruct-4bit"))
        self.assertTrue(lms._is_mlx_target("owner/model-mlx"))
        self.assertFalse(lms._is_mlx_target("https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF"))

    def test_direct_hf_mlx_fallback_when_lms_missing(self):
        from hearth.backends import lmstudio_client as lms

        tree_resp = MagicMock()
        tree_resp.status_code = 200
        tree_resp.json.return_value = [
            {"type": "file", "path": ".gitattributes", "size": 10},
            {"type": "file", "path": "config.json", "size": 12},
            {"type": "file", "path": "model.safetensors", "size": 16},
        ]

        def fake_get(url, **kwargs):
            if "/api/models/" in url:
                return tree_resp
            data = b'{"ok": true}' if url.endswith("config.json") else b"0123456789abcdef"
            resp = MagicMock()
            resp.status_code = 200
            resp.headers = {"Content-Length": str(len(data))}
            resp.iter_content.return_value = [data]
            resp.__enter__.return_value = resp
            resp.__exit__.return_value = False
            return resp

        with tempfile.TemporaryDirectory() as td:
            with (
                patch.object(lms, "LMS_CLI", "/nonexistent/lms"),
                patch.object(lms, "LMSTUDIO_MODELS_DIR", td),
                patch.object(lms.requests, "get", side_effect=fake_get),
            ):
                lines = list(
                    lms.search_and_download(
                        "https://huggingface.co/exa-quants/Muse-Glimmer-30B-assistant-MLX-6bit"
                    )
                )
            repo_dir = Path(td) / "exa-quants" / "Muse-Glimmer-30B-assistant-MLX-6bit"
            self.assertEqual((repo_dir / "config.json").read_bytes(), b'{"ok": true}')
            self.assertEqual((repo_dir / "model.safetensors").read_bytes(), b"0123456789abcdef")
            self.assertFalse((repo_dir / ".gitattributes").exists())
            self.assertTrue(any("Saved 2 file(s)" in ln for ln in lines))

    def test_fuzzy_query_still_requires_lms_when_missing(self):
        from hearth.backends import lmstudio_client as lms

        with patch.object(lms, "LMS_CLI", "/nonexistent/lms"):
            with self.assertRaises(lms.LMStudioError) as ctx:
                list(lms.search_and_download("llama 3"))
        self.assertIn("lms", str(ctx.exception))

    def test_apply_host_size_limits_checks_mlx_models(self):
        mac_8gb = build_host_profile(
            os_name="macos", arch="arm64", gpu_vendor="apple", has_metal=True, ram_gb=8.0,
        )
        cards = [
            {"id": "mlx-community/Small-3B-MLX-4bit", "format": "MLX", "supported": True, "size_gb": 2.1, "supported_backends": ["lmstudio"]},
            {"id": "exa-quants/Muse-Glimmer-30B-assistant-MLX-6bit", "format": "MLX", "supported": True, "size_gb": 22.5, "supported_backends": ["lmstudio"]},
        ]
        hf_search.apply_host_size_limits(cards, profile=mac_8gb)
        self.assertTrue(cards[0]["supported"])
        self.assertFalse(cards[1]["supported"])
        self.assertIn("MLX size", cards[1]["support_reason"])

    def test_local_disk_list_and_delete_when_lms_missing(self):
        from hearth.backends import lmstudio_client as lms

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mlx_dir = root / "exa-quants" / "Small-MLX-4bit"
            mlx_dir.mkdir(parents=True)
            (mlx_dir / "model.safetensors").write_bytes(b"12345678")
            gguf_dir = root / "unsloth" / "Only-GGUF"
            gguf_dir.mkdir(parents=True)
            (gguf_dir / "model-Q4_K_M.gguf").write_bytes(b"GGUF")

            with (
                patch.object(lms, "LMS_CLI", "/nonexistent/lms"),
                patch.object(lms, "LMSTUDIO_MODELS_DIR", td),
            ):
                entries = lms.list_local_models()
                self.assertEqual([e["id"] for e in entries], ["exa-quants/Small-MLX-4bit"])
                self.assertFalse(entries[0]["loadable"])
                self.assertTrue(entries[0]["deletable"])

                lms.delete_model("exa-quants/Small-MLX-4bit")
                self.assertFalse(mlx_dir.exists())
                self.assertEqual(lms.list_local_models(), [])
                # GGUF folder untouched.
                self.assertTrue(gguf_dir.exists())


if __name__ == "__main__":
    unittest.main()
