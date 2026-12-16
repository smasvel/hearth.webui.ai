import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hearth.backends import gguf_shards, local_mlx_client, local_mlx_server, lmstudio_client as lms
from hearth.core import resource_guard


class LocalMlxServerHelpersTests(unittest.TestCase):
    def test_detect_model_kind_distinguishes_lookatmyquant_and_mlx(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lamq_dir = root / "lamq"
            lamq_dir.mkdir()
            (lamq_dir / "manifest.json").write_text(
                json.dumps({"format": "qwen4-packed-1-split", "ram_weights_gb": 2.9, "flash_cold_gb": 15.6}),
                encoding="utf-8",
            )
            (lamq_dir / "config.json").write_text(
                json.dumps({"text_config": {"max_position_embeddings": 262144}}),
                encoding="utf-8",
            )
            self.assertEqual(local_mlx_server.detect_model_kind(lamq_dir), "lookatmyquant")
            self.assertEqual(local_mlx_server.read_max_context_length(lamq_dir), 262144)

            mlx_dir = root / "mlx"
            mlx_dir.mkdir()
            (mlx_dir / "config.json").write_text(
                json.dumps({"max_position_embeddings": 32768, "quantization": {"bits": 4}}),
                encoding="utf-8",
            )
            self.assertEqual(local_mlx_server.detect_model_kind(mlx_dir), "mlx")
            self.assertEqual(local_mlx_server.read_max_context_length(mlx_dir), 32768)

    def test_think_stream_parser_splits_inline_and_chunked_tags(self):
        parser = local_mlx_server.ThinkStreamParser(start_in_thinking=False)
        events = []
        for piece in ["<thi", "nk>step 1", " step 2</th", "ink>\nFinal answer"]:
            events.extend(parser.feed(piece))
        events.extend(parser.flush())

        reasoning = "".join(delta for kind, delta in events if kind == "reasoning")
        content = "".join(delta for kind, delta in events if kind == "content")
        self.assertEqual(reasoning, "step 1 step 2")
        self.assertEqual(content, "Final answer")

    def test_think_stream_parser_handles_prompt_opened_think(self):
        parser = local_mlx_server.ThinkStreamParser(start_in_thinking=True)
        events = []
        for piece in ["reasoning", " done</think>\n", "hello"]:
            events.extend(parser.feed(piece))
        events.extend(parser.flush())

        reasoning = "".join(delta for kind, delta in events if kind == "reasoning")
        content = "".join(delta for kind, delta in events if kind == "content")
        self.assertEqual(reasoning, "reasoning done")
        self.assertEqual(content, "hello")


class LocalMlxClientInspectionTests(unittest.TestCase):
    def test_inspect_lookatmyquant_uses_ram_weights_for_load_size(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "manifest.json").write_text(
                json.dumps({"format": "qwen4-packed-1-split", "ram_weights_gb": 2.9, "flash_cold_gb": 15.6}),
                encoding="utf-8",
            )
            (repo / "config.json").write_text(json.dumps({"max_position_embeddings": 65536}), encoding="utf-8")
            (repo / "layer_00_packed.safetensors").write_bytes(b"x" * 1024)

            with (
                patch.object(local_mlx_client, "is_apple_silicon", return_value=True),
                patch.object(local_mlx_client, "runtime_available", return_value=True),
            ):
                info = local_mlx_client.inspect_local_repo("owner/lamq-split", repo)
            self.assertIsNotNone(info)
            self.assertEqual(info["kind"], "lookatmyquant")
            self.assertTrue(info["loadable"])
            self.assertEqual(info["load_size_gb"], 3.5)
            self.assertEqual(info["max_context_length"], 65536)

    def test_inspect_marks_unavailable_when_runtime_missing(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "config.json").write_text(json.dumps({"max_position_embeddings": 32768}), encoding="utf-8")
            (repo / "model.safetensors").write_bytes(b"x" * 1024)

            with (
                patch.object(local_mlx_client, "is_apple_silicon", return_value=True),
                patch.object(local_mlx_client, "runtime_available", return_value=False),
            ):
                info = local_mlx_client.inspect_local_repo("owner/mlx-model", repo)
            self.assertFalse(info["loadable"])
            self.assertIn("mlx-lm", info["load_error"])


class LMStudioLocalMlxRoutingTests(unittest.TestCase):
    def test_list_load_chat_unload_routes_to_local_mlx_when_lms_missing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "shinmegamiboson" / "Qwen4-Split"
            repo.mkdir(parents=True)
            (repo / "manifest.json").write_text(
                json.dumps({"format": "qwen4-packed-1-split", "ram_weights_gb": 2.9, "flash_cold_gb": 15.6}),
                encoding="utf-8",
            )
            (repo / "config.json").write_text(json.dumps({"max_position_embeddings": 131072}), encoding="utf-8")
            (repo / "embed_packed.safetensors").write_bytes(b"01234567")

            active_state = {"info": None}

            def fake_load(model_id, model_dir, context_length=None):
                active_state["info"] = {
                    "model": model_id,
                    "status": "ready",
                    "runtime": "lookatmyquant",
                    "context_length": context_length or 32768,
                    "port": 5017,
                }
                return active_state["info"]

            def fake_unload(model_id=None):
                active_state["info"] = None

            def fake_stream(messages, model, **kwargs):
                yield 'data: {"choices":[{"delta":{"content":"hi"}}]}'
                yield "data: [DONE]"

            with (
                patch.object(lms, "LMS_CLI", "/nonexistent/lms"),
                patch.object(lms, "LMSTUDIO_MODELS_DIR", td),
                patch.object(local_mlx_client, "is_apple_silicon", return_value=True),
                patch.object(local_mlx_client, "runtime_available", return_value=True),
                patch.object(local_mlx_client, "active_model_info", side_effect=lambda: active_state["info"]),
                patch.object(local_mlx_client, "load_model", side_effect=fake_load),
                patch.object(local_mlx_client, "unload_model", side_effect=fake_unload),
                patch.object(local_mlx_client, "chat_stream", side_effect=fake_stream),
            ):
                entries = lms.list_local_models()
                self.assertEqual(len(entries), 1)
                self.assertTrue(entries[0]["loadable"])
                self.assertTrue(entries[0]["native_mlx"])
                self.assertEqual(entries[0]["state"], "not-loaded")
                self.assertEqual(lms.model_size_gb("shinmegamiboson/Qwen4-Split"), 3.5)

                lms.load_model("shinmegamiboson/Qwen4-Split", context_length=16384)
                entries_loaded = lms.list_local_models()
                self.assertEqual(entries_loaded[0]["state"], "loaded")
                self.assertEqual(entries_loaded[0]["loaded_context_length"], 16384)

                lines = list(lms.chat_stream([{"role": "user", "content": "hi"}], "shinmegamiboson/Qwen4-Split"))
                self.assertEqual(lines[-1], "data: [DONE]")

                lms.unload_model("shinmegamiboson/Qwen4-Split")
                self.assertEqual(lms.list_local_models()[0]["state"], "not-loaded")


class GgufDraftFilterAndResourceGuardTests(unittest.TestCase):
    def test_group_hf_tree_shards_skips_dflash_and_draft_ggufs(self):
        entries = [
            {"type": "file", "path": "dflash-Qwen4-35B-A3B-Q4_K_M.gguf", "size": 240_000_000},
            {"type": "file", "path": "draft-Qwen4-Q4_K_M.gguf", "size": 200_000_000},
            {"type": "file", "path": "mmproj-F16.gguf", "size": 500_000_000},
            {"type": "file", "path": "Qwen4-35B-A3B-Q4_K_M.gguf", "size": 21_000_000_000},
        ]
        groups = gguf_shards.group_hf_tree_shards(entries)
        self.assertEqual([g["path"] for g in groups], ["Qwen4-35B-A3B-Q4_K_M.gguf"])

    def test_resource_guard_macos_accounts_for_reclaimable_unified_memory(self):
        fake_vm = SimpleNamespace(total=8_589_934_592, available=2_600_000_000, wired=1_350_000_000)
        with (
            patch.object(resource_guard.sys, "platform", "darwin"),
            patch.object(resource_guard.psutil, "virtual_memory", return_value=fake_vm),
        ):
            # 3.5 GB + 1.0 GB headroom = 4.5 GB <= ~6.24 GB reclaimable -> allowed
            self.assertIsNone(resource_guard.check_available_memory(3.5))
            # 8.0 GB + 1.0 GB headroom = 9.0 GB > ~6.24 GB reclaimable -> refused
            refusal = resource_guard.check_available_memory(8.0)
            self.assertIsNotNone(refusal)
            self.assertIn("Refusing to load", refusal)


class ApiLoadLocalMlxWhenLemonadeOfflineTests(unittest.TestCase):
    def test_api_load_model_succeeds_for_local_mlx_when_lemonade_and_lms_offline(self):
        import app as hearth_app

        model_id = "shinmegamiboson/Qwen4-Split"
        loaded_calls = []

        def fake_load(key, **kwargs):
            loaded_calls.append((key, kwargs))

        import time
        client = hearth_app.app.test_client()
        with client.session_transaction() as sess:
            sess["logged_in"] = True
            sess["user_id"] = "1"
            sess["username"] = "admin"
            sess["role"] = "admin"
            sess["login_csrf_token"] = "tok"
            sess["last_activity"] = time.time()

        from contextlib import ExitStack

        patches = [
            patch.object(hearth_app.users_store, "get_user_by_id", return_value={"id": "1", "username": "admin", "role": "admin"}),
            patch.object(hearth_app.zen, "owns_model", return_value=False),
            patch.object(hearth_app.llamacpp, "owns_model", return_value=False),
            patch.object(hearth_app.q38rocm, "owns_model", return_value=False),
            patch.object(hearth_app.hearth_npu, "owns_model", return_value=False),
            patch.object(hearth_app.fastflowlm, "owns_model", return_value=False),
            patch.object(hearth_app.vllm, "owns_model", return_value=False),
            patch.object(hearth_app.kobold, "owns_model", return_value=False),
            patch.object(hearth_app.lemonade, "owns_model", return_value=False),
            patch.object(hearth_app.lemonade, "catalog_ids_or_raise", side_effect=RuntimeError("Connection refused")),
            patch.object(hearth_app.lms, "owns_model", return_value=True),
            patch.object(hearth_app.lms, "uses_local_mlx", return_value=True),
            patch.object(hearth_app.lms, "list_models_or_local", return_value=[{"id": model_id, "state": "not-loaded", "type": "llm"}]),
            patch.object(hearth_app.lms, "model_size_gb", return_value=3.5),
            patch.object(hearth_app.lms, "load_model", side_effect=fake_load),
            patch.object(hearth_app, "_unload_reasoning_models_before_load", return_value=[]),
            patch.object(hearth_app.resource_guard, "check_available_memory", return_value=None),
            patch.object(hearth_app.model_metadata_store, "mark_model_load_success"),
            patch.object(hearth_app.model_metadata_store, "record_model_load_event"),
            patch.object(hearth_app.model_metadata_store, "record_service_status"),
            patch.object(hearth_app, "_agent_tasks", SimpleNamespace(busy=lambda: False)),
            patch.object(hearth_app, "_model_test_registry", SimpleNamespace(list=lambda: [])),
        ]
        with ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            resp = client.post(
                "/api/models/load",
                json={"model": model_id, "context_length": 16384},
                headers={"X-CSRF-Token": "tok"},
            )
            self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
            self.assertTrue(resp.get_json()["ok"])
            self.assertEqual(len(loaded_calls), 1)
            self.assertEqual(loaded_calls[0][0], model_id)


if __name__ == "__main__":
    unittest.main()
