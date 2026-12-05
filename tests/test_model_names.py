"""Tests for canonical short model names, '<short name> - <backend>' dropdowns, and PostgreSQL persistence."""
import contextlib
import json
import time
import unittest
from unittest.mock import patch

from hearth.core import model_names
from hearth.storage import database, model_metadata_store, settings_store


class ModelNamesTests(unittest.TestCase):
    def test_short_model_name_and_dropdown_label_across_backends(self):
        cases = [
            ("llamacpp", "llamacpp/Qwen4-35B-A3B-Q4_K_M", None, "Qwen4-35B-A3B-Q4_K_M - llama.cpp"),
            ("llamacpp", "llamacpp/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", None, "Qwen4-35B-A3B-Q4_K_M - llama.cpp"),
            ("llamacpp", "llamacpp/Ternary-Bonsai-2-27B-Heretic-Satellite-Q4_K_M", None, "Ternary-Bonsai-2-27B-Q4_K_M - llama.cpp"),
            ("kobold", "koboldcpp/Qwen3.8-2B-Q8_0", None, "Qwen3.8-2B-Q8_0 - KoboldCPP"),
            ("vllm", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", None, "TinyLlama-1.1B-Chat-v1.0 - vLLM"),
            ("lemonade", "PhillyLabs-KAT-Coder-V2.5-Dev-35B-A3B-ABLITERATED-UNCENSORED-PHILADELPHIA-CLASS", None, "KAT-Coder-V2.5-Dev-35B-A3B - Lemonade"),
            ("lemonade", "Devstral-Small-2507-GGUF", None, "Devstral-Small-2507 - Lemonade"),
            ("lemonade", "qwen3.6-moe-35b-a3b-FLM", None, "qwen3.6-moe-35b-a3b - Lemonade"),
            ("fastflowlm", "flm/minicpm-v-4.7:1b", None, "minicpm-v-4.7:1b - FastFlowLM"),
            ("lmstudio", "qwen4-35b-a3b", None, "qwen4-35b-a3b - LM Studio"),
            ("q38rocm", "Qwen3.8-27B-Q3_K_M", None, "Qwen3.8-27B-Q3_K_M - q38rocm"),
            ("opencode", "opencode/deepseek-v4-pro", "DeepSeek V4 Pro (opencode.ai)", "DeepSeek V4 Pro - opencode.ai"),
        ]
        for backend, model_id, raw_name, expected in cases:
            with self.subTest(backend=backend, model_id=model_id):
                first = model_names.dropdown_label(model_id, backend, raw_name=raw_name)
                self.assertEqual(first, expected)
                # Idempotent: passing an already-formatted label never duplicates " - backend".
                self.assertEqual(model_names.dropdown_label(model_id, backend, raw_name=first), expected)

    def test_postgres_model_display_names_upsert_and_backfill(self):
        with database.temporary_schema():
            model_metadata_store.init_db()
            model_metadata_store.save_registry("kobold", {
                "koboldcpp/Qwen3.8-2B-Q8_0": {"path": "/tmp/q.gguf", "size_gb": 2.1},
            })
            model_metadata_store.set_model_configured_context("llamacpp", "llamacpp/Qwen4-35B-A3B-Q4_K_M", 65536)
            count = model_metadata_store.backfill_model_display_names(live_models=[
                {"backend": "lemonade", "id": "Devstral-Small-2507-GGUF"},
                {"backend": "opencode", "id": "opencode/glm-5.4", "name": "GLM-5.4"},
            ])
            self.assertGreaterEqual(count, 4)
            names = model_metadata_store.get_model_display_names()
            self.assertEqual(
                names[("kobold", "koboldcpp/qwen3.8-2b-q8_0")]["display_label"],
                "Qwen3.8-2B-Q8_0 - KoboldCPP",
            )
            self.assertEqual(
                names[("llamacpp", "llamacpp/qwen4-35b-a3b-q4_k_m")]["display_label"],
                "Qwen4-35B-A3B-Q4_K_M - llama.cpp",
            )
            self.assertEqual(
                names[("lemonade", "devstral-small-2507-gguf")]["display_label"],
                "Devstral-Small-2507 - Lemonade",
            )
            self.assertEqual(
                names[("opencode", "opencode/glm-5.4")]["display_label"],
                "GLM-5.4 - opencode.ai",
            )
            # model_registry JSON payload is also enriched with short_name and display_label.
            reg = model_metadata_store.registry("kobold")
            self.assertEqual(reg["koboldcpp/Qwen3.8-2B-Q8_0"]["short_name"], "Qwen3.8-2B-Q8_0")
            self.assertEqual(reg["koboldcpp/Qwen3.8-2B-Q8_0"]["display_label"], "Qwen3.8-2B-Q8_0 - KoboldCPP")

    def test_api_models_and_agent_models_return_short_display_labels(self):
        with contextlib.ExitStack() as stack:
            stack.enter_context(database.temporary_schema())
            settings_store.init_db()
            model_metadata_store.init_db()
            import app
            stack.enter_context(patch.object(
                app.users_store, "get_user_by_id",
                side_effect=lambda uid: {"id": uid, "username": uid, "role": "admin"},
            ))
            stack.enter_context(patch.object(app.lms, "list_models", return_value=[]))
            stack.enter_context(patch.object(app.lemonade, "list_models", return_value=[
                {"id": "Devstral-Small-2507-GGUF", "state": "loaded", "type": "llm"},
            ]))
            stack.enter_context(patch.object(app.vllm, "list_models", return_value=[]))
            stack.enter_context(patch.object(app.kobold, "list_models", return_value=[]))
            stack.enter_context(patch.object(app.fastflowlm, "list_models", return_value=[]))
            stack.enter_context(patch.object(app.q38rocm, "list_models", return_value=[]))
            stack.enter_context(patch.object(app.llamacpp, "list_models", return_value=[
                {"id": "llamacpp/Qwen4-35B-A3B-Q4_K_M", "state": "loaded", "type": "llm"},
            ]))
            stack.enter_context(patch.object(app.zen, "list_models", return_value=[]))
            stack.enter_context(patch.object(
                app.video_generation, "model_inventory_entry",
                return_value={"id": "wan22", "backend": "wan22", "type": "video", "state": "not-loaded"},
            ))

            client = app.app.test_client()
            with client.session_transaction() as sess:
                sess.update(
                    logged_in=True, user_id="admin", username="admin", role="admin",
                    login_csrf_token="tok", last_activity=time.time(),
                )
            res = client.get("/api/models")
            self.assertEqual(res.status_code, 200)
            by_id = {m["id"]: m for m in res.get_json()["models"]}
            self.assertEqual(by_id["Devstral-Small-2507-GGUF"]["display_label"], "Devstral-Small-2507 - Lemonade")
            self.assertEqual(by_id["llamacpp/Qwen4-35B-A3B-Q4_K_M"]["display_label"], "Qwen4-35B-A3B-Q4_K_M - llama.cpp")

            # Verify both were persisted in PostgreSQL model_display_names.
            stored = model_metadata_store.get_model_display_names()
            self.assertEqual(stored[("lemonade", "devstral-small-2507-gguf")]["display_label"], "Devstral-Small-2507 - Lemonade")
            self.assertEqual(stored[("llamacpp", "llamacpp/qwen4-35b-a3b-q4_k_m")]["display_label"], "Qwen4-35B-A3B-Q4_K_M - llama.cpp")


if __name__ == "__main__":
    unittest.main()
