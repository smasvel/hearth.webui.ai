"""Tests for encrypted Hugging Face credential storage and authenticated model downloads."""
import contextlib
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from hearth.backends import kobold_client as kobold
from hearth.backends import llamacpp_client as llamacpp
from hearth.backends import lmstudio_client as lms
from hearth.backends import vllm_client as vllm
from hearth.core.host_profile import build_host_profile
from hearth.integrations import hf_auth, hf_search
from hearth.storage import database, settings_store

TEST_TOKEN = "hf_" + "test_unit_9876"
LINUX_AMD = build_host_profile(
    os_name="linux", arch="x86_64", gpu_vendor="amd", has_npu=True, ram_gb=43.7, vram_gb=2.0, swap_gb=8.0,
)


class HuggingFaceCredentialsTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(database.temporary_schema())
        settings_store.init_db()
        self.stack.enter_context(patch.dict(os.environ, {"HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": ""}, clear=False))
        import app
        self.app = app
        self.stack.enter_context(patch.object(
            app.users_store, "get_user_by_id",
            side_effect=lambda uid: {"id": uid, "username": uid, "role": "admin"},
        ))
        self.client = app.app.test_client()
        with self.client.session_transaction() as sess:
            sess.update(
                logged_in=True, user_id="admin", username="admin", role="admin",
                login_csrf_token="tok", last_activity=time.time(),
            )
        self.headers = {"X-CSRF-Token": "tok"}

    def test_token_is_encrypted_at_rest_in_postgres_and_never_returned_raw(self):
        settings_store.set("huggingface_token", TEST_TOKEN)
        with database.connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = %s", ("huggingface_token",)).fetchone()
        self.assertIsNotNone(row)
        self.assertTrue(row["value"].startswith("v1:"))
        self.assertNotIn(TEST_TOKEN, row["value"])
        self.assertEqual(hf_auth.get_token(), TEST_TOKEN)

        res = self.client.get("/api/settings")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertTrue(body["huggingface_token_configured"])
        self.assertEqual(body["huggingface_token_hint"], "hf_••••9876")
        self.assertNotIn(TEST_TOKEN, res.get_data(as_text=True))

    def test_save_verify_empty_noop_and_clear_via_settings_api(self):
        mock_resp = MagicMock(status_code=200)
        mock_resp.json.return_value = {"name": "demo_hf_user"}
        with patch.object(hf_auth.requests, "get", return_value=mock_resp) as get_mock:
            res = self.client.post(
                "/api/settings/test",
                json={"target": "huggingface", "token": TEST_TOKEN},
                headers=self.headers,
            )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["ok"])
        self.assertTrue(data["configured"])
        self.assertEqual(data["username"], "demo_hf_user")
        self.assertEqual(data["token_hint"], "hf_••••9876")
        self.assertEqual(
            get_mock.call_args.kwargs["headers"]["Authorization"],
            f"Bearer {TEST_TOKEN}",
        )
        self.assertEqual(hf_auth.get_token(), TEST_TOKEN)
        self.assertEqual(hf_auth.get_username(), "demo_hf_user")

        # Submitting an empty huggingface_token must NOT erase the stored credential.
        res2 = self.client.post(
            "/api/settings",
            json={"huggingface_token": ""},
            headers=self.headers,
        )
        self.assertEqual(res2.status_code, 200)
        self.assertEqual(hf_auth.get_token(), TEST_TOKEN)

        # Explicit clear removes both token and cached username.
        res3 = self.client.post(
            "/api/settings",
            json={"huggingface_token_clear": True},
            headers=self.headers,
        )
        self.assertEqual(res3.status_code, 200)
        self.assertIsNone(hf_auth.get_token())
        self.assertEqual(hf_auth.get_username(), "")
        self.assertFalse(res3.get_json()["huggingface_token_configured"])

    def test_auth_headers_only_sent_to_official_hf_domains(self):
        settings_store.set("huggingface_token", TEST_TOKEN)
        self.assertEqual(
            hf_auth.auth_headers(url="https://huggingface.co/owner/repo/resolve/main/a.gguf"),
            {"Authorization": f"Bearer {TEST_TOKEN}"},
        )
        self.assertEqual(
            hf_auth.auth_headers(url="https://example.com/evil.gguf"),
            {},
        )
        self.assertEqual(
            hf_auth.auth_headers(url="http://huggingface.co/insecure.gguf"),
            {},
        )

    def test_gated_and_private_models_unlock_when_hf_token_is_stored(self):
        gated_gguf = {
            "id": "meta-llama/Llama-3.3-70B-Instruct-GGUF",
            "tags": ["gguf"],
            "gated": "manual",
            "private": False,
        }
        # Without token: gated repo is unsupported and points user to HF token setup.
        locked = hf_search.assess_compatibility(gated_gguf, profile=LINUX_AMD, has_hf_token=False)
        self.assertFalse(locked["supported"])
        self.assertIn("Hugging Face access token", locked["support_reason"])

        # With stored token: gated GGUF repo becomes supported and notes stored HF token usage.
        settings_store.set("huggingface_token", TEST_TOKEN)
        unlocked = hf_search.assess_compatibility(gated_gguf, profile=LINUX_AMD)
        self.assertTrue(unlocked["supported"])
        self.assertTrue(unlocked.get("requires_hf_auth"))
        self.assertIn("stored Hugging Face token", unlocked["support_reason"])

    def test_download_backends_inject_stored_hf_token(self):
        settings_store.set("huggingface_token", TEST_TOKEN)

        # 1. llama.cpp direct HTTP download sends Bearer header.
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "model.gguf"
            fake_resp = MagicMock(status_code=200)
            fake_resp.headers = {"Content-Length": "4"}
            fake_resp.iter_content.return_value = [b"GGUF"]
            fake_resp.__enter__.return_value = fake_resp
            fake_resp.__exit__.return_value = False
            with patch.object(llamacpp.requests, "get", return_value=fake_resp) as req_get:
                list(llamacpp._download_one(
                    "https://huggingface.co/meta-llama/Test/resolve/main/model.gguf",
                    target, "model.gguf",
                ))
            self.assertEqual(
                req_get.call_args.kwargs["headers"]["Authorization"],
                f"Bearer {TEST_TOKEN}",
            )

        # 2. Subprocess env for vLLM (`hf download`) and LM Studio (`lms get`) receives HF_TOKEN.
        env = hf_auth.subprocess_env({})
        self.assertEqual(env["HF_TOKEN"], TEST_TOKEN)
        self.assertEqual(env["HUGGING_FACE_HUB_TOKEN"], TEST_TOKEN)

    def test_settings_and_downloads_pages_render_hf_credential_controls(self):
        settings_store.set("huggingface_token", TEST_TOKEN)
        settings_store.set("huggingface_username", "demo_hf_user")
        s_res = self.client.get("/settings")
        self.assertEqual(s_res.status_code, 200)
        s_html = s_res.get_data(as_text=True)
        self.assertIn("settings-backend-huggingface", s_html)
        self.assertIn("settings-hf-token", s_html)
        self.assertNotIn(TEST_TOKEN, s_html)

        d_res = self.client.get("/downloads")
        self.assertEqual(d_res.status_code, 200)
        d_html = d_res.get_data(as_text=True)
        self.assertIn("hf-auth-pill", d_html)
        self.assertIn("@demo_hf_user", d_html)
        self.assertIn("hf_••••9876", d_html)
        self.assertNotIn(TEST_TOKEN, d_html)


if __name__ == "__main__":
    unittest.main()
