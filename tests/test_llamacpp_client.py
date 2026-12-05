import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hearth.backends import llamacpp_client as llamacpp


class LlamaCppClientTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "models--x" / "snapshots" / "abc").mkdir(parents=True)
        self.model = root / "models--x" / "snapshots" / "abc" / "Tiny-Q4.gguf"
        self.model.write_bytes(b"gguf")
        (root / "models--x" / "snapshots" / "abc" / "mmproj-Tiny.gguf").write_bytes(b"gguf")
        self.patch_dirs = patch.object(llamacpp, "_model_dirs", return_value=[root])
        self.patch_dirs.start()

    def tearDown(self):
        self.patch_dirs.stop()
        self.tmp.cleanup()

    def test_lists_gguf_files_and_skips_projectors(self):
        with patch.object(llamacpp, "_server_model", return_value=None):
            models = llamacpp.list_models()
        self.assertEqual([m["id"] for m in models], ["llamacpp/Tiny-Q4"])
        self.assertEqual(models[0]["state"], "not-loaded")

    def test_owns_only_prefixed_ids(self):
        self.assertTrue(llamacpp.owns_model("llamacpp/Tiny-Q4"))
        self.assertFalse(llamacpp.owns_model("q38rocm/Qwen3.8-27B-Q3_K_M"))

    def test_load_writes_env_and_rejects_unknown(self):
        env = Path(self.tmp.name) / "service.env"
        with patch.object(llamacpp, "_ENV_FILE", env), \
             patch.object(llamacpp, "_systemctl"), \
             patch.object(llamacpp, "_server_model", return_value={"id": "x"}):
            llamacpp.load_model("llamacpp/Tiny-Q4", context_length=4096)
            text = env.read_text()
            self.assertIn(f"LLAMACPP_MODEL={self.model}", text)
            self.assertIn("LLAMACPP_CTX=4096", text)
            self.assertIn("LLAMACPP_PORT=5016", text)
            with self.assertRaises(llamacpp.LlamaCppError):
                llamacpp.load_model("llamacpp/missing")


    def test_delete_removes_model_inside_configured_folder(self):
        with patch.object(llamacpp, "_server_model", return_value=None):
            llamacpp.delete_model("llamacpp/Tiny-Q4")
        self.assertFalse(self.model.exists())

    def test_download_rejects_malformed_ids(self):
        with self.assertRaises(llamacpp.LlamaCppError):
            next(llamacpp.download_model("owner/repo"))

    def test_systemd_unit_defaults_to_single_parallel_slot(self):
        unit = Path("deploy/systemd/llamacpp.service").read_text(encoding="utf-8")
        self.assertIn('--parallel "${LLAMACPP_PARALLEL:-1}"', unit)


if __name__ == "__main__":
    unittest.main()
