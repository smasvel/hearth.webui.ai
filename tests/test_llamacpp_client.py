import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hearth.backends import llamacpp_client as llamacpp


class LlamaCppClientTests(unittest.TestCase):
    def setUp(self):
        settings = patch.object(llamacpp.settings_store, "get", return_value=None)
        settings.start()
        self.addCleanup(settings.stop)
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

    def test_hearth_mlx_runtime_and_external_management(self):
        with patch.object(llamacpp.settings_store, "get", return_value="hearth-mlx"):
            self.assertTrue(Path(llamacpp.binary_path()).is_file())
            self.assertEqual(llamacpp._gpu_layers(), "0")
        with patch.object(llamacpp, "binary_path", return_value="hearth-mlx-api"), \
             patch.object(llamacpp.requests, "get") as get, \
             patch.object(llamacpp.requests, "post") as post, \
             patch.object(llamacpp, "_systemctl") as systemctl:
            get.return_value.json.return_value = {"data": [
                {"id": "tiny", "state": "loaded", "owned_by": "hearth-mlx"}]}
            self.assertEqual(llamacpp.request_model_id(), "llamacpp/tiny")
            self.assertFalse(llamacpp.list_models()[0]["deletable"])
            llamacpp.load_model("llamacpp/tiny", 4096)
            self.assertEqual(post.call_args.kwargs["json"]["context_length"], 4096)
            post.return_value.json.return_value = {"cancelled": ["tiny"]}
            self.assertTrue(llamacpp.cancel_active("llamacpp/tiny"))
            llamacpp.unload_model("llamacpp/tiny")
            self.assertTrue(post.call_args.args[0].endswith("/v1/unload"))
            systemctl.assert_not_called()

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

    def test_delete_loaded_model_is_refused(self):
        with patch.object(llamacpp, "_loaded_path", return_value=self.model), \
             patch.object(llamacpp, "_server_model", return_value={"id": "Tiny-Q4"}):
            with self.assertRaisesRegex(llamacpp.LlamaCppError, "Unload"):
                llamacpp.delete_model("llamacpp/Tiny-Q4")
        self.assertTrue(self.model.is_file())

    def test_delete_split_checks_every_part_before_removing_files(self):
        first, second = [self.model.with_name(f"Split-{i:05}-of-00002.gguf") for i in (1, 2)]
        first.write_bytes(b"first")
        with tempfile.TemporaryDirectory() as outside:
            other = Path(outside) / "other.gguf"
            other.write_bytes(b"untouched")
            second.symlink_to(other)
            with self.assertRaises(llamacpp.LlamaCppError):
                llamacpp.delete_model("llamacpp/Split")
            self.assertTrue(first.exists())
            self.assertTrue(other.exists())
            second.unlink()
            second.write_bytes(b"second")
            llamacpp.delete_model("llamacpp/Split")
            self.assertFalse(first.exists())
            self.assertFalse(second.exists())
            self.assertTrue(self.model.exists())

    def test_download_rejects_malformed_ids(self):
        with self.assertRaises(llamacpp.LlamaCppError):
            next(llamacpp.download_model("owner/repo"))

    def test_systemd_unit_defaults_to_single_parallel_slot(self):
        unit = Path("deploy/systemd/llamacpp.service").read_text(encoding="utf-8")
        self.assertIn('--parallel "${LLAMACPP_PARALLEL:-1}"', unit)


if __name__ == "__main__":
    unittest.main()
