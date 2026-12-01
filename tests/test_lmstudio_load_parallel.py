"""Hearth-controlled LM Studio loads serialize predictions by default.

Live incident (2026-12-01): two concurrent large prompts on a 4-slot load drove the
host into swap thrash and stalled the engine past the client's read budget. Loads now
pass --parallel (default 1, admin-overridable via Settings) instead of inheriting LM
Studio's saved per-model slot count.
"""
import unittest
from unittest.mock import patch

from hearth.backends import lmstudio_client as lms


class LoadModelParallelFlagTests(unittest.TestCase):
    def _load(self, **kwargs):
        with patch.object(lms, "default_gpu_offload", return_value="auto"), \
             patch.object(lms, "_run_lms") as run:
            lms.load_model("m", **kwargs)
        return run.call_args.args[0]

    def test_positive_parallel_is_passed_to_the_cli(self):
        args = self._load(parallel=2)
        self.assertEqual(args[args.index("--parallel") + 1], "2")

    def test_default_load_uses_a_single_slot(self):
        args = self._load(parallel=lms.DEFAULT_LOAD_PARALLEL)
        self.assertEqual(args[args.index("--parallel") + 1], "1")

    def test_no_parallel_flag_when_unset(self):
        self.assertNotIn("--parallel", self._load())

    def test_non_positive_parallel_is_ignored(self):
        for value in (0, -3):
            with self.subTest(value=value):
                self.assertNotIn("--parallel", self._load(parallel=value))


class LoadParallelResolverTests(unittest.TestCase):
    def test_absent_setting_falls_back_to_the_safe_default(self):
        with patch.object(lms.settings_store, "get", return_value=None):
            self.assertEqual(lms.load_parallel(), lms.DEFAULT_LOAD_PARALLEL)

    def test_admin_override_is_honored(self):
        with patch.object(lms.settings_store, "get", return_value="4"):
            self.assertEqual(lms.load_parallel(), 4)

    def test_invalid_or_non_positive_values_fall_back(self):
        for raw in ("", "  ", "abc", "0", "-2", "2.5"):
            with self.subTest(raw=raw), \
                 patch.object(lms.settings_store, "get", return_value=raw):
                self.assertEqual(lms.load_parallel(), lms.DEFAULT_LOAD_PARALLEL)

    def test_store_failure_falls_back_to_the_safe_default(self):
        with patch.object(lms.settings_store, "get", side_effect=RuntimeError("db down")):
            self.assertEqual(lms.load_parallel(), lms.DEFAULT_LOAD_PARALLEL)


if __name__ == "__main__":
    unittest.main()