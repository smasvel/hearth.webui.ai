"""Check the Python result buffer against the native Qwen4 API without hardware."""
import ctypes
from pathlib import Path
import shutil
import subprocess
import unittest

from hearth_npu.runtime import _Qwen4StepStats


class Qwen4AbiTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("c++"), "Requires a C++ compiler")
    def test_step_stats_layout(self):
        include = Path(__file__).resolve().parents[1] / "include"
        checks = [
            '#include "hearth_npu.h"',
            "using Stats = hearth_qwen4_step_stats;",
            f"static_assert(sizeof(Stats) == {ctypes.sizeof(_Qwen4StepStats)});",
        ]
        for name, field_type in _Qwen4StepStats._fields_:
            offset = getattr(_Qwen4StepStats, name).offset
            checks.append(f"static_assert(offsetof(Stats, {name}) == {offset});")
            checks.append(f"static_assert(sizeof(Stats::{name}) == {ctypes.sizeof(field_type)});")
        result = subprocess.run(
            ["c++", "-std=c++20", "-fsyntax-only", "-I", str(include), "-x", "c++", "-"],
            text=True, input="\n".join(checks), capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
