from hearth.storage import database
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from hearth.storage import metrics_store


class ModelReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = database.temporary_schema()
        self.db.__enter__()
        metrics_store.init_db()

    def tearDown(self):
        self.db.__exit__(None, None, None)
        self.tmp.cleanup()

    def record(self, **fields):
        metrics_store.record(source="opencode", backend="lemonade", model="model-a",
                             request_type="chat_completion", ask_category="code", **fields)

    def test_admin_view_includes_unattributed_gateway_rows(self):
        metrics_store.record(source="opencode", backend="lmstudio", model="owned",
                             user_id="admin", status=200)
        metrics_store.record(source="lan", backend="lmstudio", model="gateway",
                             status=200)
        summary = metrics_store.summary(1, user_id="admin")
        self.assertEqual(summary["totals"]["requests"], 2)
        recent = metrics_store.recent(hours=1, user_id="admin")
        self.assertEqual(recent["total"], 2)

    def test_report_counts_coverage_errors_and_reviewed_accuracy(self):
        self.record(status=200, completion_tokens=100, tokens_per_sec=10, duration_ms=1000)
        self.record(status=400, duration_ms=200)
        self.record(status=500, completion_tokens=0, tokens_per_sec=0)
        self.record(status=None)
        metrics_store.record(source="lan", model="model-a", request_type="models", status=200)
        metrics_store.record(source="opencode", backend="lemonade", model="old",
                             request_type="completion", ts=time.time()-7200, status=200)
        row = metrics_store.summary(1)["by_model"][0]
        self.assertEqual(row["requests"], 4)
        self.assertEqual(row["output_tokens"], 100)
        self.assertEqual(row["token_samples"], 2)
        # The 500-error row records tokens_per_sec=0 — a broken measurement, not a speed —
        # so it is excluded from the average (a zero would otherwise drag it toward 0).
        self.assertEqual(row["avg_tps"], 10)
        self.assertEqual(row["error_rate"], 66.7)
        self.assertEqual(row["unknown_status"], 1)
        self.assertIsNone(row["coding_accuracy"])
        self.assertTrue(metrics_store.review_coding(1, True))
        self.assertTrue(metrics_store.review_coding(2, False))
        row = metrics_store.model_report(1)[0]
        self.assertEqual((row["reviewed"], row["coding_accuracy"]), (2, 50))
        self.assertTrue(metrics_store.review_coding(2, None))
        self.assertEqual(metrics_store.model_report(1)[0]["coding_accuracy"], 100)
        self.assertFalse(metrics_store.review_coding(5, True))
        self.assertEqual(metrics_store.recent(1)["rows"][-1]["coding_passed"], 1)

    def test_unknown_tokens_are_not_reported_as_zero(self):
        self.record(status=None)
        row = metrics_store.model_report(1)[0]
        self.assertIsNone(row["output_tokens"])
        self.assertIsNone(row["error_rate"])

    def test_nonpositive_speed_readings_are_treated_as_unknown(self):
        # A broken or zero measurement must count as missing, not drag the average toward 0.
        self.record(status=200, completion_tokens=100, tokens_per_sec=10, duration_ms=1000)
        self.record(status=200, completion_tokens=100, tokens_per_sec=0, duration_ms=1000)
        row = metrics_store.model_report(1)[0]
        self.assertEqual(row["avg_tps"], 10)

    def test_proxy_records_without_model_are_labeled_as_unattributed(self):
        metrics_store.record(source="opencode", backend="lemonade",
                             request_type="chat_completion", status=0)
        row = metrics_store.model_report(1)[0]
        self.assertEqual(row["model"], "Unattributed requests")
        self.assertEqual(row["unknown_status"], 1)

    def test_model_test_rows_appear_in_model_report_and_infer_npu_for_hearth_npu(self):
        metrics_store.record(
            source="model-test",
            backend="hearth_npu",
            model="Qwen4-35B-A3B-NPU2",
            request_type="model-test",
            ask_category="chat",
            prompt_tokens=120,
            completion_tokens=80,
            total_tokens=200,
            tokens_per_sec=8.2,
            tops_used=18.5,
            npu_percent=37.0,
            duration_ms=12000,
            status=200,
        )
        summary = metrics_store.summary(1)
        self.assertEqual(summary["bucket_seconds"], 300)
        self.assertEqual(summary["totals"]["npu_requests"], 1)
        self.assertEqual(summary["totals"]["pct_npu"], 100.0)
        self.assertEqual(summary["totals"]["avg_tops"], 18.5)
        self.assertEqual(len(summary["by_model"]), 1)
        self.assertEqual(summary["by_model"][0]["model"], "Qwen4-35B-A3B-NPU2")
        self.assertEqual(summary["by_model"][0]["requests"], 1)
