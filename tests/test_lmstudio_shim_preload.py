"""Shim preload of unloaded LM Studio models and error-detail reporting.

Live incident (2026-11-30): after an idle-TTL unload, LM Studio's own just-in-time
load served the stock 8192 window while Hearth advertised 65536, so every larger
OpenCode request failed with exceed_context_size_error. The shim now loads unloaded
models with hearth's saved context, and failed requests record why in the live feed.
"""
import unittest
from unittest.mock import Mock, patch

import requests

from hearth.backends import lmstudio_shim as shim
from hearth.backends import lmstudio_client as lms


def _model(mid, state="not-loaded", mtype="llm", **extra):
    return {"id": mid, "state": state, "type": mtype, **extra}


class EnsureModelLoadedTests(unittest.TestCase):
    def test_unloaded_model_loads_with_saved_context_and_evicts_other_chat_models(self):
        models = [_model("wanted"), _model("other-chat", "loaded"),
                  _model(lms.EMBEDDING_MODEL_ID, "loaded", "embeddings")]
        with patch.object(shim.lms, "list_models", return_value=models), \
             patch.object(shim.lms, "load_context_for", return_value=65536), \
             patch.object(shim.lms, "load_parallel", return_value=1), \
             patch.object(shim.lms, "model_size_gb", return_value=10.0), \
             patch.object(shim.resource_guard, "check_available_memory", return_value=None), \
             patch.object(shim.lms, "unload_model") as unload, \
             patch.object(shim.lms, "load_model") as load:
            shim._ensure_model_loaded("wanted")
        unload.assert_called_once_with("other-chat")
        load.assert_called_once_with("wanted", context_length=65536, parallel=1)

    def test_preload_forwards_the_configured_parallel_slots(self):
        with patch.object(shim.lms, "list_models", return_value=[_model("wanted")]), \
             patch.object(shim.lms, "load_context_for", return_value=32768), \
             patch.object(shim.lms, "load_parallel", return_value=3), \
             patch.object(shim.lms, "model_size_gb", return_value=None), \
             patch.object(shim.resource_guard, "check_available_memory", return_value=None), \
             patch.object(shim.lms, "unload_model"), \
             patch.object(shim.lms, "load_model") as load:
            shim._ensure_model_loaded("wanted")
        load.assert_called_once_with("wanted", context_length=32768, parallel=3)

    def test_loaded_model_is_forwarded_without_touching_the_cli(self):
        with patch.object(shim.lms, "list_models",
                          return_value=[_model("wanted", "loaded")]), \
             patch.object(shim.lms, "load_model") as load, \
             patch.object(shim.lms, "unload_model") as unload:
            shim._ensure_model_loaded("wanted")
        load.assert_not_called()
        unload.assert_not_called()

    def test_unknown_model_is_left_to_the_upstream(self):
        with patch.object(shim.lms, "list_models", return_value=[]), \
             patch.object(shim.lms, "load_model") as load:
            shim._ensure_model_loaded("not-in-catalog")
        load.assert_not_called()

    def test_unreachable_lmstudio_is_fail_soft(self):
        with patch.object(shim.lms, "list_models",
                          side_effect=lms.LMStudioError("connection refused")), \
             patch.object(shim.lms, "load_model") as load:
            shim._ensure_model_loaded("wanted")  # must not raise
        load.assert_not_called()

    def test_transient_load_failures_are_retried_then_raised(self):
        models = [_model("wanted")]
        with patch.object(shim.lms, "list_models", return_value=models), \
             patch.object(shim.lms, "load_context_for", return_value=32768), \
             patch.object(shim.lms, "load_parallel", return_value=1), \
             patch.object(shim.lms, "model_size_gb", return_value=None), \
             patch.object(shim.resource_guard, "check_available_memory", return_value=None), \
             patch.object(shim.lms, "unload_model"), \
             patch.object(shim.time, "sleep"), \
             patch.object(shim.lms, "load_model",
                          side_effect=lms.LMStudioError("engine busy")) as load:
            with self.assertRaises(lms.LMStudioError):
                shim._ensure_model_loaded("wanted")
        self.assertEqual(load.call_count, 3)

    def test_memory_refusal_raises_before_loading(self):
        with patch.object(shim.lms, "list_models", return_value=[_model("wanted")]), \
             patch.object(shim.lms, "model_size_gb", return_value=30.0), \
             patch.object(shim.resource_guard, "check_available_memory",
                          return_value="Refusing to load: not enough RAM"), \
             patch.object(shim.lms, "unload_model"), \
             patch.object(shim.lms, "load_model") as load:
            with self.assertRaises(lms.LMStudioError):
                shim._ensure_model_loaded("wanted")
        load.assert_not_called()


class ChatErrorDetailTests(unittest.TestCase):
    def _post(self, body=None):
        return shim.app.test_client().post(
            "/v1/chat/completions",
            json=body or {"model": "test", "messages": [{"role": "user", "content": "hi"}]})

    def test_upstream_timeout_returns_504_json_and_records_detail(self):
        with patch.object(shim.lms, "list_models",
                          return_value=[_model("test", "loaded")]), \
             patch.object(shim.live_report, "start", return_value=7), \
             patch.object(shim.live_report, "finish") as finish, \
             patch.object(shim.live_report, "record_metric"), \
             patch.object(shim.requests, "post",
                          side_effect=requests.ReadTimeout("read timed out")):
            response = self._post()
        self.assertEqual(response.status_code, 504)
        self.assertIn("read timed out", response.get_json()["error"]["message"])
        finish.assert_called_once()
        self.assertEqual(finish.call_args.kwargs["status"], "error")
        self.assertIn("ReadTimeout", finish.call_args.kwargs["error_detail"])

    def test_upstream_connection_error_returns_502_json_and_records_detail(self):
        with patch.object(shim.lms, "list_models",
                          return_value=[_model("test", "loaded")]), \
             patch.object(shim.live_report, "start", return_value=7), \
             patch.object(shim.live_report, "finish") as finish, \
             patch.object(shim.live_report, "record_metric"), \
             patch.object(shim.requests, "post",
                          side_effect=requests.ConnectionError("connection refused")):
            response = self._post()
        self.assertEqual(response.status_code, 502)
        finish.assert_called_once()
        self.assertIn("ConnectionError", finish.call_args.kwargs["error_detail"])

    def test_preload_failure_returns_502_json_and_records_detail(self):
        with patch.object(shim, "_ensure_model_loaded",
                          side_effect=lms.LMStudioError("Refusing to load: not enough RAM")), \
             patch.object(shim.live_report, "start", return_value=7), \
             patch.object(shim.live_report, "finish") as finish, \
             patch.object(shim.live_report, "record_metric"), \
             patch.object(shim.requests, "post") as post:
            response = self._post()
        self.assertEqual(response.status_code, 502)
        self.assertIn("Refusing to load", response.get_json()["error"]["message"])
        post.assert_not_called()
        finish.assert_called_once()
        self.assertIn("Refusing to load", finish.call_args.kwargs["error_detail"])

    def test_mid_stream_timeout_records_detail(self):
        upstream = Mock()
        upstream.ok = True
        upstream.status_code = 200
        upstream.headers = {"content-type": "text/event-stream"}
        upstream.iter_lines.side_effect = requests.ReadTimeout("read timed out")
        with patch.object(shim.lms, "list_models",
                          return_value=[_model("test", "loaded")]), \
             patch.object(shim.live_report, "start", return_value=7), \
             patch.object(shim.live_report, "update"), \
             patch.object(shim.live_report, "finish") as finish, \
             patch.object(shim.live_report, "record_metric"), \
             patch.object(shim.requests, "post", return_value=upstream):
            with self.assertRaises(requests.ReadTimeout):
                self._post({"model": "test", "stream": True,
                            "messages": [{"role": "user", "content": "hi"}]})
        finish.assert_called_once()
        self.assertEqual(finish.call_args.kwargs["status"], "error")
        self.assertIn("ReadTimeout", finish.call_args.kwargs["error_detail"])


class LoadContextForTests(unittest.TestCase):
    def test_saved_context_wins_over_default(self):
        with patch.object(lms.model_metadata_store, "get_model_configured_context",
                          return_value=65536):
            self.assertEqual(lms.load_context_for("m"), 65536)

    def test_missing_or_invalid_saved_value_falls_back_to_load_default(self):
        for saved in (None, 0, -5, "big"):
            with self.subTest(saved=saved), \
                 patch.object(lms.model_metadata_store, "get_model_configured_context",
                              return_value=saved):
                self.assertEqual(lms.load_context_for("m"), lms.DEFAULT_LOAD_CONTEXT)

    def test_store_failure_falls_back_to_load_default(self):
        with patch.object(lms.model_metadata_store, "get_model_configured_context",
                          side_effect=RuntimeError("db down")):
            self.assertEqual(lms.load_context_for("m"), lms.DEFAULT_LOAD_CONTEXT)


if __name__ == "__main__":
    unittest.main()
