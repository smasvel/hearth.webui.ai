import json
import unittest
from unittest.mock import MagicMock, patch

import app
from hearth.backends import (
    fastflowlm_client,
    flm_tool_shim,
    kobold_client,
    kobold_tool_shim,
    lemonade_client,
    lemonade_guard_shim,
    llamacpp_shim,
    lmstudio_client,
    lmstudio_shim,
)
from hearth.core import live_requests
from tools.test_flm_model import run_suite


class _OkResponse:
    status_code = 200
    ok = True
    headers = {"content-type": "application/json"}

    def __init__(self, payload=None):
        self._payload = payload or {
            "choices": [{"message": {"content": "4"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
        }
        self.content = json.dumps(self._payload).encode("utf-8")

    def json(self):
        return self._payload

    def raise_for_status(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def iter_lines(self, chunk_size=1):
        return iter([b'data: {"choices":[{"delta":{"content":"ok"}}]}', b"data: [DONE]"])


class DuplicateLoggingPreventionTests(unittest.TestCase):
    def tearDown(self):
        with live_requests._lock:
            live_requests._active.clear()
        with app._recent_metrics_lock:
            app._recent_metrics.clear()

    def test_shims_skip_live_and_metric_logging_when_caller_logged(self):
        body = {"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "stream": False}
        for header_name in ("X-Hearth-Caller-Logged", "X-Hearth-Agent-Relay"):
            with self.subTest(shim="lmstudio", header=header_name):
                client = lmstudio_shim.app.test_client()
                with patch.object(lmstudio_shim, "_ensure_model_loaded"), \
                     patch.object(lmstudio_shim.requests, "post", return_value=_OkResponse()) as post, \
                     patch.object(lmstudio_shim.live_report, "start") as start, \
                     patch.object(lmstudio_shim.live_report, "record_metric") as metric:
                    resp = client.post("/v1/chat/completions", json=body, headers={header_name: "1"})
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.headers.get("X-Hearth-Metrics-Recorded"), "1")
                start.assert_not_called()
                metric.assert_not_called()
                forwarded = {k.lower() for k in post.call_args.kwargs["headers"]}
                self.assertNotIn("x-hearth-caller-logged", forwarded)
                self.assertNotIn("x-hearth-agent-relay", forwarded)

            with self.subTest(shim="llamacpp", header=header_name):
                client = llamacpp_shim.app.test_client()
                with patch.object(llamacpp_shim.requests, "post", return_value=_OkResponse()) as post, \
                     patch.object(llamacpp_shim.live_report, "start") as start, \
                     patch.object(llamacpp_shim.live_report, "record_metric") as metric:
                    resp = client.post("/v1/chat/completions", json=body, headers={header_name: "1"})
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.headers.get("X-Hearth-Metrics-Recorded"), "1")
                start.assert_not_called()
                metric.assert_not_called()
                forwarded = {k.lower() for k in post.call_args.kwargs["headers"]}
                self.assertNotIn("x-hearth-caller-logged", forwarded)

            with self.subTest(shim="lemonade", header=header_name):
                client = lemonade_guard_shim.app.test_client()
                with patch.object(lemonade_guard_shim, "_is_npu_model", return_value=False), \
                     patch.object(lemonade_guard_shim, "_unload_before_implicit_load"), \
                     patch.object(lemonade_guard_shim, "_post_chat_with_utf8_recovery", return_value=(_OkResponse(), 0)), \
                     patch.object(lemonade_guard_shim.live_report, "start") as start, \
                     patch.object(lemonade_guard_shim.live_report, "record_metric") as metric:
                    resp = client.post("/v1/chat/completions", json=body, headers={header_name: "1"})
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.headers.get("X-Hearth-Metrics-Recorded"), "1")
                start.assert_not_called()
                metric.assert_not_called()

            with self.subTest(shim="kobold", header=header_name):
                client = kobold_tool_shim.app.test_client()
                with patch.object(kobold_tool_shim.requests, "post", return_value=_OkResponse()), \
                     patch.object(kobold_tool_shim.live_report, "start") as start:
                    resp = client.post("/v1/chat/completions", json=body, headers={header_name: "1"})
                self.assertEqual(resp.status_code, 200)
                start.assert_not_called()

    def test_shim_error_responses_set_metrics_recorded_header_for_caddy(self):
        body = {"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "stream": False}
        with patch.object(lmstudio_shim, "_ensure_model_loaded", side_effect=lmstudio_shim.lms.LMStudioError("boom")), \
             patch.object(lmstudio_shim.live_report, "start", return_value=1), \
             patch.object(lmstudio_shim.live_report, "finish"), \
             patch.object(lmstudio_shim.live_report, "record_metric"):
            resp = lmstudio_shim.app.test_client().post("/v1/chat/completions", json=body)
        self.assertEqual(resp.status_code, 502)
        self.assertEqual(resp.headers.get("X-Hearth-Metrics-Recorded"), "1")

        with patch.object(llamacpp_shim.requests, "post", side_effect=llamacpp_shim.requests.ConnectionError("down")), \
             patch.object(llamacpp_shim.live_report, "start", return_value=1), \
             patch.object(llamacpp_shim.live_report, "finish"), \
             patch.object(llamacpp_shim.live_report, "record_metric"):
            resp = llamacpp_shim.app.test_client().post("/v1/chat/completions", json=body)
        self.assertEqual(resp.status_code, 502)
        self.assertEqual(resp.headers.get("X-Hearth-Metrics-Recorded"), "1")

    def test_tool_clients_and_model_tests_send_caller_logged_header(self):
        tools = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}]
        for client_mod in (lmstudio_client, lemonade_client, fastflowlm_client):
            with self.subTest(client=client_mod.__name__), \
                 patch.object(client_mod.requests, "post", return_value=_OkResponse()) as post, \
                 patch.object(client_mod.settings_store, "get", return_value=None), \
                 patch.object(client_mod.model_test_profiles, "apply", side_effect=lambda p, *_: p), \
                 patch.object(client_mod, "_auth_headers", return_value={}):
                list(client_mod.chat_stream([{"role": "user", "content": "hi"}], "m", tools=tools))
            self.assertEqual(post.call_args.kwargs["headers"].get("X-Hearth-Caller-Logged"), "1")

        with patch.object(kobold_tool_shim, "start_server", return_value="http://127.0.0.1:13308"), \
             patch.object(kobold_client.requests, "post", return_value=_OkResponse()) as post, \
             patch.object(kobold_client.settings_store, "get", return_value=None), \
             patch.object(kobold_client.model_test_profiles, "apply", side_effect=lambda p, *_: p), \
             patch.object(kobold_client, "_auth_headers", return_value={}):
            list(kobold_client.chat_stream([{"role": "user", "content": "hi"}], "m", tools=tools))
        self.assertEqual(post.call_args.kwargs["headers"].get("X-Hearth-Caller-Logged"), "1")

        with patch("tools.test_flm_model.requests.post", return_value=_OkResponse()) as post, \
             patch("tools.test_flm_model._quiet", return_value=None):
            run_suite("test-model", "http://127.0.0.1:13307/v1/chat/completions",
                      suite="core", only={("plain-chat", False)})
        self.assertEqual(post.call_args.kwargs["headers"].get("X-Hearth-Caller-Logged"), "1")

    def test_live_requests_deduplicates_model_tests_chat_and_identical_opencode_requests(self):
        with patch.object(live_requests, "_persist_started"):
            first = live_requests.start(
                source="model-test", backend="lmstudio", model="qwen4-35b-a3b",
                request_content="What is 2+2?", deduplicate=True,
            )
            self.assertIsNotNone(first)
            dup_test = live_requests.start(
                source="model-tests", backend="lmstudio", model="qwen4-35b-a3b",
                request_content="user: What is 2+2?", deduplicate=True,
            )
            self.assertIsNone(dup_test)

            chat_id = live_requests.start(
                source="webui-chat", backend="lemonade", model="m1",
                request_content="Explain gravity", deduplicate=True,
            )
            self.assertIsNotNone(chat_id)
            dup_chat = live_requests.start(
                source="lan", backend="lemonade", model="m1",
                request_content="user: Explain gravity", deduplicate=True,
            )
            self.assertIsNone(dup_chat)

            oc1 = live_requests.start(
                source="opencode", backend="llamacpp", model="qwen",
                request_content="Fix the unit test failure in auth.py and rerun pytest.",
                deduplicate=True,
            )
            self.assertIsNotNone(oc1)
            oc_dup = live_requests.start(
                source="opencode", backend="llamacpp", model="qwen",
                request_content="Fix the unit test failure in auth.py and rerun pytest.",
                deduplicate=True,
            )
            self.assertIsNone(oc_dup)
            oc_distinct = live_requests.start(
                source="opencode", backend="llamacpp", model="qwen",
                request_content="Summarize this conversation in one short title.",
                deduplicate=True,
            )
            self.assertIsNotNone(oc_distinct)

    def test_internal_metrics_endpoint_deduplicates_twin_records(self):
        client = app.app.test_client()
        with patch.object(app.metrics_store, "record") as record:
            p1 = {"source": "model-tests", "backend": "lmstudio", "model": "qwen4-35b-a3b",
                  "request_type": "chat_completion", "status": 200, "duration_ms": 20415.4}
            p2 = {"source": "model-test", "backend": "lmstudio", "model": "qwen4-35b-a3b",
                  "request_type": "model-test", "status": 200, "duration_ms": 20480.0}
            r1 = client.post("/api/internal/metrics/record", json=p1, environ_base={"REMOTE_ADDR": "127.0.0.1"})
            r2 = client.post("/api/internal/metrics/record", json=p2, environ_base={"REMOTE_ADDR": "127.0.0.1"})
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        record.assert_called_once()


if __name__ == "__main__":
    unittest.main()
