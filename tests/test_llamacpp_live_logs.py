"""OpenCode and LAN requests to llama.cpp must report real-time Live logs and metrics."""
import json
import unittest
from unittest.mock import MagicMock, patch

import requests

from hearth.backends import llamacpp_shim, wire_lmstudio_proxy
from hearth.core import help_data, live_requests


class _FakeStreamResponse:
    def __init__(self, lines, status_code=200, content_type="text/event-stream"):
        self._lines = lines
        self.status_code = status_code
        self.ok = 200 <= status_code < 400
        self.headers = {"content-type": content_type}
        self.text = ""
        self.closed = False

    def iter_lines(self, chunk_size=1):
        for line in self._lines:
            yield line

    def close(self):
        self.closed = True


class LlamaCppLiveLogsTests(unittest.TestCase):
    def setUp(self):
        for name, value in (("_active", {}), ("_cancel_events", {}), ("_recent", [])):
            self.enterContext(patch.object(live_requests, name, value))
        self.enterContext(patch.object(live_requests, "_persist_started"))
        self.enterContext(patch.object(live_requests, "_persist_finished"))
        self.enterContext(patch.object(llamacpp_shim.live_report, "start", live_requests.start))
        self.enterContext(patch.object(llamacpp_shim.live_report, "update", live_requests.update))
        self.enterContext(patch.object(llamacpp_shim.live_report, "finish", live_requests.finish))
        self.record_metric = self.enterContext(patch.object(llamacpp_shim.live_report, "record_metric"))
        self.enterContext(patch.object(llamacpp_shim.settings_store, "get", return_value=None))
        self.enterContext(patch.object(llamacpp_shim, "_ensure_model_loaded"))
        self.client = llamacpp_shim.app.test_client()

    def test_streaming_opencode_request_appears_in_live_logs_and_records_metrics(self):
        sse_lines = [
            b'data: ' + json.dumps({
                "choices": [],
                "prompt_progress": {"processed": 120, "cache": 40, "total": 200},
            }).encode(),
            b"",
            b'data: ' + json.dumps({
                "choices": [{"delta": {"reasoning_content": "Thinking through the problem carefully."}}],
            }).encode(),
            b"",
            b'data: ' + json.dumps({
                "choices": [{"delta": {"content": "Here is the answer from llama.cpp."}}],
            }).encode(),
            b"",
            b'data: ' + json.dumps({
                "choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "read", "arguments": "{\"path\":\"app.py\"}"}}]}}],
            }).encode(),
            b"",
            b'data: ' + json.dumps({
                "choices": [],
                "usage": {"prompt_tokens": 200, "completion_tokens": 42, "total_tokens": 242},
            }).encode(),
            b"",
            b"data: [DONE]",
            b"",
        ]
        fake_upstream = _FakeStreamResponse(sse_lines)
        with patch.object(llamacpp_shim.requests, "post", return_value=fake_upstream) as post_mock:
            response = self.client.post(
                "/v1/chat/completions",
                json={
                    "model": "llamacpp/Qwen4-35B-A3B-Q4_K_M",
                    "messages": [{"role": "user", "content": "Inspect app.py"}],
                    "stream": True,
                },
                headers={"X-Hearth-Client": "opencode", "X-Forwarded-For": "203.0.113.10"},
            )
            body = response.get_data()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("X-Hearth-Metrics-Recorded"), "1")
        self.assertIn(b"data: [DONE]", body)
        self.assertTrue(fake_upstream.closed)
        sent_json = post_mock.call_args.kwargs["json"]
        self.assertTrue(sent_json["stream_options"]["include_usage"])

        rows = live_requests.snapshot()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["source"], "opencode")
        self.assertEqual(row["backend"], "llamacpp")
        self.assertEqual(row["model"], "llamacpp/Qwen4-35B-A3B-Q4_K_M")
        self.assertEqual(row["status"], "done")
        self.assertEqual(row["tokens"], 42)
        self.assertEqual(row["prompt_progress"], {"processed": 120, "cache": 40, "total": 200})

        trace = live_requests.trace(row["id"])
        self.assertIn("user: Inspect app.py", trace["request_content"])
        self.assertIn("Here is the answer from llama.cpp.", trace["response_content"])
        self.assertIn("[tool arguments]", trace["response_content"])

        self.record_metric.assert_called_once()
        metric = self.record_metric.call_args.kwargs
        self.assertEqual(metric["source"], "opencode")
        self.assertEqual(metric["backend"], "llamacpp")
        self.assertEqual(metric["model"], "llamacpp/Qwen4-35B-A3B-Q4_K_M")
        self.assertEqual(metric["ask_category"], "code")
        self.assertEqual(metric["completion_tokens"], 42)
        self.assertEqual(metric["client_ip"], "203.0.113.10")

    def test_non_streaming_request_reports_live_log_and_metric(self):
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.ok = True
        fake_resp.headers = {"content-type": "application/json"}
        payload = {
            "choices": [{"message": {"role": "assistant", "content": "Hello from llama-server"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19},
        }
        fake_resp.json.return_value = payload
        fake_resp.content = json.dumps(payload).encode()

        with patch.object(llamacpp_shim.requests, "post", return_value=fake_resp):
            response = self.client.post(
                "/v1/chat/completions",
                json={
                    "model": "llamacpp/Tiny-Q4",
                    "messages": [{"role": "user", "content": "Hi"}],
                    "stream": False,
                },
                headers={"X-Hearth-Client": "opencode"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("X-Hearth-Metrics-Recorded"), "1")
        row, = live_requests.snapshot()
        self.assertEqual((row["backend"], row["source"], row["status"], row["tokens"]),
                         ("llamacpp", "opencode", "done", 7))
        self.assertIn("Hello from llama-server", live_requests.trace(row["id"])["response_content"])
        self.record_metric.assert_called_once()

    def test_upstream_failure_records_error_in_live_logs(self):
        with patch.object(llamacpp_shim.requests, "post", side_effect=requests.ConnectionError("refused")):
            response = self.client.post(
                "/v1/chat/completions",
                json={
                    "model": "llamacpp/Tiny-Q4",
                    "messages": [{"role": "user", "content": "Hi"}],
                    "stream": True,
                },
                headers={"X-Hearth-Client": "opencode"},
            )

        self.assertEqual(response.status_code, 502)
        row, = live_requests.snapshot()
        self.assertEqual((row["backend"], row["source"], row["status"]), ("llamacpp", "opencode", "error"))
        self.assertIn("ConnectionError", row["error_detail"])

    def test_agent_relay_skips_duplicate_live_log_row(self):
        fake_resp = MagicMock(status_code=200, ok=True, headers={"content-type": "application/json"},
                              content=b'{"choices":[{"message":{"content":"ok"}}]}')
        fake_resp.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
        with patch.object(llamacpp_shim.requests, "post", return_value=fake_resp):
            response = self.client.post(
                "/v1/chat/completions",
                json={"model": "llamacpp/Tiny-Q4", "messages": [{"role": "user", "content": "Hi"}]},
                headers={"X-Hearth-Agent-Relay": "1"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(live_requests.snapshot(), [])

    def test_thinking_override_applied_when_model_disabled(self):
        overrides = json.dumps({"llamacpp/Qwen4-35B-A3B-Q4_K_M": False})
        fake_resp = MagicMock(status_code=200, ok=True, headers={"content-type": "application/json"},
                              content=b'{"choices":[{"message":{"content":"ok"}}]}')
        fake_resp.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
        with (
            patch.object(llamacpp_shim.settings_store, "get",
                         side_effect=lambda k: overrides if k == "llamacpp_model_thinking_overrides" else None),
            patch.object(llamacpp_shim.requests, "post", return_value=fake_resp) as post_mock,
        ):
            self.client.post(
                "/v1/chat/completions",
                json={
                    "model": "llamacpp/Qwen4-35B-A3B-Q4_K_M",
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
        sent = post_mock.call_args.kwargs["json"]
        self.assertIs(sent["enable_thinking"], False)
        self.assertEqual(sent["chat_template_kwargs"]["enable_thinking"], False)

    def test_wire_llamacpp_proxy_and_help_data_upstream_mapping(self):
        self.assertEqual(help_data._UPSTREAM_BACKEND.get("13309"), "llamacpp")
        caddy_cfg = {
            "srv5": {
                "listen": [":8448"],
                "routes": [{"handle": [{"upstreams": [{"dial": "localhost:5016"}]}]}],
            }
        }
        get_resp = MagicMock()
        get_resp.json.return_value = caddy_cfg
        patch_resp = MagicMock()
        with (
            patch.object(wire_lmstudio_proxy.requests, "get", return_value=get_resp),
            patch.object(wire_lmstudio_proxy.requests, "patch", return_value=patch_resp) as patch_mock,
        ):
            updated = wire_lmstudio_proxy.wire(5016, 13309)
        self.assertEqual(updated, 1)
        patch_mock.assert_called_once()
        self.assertTrue(patch_mock.call_args.args[0].endswith("/srv5/routes/0/handle/0/upstreams/0/dial"))
        self.assertEqual(patch_mock.call_args.kwargs["json"], "127.0.0.1:13309")


if __name__ == "__main__":
    unittest.main()
