"""LM Studio shim stream guards.

Live incident (2026-12-01, req#21871): an agent turn with no max_tokens generated for
minutes while its tool-call stream was buffered, so the client saw no bytes and timed
out. The shim now caps omitted output and emits SSE keepalives while upstream is quiet.
"""
import threading
import time
import unittest
from unittest.mock import Mock, patch

from hearth.backends import lmstudio_client as lms
from hearth.backends import lmstudio_shim as shim


class _SlowUpstream:
    def __init__(self, lines, delay=0.0, error=None):
        self._lines = lines
        self._delay = delay
        self._error = error

    def iter_lines(self, chunk_size=1):
        for line in self._lines:
            time.sleep(self._delay)
            yield line
        if self._error is not None:
            raise self._error


class UpstreamKeepaliveTests(unittest.TestCase):
    def test_idle_upstream_yields_keepalive_ticks(self):
        upstream = _SlowUpstream([b"data: a"], delay=0.3)
        items = list(shim._upstream_lines_with_keepalive(upstream, interval=0.05))
        self.assertIn(None, items)
        self.assertEqual([i for i in items if i is not None], [b"data: a"])

    def test_fast_upstream_yields_no_keepalive(self):
        upstream = _SlowUpstream([b"data: a", b"", b"data: b"])
        items = list(shim._upstream_lines_with_keepalive(upstream, interval=5))
        self.assertEqual(items, [b"data: a", b"", b"data: b"])

    def test_upstream_error_is_raised_to_the_consumer(self):
        upstream = _SlowUpstream([b"data: a"], error=ConnectionError("gone"))
        with self.assertRaises(ConnectionError):
            list(shim._upstream_lines_with_keepalive(upstream, interval=5))

    def test_keepalive_is_a_valid_sse_comment(self):
        self.assertTrue(shim._KEEPALIVE.startswith(b":"))
        self.assertTrue(shim._KEEPALIVE.endswith(b"\n\n"))


class NoopToolDetailTests(unittest.TestCase):
    def _call(self, command, name="shell"):
        import json as _json
        return (name, _json.dumps({"command": command}))

    def test_placeholder_shell_commands_are_flagged(self):
        for command in ("mkdir -p /tmp/opencode/gc_run && echo ok", "echo ok", "true", ":"):
            with self.subTest(command=command):
                detail = shim._noop_tool_detail([self._call(command)])
                self.assertIsNotNone(detail)
                self.assertIn("no-op tool call", detail)

    def test_real_work_is_not_flagged(self):
        for command in ("python3 build.py", "mkdir -p out && cp a.txt out/", "echo ok > result.txt"):
            with self.subTest(command=command):
                self.assertIsNone(shim._noop_tool_detail([self._call(command)]))

    def test_non_shell_or_mixed_turns_are_not_flagged(self):
        self.assertIsNone(shim._noop_tool_detail([("read", '{"path":"a.txt"}')]))
        self.assertIsNone(shim._noop_tool_detail([self._call("echo ok"), self._call("ls")]))

    def test_malformed_arguments_are_not_flagged(self):
        self.assertIsNone(shim._noop_tool_detail([("shell", '{"command": "echo ok"')]))
        self.assertIsNone(shim._noop_tool_detail([]))


class EngineCrashRetryTests(unittest.TestCase):
    CRASH = b'{"error":"Engine protocol predict request failed: fetch failed"}'

    def _response(self, status, body=b"{}"):
        resp = Mock(status_code=status, ok=status < 400, headers={}, content=body)
        resp.text = body.decode()
        resp.iter_content = lambda **kw: iter([body])
        resp.json = lambda: {}
        return resp

    def _post(self, responses):
        post = Mock(side_effect=responses)
        with patch.object(shim.lms, "list_models", return_value=[]), \
             patch.object(shim.live_report, "start", return_value=1), \
             patch.object(shim.live_report, "finish"), \
             patch.object(shim.live_report, "record_metric"), \
             patch.object(shim.time, "sleep"), \
             patch.object(shim.requests, "post", post):
            response = shim.app.test_client().post(
                "/v1/chat/completions",
                json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        return response, post

    def test_engine_crash_is_retried_and_the_reply_passes_through(self):
        responses = [self._response(400, self.CRASH), self._response(200, b'{"ok":1}')]
        response, post = self._post(responses)
        self.assertEqual(post.call_count, 2)
        self.assertEqual(response.status_code, 200)

    def test_persistent_engine_crash_becomes_503_not_400(self):
        crash = [self._response(400, self.CRASH) for _ in range(3)]
        response, post = self._post(crash)
        self.assertEqual(post.call_count, 1 + shim.ENGINE_CRASH_RETRIES)
        self.assertEqual(response.status_code, 503)

    def test_ordinary_bad_request_is_not_retried(self):
        bad = self._response(400, b'{"error":"invalid tool schema"}')
        response, post = self._post([bad])
        self.assertEqual(post.call_count, 1)
        self.assertEqual(response.status_code, 400)


class OutputCapTests(unittest.TestCase):
    def _forwarded_body(self, body):
        post = Mock(return_value=Mock(ok=True, status_code=200, headers={},
                                      iter_content=lambda **kw: iter([b"{}"]),
                                      content=b"{}", json=lambda: {}))
        with patch.object(shim.lms, "list_models", return_value=[]), \
             patch.object(shim.live_report, "start", return_value=1), \
             patch.object(shim.live_report, "finish"), \
             patch.object(shim.live_report, "record_metric"), \
             patch.object(shim.requests, "post", post):
            shim.app.test_client().post("/v1/chat/completions", json=body)
        return post.call_args.kwargs["json"]

    def test_omitted_max_tokens_gets_the_advertised_cap(self):
        forwarded = self._forwarded_body({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(forwarded["max_tokens"], lms.DEFAULT_OUTPUT_TOKENS)

    def test_client_max_tokens_is_preserved(self):
        forwarded = self._forwarded_body({"model": "m", "max_tokens": 256,
                                          "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(forwarded["max_tokens"], 256)

    def test_max_completion_tokens_counts_as_explicit(self):
        forwarded = self._forwarded_body({"model": "m", "max_completion_tokens": 512,
                                          "messages": [{"role": "user", "content": "hi"}]})
        self.assertNotIn("max_tokens", forwarded)
        self.assertEqual(forwarded["max_completion_tokens"], 512)


if __name__ == "__main__":
    unittest.main()
