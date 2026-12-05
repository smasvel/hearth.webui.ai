import contextlib
import json
import time
import unittest
from unittest.mock import patch

import app
from hearth.storage import chat_store, database, settings_store


class DirectAIResearchAndVoiceTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(database.temporary_schema())
        chat_store.init_db()
        app.agent_store.init_db()
        settings_store.init_db()
        self.stack.enter_context(patch.object(app.users_store, "get_user_by_id", side_effect=lambda uid: {
            "id": uid, "username": uid, "role": "admin",
        }))
        for backend in [app.lemonade, app.vllm, app.kobold, app.fastflowlm, app.llamacpp, app.q38rocm, app.zen]:
            self.stack.enter_context(patch.object(backend, "owns_model", return_value=False))
        self.stack.enter_context(patch.object(app, "_recall_memory", return_value=None))
        self.stack.enter_context(patch.object(app, "_remember_exchange"))
        self.stack.enter_context(patch.object(app.metrics_store, "record"))

        self.client = app.app.test_client()
        with self.client.session_transaction() as sess:
            sess.update(
                logged_in=True, user_id="u1", username="u1", role="admin",
                last_activity=time.time(), login_csrf_token="test-csrf",
            )

    def test_chat_lets_ai_think_directly_without_preflight_routing(self):
        captured = {}

        def fake_stream(messages, model, **kwargs):
            captured["messages"] = messages
            captured["tools"] = kwargs.get("tools")
            return iter([
                "data: " + json.dumps({"choices": [{"delta": {"reasoning_content": "I already know this fact."}}]}),
                "data: " + json.dumps({"choices": [{"delta": {"content": "The boiling point of water is 100 C."}}]}),
                "data: [DONE]",
            ])

        with patch.object(app.web_search, "should_search_web", side_effect=AssertionError("should not pre-route")), \
             patch.object(app, "_web_search_context", side_effect=AssertionError("should not pre-search")), \
             patch.object(app.lms, "chat_stream", side_effect=fake_stream):
            with self.client.post(
                "/api/chat",
                headers={"X-CSRF-Token": "test-csrf"},
                json={"model": "test-model", "conversation_id": "direct-local",
                      "messages": [{"role": "user", "content": "What is the boiling point of water?"}]},
            ) as response:
                self.assertEqual(response.status_code, 200)
                stream = response.get_data(as_text=True)

        tool_names = [tool["function"]["name"] for tool in (captured["tools"] or [])]
        self.assertEqual(tool_names, ["online_research", "playwright_search"])
        self.assertIn("DuckDuckGo", captured["messages"][0]["content"])
        self.assertIn("boiling point of water is 100 C", stream)
        self.assertEqual(stream.count("data: [DONE]"), 1)

    def test_chat_ai_decides_online_research_and_only_runs_when_called(self):
        call_count = 0

        def fake_stream(messages, model, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return iter([
                    "data: " + json.dumps({"choices": [{
                        "delta": {
                            "reasoning_content": "Need live info, calling online_research.",
                            "tool_calls": [{
                                "index": 0,
                                "id": "call_or_1",
                                "function": {
                                    "name": "online_research",
                                    "arguments": json.dumps({"query": "latest Python release", "mode": "search"}),
                                },
                            }],
                        },
                        "finish_reason": "tool_calls",
                    }]}),
                    "data: [DONE]",
                ])
            tool_msg = next(m["content"] for m in reversed(messages) if m.get("role") == "tool")
            return iter([
                "data: " + json.dumps({"choices": [{"delta": {"content": f"Verified: {tool_msg}"}}]}),
                "data: [DONE]",
            ])

        with patch.object(app, "_web_search_context", return_value=("- Python 3.14 (https://python.org)", [])) as web_ctx, \
             patch.object(app.lms, "chat_stream", side_effect=fake_stream):
            with self.client.post(
                "/api/chat",
                headers={"X-CSRF-Token": "test-csrf"},
                json={"model": "test-model", "conversation_id": "direct-online",
                      "messages": [{"role": "user", "content": "What is the latest Python release?"}]},
            ) as response:
                self.assertEqual(response.status_code, 200)
                stream = response.get_data(as_text=True)

        web_ctx.assert_called_once_with("latest Python release", user_id="u1")
        self.assertEqual(call_count, 2)
        self.assertIn("Python 3.14", stream)
        self.assertEqual(stream.count("data: [DONE]"), 1)

    def test_chat_ai_decides_playwright_search_and_rewrites_google_to_duckduckgo(self):
        call_count = 0
        seen_tools_round2 = []

        def fake_stream(messages, model, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return iter([
                    "data: " + json.dumps({"choices": [{
                        "delta": {
                            "reasoning_content": "Need live browser lookup via playwright_search.",
                            "tool_calls": [{
                                "index": 0,
                                "id": "call_pw_1",
                                "function": {
                                    "name": "playwright_search",
                                    "arguments": json.dumps({"url": "https://www.google.com/search?q=public+library+hours"}),
                                },
                            }],
                        },
                        "finish_reason": "tool_calls",
                    }]}),
                    "data: [DONE]",
                ])
            seen_tools_round2.extend(tool["function"]["name"] for tool in (kwargs.get("tools") or []))
            return iter([
                "data: " + json.dumps({"choices": [{"delta": {"content": "The library is open until 8 PM."}}]}),
                "data: [DONE]",
            ])

        mcp_tools = [
            {"type": "function", "function": {"name": "playwright__browser_navigate"}},
            {"type": "function", "function": {"name": "playwright__browser_snapshot"}},
            {"type": "function", "function": {"name": "python_repl__execute_python"}},
        ]
        with patch.object(app.mcp_tools_client, "ensure_started", return_value=mcp_tools), \
             patch.object(app.mcp_tools_client, "call_tool", return_value="DuckDuckGo results: Open until 8 PM") as call_tool, \
             patch.object(app.lms, "chat_stream", side_effect=fake_stream):
            with self.client.post(
                "/api/chat",
                headers={"X-CSRF-Token": "test-csrf"},
                json={"model": "test-model", "conversation_id": "direct-pw",
                      "messages": [{"role": "user", "content": "Check public library hours"}]},
            ) as response:
                self.assertEqual(response.status_code, 200)
                stream = response.get_data(as_text=True)

        call_tool.assert_called_once_with(
            "playwright__browser_navigate",
            {"url": "https://duckduckgo.com/?q=public+library+hours"},
        )
        self.assertIn("playwright__browser_snapshot", seen_tools_round2)
        self.assertNotIn("python_repl__execute_python", seen_tools_round2)
        self.assertIn("open until 8 PM", stream)

    def test_chat_omits_research_tools_when_web_search_disabled(self):
        settings_store.set("web_search_enabled", "false")
        captured = {}

        def fake_stream(messages, model, **kwargs):
            captured["tools"] = kwargs.get("tools")
            return iter([
                "data: " + json.dumps({"choices": [{"delta": {"content": "Local answer"}}]}),
                "data: [DONE]",
            ])

        with patch.object(app.lms, "chat_stream", side_effect=fake_stream):
            with self.client.post(
                "/api/chat",
                headers={"X-CSRF-Token": "test-csrf"},
                json={"model": "test-model", "conversation_id": "web-off",
                      "messages": [{"role": "user", "content": "Hello"}]},
            ) as response:
                self.assertEqual(response.status_code, 200)
                response.get_data()

        self.assertIsNone(captured["tools"])

    def test_voice_stream_filter_strips_split_think_tags_across_chunks(self):
        filt = app._VoiceStreamFilter()
        chunks = [
            "<th",
            "ink>Internal chain of thought about ",
            "choosing DuckDuckGo</thi",
            "nk>[emotion: calm] The library is open.",
        ]
        output = "".join(filt.feed(chunk) for chunk in chunks) + filt.flush()
        self.assertEqual(output, "[emotion: calm] The library is open.")

    def test_voice_call_thinks_silently_and_dispatches_online_research_and_playwright(self):
        for tool_name, tool_args, expected_status in (
            ("online_research", {"query": "weather in Madison", "mode": "weather"}, "Researching online…"),
            ("playwright_search", {"url": "https://search.live.com/results.aspx?q=museum+hours"}, "Searching DuckDuckGo with Playwright…"),
        ):
            with self.subTest(tool=tool_name):
                call_count = 0

                def fake_stream(messages, model, **kwargs):
                    nonlocal call_count
                    call_count += 1
                    if call_count == 1:
                        return iter([
                            "data: " + json.dumps({"choices": [{"delta": {"reasoning_content": "Let me think which tool to call."}}]}),
                            "data: " + json.dumps({"choices": [{
                                "delta": {
                                    "tool_calls": [{
                                        "index": 0,
                                        "id": f"voice_{tool_name}",
                                        "function": {"name": tool_name, "arguments": json.dumps(tool_args)},
                                    }],
                                },
                                "finish_reason": "tool_calls",
                            }]}),
                            "data: [DONE]",
                        ])
                    return iter([
                        "data: " + json.dumps({"choices": [{"delta": {"content": "<think>Hidden draft"}}]}),
                        "data: " + json.dumps({"choices": [{"delta": {"content": "</think>[emotion: friendly] It is open today."}}]}),
                        "data: [DONE]",
                    ])

                mcp_tools = [{"type": "function", "function": {"name": "playwright__browser_navigate"}}]
                with patch.object(app.lms, "chat_stream", side_effect=fake_stream), \
                     patch.object(app, "_live_weather_reply", return_value="Sunny 72F in Madison") as weather_fn, \
                     patch.object(app.mcp_tools_client, "ensure_started", return_value=mcp_tools), \
                     patch.object(app.mcp_tools_client, "call_tool", return_value="DuckDuckGo: Museum open 10-5") as mcp_call, \
                     patch.object(app, "_collect_completion", return_value="It is open today."):
                    with self.client.post(
                        "/api/voice/ask",
                        headers={"X-CSRF-Token": "test-csrf"},
                        json={
                            "model": "test-model",
                            "conversation_id": f"voice-{tool_name}",
                            "message": "Check this for me",
                            "history": [],
                        },
                    ) as response:
                        self.assertEqual(response.status_code, 200)
                        raw_sse = response.get_data(as_text=True)

                events = [
                    json.loads(line[5:].strip())
                    for line in raw_sse.splitlines()
                    if line.startswith("data:") and line[5:].strip() != "[DONE]"
                ]
                statuses = [ev["status"] for ev in events if "status" in ev]
                spoken = "".join(
                    (ev.get("choices") or [{}])[0].get("delta", {}).get("content", "")
                    for ev in events
                )
                self.assertIn(expected_status, statuses)
                self.assertIn("Thinking…", statuses)
                self.assertNotIn("Hidden draft", raw_sse)
                self.assertNotIn("Let me think", raw_sse)
                self.assertEqual(spoken, "[emotion: friendly] It is open today.")
                if tool_name == "online_research":
                    weather_fn.assert_called_once()
                else:
                    mcp_call.assert_called_once_with(
                        "playwright__browser_navigate",
                        {"url": "https://duckduckgo.com/?q=museum+hours"},
                    )


if __name__ == "__main__":
    unittest.main()
