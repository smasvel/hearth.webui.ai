"""Cross-chat memory recall must surface a directive-style personal-name fact.

Regression (2026-11-09, KoboldCPP Qwen3.8-2B): "what's my name?" relied purely on
embedding rank, where a stored past refusal outranked the actual "My name is ..."
chunk, and the soft recall framing let weak models answer "You didn't tell me your
name!" even with the fact injected. The name fact must now be recalled even when
the embedding search itself is unavailable.
"""
from hearth.storage import database
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hearth.storage import memory_store
import app


class RecallMemoryTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tempdir.name) / "memory.db"
        self.db_patch = database.temporary_schema()
        self.db_patch.__enter__()
        memory_store.init_db()

    def tearDown(self):
        self.db_patch.__exit__(None, None, None)
        self.tempdir.cleanup()

    def _recall(self, query, conversation_id="current"):
        # Lemonade being down (embedding recall impossible) must not hide the
        # structured personal-name fact.
        with patch.object(app, "_ensure_embedding_model_loaded"), \
             patch.object(app.lemonade, "embed", side_effect=app.lemonade.LemonadeError("down")):
            return app._recall_memory("u", conversation_id, query)

    def test_name_query_returns_directive_fact_without_embeddings(self):
        memory_store.add_chunk("u", "past", "user", "My name is Maya Patel", [1.0])
        memory_store.add_chunk(
            "u", "past", "assistant",
            "I'm an AI assistant. I don't have a name - I'm just a helpful assistant.", [1.0],
        )

        note = self._recall("what's my name?")

        self.assertIsNotNone(note)
        self.assertIn("the user's name is Maya Patel", note)
        self.assertIn("do not claim that the name cannot be remembered", note)

    def test_recall_keeps_user_facts_and_excludes_old_assistant_refusals(self):
        memory_store.add_chunk("u", "past", "user", "I prefer short replies", [1.0])
        memory_store.add_chunk("u", "past", "assistant", "I cannot do that.", [1.0])
        with patch.object(app, "_embed_rag_texts", return_value=("lemonade", [[1.0]])):
            note = app._recall_memory("u", "current", "Write a short reply")

        self.assertIn("I prefer short replies", note)
        self.assertNotIn("I cannot do that.", note)

    def test_non_name_query_returns_no_name_directive(self):
        memory_store.add_chunk("u", "past", "user", "My name is Maya Patel", [1.0])

        note = self._recall("how do I sort a list in python?")

        self.assertIsNone(note)

    def test_name_query_drops_general_recall_list(self):
        memory_store.add_chunk("u", "past", "user", "My name is Maya Patel", [1.0])
        noisy_hits = [
            {"role": "assistant", "content": "I'm an AI assistant. I don't have a name.", "created_at": 0.0},
            {"role": "assistant", "content": "Your location is 1436 Example St, Wake Forest NC", "created_at": 0.0},
        ]
        with patch.object(app, "_ensure_embedding_model_loaded"), \
             patch.object(app.lemonade, "embed", return_value=[[1.0]]), \
             patch.object(memory_store, "search", return_value=noisy_hits):
            note = app._recall_memory("u", "current", "what's my name?")

        self.assertIn("the user's name is Maya Patel", note)
        self.assertIn("not your own name", note)
        # Unrelated recalled chunks must not ride along on a name query.
        self.assertNotIn("I don't have a name", note)
        self.assertNotIn("Wake Forest", note)
        self.assertNotIn("other past conversations (may or may not", note)

    def test_location_questions_recall_the_saved_place_as_a_direct_fact(self):
        memory_store.add_chunk("u", "past", "user", "I'm located in Exampleville ZZ", [1.0])
        distracting_hits = [{
            "role": "assistant", "content": "[Clear, concise confirmation of your location]",
            "created_at": 0.0,
        }]
        for query in ("What's my location?", "Where am I located?", "What city am I in?"):
            with self.subTest(query=query), \
                    patch.object(app.kobold, "owns_model", return_value=True), \
                    patch.object(app, "_embed_rag_texts", return_value=("lemonade", [[1.0]])), \
                    patch.object(memory_store, "search", return_value=distracting_hits) as search:
                note = app._recall_memory("u", "current", query, model="koboldcpp/model")

            self.assertIn("the user's current city/location is Exampleville ZZ", note)
            self.assertIn("answer with this saved place directly and concisely", note)
            self.assertNotIn("Clear, concise confirmation", note)
            self.assertEqual(search.call_args.kwargs["embedding_backend"], "lemonade")

    def test_location_question_does_not_inject_placeholder_when_no_place_is_saved(self):
        with patch.object(app.kobold, "owns_model", return_value=True), \
                patch.object(app, "_embed_rag_texts", return_value=("lemonade", [[1.0]])), \
                patch.object(memory_store, "search", return_value=[{
                    "role": "assistant",
                    "content": "[Clear, concise confirmation of your location]",
                    "created_at": 0.0,
                }]):
            note = app._recall_memory(
                "u", "current", "What's my location?", model="koboldcpp/model")

        self.assertIsNone(note)

    def test_weather_recall_keeps_preferences_without_injecting_a_city(self):
        memory_store.add_chunk("u", "past", "user", "My city is Exampleville ZZ", [1.0])
        with patch.object(app, "_ensure_embedding_model_loaded"), \
                patch.object(app.lemonade, "embed", return_value=[[1.0]]), \
                patch.object(memory_store, "search", return_value=[{
                    "role": "user", "content": "I prefer Celsius forecasts", "created_at": 0.0,
                }]) as search:
            note = app._recall_memory("u", "current", "What's the weather tomorrow?")

        self.assertNotIn("Exampleville ZZ", note)
        self.assertIn("I prefer Celsius forecasts", note)
        self.assertEqual(search.call_args.kwargs["embedding_backend"], "lemonade")


class MemoryInjectionPlacementTests(unittest.TestCase):
    """The recall note must reach the model adjacent to the user's question.

    Weak backends (verified live with KoboldCPP Qwen3.8-2B) ignore the note when
    it lives in the leading system message but follow it next to the question.
    """

    def setUp(self):
        from hearth.storage import chat_store
        from hearth.storage import settings_store
        from hearth.core import chat_jobs
        import contextlib
        import time
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(tempfile.TemporaryDirectory())
        self.stack.enter_context(database.temporary_schema())
        chat_store.init_db()
        settings_store.init_db()
        self.stack.enter_context(patch.object(chat_jobs, "registry", chat_jobs.JobRegistry()))
        self.stack.enter_context(patch.object(app.users_store, "get_user_by_id", side_effect=lambda uid: {
            "id": uid, "username": uid, "role": "admin",
        }))
        for backend in [app.lemonade, app.vllm, app.kobold, app.fastflowlm, app.q38rocm, app.zen]:
            self.stack.enter_context(patch.object(backend, "owns_model", return_value=False))
        self.recall_memory = app._recall_memory
        self.remember_exchange = app._remember_exchange
        self.should_search_web = app.web_search.should_search_web
        self.stack.enter_context(patch.object(app, "_recall_memory", return_value=(
            "Known personal fact explicitly saved from a past conversation: "
            "the user's name is Maya Patel."
        )))
        self.stack.enter_context(patch.object(app, "_remember_exchange"))
        self.stack.enter_context(patch.object(app.web_search, "should_search_web", return_value=False))
        self.stack.enter_context(patch.object(app.mcp_tools_client, "ensure_started",
                                              side_effect=RuntimeError("no mcp in test")))
        self.stack.enter_context(patch.object(app.metrics_store, "record"))
        self.captured = {}

        def backend_stream(messages, model, **kwargs):
            self.captured["messages"] = [dict(m) for m in messages]
            yield "data: " + json.dumps({"choices": [{"delta": {"content": "Your name is Maya Patel."}}]})
            yield "data: [DONE]"

        self.stack.enter_context(patch.object(app.lms, "chat_stream", side_effect=backend_stream))
        self.client = app.app.test_client()
        with self.client.session_transaction() as session:
            session.update(logged_in=True, user_id="u", username="u", role="admin",
                           last_activity=time.time(), login_csrf_token="test-csrf")

    def test_note_is_injected_into_latest_user_message_not_system(self):
        from hearth.storage import chat_store
        body = {"model": "test-model", "conversation_id": "conv",
                "messages": [{"role": "user", "content": "what's my name?"}], "max_tokens": 32}
        response = self.client.post("/api/chat", json=body, headers={"X-CSRF-Token": "test-csrf"})
        self.assertEqual(response.status_code, 200, response.get_json())
        # Drain the streamed response through its terminal event so the background
        # worker completes before this test tears down its temporary database schema.
        response.get_data()
        response.close()

        sent = self.captured["messages"]
        self.assertIn("Hearth cross-chat memory", sent[-1]["content"])
        self.assertIn("Maya Patel", sent[-1]["content"])
        self.assertTrue(sent[-1]["content"].endswith("what's my name?"))
        # The system channel must not carry the note (weak models ignore it there).
        system = next((m for m in sent if m.get("role") == "system"), None)
        self.assertTrue(system is None or "Maya Patel" not in system["content"])
        # Saved history keeps the clean user text, not the injected note.
        saved = chat_store.get_conversation("conv", "u")["messages"]
        self.assertEqual(saved[0]["content"], "what's my name?")


    def test_chat_sends_updated_fact_first_without_copying_it_to_history(self):
        from hearth.storage import chat_store

        old = "Project Atlas uses the blue staging cluster."
        new = "Project Atlas uses the green staging cluster."
        ask = "Which staging cluster does Project Atlas use?"

        def send(conversation_id, text):
            with self.client.post(
                "/api/chat",
                json={"model": "test-model", "conversation_id": conversation_id,
                      "messages": [{"role": "user", "content": text}], "max_tokens": 32},
                headers={"X-CSRF-Token": "test-csrf"},
            ) as response:
                self.assertEqual(response.status_code, 200)
                response.get_data()

        with (
            patch.object(app, "_recall_memory", self.recall_memory),
            patch.object(app, "_remember_exchange", self.remember_exchange),
            patch.object(app, "_embed_rag_texts", side_effect=lambda texts, provider: (
                provider, [[1.0, 0.0] for _ in texts],
            )),
        ):
            send("first-chat", old)
            send("updated-chat", new)
            send("duplicate-chat", new)
            send("lookup-chat", ask)

        prompt = self.captured["messages"][-1]["content"]
        self.assertLess(prompt.index(new), prompt.index(old))
        self.assertEqual(prompt.count(new), 1)
        self.assertTrue(prompt.endswith(ask))
        saved = chat_store.get_conversation("lookup-chat", "u")["messages"]
        self.assertEqual(saved[0]["content"], ask)

    def test_history_match_reaches_chat_when_vector_index_returns_only_a_stale_fact(self):
        from hearth.storage import chat_store

        old = "Project Juniper's codeword is violet compass."
        fresh = "Project Juniper's codeword is silver lantern."
        other = "Project Juniper's codeword is orange bicycle."
        ask = "What is the codeword for Project Juniper?"
        memory_store.add_chunk("u", "old-chat", "user", old, [1.0, 0.0])
        for conversation, account, content in (("fresh-chat", "u", fresh), ("private-chat", "other", other)):
            chat_store.ensure_conversation(conversation, account, None, content)
            chat_store.add_message(conversation, "user", content)

        with patch.object(app, "_recall_memory", self.recall_memory), \
             patch.object(app, "_embed_rag_texts", return_value=("lemonade", [[1.0, 0.0]])):
            response = self.client.post(
                "/api/chat", headers={"X-CSRF-Token": "test-csrf"},
                json={"model": "test-model", "conversation_id": "lookup-chat",
                      "messages": [{"role": "user", "content": ask}], "max_tokens": 32},
            )
            self.assertEqual(response.status_code, 200)
            response.get_data()
            response.close()

        prompt = self.captured["messages"][-1]["content"]
        self.assertLess(prompt.index(fresh), prompt.index(old))
        self.assertNotIn(other, prompt)
        self.assertTrue(prompt.endswith(ask))
        self.assertEqual(chat_store.get_conversation("lookup-chat", "u")["messages"][0]["content"], ask)

    def test_profile_questions_use_old_saved_chats_without_model_or_embeddings(self):
        from hearth.storage import chat_store

        chat_store.ensure_conversation("old", "u", None, None)
        chat_store.add_message("old", "user", "My name is Maya Patel and I live in Madison, Wisconsin.")
        chat_store.ensure_conversation("unrelated", "other", None, None)
        chat_store.add_message("unrelated", "user", "My name is Riley Singh and I live in Austin, Texas.")
        with database.connect() as conn:
            conn.execute(
                "INSERT INTO messages (conversation_id, role, content, created_at) "
                "SELECT 'old', 'user', 'Unrelated routine message', EXTRACT(EPOCH FROM NOW()) + n "
                "FROM generate_series(1, 2001) AS messages(n)"
            )
        cases = {
            "What's my name?": "Your saved name is Maya Patel.",
            "What state do I live in?": "Your saved location is Madison, Wisconsin.",
            "What is my name, city, and state?": "Your saved name is Maya Patel. Your saved location is Madison, Wisconsin.",
        }
        with patch.object(app, "_recall_memory") as recall, patch.object(app.lms, "chat_stream") as model:
            for index, (question, expected) in enumerate(cases.items()):
                with self.subTest(question=question):
                    conversation = f"profile-{index}"
                    with self.client.post("/api/chat", headers={"X-CSRF-Token": "test-csrf"},
                                          json={"model": "test-model", "conversation_id": conversation,
                                                "messages": [{"role": "user", "content": question}]}) as response:
                        self.assertEqual(response.status_code, 200)
                        payload = json.loads(response.get_data(as_text=True).splitlines()[0][6:])
                    self.assertEqual(payload["choices"][0]["delta"]["content"], expected)
                    saved = chat_store.get_conversation(conversation, "u")["messages"]
                    self.assertEqual(saved[-1]["content"], expected)
            recall.assert_not_called()
            model.assert_not_called()

    def test_weather_lookup_runs_via_ai_online_research_tool_even_when_provider_fails(self):
        from hearth.storage import chat_store

        chat_store.ensure_conversation("saved-place", "u", None, None)
        chat_store.add_message("saved-place", "user", "My city and state are Boston, Massachusetts.")
        for index, forecast in enumerate(("Live forecast fixture", None)):
            tool_call_chunk = "data: " + json.dumps({
                "choices": [{
                    "delta": {
                        "reasoning_content": "The user wants a 10-day forecast; I should call online_research.",
                        "tool_calls": [{
                            "index": 0,
                            "id": f"call_weather_{index}",
                            "function": {
                                "name": "online_research",
                                "arguments": json.dumps({"query": "10-day forecast here please?", "mode": "weather"}),
                            },
                        }],
                    },
                    "finish_reason": "tool_calls",
                }],
            })

            def fake_stream(messages, *_args, **_kwargs):
                if any(m.get("role") == "tool" for m in messages):
                    tool_msg = next(m["content"] for m in reversed(messages) if m.get("role") == "tool")
                    return iter([
                        "data: " + json.dumps({"choices": [{"delta": {"content": tool_msg}}]}),
                        "data: [DONE]",
                    ])
                return iter([tool_call_chunk, "data: [DONE]"])

            with self.subTest(forecast=forecast), \
                 patch.object(app.web_search, "fetch_weather", return_value=forecast) as fetch, \
                 patch.object(app, "_web_search_context") as generic_search, \
                 patch.object(app.lms, "chat_stream", side_effect=fake_stream) as model:
                conversation = f"weather-{index}"
                with self.client.post(
                    "/api/chat", headers={"X-CSRF-Token": "test-csrf"},
                    json={"model": "test-model", "conversation_id": conversation,
                          "messages": [{"role": "user", "content": "10-day forecast here please?"}]},
                ) as response:
                    self.assertEqual(response.status_code, 200)
                    text = response.get_data(as_text=True)
                self.assertIn("data: [DONE]", text)
                reply = chat_store.get_conversation(conversation, "u")["messages"][-1]["content"]
                self.assertIn(forecast or "couldn't retrieve a live forecast", reply)
                fetch.assert_called_once_with("Boston, Massachusetts", forecast_days=10)
                generic_search.assert_not_called()
                self.assertEqual(model.call_count, 2)

    def test_playwright_followup_runs_via_ai_playwright_search_with_duckduckgo(self):
        from hearth.storage import chat_store

        topic = "Find the launch date of the James Webb Space Telescope"
        followup = "Search online using Playwright"
        ddg_snapshot = (
            "Navigated to https://duckduckgo.com/?q=James+Webb+Space+Telescope+launch+date\n"
            "- NASA mission (https://www.nasa.gov/mission/webb/): Webb launched on December 25, 2021."
        )
        tool_call_chunk = "data: " + json.dumps({
            "choices": [{
                "delta": {
                    "reasoning_content": "The user wants a Playwright search; I will search DuckDuckGo.",
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_pw_1",
                        "function": {
                            "name": "playwright_search",
                            "arguments": json.dumps({"query": "James Webb Space Telescope launch date"}),
                        },
                    }],
                },
                "finish_reason": "tool_calls",
            }],
        })

        def fake_stream(messages, *_args, **_kwargs):
            if any(m.get("role") == "tool" for m in messages):
                return iter([
                    "data: " + json.dumps({"choices": [{"delta": {
                        "content": "Webb launched on December 25, 2021, according to NASA (https://www.nasa.gov/mission/webb/)."
                    }}]}),
                    "data: [DONE]",
                ])
            return iter([tool_call_chunk, "data: [DONE]"])

        pw_tools = [{"type": "function", "function": {"name": "playwright__browser_navigate"}}]
        with patch.object(app.mcp_tools_client, "ensure_started", return_value=pw_tools), \
             patch.object(app.mcp_tools_client, "call_tool", return_value=ddg_snapshot) as call_tool, \
             patch.object(app.lms, "chat_stream", side_effect=fake_stream) as model:
            conversation = "research-playwright-ddg"
            with self.client.post(
                "/api/chat", headers={"X-CSRF-Token": "test-csrf"},
                json={"model": "test-model", "conversation_id": conversation,
                      "messages": [{"role": "user", "content": text} for text in (topic, followup)]},
            ) as response:
                self.assertEqual(response.status_code, 200)
                stream = response.get_data(as_text=True)
            call_tool.assert_called_once_with(
                "playwright__browser_navigate",
                {"url": "https://duckduckgo.com/?q=James+Webb+Space+Telescope+launch+date"},
            )
            self.assertEqual(model.call_count, 2)
            self.assertIn("according to NASA", stream)
            self.assertLess(stream.index("according to NASA"), stream.index("data: [DONE]"))
            self.assertIn("according to NASA", chat_store.get_conversation(conversation, "u")["messages"][-1]["content"])

    def test_remember_location_then_recall_city_and_weather_across_chats(self):
        cases = [
            ("remember-location", ["Note my location the city of Madison, Wisconsin"], "remember your location as Madison"),
            ("recall-city", ["What’s my city?"], "Your saved location is Madison, Wisconsin."),
            ("check-location", ["Check for my location"], "Your saved location is Madison, Wisconsin."),
            ("history-followup", ["How’s the weather today?", "Check my history of chats and find it"],
             "Your saved location is Madison, Wisconsin."),
            ("history-reference", ["Do you remember my location?", "Okay", "They are in the previous chat"],
             "Your saved location is Madison, Wisconsin."),
            ("where-followup", ["Do you remember my location?", "Where?"],
             "Your saved location is Madison, Wisconsin."),
        ]
        with patch.object(app.lms, "chat_stream") as model, \
             patch.object(app, "_recall_memory") as recall:
            for conversation, questions, expected in cases:
                with self.subTest(conversation=conversation), self.client.post(
                    "/api/chat", headers={"X-CSRF-Token": "test-csrf"},
                    json={"model": "test-model", "conversation_id": conversation,
                          "messages": [{"role": "user", "content": question} for question in questions]},
                ) as response:
                    self.assertEqual(response.status_code, 200)
                    self.assertIn(expected, response.get_data(as_text=True))
            model.assert_not_called()
            recall.assert_not_called()

        # Weather for the saved city now runs when the AI chooses online_research.
        weather_tool_chunk = "data: " + json.dumps({
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_saved_city_weather",
                        "function": {
                            "name": "online_research",
                            "arguments": json.dumps({"query": "How's weather today for my city?", "mode": "weather"}),
                        },
                    }],
                },
                "finish_reason": "tool_calls",
            }],
        })

        def weather_stream(messages, *_args, **_kwargs):
            if any(m.get("role") == "tool" for m in messages):
                tool_msg = next(m["content"] for m in reversed(messages) if m.get("role") == "tool")
                return iter([
                    "data: " + json.dumps({"choices": [{"delta": {"content": tool_msg}}]}),
                    "data: [DONE]",
                ])
            return iter([weather_tool_chunk, "data: [DONE]"])

        with patch.object(app.lms, "chat_stream", side_effect=weather_stream), \
             patch.object(app.web_search, "fetch_weather", return_value="Weather fixture for the saved city") as forecast:
            with self.client.post(
                "/api/chat", headers={"X-CSRF-Token": "test-csrf"},
                json={"model": "test-model", "conversation_id": "saved-city-weather",
                      "messages": [
                          {"role": "user", "content": "What is the weather in Boston, MA?"},
                          {"role": "user", "content": "How’s weather today for my city?"},
                      ]},
            ) as response:
                self.assertEqual(response.status_code, 200)
                self.assertIn("Weather fixture for the saved city", response.get_data(as_text=True))
            forecast.assert_called_once_with("Madison, Wisconsin", forecast_days=3)

    def test_background_chat_recalls_only_signed_in_users_memory_when_embeddings_are_offline(self):
        import time
        from hearth.core import chat_jobs
        from hearth.storage import chat_store

        fact = "Project Juniper uses the silver lantern codeword."
        decoy = "Project Juniper uses the orange bicycle codeword."
        for account, statement in (("u", fact), ("second-admin", decoy)):
            old_chat = f"{account}-old"
            chat_store.ensure_conversation(old_chat, account, None, statement)
            chat_store.add_message(old_chat, "user", statement)
        question = "Which codeword belongs to Project Juniper?"
        for account, expected, other in (("u", fact, decoy), ("second-admin", decoy, fact)):
            with self.subTest(account=account), \
                 patch.object(app, "_recall_memory", self.recall_memory), \
                 patch.object(app, "_embed_rag_texts", side_effect=app.lemonade.LemonadeError("down")):
                with self.client.session_transaction() as session:
                    session.update(user_id=account, last_activity=time.time())
                conversation = f"{account}-question"
                response = self.client.post(
                    "/api/chat/start", headers={"X-CSRF-Token": "test-csrf"},
                    json={"model": "test-model", "conversation_id": conversation,
                          "messages": [{"role": "user", "content": question}]},
                )
                self.assertEqual(response.status_code, 202)
                response.close()
                job = chat_jobs.registry.get(account, conversation)
                deadline = time.monotonic() + 4
                while job.snapshot()["status"] == "running" and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertEqual(job.snapshot()["status"], "completed", job.snapshot())
                prompt = self.captured["messages"][-1]["content"]
                self.assertIn(expected, prompt)
                self.assertNotIn(other, prompt)
                self.assertEqual(chat_store.get_conversation(conversation, account)["messages"][0]["content"],
                                 question)

    def test_explicit_memory_lookup_and_reasoning_only_reply_show_saved_evidence(self):
        from hearth.storage import chat_store

        fact = "Project Juniper uses the silver lantern codeword."
        chat_store.ensure_conversation("old-lookup", "u", None, fact)
        chat_store.add_message("old-lookup", "user", fact)
        cases = (
            ("What codeword did I save for Project Juniper?", False),
            ("Which codeword belongs to Project Juniper?", True),
        )
        for index, (question, uses_model) in enumerate(cases):
            with self.subTest(uses_model=uses_model), \
                 patch.object(app, "_recall_memory", self.recall_memory), \
                 patch.object(app, "_embed_rag_texts", side_effect=app.lemonade.LemonadeError("down")), \
                 patch.object(app.lms, "chat_stream", return_value=iter([
                     'data: {"choices":[{"delta":{"reasoning_content":"Thinking"},"finish_reason":"length"}]}',
                     "data: [DONE]",
                 ])) as model:
                conversation = f"lookup-fallback-{index}"
                with self.client.post(
                    "/api/chat", headers={"X-CSRF-Token": "test-csrf"},
                    json={"model": "test-model", "conversation_id": conversation,
                          "messages": [{"role": "user", "content": question}]},
                ) as response:
                    self.assertEqual(response.status_code, 200)
                    streamed = response.get_data(as_text=True)
                    self.assertLess(streamed.index(fact), streamed.index("data: [DONE]"))
                self.assertEqual(model.called, uses_model)
                self.assertIn(fact, chat_store.get_conversation(conversation, "u")["messages"][-1]["content"])


if __name__ == "__main__":
    unittest.main()
