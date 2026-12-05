import asyncio
import threading
import unittest
from unittest.mock import AsyncMock, Mock, patch

from hearth.integrations import mcp_tools_client


class MCPEventLoopTests(unittest.TestCase):
    def test_chat_tool_subset_keeps_browser_workflow_and_drops_advanced_tools(self):
        names = ["browser_navigate", "browser_snapshot", "browser_find", "browser_wait_for",
                 "browser_click", "browser_type", "browser_fill_form", "browser_tabs",
                 "browser_run_code_unsafe", "browser_take_screenshot", "execute_python"]
        tools = [{"type": "function", "function": {"name": "playwright__" + name}}
                 for name in names]
        selected = mcp_tools_client.select_chat_tools(tools, "Click the button and run Python")
        selected_names = [tool["function"]["name"] for tool in selected]
        self.assertIn("playwright__browser_navigate", selected_names)
        self.assertIn("playwright__browser_snapshot", selected_names)
        self.assertIn("playwright__browser_find", selected_names)
        self.assertIn("playwright__browser_click", selected_names)
        self.assertIn("playwright__execute_python", selected_names)
        self.assertNotIn("playwright__browser_run_code_unsafe", selected_names)
        self.assertNotIn("playwright__browser_take_screenshot", selected_names)

    def test_blocked_page_snapshot_is_flagged_for_skip(self):
        self.assertIsNotNone(mcp_tools_client._blocked_page_notice("403 Forbidden"))
        self.assertIsNotNone(mcp_tools_client._blocked_page_notice("Page not found"))
        self.assertIsNone(mcp_tools_client._blocked_page_notice("Article about HTTP status codes"))

    def test_large_browser_result_is_bounded_with_beginning_and_end_preserved(self):
        result = "START" + ("x" * 5000) + "END"
        compacted = mcp_tools_client.compact_chat_tool_result(result)
        self.assertLessEqual(len(compacted), mcp_tools_client.CHAT_TOOL_RESULT_LIMIT)
        self.assertTrue(compacted.startswith("START"))
        self.assertTrue(compacted.endswith("END"))
        self.assertIn("omitted to fit model context", compacted)


class PlaywrightNavigationTests(unittest.IsolatedAsyncioTestCase):
    async def test_navigation_inspects_every_tab_including_popup(self):
        with patch.object(mcp_tools_client, "_call", new_callable=AsyncMock) as call:
            call.side_effect = [
                "Navigated to https://example.com", "Waited 2 seconds",
                "- 0: (current) [Example](https://example.com)\n- 1: [Popup](https://example.com/popup)",
                "Selected tab 0", "Waited 2 seconds", "- heading \\\"Example Domain\\\"",
                "Selected tab 1", "Waited 2 seconds", "- heading \\\"Popup content\\\"",
            ]
            result = await mcp_tools_client._browser_action_and_inspect(
                "browser_navigate", {"url": "https://example.com"})
        self.assertIn("Page-load confirmation", result)
        self.assertIn("Example Domain", result)
        self.assertIn("Popup", result)
        self.assertIn("Popup content", result)
        self.assertEqual(call.await_args_list[0].args,
                         ("playwright", "browser_navigate", {"url": "https://example.com"}))
        self.assertEqual(call.await_args_list[1].args,
                         ("playwright", "browser_wait_for", {"time": 2}))
        self.assertEqual(call.await_args_list[2].args,
                         ("playwright", "browser_tabs", {"action": "list"}))
        self.assertEqual(call.await_args_list[3].args,
                         ("playwright", "browser_tabs", {"action": "select", "index": 0}))
        self.assertEqual(call.await_args_list[6].args,
                         ("playwright", "browser_tabs", {"action": "select", "index": 1}))

    async def test_navigation_error_does_not_claim_page_load_confirmation(self):
        with patch.object(mcp_tools_client, "_call", new_callable=AsyncMock,
                          return_value="Tool error: navigation timed out") as call:
            result = await mcp_tools_client._browser_action_and_inspect(
                "browser_navigate", {"url": "https://example.com"})
        self.assertIn("navigation timed out", result)
        self.assertNotIn("Page-load confirmation", result)
        call.assert_awaited_once()

    def test_background_loop_runs_submitted_coroutines(self):
        original_loop = mcp_tools_client._loop
        ready = threading.Event()
        thread = threading.Thread(
            target=mcp_tools_client._run_loop_forever,
            args=(ready,),
            daemon=True,
        )
        try:
            thread.start()
            self.assertTrue(ready.wait(2))
            loop = mcp_tools_client._loop
            self.assertIsNotNone(loop)

            async def probe():
                return "running"

            future = asyncio.run_coroutine_threadsafe(probe(), loop)
            self.assertEqual(future.result(timeout=2), "running")
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
            self.assertTrue(loop.is_closed())
        finally:
            loop = mcp_tools_client._loop
            if loop is not None and not loop.is_closed():
                loop.call_soon_threadsafe(loop.stop)
                thread.join(timeout=2)
            mcp_tools_client._loop = original_loop

    @patch.object(mcp_tools_client.browse_history_store, "add_visit")
    @patch.object(mcp_tools_client.asyncio, "run_coroutine_threadsafe")
    @patch.object(mcp_tools_client, "ensure_started")
    def test_playwright_navigation_is_recorded(self, _started, submit, add_visit):
        original_loop = mcp_tools_client._loop
        self.addCleanup(setattr, mcp_tools_client, '_loop', original_loop)
        mcp_tools_client._loop = Mock()
        future = Mock()
        future.result.return_value = "Navigated to https://example.com"
        submit.return_value = future

        result = mcp_tools_client.call_tool(
            "playwright__navigate", {"url": "https://example.com"}
        )
        submit.call_args.args[0].close()

        self.assertIn("Navigated", result)
        add_visit.assert_called_once_with(
            url="https://example.com",
            title="Playwright MCP navigation",
            query="Agent browser navigation",
            source="playwright-mcp",
            ok=True,
        )

    @patch.object(mcp_tools_client.browse_history_store, "add_visit")
    @patch.object(mcp_tools_client.asyncio, "run_coroutine_threadsafe")
    @patch.object(mcp_tools_client, "ensure_started")
    def test_open_alias_logs_redirected_url_from_tool_result(self, _started, submit, add_visit):
        original_loop = mcp_tools_client._loop
        self.addCleanup(setattr, mcp_tools_client, '_loop', original_loop)
        mcp_tools_client._loop = Mock()
        future = Mock()
        future.result.return_value = "Opened https://example.org/final"
        submit.return_value = future

        mcp_tools_client.call_tool("playwright__open", {"url": "https://example.org/start"})
        submit.call_args.args[0].close()

        add_visit.assert_called_once_with(
            url="https://example.org/start", title="Playwright MCP navigation",
            query="Agent browser navigation", source="playwright-mcp", ok=True,
        )

    def test_enforce_duckduckgo_rewrites_other_search_engines_and_preserves_normal_urls(self):
        rewritten_cases = [
            ("https://www.google.com/search?q=madison+weather", "https://duckduckgo.com/?q=madison+weather"),
            ("https://google.co.uk/search?q=green+tea", "https://duckduckgo.com/?q=green+tea"),
            ("https://www.google.com/", "https://duckduckgo.com/"),
            ("https://www.bing.com/search?q=linux+kernel", "https://duckduckgo.com/?q=linux+kernel"),
            ("https://search.live.com/results.aspx?q=public+library", "https://duckduckgo.com/?q=public+library"),
            ("https://www.live.com/", "https://duckduckgo.com/"),
            ("https://search.yahoo.com/search?p=python+docs", "https://duckduckgo.com/?q=python+docs"),
            ("https://yandex.com/search/?text=rust+lang", "https://duckduckgo.com/?q=rust+lang"),
            ("https://search.brave.com/search?q=hearth+webui", "https://duckduckgo.com/?q=hearth+webui"),
        ]
        for raw, expected in rewritten_cases:
            with self.subTest(raw=raw):
                rewritten, notice = mcp_tools_client.enforce_duckduckgo_search_url(raw)
                self.assertEqual(rewritten, expected)
                self.assertIsNotNone(notice)
                self.assertIn("DuckDuckGo", notice)

        untouched_cases = [
            "https://duckduckgo.com/?q=already+ddg",
            "https://docs.google.com/document/d/abc123",
            "https://maps.google.com/?q=Madison",
            "https://example.com/search?q=site-search",
        ]
        for raw in untouched_cases:
            with self.subTest(untouched=raw):
                rewritten, notice = mcp_tools_client.enforce_duckduckgo_search_url(raw)
                self.assertEqual(rewritten, raw)
                self.assertIsNone(notice)

    @patch.object(mcp_tools_client.browse_history_store, "add_visit")
    @patch.object(mcp_tools_client.asyncio, "run_coroutine_threadsafe")
    @patch.object(mcp_tools_client, "ensure_started")
    def test_call_tool_rewrites_google_and_live_navigation_to_duckduckgo(self, _started, submit, add_visit):
        original_loop = mcp_tools_client._loop
        self.addCleanup(setattr, mcp_tools_client, "_loop", original_loop)
        mcp_tools_client._loop = Mock()
        future = Mock()
        future.result.return_value = "Navigated to https://duckduckgo.com/?q=local+library"
        submit.return_value = future

        result = mcp_tools_client.call_tool(
            "playwright__browser_navigate", {"url": "https://www.google.com/search?q=local+library"}
        )
        submit.call_args.args[0].close()

        self.assertIn("DuckDuckGo", result)
        self.assertIn("https://duckduckgo.com/?q=local+library", result)
        add_visit.assert_called_once_with(
            url="https://duckduckgo.com/?q=local+library",
            title="Playwright MCP navigation",
            query="Agent browser navigation",
            source="playwright-mcp",
            ok=True,
        )

    def test_select_research_browser_tools_excludes_python_and_unsafe_tools(self):
        names = [
            "playwright__browser_navigate",
            "playwright__browser_snapshot",
            "playwright__browser_click",
            "playwright__browser_run_code_unsafe",
            "python_repl__execute_python",
        ]
        tools = [{"type": "function", "function": {"name": name}} for name in names]
        selected_names = [
            tool["function"]["name"]
            for tool in mcp_tools_client.select_research_browser_tools(tools)
        ]
        self.assertEqual(
            selected_names,
            ["playwright__browser_navigate", "playwright__browser_snapshot", "playwright__browser_click"],
        )


if __name__ == "__main__":
    unittest.main()
