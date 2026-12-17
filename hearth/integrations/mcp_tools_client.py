"""Bridges Hearth's own (synchronous, threaded) chat worker to the MCP servers configured
for OpenCode (~/.config/opencode/opencode.jsonc) -- Playwright browser automation and the
persistent Python REPL -- so the same tools are available from Hearth's own chat UI, not
just OpenCode.

The `mcp` client SDK is async-only; the webui-chat worker in app.py is a plain background
thread, not asyncio. Rather than threading asyncio through the whole chat pipeline, this
module owns one persistent event loop in a dedicated background thread (started once, lives
for the app's lifetime) and exposes plain synchronous functions that hop onto that loop via
asyncio.run_coroutine_threadsafe() and block for the result -- the same bridging pattern
used anywhere a sync codebase needs to call a handful of async operations without going
async everywhere.

Each MCP server is started once (persistent subprocess, same one OpenCode would otherwise
launch itself) and kept alive for the app's lifetime, not spawned fresh per tool call --
matters most for python-repl, whose entire point is a persistent namespace across calls.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import threading
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import get_default_environment, stdio_client
import playwright

from hearth.storage import browse_history_store

# Same commands as ~/.config/opencode/opencode.jsonc's "mcp" block -- keep these in sync
# if that config ever changes (e.g. a different venv path after a reinstall).
#
# playwright-mcp needs DISPLAY explicitly: stdio_client's default env (when `env` is
# left unset) is a deliberately restricted safe-variables allowlist that does NOT
# include DISPLAY - reasonable as a general MCP security default, wrong for a tool that
# launches a real (non-headless) browser window. Confirmed live: without this, Chromium
# fails with "Missing X server or $DISPLAY" even though this process's own environment
# has DISPLAY set correctly - the subprocess just never receives it. Hardcoded to this
# machine's VNC display since that's the only display this single-user setup has.
def _node_bin() -> str:
    override = os.environ.get("HEARTH_NODE_BIN")
    if override:
        return override
    bundled = Path.home() / ".local/share/hearth/node/bin/node"
    if bundled.is_file():
        return str(bundled)
    return shutil.which("node") or str(bundled)


def _chromium_path() -> str:
    override = os.environ.get("HEARTH_CHROMIUM_PATH")
    if override:
        return override
    manifest = Path(playwright.__file__).parent / "driver/package/browsers.json"
    browsers = json.loads(manifest.read_text())["browsers"]
    revision = next(b["revision"] for b in browsers if b["name"] == "chromium")
    default_cache = (
        Path.home() / "Library/Caches/ms-playwright"
        if sys.platform == "darwin"
        else Path.home() / ".cache/ms-playwright"
    )
    cache = Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH", str(default_cache)))
    root = cache / f"chromium-{revision}"
    if sys.platform == "darwin":
        for rel in (
            "chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing",
            "chrome-mac/Chromium.app/Contents/MacOS/Chromium",
        ):
            cand = root / rel
            if cand.is_file():
                return str(cand)
    return str(root / "chrome-linux64/chrome")


_SERVERS = {
    "playwright": StdioServerParameters(
        command=_node_bin(),
        args=[str(Path.home() / ".local/share/hearth/mcp/node_modules/@playwright/mcp/cli.js"), "--headless", "--browser", "chromium", "--executable-path", _chromium_path()],
        env={**get_default_environment(), "DISPLAY": os.environ.get("DISPLAY", ":2")},
    ),
    "python_repl": StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).resolve().parents[2] / "tools/python_repl_mcp.py")],
    ),
}

_loop: asyncio.AbstractEventLoop | None = None
_loop_thread: threading.Thread | None = None
_sessions: dict[str, ClientSession] = {}
_openai_tools_cache: list[dict] | None = None
_init_lock = threading.Lock()

# Keep Hearth chat's fixed tool overhead small enough for local 8K models. These
# cover ordinary browser navigation, inspection, waiting, and form interaction;
# advanced automation tools remain available to OpenCode through its own config.
_CHAT_TOOL_NAMES = {
    "browser_navigate", "navigate",
    "browser_navigate_back", "navigate_back",
    "browser_tabs", "browse_tabs", "browser_snapshot", "browse_tab",
    "browser_find", "find", "browser_wait_for", "wait_for",
    # Form interaction is exercised through the same inspect-after-action path the
    # other playwright actions use (see _browser_action_and_inspect), so these stay in
    # chat rather than being OpenCode-only.
    "browser_click", "click", "browser_type", "type", "browser_fill_form", "fill_form",
    "execute_python",
}
_BROWSER_INTENT_RE = re.compile(
    r"\b(?:navigate to|go to|browse|inspect|click|fill|interact with)\b"
    r"|\b(?:open|visit|read)\s+(?:the\s+)?(?:page|website|site|link|url|tab)\b"
    r"|\b(?:web ?page|website|browser tab|this link|this url|playwright|mcp tools?)\b",
    re.IGNORECASE,
)
_LIVE_LOOKUP_RE = re.compile(
    r"\b(?:wait(?:ing)?\s+times?|availability|open(?:ing)?\s+hours?|"
    r"appointments?|reservations?|queue|in stock|stock levels?)\b",
    re.IGNORECASE,
)
_BROWSER_INTERACTION_RE = re.compile(
    r"\b(?:click|fill|type|select|submit|interact with)\b", re.IGNORECASE,
)
_PYTHON_INTENT_RE = re.compile(
    r"\b(?:python|execute code|run code|run a script|analyze this (?:file|csv|dataset)|"
    r"process this (?:file|csv|dataset))\b",
    re.IGNORECASE,
)
CHAT_TOOL_RESULT_LIMIT = 1400
CHAT_BROWSER_INSPECTION_LIMIT = 6000
DUCKDUCKGO_BASE_URL = "https://duckduckgo.com/"

_RESEARCH_BROWSER_TOOL_NAMES = {
    "browser_navigate", "navigate",
    "browser_navigate_back", "navigate_back",
    "browser_tabs", "browse_tabs", "browser_snapshot", "browse_tab",
    "browser_find", "find", "browser_wait_for", "wait_for",
    "browser_click", "click", "browser_type", "type",
    "browser_fill_form", "fill_form",
}
_PLAYWRIGHT_NAV_TOOLS = {"navigate", "browser_navigate", "browser_open", "go", "open"}
_GOOGLE_SEARCH_HOST_RE = re.compile(r"^(?:(?:www|m|encrypted)\.)?google\.[a-z.]+$", re.IGNORECASE)
_YANDEX_SEARCH_HOST_RE = re.compile(r"^(?:www\.)?yandex\.[a-z.]+$", re.IGNORECASE)
_SEARCH_QUERY_PARAMS = ("q", "p", "query", "text", "wd", "s", "k")


def duckduckgo_search_url(query: str | None) -> str:
    """Return a DuckDuckGo search URL for Playwright browsing."""
    cleaned = (query or "").strip()
    if not cleaned:
        return DUCKDUCKGO_BASE_URL
    return f"{DUCKDUCKGO_BASE_URL}?{urlencode({'q': cleaned})}"


def enforce_duckduckgo_search_url(url: str) -> tuple[str, str | None]:
    """Rewrite non-DuckDuckGo search engine URLs to DuckDuckGo for Playwright."""
    if not isinstance(url, str) or not url.strip():
        return url, None
    raw = url.strip()
    try:
        parsed = urlparse(raw)
    except ValueError:
        return raw, None
    if parsed.scheme not in ("http", "https"):
        return raw, None
    host = (parsed.hostname or "").lower()
    path = (parsed.path or "").lower()
    if not host or host == "duckduckgo.com" or host.endswith(".duckduckgo.com"):
        return raw, None

    is_other_search = (
        (_GOOGLE_SEARCH_HOST_RE.match(host) and path in {"", "/", "/search", "/webhp", "/m", "/news"})
        or (host in {"bing.com", "www.bing.com", "cn.bing.com"}
            and path in {"", "/", "/search", "/news/search", "/videos/search", "/images/search", "/shop"})
        or (host == "search.live.com"
            or (host in {"live.com", "www.live.com"} and path in {"", "/", "/results.aspx", "/results", "/search"}))
        or (host == "search.yahoo.com" or host.endswith(".search.yahoo.com"))
        or (_YANDEX_SEARCH_HOST_RE.match(host) and (path in {"", "/", "/search"} or path.startswith("/search/")))
        or (host in {"baidu.com", "www.baidu.com"} and path in {"", "/", "/s"})
        or host == "search.brave.com"
        or host in {"startpage.com", "www.startpage.com"}
        or (host in {"ecosia.org", "www.ecosia.org"} and path in {"", "/", "/search"})
        or (host in {"ask.com", "www.ask.com"} and path in {"", "/", "/web"})
        or host in {"qwant.com", "www.qwant.com"}
        or host == "search.aol.com"
    )
    if not is_other_search:
        return raw, None

    params = parse_qs(parsed.query, keep_blank_values=False)
    extracted_query = ""
    for key in _SEARCH_QUERY_PARAMS:
        values = params.get(key)
        if values and values[0].strip():
            extracted_query = values[0].strip()
            break
    rewritten = duckduckgo_search_url(extracted_query)
    notice = f"Hearth uses DuckDuckGo for Playwright searches; routed {host} to {rewritten}."
    return rewritten, notice


def select_research_browser_tools(tools: list[dict]) -> list[dict]:
    """Return safe Playwright browser tools directly without regex pre-gating."""
    selected = []
    for tool in tools or []:
        name = (tool.get("function") or {}).get("name", "")
        if not name.startswith("playwright__"):
            continue
        short_name = name.split("__", 1)[-1]
        if short_name in _RESEARCH_BROWSER_TOOL_NAMES:
            selected.append(tool)
    return selected


def chat_tool_mode(user_text: str | None, *, research_fallback: bool = False) -> str | None:
    """Select MCP tools only when a user turn explicitly needs them."""
    text = user_text or ""
    modes = []
    if (research_fallback or "http://" in text.lower() or "https://" in text.lower()
            or _BROWSER_INTENT_RE.search(text) or _LIVE_LOOKUP_RE.search(text)):
        modes.append("browser")
    if _PYTHON_INTENT_RE.search(text):
        modes.append("python")
    return "+".join(modes) if modes else None


def select_chat_tools(tools: list[dict], user_text: str | None = None, *,
                      web_evidence_ready: bool = False, research_fallback: bool = False) -> list[dict]:
    """Return only the small MCP tool subset relevant to this Hearth chat turn."""
    mode = chat_tool_mode(user_text, research_fallback=research_fallback)
    if not mode:
        return []
    selected_names = set()
    needs_interaction = _BROWSER_INTERACTION_RE.search(user_text or "")
    if "browser" in mode and (not web_evidence_ready or needs_interaction):
        # Navigation and a rendered-page snapshot cover inspection. Include form
        # controls only when the user explicitly asks to interact with the page.
        selected_names.update({
            "browser_navigate", "navigate", "browser_snapshot", "browse_tab",
            "browser_find", "find", "browser_wait_for", "wait_for",
        })
        if needs_interaction:
            selected_names.update({
                "browser_navigate_back", "navigate_back", "browser_tabs", "browse_tabs",
                "browser_click", "click", "browser_type", "type",
                "browser_fill_form", "fill_form",
            })
    if "python" in mode:
        selected_names.add("execute_python")
    selected = [
        tool for tool in tools
        if (tool.get("function") or {}).get("name", "").split("__", 1)[-1]
        in selected_names & _CHAT_TOOL_NAMES
    ]
    return selected


def compact_chat_tool_result(result: str, limit: int = CHAT_TOOL_RESULT_LIMIT) -> str:
    """Bound browser output retained in the model context without losing both ends."""
    if len(result) <= limit:
        return result
    marker = "\n[… middle of browser result omitted to fit model context …]\n"
    remaining = max(0, limit - len(marker))
    head = (remaining * 3) // 4
    return result[:head] + marker + result[-(remaining - head):]


def _run_loop_forever(ready: threading.Event) -> None:
    """Create and run the event loop in its owning thread.

    Python 3.14 no longer reliably wakes a loop that was constructed in one
    thread and then run in another. That left every MCP lifecycle coroutine
    queued forever, so Playwright and the Python REPL both hit the 30-second
    startup timeout. Constructing the loop here also follows asyncio's thread
    ownership contract.
    """
    global _loop
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    _loop = loop

    # Keep a short timer pending so cross-thread submissions are observed even on
    # Python/platform combinations where the selector's self-pipe wakeup is missed.
    # Without a pending timer run_forever() can remain blocked indefinitely despite
    # run_coroutine_threadsafe() having queued work.
    def wake_tick() -> None:
        loop.call_later(0.05, wake_tick)

    loop.call_later(0.05, wake_tick)
    ready.set()
    try:
        loop.run_forever()
    finally:
        pending = asyncio.all_tasks(loop)
        for task in pending:
            task.cancel()
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.run_until_complete(loop.shutdown_default_executor())
        loop.close()
        asyncio.set_event_loop(None)


async def _server_lifecycle(server_name: str, params: StdioServerParameters, ready: threading.Event, tools_out: list) -> None:
    """Owns one MCP server's whole lifetime in a single task, exactly as anyio's
    structured concurrency requires (stdio_client's context manager uses task-group-based
    cancel scopes that must be entered and exited by the same task - a first attempt at
    this that did `await stdio_cm.__aenter__()` and never exited, from what became a
    *different* task once the setup coroutine returned, hit exactly that: "Attempted to
    exit cancel scope in a different task than it was entered in"). This coroutine instead
    stays alive for the app's whole lifetime, blocking on `_forever` after setup - the
    `async with` blocks below only ever get entered and exited by this one task, which
    never actually exits until the app process does."""
    try:
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                listed = await session.list_tools()
                _sessions[server_name] = session
                for tool in listed.tools:
                    tools_out.append({
                        "type": "function",
                        "function": {
                            # Qualified with the server name so call_tool() below knows
                            # which session owns it - OpenAI's tools array is flat, MCP's isn't.
                            "name": f"{server_name}__{tool.name}",
                            "description": tool.description or "",
                            "parameters": tool.inputSchema or {"type": "object", "properties": {}},
                        },
                    })
                ready.set()
                await asyncio.Event().wait()  # block forever - keeps the context open
    except Exception as exc:
        print(f"[mcp_tools_client] '{server_name}' failed: {exc}", flush=True)
        ready.set()  # unblock the waiting thread either way, just with no tools added


def _connect_all_sync(loop: asyncio.AbstractEventLoop) -> list[dict]:
    """Starts every configured MCP server's lifecycle task (each running forever on
    `loop`) and waits, from this thread, for each to finish its setup - a plain
    threading.Event is safe to .set() from the loop's own thread since it isn't an
    asyncio primitive, unlike asyncio.Event which only works within one loop."""
    tools: list[dict] = []
    for server_name, params in _SERVERS.items():
        ready = threading.Event()
        asyncio.run_coroutine_threadsafe(_server_lifecycle(server_name, params, ready, tools), loop)
        if not ready.wait(timeout=30):
            print(f"[mcp_tools_client] '{server_name}' timed out starting up.", flush=True)
    return tools


def ensure_started() -> list[dict]:
    """Idempotent: starts the background loop and connects to every MCP server on first
    call, returns the cached OpenAI-format tool list on every call after that. Safe to
    call from any thread, any number of times - callers don't need to know whether this
    is the first call."""
    global _loop, _loop_thread, _openai_tools_cache
    with _init_lock:
        if _openai_tools_cache is not None:
            return _openai_tools_cache
        loop_ready = threading.Event()
        _loop_thread = threading.Thread(target=_run_loop_forever, args=(loop_ready,), daemon=True)
        _loop_thread.start()
        if not loop_ready.wait(timeout=5) or _loop is None:
            raise RuntimeError("MCP event loop failed to start")
        _openai_tools_cache = _connect_all_sync(_loop)
        return _openai_tools_cache


def available() -> bool:
    """True if at least one MCP server actually started - callers should skip offering
    tools entirely rather than advertise an empty list (some backends treat an empty
    `tools: []` array differently from omitting the field altogether)."""
    return bool(ensure_started())


async def _call(server_name: str, tool_name: str, arguments: dict) -> str:
    session = _sessions.get(server_name)
    if session is None:
        return f"Error: MCP server '{server_name}' is not connected."
    result = await session.call_tool(tool_name, arguments)
    parts = []
    for block in result.content:
        if block.type == "text":
            parts.append(block.text)
        elif block.type == "image":
            parts.append(f"[image result, {len(block.data)} base64 chars - not shown as text]")
        else:
            parts.append(f"[unsupported content type: {block.type}]")
    text = "\n".join(parts) if parts else "(tool returned no content)"
    if result.isError:
        return f"Tool error: {text}"
    return text


_BLOCKED_PAGE_RE = re.compile(
    r"\b(?:404|not found|403|forbidden|401|unauthorized|access denied|permission denied|"
    r"418|captcha|verify you are human|bots use duckduckgo|anomaly-modal)\b",
    re.I,
)


def _blocked_page_notice(snapshot: str) -> str | None:
    """Detect an error/auth page so the model skips it instead of treating it as evidence."""
    head = (snapshot or "")[:800]
    if _BLOCKED_PAGE_RE.search(head):
        return "Page validation: unavailable, not found, or access denied — skip this result and try the next one."
    return None


async def _inspect_open_tabs() -> str:
    """Wait for pages/popups, then select and snapshot every open browser tab."""
    wait_result = await _call("playwright", "browser_wait_for", {"time": 2})
    tabs = await _call("playwright", "browser_tabs", {"action": "list"})
    if tabs.startswith(("Error:", "Tool error:")):
        return f"Page settling wait: {wait_result}\nCould not list open pages: {tabs}"
    tab_lines = [line for line in tabs.splitlines() if re.match(r"\s*-\s*\d+:", line)]
    if not tab_lines:
        snapshot = await _call("playwright", "browser_snapshot", {"depth": 4})
        notice = _blocked_page_notice(snapshot)
        return (f"Open-page inspection (current page):\n{notice}" if notice
                else f"Open-page inspection (current page):\n{snapshot}")

    sections = ["Open pages discovered (including popup tabs):", tabs]
    for line in tab_lines:
        match = re.match(r"\s*-\s*(\d+):", line)
        if not match:
            continue
        index = int(match.group(1))
        selected = await _call("playwright", "browser_tabs", {"action": "select", "index": index})
        if selected.startswith(("Error:", "Tool error:")):
            sections.append(f"\n{line}\nCould not select tab {index}: {selected}")
            continue
        page_wait = await _call("playwright", "browser_wait_for", {"time": 2})
        snapshot = await _call("playwright", "browser_snapshot", {"depth": 4})
        notice = _blocked_page_notice(snapshot)
        if notice:
            sections.append(f"\n{line}\nPage settled: {page_wait}\n{notice}")
            continue
        if len(snapshot) > 850:
            snapshot = snapshot[:620] + "\n[… page snapshot shortened …]\n" + snapshot[-190:]
        sections.append(f"\n{line}\nPage settled: {page_wait}\nPage snapshot:\n{snapshot}")
    return "\n".join(sections)


async def _browser_action_and_inspect(tool_name: str, arguments: dict) -> str:
    """Run a page-changing action, settle, and inspect all tabs including popups."""
    action = await _call("playwright", tool_name, arguments)
    if action.startswith(("Error:", "Tool error:")):
        return action
    inspection = await _inspect_open_tabs()
    if inspection.startswith(("Error:", "Tool error:")):
        return f"{action}\nPage inspection failed: {inspection}"
    return (f"{action}\n\nPage-load confirmation: waited after the action and inspected "
            "every open tab, including popups.\n\n" + inspection)


def call_tool(qualified_name: str, arguments: dict | str) -> str:
    """Synchronous, thread-safe. `qualified_name` is "server__toolname" as produced by
    ensure_started()'s tool list. `arguments` may be a dict or a JSON string (chat
    completion tool_calls arrive as a JSON-encoded string in every backend this app
    talks to, so accepting either saves every caller from repeating the same json.loads).
    """
    ensure_started()
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError as exc:
            return f"Error: tool arguments were not valid JSON: {exc}"
    if "__" not in qualified_name:
        return f"Error: unknown tool '{qualified_name}' (missing server prefix)."
    server_name, tool_name = qualified_name.split("__", 1)
    redirect_notice = None
    if (
        server_name == "playwright"
        and tool_name in _PLAYWRIGHT_NAV_TOOLS
        and isinstance(arguments, dict)
        and isinstance(arguments.get("url"), str)
    ):
        rewritten_url, redirect_notice = enforce_duckduckgo_search_url(arguments["url"])
        if redirect_notice:
            arguments = {**arguments, "url": rewritten_url}
    assert _loop is not None
    if server_name == "playwright" and tool_name in {
            "browser_navigate", "browser_navigate_back", "browser_click", "browser_type",
            "browser_fill_form", "browser_select_option", "browser_wait_for", "browser_tabs"}:
        operation = _browser_action_and_inspect(tool_name, arguments)
    else:
        operation = _call(server_name, tool_name, arguments)
    future = asyncio.run_coroutine_threadsafe(operation, _loop)
    try:
        result = future.result(timeout=120)
        # Browser actions initiated by a model bypass page_scraper.fetch_pages(), the
        # normal history choke point. Record explicit MCP navigations here so online
        # history remains complete whether research was server-driven or tool-driven.
        if server_name == "playwright" and tool_name in _PLAYWRIGHT_NAV_TOOLS:
            url = arguments.get("url") if isinstance(arguments, dict) else None
            if not isinstance(url, str):
                url = next((line.strip() for line in result.splitlines()
                            if "http://" in line or "https://" in line), None)
                if url:
                    match = re.search(r"https?://[^\s\])>]+", url)
                    url = match.group(0).rstrip(".,;:") if match else None
            if isinstance(url, str) and url.startswith(("http://", "https://")):
                failed = result.startswith(("Error:", "Tool error:"))
                browse_history_store.add_visit(
                    url=url,
                    title="Playwright MCP navigation",
                    query="Agent browser navigation",
                    source="playwright-mcp",
                    ok=not failed,
                )
        if redirect_notice:
            return f"{redirect_notice}\n\n{result}"
        return result
    except Exception as exc:
        if server_name == "playwright" and tool_name in _PLAYWRIGHT_NAV_TOOLS:
            url = arguments.get("url") if isinstance(arguments, dict) else None
            if isinstance(url, str) and url.startswith(("http://", "https://")):
                browse_history_store.add_visit(
                    url=url,
                    title="Playwright MCP navigation",
                    query=url,
                    source="playwright-mcp",
                    ok=False,
                )
        return f"Error calling tool '{qualified_name}': {exc}"
