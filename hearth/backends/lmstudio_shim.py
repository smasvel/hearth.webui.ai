"""Tiny reverse-proxy shim between Caddy's :8443 LAN endpoint and LM Studio's own server
(127.0.0.1:1234) — reports live streaming activity into the metrics page's live-activity feed,
the same way lemonade_guard_shim.py/flm_tool_shim.py do for Lemonade/FastFlowLM traffic.

Real gap this closes (2026-08-23): api_metrics_live()'s own docstring in app.py documents that
LM Studio/vLLM/KoboldCPP LAN traffic "still can't appear here — no shim sits inline for those,
so nothing on this app's side ever sees their streaming bodies." Requests DID already land
correctly in the historical Recent Requests table via caddy_metrics.py tailing Caddy's access
log — that only records after the fact, from the log line written once the response completes.
This shim adds the missing real-time half for LM Studio specifically, by actually sitting
inline for every request instead of tailing a log after the fact.

Tool requests also normalize textual tool calls and repair supported argument encoding
errors. Ordinary text streams live; possible textual tool-call markup and structured
tool-call fragments stay buffered until validation completes. No NPU eviction occurs.

Runs as its own systemd --user unit (lmstudio-shim.service) on 127.0.0.1:13307. Caddy's :8443
block points its `reverse_proxy` here instead of LM Studio's raw 1234 so LAN clients get live
reporting; this app's own lmstudio_client.py talks to LM Studio directly on 1234 and is
unaffected either way — same relationship fastflowlm_client.py has with flm_tool_shim.py.
"""
from __future__ import annotations

import json
import queue
import re
import threading
import time

import requests
from hearth.backends import lmstudio_client as lms
from hearth.core import model_stream_cancel
from hearth.core import resource_guard
from hearth.models import model_test_profiles
from hearth.backends import lmstudio_thinking
from hearth.agents import agent_request_policy
from hearth.compat import question_tool_compat
from hearth.compat import exact_file_content
from hearth.compat import tool_argument_json
from hearth.compat import tool_name_contract
from hearth.compat import exact_tool_contract
from hearth.backends.flm_tool_shim import (
    _live_content_event, _remove_streamed_content_prefix, _repair_textual_tool_calls,
    _repair_streamed_textual_tool_calls, _streamable_text_prefix,
)
from flask import Flask, Response, request

from hearth.core import live_report
from hearth.core import advice_disclaimer

LMSTUDIO_BASE = "http://127.0.0.1:1234"
LISTEN_PORT = 13307

app = Flask(__name__)

_load_lock = threading.Lock()

# Tool-call streams are buffered until repair finishes, so clients would otherwise see
# no bytes for the whole generation. An SSE comment keeps their idle timer from firing.
SSE_KEEPALIVE_SECONDS = 3
_KEEPALIVE = b": keepalive\n\n"
_UPSTREAM_DONE = object()


def _upstream_lines_with_keepalive(upstream, interval=None):
    """Yield upstream SSE lines, or None whenever `interval` seconds pass without one."""
    interval = SSE_KEEPALIVE_SECONDS if interval is None else interval
    pending = queue.Queue()

    def pump():
        try:
            for raw in upstream.iter_lines(chunk_size=1):
                pending.put(raw)
        except BaseException as exc:
            pending.put(exc)
        finally:
            pending.put(_UPSTREAM_DONE)

    threading.Thread(target=pump, daemon=True).start()
    while True:
        try:
            item = pending.get(timeout=interval)
        except queue.Empty:
            yield None
            continue
        if item is _UPSTREAM_DONE:
            return
        if isinstance(item, BaseException):
            raise item
        yield item


def _ensure_model_loaded(model: str) -> None:
    """Load an unloaded chat model with hearth's saved context before forwarding.

    LM Studio's own just-in-time load uses its stock 8192 window, ignoring both the
    model's native maximum and the context Hearth advertises to OpenCode. After an
    idle-TTL unload, that silently turned a advertised-65536 model into an 8192 one:
    every larger request failed with exceed_context_size_error and compaction could
    not dig the session out (live incident 2026-11-30). Loading here keeps the load
    under hearth's control, so the advertised window is the window actually served.
    Mirrors app.py's Load action: one reasoning model at a time, memory guard, and
    retries for transient engine failures. Fail-soft when LM Studio is unreachable —
    the forwarded request then surfaces the real upstream error with its detail.
    """
    def _needs_reload(entry: dict) -> tuple[bool, int]:
        desired = lms.load_context_for(model)
        max_ctx = entry.get("max_context_length")
        if isinstance(max_ctx, int) and not isinstance(max_ctx, bool) and max_ctx >= 512:
            desired = min(desired, max_ctx)
        if entry.get("state") != "loaded":
            return True, desired
        loaded_ctx = entry.get("loaded_context_length")
        if isinstance(loaded_ctx, int) and not isinstance(loaded_ctx, bool) and loaded_ctx > 0 and loaded_ctx < desired:
            return True, desired
        return False, desired

    try:
        models = lms.list_models()
    except lms.LMStudioError:
        return
    entry = next((m for m in models if m.get("id") == model), None)
    if entry is None:
        return
    if entry.get("state") == "loaded" and not isinstance(entry.get("loaded_context_length"), int):
        return
    needs_load, _ = _needs_reload(entry)
    if not needs_load:
        return
    with _load_lock:
        # Re-check under the lock: a concurrent request may have loaded it already.
        try:
            models = lms.list_models()
        except lms.LMStudioError:
            return
        entry = next((m for m in models if m.get("id") == model), None)
        if entry is None:
            return
        needs_load, context = _needs_reload(entry)
        if not needs_load:
            return
        for other in models:
            if (other.get("state") == "loaded"
                    and other.get("type") not in ("embedding", "embeddings")
                    and (other.get("id") != model or entry.get("state") == "loaded")):
                try:
                    lms.unload_model(other["id"])
                except lms.LMStudioError:
                    pass  # LM Studio evicts on its own if the unload races a load
        refusal = resource_guard.check_available_memory(lms.model_size_gb(model))
        if refusal:
            raise lms.LMStudioError(refusal)
        last_exc: lms.LMStudioError | None = None
        for attempt in range(3):
            try:
                lms.load_model(model, context_length=context, parallel=lms.load_parallel())
                return
            except lms.LMStudioError as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(2 + attempt)
        raise last_exc


@app.post('/_hearth/cancel/<stream_id>')
def cancel_stream(stream_id):
    if request.remote_addr not in ('127.0.0.1', '::1') or not re.fullmatch(r'[0-9a-f]{48}', stream_id):
        return '', 403
    model_stream_cancel.streams.cancel(stream_id)
    return '', 204


def normalize_tool_choice(body):
    """Translate OpenAI named-function forcing to LM Studio's required-only form."""
    choice = body.get("tool_choice")
    if not isinstance(choice, dict):
        return body
    function = choice.get("function")
    if not isinstance(function, dict):
        raise ValueError("tool_choice must name an offered function")
    name = function.get("name")
    if choice.get("type") != "function" or not isinstance(name, str) or not name:
        raise ValueError("tool_choice must name an offered function")
    selected = [tool for tool in body.get("tools", [])
                if tool.get("type") == "function" and (tool.get("function") or {}).get("name") == name]
    if len(selected) != 1:
        raise ValueError("tool_choice must name exactly one offered function")
    return {**body, "tools": selected, "tool_choice": "required"}

_HOP_BY_HOP = {"connection", "keep-alive", "transfer-encoding", "content-encoding", "content-length"}


def _forward_headers(headers) -> dict:
    # Hearth uses this label for local metrics attribution only. Do not expose it
    # to the model server, which may reject or interpret unknown request headers.
    return {k: v for k, v in headers.items()
            if k.lower() not in _HOP_BY_HOP
            and k.lower() not in {"host", "x-hearth-agent-name", "x-hearth-agent-relay", "x-hearth-caller-logged"}}


def _caller_logged(headers) -> bool:
    return (
        headers.get("X-Hearth-Agent-Relay") == "1"
        or headers.get("X-Hearth-Caller-Logged") == "1"
    )


def _source_from_headers(headers) -> str:
    """Prefer a named Hearth agent, then the client label configured for other callers."""
    agent_name = (headers.get("X-Hearth-Agent-Name") or headers.get("x-hearth-agent-name") or "").strip()
    if agent_name and len(agent_name) <= 120 and not any(ord(char) < 32 for char in agent_name):
        return agent_name
    client = (headers.get("X-Hearth-Client") or "").lower()
    return client if re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", client) else "lan"


def _client_ip(headers, fallback: str | None) -> str | None:
    forwarded = headers.get("X-Forwarded-For") or ""
    return forwarded.split(",", 1)[0].strip() or fallback


def _request_trace(body: dict) -> str:
    """Readable prompt trace only; deliberately omit headers, credentials and tool schemas."""
    rows = []
    for message in body.get("messages") or []:
        role = str(message.get("role") or "unknown")
        content = message.get("content")
        if isinstance(content, list):
            content = " ".join(
                str(part.get("text") or f"[{part.get('type', 'content')}]")
                for part in content if isinstance(part, dict)
            )
        if content:
            rows.append(f"{role}: {content}")
        if message.get("tool_calls"):
            rows.append(f"{role}: [tool calls: {len(message['tool_calls'])}]")
    return "\n".join(rows)[-4000:]


_NOOP_SHELL_COMMAND = re.compile(
    r'^\s*(?:(?:mkdir\s+-p\s+\S+|cd\s+\S+)\s*&&\s*)*(?:echo\s+\S+|true|:)\s*$')


def _noop_tool_detail(calls) -> str | None:
    """Describe a turn whose only tool calls are placeholder shell commands, else None.

    Live incident (req#21870): the model planned a script, then called
    `mkdir -p ... && echo ok` instead of doing the work, and the next turn failed.
    """
    commands = []
    for name, arguments in calls:
        if name != 'shell':
            return None
        try:
            command = json.loads(arguments or '{}').get('command')
        except (ValueError, AttributeError):
            return None
        if not isinstance(command, str) or not _NOOP_SHELL_COMMAND.match(command):
            return None
        commands.append(command)
    if not commands:
        return None
    return f'no-op tool call: shell command did no work ({commands[0][:200]})'


ENGINE_CRASH_RETRIES = 2
ENGINE_CRASH_BACKOFF_SECONDS = 5
_ENGINE_CRASH_MARKERS = ("Engine protocol predict request failed", "ErrorDeviceLost")


def _engine_crashed(resp) -> bool:
    """LM Studio's engine process died mid-request (for example a Vulkan device loss)
    and is being restarted. It surfaces as a 400 before any body streams, so the shim
    can wait for the reload and retry instead of passing a bogus bad-request to clients."""
    if resp.status_code < 400:
        return False
    try:
        text = resp.text or ""
    except Exception:
        return False
    return any(marker in text for marker in _ENGINE_CRASH_MARKERS)


def _upstream_error_detail(resp) -> str | None:
    if resp.ok:
        return None
    try:
        payload = resp.json()
        err = payload.get("error", payload)
        if isinstance(err, dict):
            return str(err.get("message") or err.get("type") or payload)[:300]
        return str(err)[:300]
    except (ValueError, AttributeError):
        return (resp.text or f"HTTP {resp.status_code}")[:300]


def _record_chat_metric(*, started: float, source: str, model: str,
                        status: int, usage: dict | None, client_ip: str | None,
                        skip: bool = False) -> None:
    if skip:
        return
    usage = usage or {}
    duration_ms = round((time.monotonic() - started) * 1000, 1)
    completion = usage.get("completion_tokens")
    # Completion tokens / full request elapsed time — an average, not a decode speed, because
    # the shim has no first-token timestamp. Non-positive or non-numeric readings are dropped
    # (None) so the metrics table shows "—" instead of a bogus 0.
    tps = round(completion / (duration_ms / 1000), 3) if isinstance(completion, (int, float)) and duration_ms > 0 else None
    if not isinstance(tps, (int, float)) or tps <= 0:
        tps = None
    live_report.record_metric(
        source=source, backend="lmstudio", model=model,
        request_type="chat_completion", ask_category="chat",
        duration_ms=duration_ms, prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=completion, total_tokens=usage.get("total_tokens"),
        tokens_per_sec=tps, status=status, client_ip=client_ip, is_npu=False,
    )


@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    stream_id = request.headers.get('X-Hearth-Stream-ID')
    if stream_id and not re.fullmatch(r'[0-9a-f]{48}', stream_id):
        return '', 400
    model_stream_cancel.streams.begin(stream_id)
    started = time.monotonic()
    body = request.get_json(force=True, silent=True) or {}
    body = advice_disclaimer.apply_body(body)
    if body.get("stream"):
        body["stream_options"] = {**(body.get("stream_options") or {}), "include_usage": True}
    # normalize_tool_choice below rewrites a named tool_choice into LM Studio's
    # required-only form, which erases the exact-arguments contract the client asked
    # for. enforce_named_choice_* (mirroring lemonade_guard_shim.py) needs that named
    # contract to rebuild a call the backend mangled or dropped, so it receives this
    # untouched copy. Other repairs keep using the normalized body they run against.
    client_body = body
    body = lmstudio_thinking.apply(model_test_profiles.apply(body, "lmstudio"))
    body = agent_request_policy.prepare(body, compact_history=False, qwen_penalty=False)
    try:
        body = normalize_tool_choice(body)
    except ValueError as exc:
        return {"error": {"message": str(exc), "type": "invalid_request_error", "param": "tool_choice"}}, 400
    if body.get("max_tokens") is None and body.get("max_completion_tokens") is None:
        body["max_tokens"] = lms.DEFAULT_OUTPUT_TOKENS
    source = _source_from_headers(request.headers)
    model = body.get("model") or "unknown"
    client_ip = _client_ip(request.headers, request.remote_addr)
    streamed = bool(body.get("stream"))
    caller_logged = _caller_logged(request.headers)
    live_id = None if caller_logged else live_report.start(
        source=source, backend="lmstudio",
        model=model, max_tokens=body.get("max_tokens"), is_npu=False,
        request_content=_request_trace(body),
    )
    try:
        _ensure_model_loaded(model)
    except lms.LMStudioError as exc:
        model_stream_cancel.streams.finish(stream_id)
        detail = str(exc)[:300]
        live_report.finish(live_id, status="error", error_detail=detail)
        _record_chat_metric(started=started, source=source, model=model,
                            status=502, usage={}, client_ip=client_ip, skip=caller_logged)
        return {"error": {"message": detail, "type": "server_error"}}, 502, {"X-Hearth-Metrics-Recorded": "1"}
    def _post_upstream():
        return requests.post(
            f"{LMSTUDIO_BASE}/v1/chat/completions", json=body,
            headers=_forward_headers(request.headers), stream=streamed, timeout=(10, 900),
        )
    try:
        upstream = _post_upstream()
        for attempt in range(ENGINE_CRASH_RETRIES):
            if not _engine_crashed(upstream):
                break
            upstream.close()
            time.sleep(ENGINE_CRASH_BACKOFF_SECONDS * (attempt + 1))
            try:
                _ensure_model_loaded(model)
            except lms.LMStudioError:
                pass
            upstream = _post_upstream()
        if _engine_crashed(upstream):
            upstream.close()
            model_stream_cancel.streams.finish(stream_id)
            detail = "LM Studio engine stopped during the request and did not recover; retry shortly."
            live_report.finish(live_id, status="error", error_detail=detail)
            _record_chat_metric(started=started, source=source, model=model,
                                status=503, usage={}, client_ip=client_ip, skip=caller_logged)
            return {"error": {"message": detail, "type": "server_error"}}, 503, {"X-Hearth-Metrics-Recorded": "1"}
    except requests.RequestException as exc:
        model_stream_cancel.streams.finish(stream_id)
        detail = f"{type(exc).__name__}: {exc}"[:300]
        live_report.finish(live_id, status="error", error_detail=detail)
        status = 504 if isinstance(exc, requests.Timeout) else 502
        _record_chat_metric(started=started, source=source, model=model,
                            status=status, usage={}, client_ip=client_ip, skip=caller_logged)
        return {"error": {"message": f"LM Studio upstream request failed: {exc}",
                          "type": "server_error"}}, status, {"X-Hearth-Metrics-Recorded": "1"}
    model_stream_cancel.streams.attach(stream_id, upstream)

    if streamed:
        def tee():
            usage = {}
            pending_chars = 0
            pending_content = []
            live_text = ""
            held_text = ""
            reported_finish = False
            cancelled = False
            stream_error = None
            tool_calls_seen = {}
            pending_tools = [] if body.get('tools') and body.get('tool_choice') != 'none' else None
            try:
                # Only buffered tool-call streams go idle for long; text streams stay lazy.
                lines = (_upstream_lines_with_keepalive(upstream) if pending_tools is not None
                         else upstream.iter_lines(chunk_size=1))
                for raw_line in lines:
                    if raw_line is None:
                        if live_report.is_cancelled(live_id) is True:
                            cancelled = True
                            break
                        yield _KEEPALIVE
                        continue
                    wire_line = raw_line + b"\n" if raw_line else b"\n"
                    # Hold tool fragments until complete arguments can be repaired.
                    # Ordinary text continues streaming immediately.
                    try:
                        event = json.loads(raw_line[6:]) if raw_line.startswith(b"data: ") else {}
                        has_tools = any((c.get('delta') or {}).get('tool_calls') for c in event.get('choices', []))
                    except (ValueError, TypeError):
                        has_tools = False
                    if has_tools and pending_tools is None:
                        pending_tools = []
                    # Reasoning is safe to forward while tool arguments are buffered.
                    # Keep it out of the replay so clients never see it twice.
                    reasoning_only = False
                    if pending_tools is not None and raw_line.startswith(b'data: '):
                        try:
                            choice = (event.get('choices') or [{}])[0]
                            delta = choice.get('delta') or {}
                            reasoning_only = bool(delta.get('reasoning_content') or delta.get('reasoning')) and not any(
                                delta.get(key) for key in ('content', 'tool_calls')) and not choice.get('finish_reason')
                        except (AttributeError, TypeError, IndexError):
                            reasoning_only = False
                    if reasoning_only:
                        reasoning_text = delta.get('reasoning_content') or delta.get('reasoning')
                        if isinstance(reasoning_text, str):
                            if live_report.update(live_id, delta_chars=len(reasoning_text),
                                                  delta_content=reasoning_text) is True:
                                cancelled = True
                                break
                        yield wire_line + b'\n'
                        continue
                    if pending_tools is None:
                        yield wire_line
                    else:
                        pending_tools.append(wire_line)
                        content_piece = ((event.get('choices') or [{}])[0].get('delta') or {}).get('content') or ''
                        if isinstance(content_piece, str) and content_piece:
                            visible, held_text = _streamable_text_prefix(held_text + content_piece)
                            if visible:
                                yield _live_content_event(event, visible)
                                live_text += visible
                    if not raw_line.startswith(b"data: "):
                        continue
                    payload = raw_line[len(b"data: "):].strip()
                    if payload == b"[DONE]":
                        continue
                    try:
                        obj = json.loads(payload)
                    except (KeyError, IndexError, TypeError, json.JSONDecodeError):
                        continue
                    if obj.get("usage"):
                        usage = obj["usage"]
                    try:
                        delta = obj["choices"][0]["delta"]
                    except (KeyError, IndexError, TypeError):
                        continue
                    content_piece = delta.get("content") or ""
                    if content_piece:
                        pending_chars += len(content_piece)
                        pending_content.append(content_piece)
                    for tc in delta.get("tool_calls") or []:
                        fn = tc.get("function") or {}
                        slot = tool_calls_seen.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                        slot["name"] = fn.get("name") or slot["name"]
                        slot["arguments"] += fn.get("arguments") or ""
                        args = fn.get("arguments")
                        if args:
                            pending_chars += len(args)
                            pending_content.append(f"[tool arguments] {args}")
                    if pending_chars >= 20:
                        if live_report.update(
                            live_id, delta_chars=pending_chars,
                            delta_content="".join(pending_content),
                        ) is True:
                            pending_chars = 0
                            pending_content = []
                            cancelled = True
                            break
                        pending_chars = 0
                        pending_content = []
                if cancelled:
                    _record_chat_metric(
                        started=started, source=source, model=model,
                        status=499, usage=usage, client_ip=client_ip, skip=caller_logged,
                    )
                    return
                if pending_chars:
                    live_report.update(
                        live_id, delta_chars=pending_chars,
                        delta_content="".join(pending_content),
                    )
                if pending_tools is not None:
                    textual = _repair_streamed_textual_tool_calls(pending_tools, body)
                    repaired = textual.splitlines(keepends=True) if textual else pending_tools
                    repaired = tool_name_contract.repair_sse(repaired, body)
                    repaired = tool_argument_json.repair_sse(repaired)
                    repaired = exact_tool_contract.repair_sse(repaired, body)
                    repaired = question_tool_compat.repair_sse(repaired, body)
                    repaired = exact_file_content.repair_sse(repaired, body)
                    # Named-choice contracts live in the client's original tool_choice,
                    # which normalize_tool_choice has already flattened to "required".
                    repaired = exact_tool_contract.enforce_named_choice_sse(repaired, client_body, relaxed=True)
                    repaired = exact_file_content.repair_sse(repaired, body)
                    if live_text:
                        repaired = _remove_streamed_content_prefix(repaired, live_text)
                    yield from repaired
                noop = _noop_tool_detail(
                    [(s["name"], s["arguments"]) for s in tool_calls_seen.values()])
                live_report.finish(
                    live_id, status="done" if upstream.ok else "error",
                    total_tokens=usage.get("completion_tokens"), status_code=upstream.status_code,
                    error_detail=_upstream_error_detail(upstream) or noop,
                )
                _record_chat_metric(
                    started=started, source=source, model=model,
                    status=upstream.status_code, usage=usage, client_ip=client_ip, skip=caller_logged,
                )
                reported_finish = True
            except requests.RequestException as exc:
                stream_error = f"{type(exc).__name__}: {exc}"[:300]
                _record_chat_metric(
                    started=started, source=source, model=model,
                    status=504 if isinstance(exc, requests.Timeout) else 502,
                    usage=usage, client_ip=client_ip, skip=caller_logged,
                )
                raise
            finally:
                model_stream_cancel.streams.finish(stream_id)
                if not reported_finish:
                    try:
                        upstream.close()
                    except Exception:
                        pass
                    live_report.finish(live_id, status="cancelled" if cancelled else "error",
                                       total_tokens=usage.get("completion_tokens"),
                                       error_detail=None if cancelled else stream_error)
        response = Response(
            tee(),
            status=upstream.status_code,
            content_type=upstream.headers.get("content-type", "text/event-stream"),
        )
        response.headers["Cache-Control"] = "no-cache, no-transform"
        response.headers["X-Accel-Buffering"] = "no"
        response.headers["X-Hearth-Metrics-Recorded"] = "1"
        return response

    usage = {}
    repaired_completion = False
    upstream_json = None
    try:
        upstream_json = upstream.json()
        for choice in upstream_json.get('choices') or []:
            message = choice.get('message') or {}
            if not message.get('tool_calls'):
                clean, calls = _repair_textual_tool_calls(message.get('content') or '', body)
                if calls:
                    message.update(content=clean or None, tool_calls=calls)
                    choice['finish_reason'] = 'tool_calls'
                    repaired_completion = True
        repaired_completion = tool_name_contract.repair_completion(upstream_json, body) or repaired_completion
        repaired_completion = tool_argument_json.repair_completion(upstream_json) or repaired_completion
        repaired_completion = exact_tool_contract.repair_completion(upstream_json, body) or repaired_completion
        # Same reasoning as the streamed branch: the client's named tool_choice is the
        # authority for rebuilding a call the backend mangled or dropped entirely
        # (2026-10-30, mimo-v2.6-distill: LM Studio's parser swallowed its legacy tool
        # markup and returned neither a usable call nor the text it parsed).
        repaired_completion = exact_tool_contract.enforce_named_choice_completion(
            upstream_json, client_body, relaxed=True) or repaired_completion
        repaired_completion = question_tool_compat.repair_completion(upstream_json, body) or repaired_completion
        repaired_completion = exact_file_content.repair_completion(upstream_json, body) or repaired_completion
        usage = upstream_json.get("usage", {})
        response_text = (
            ((upstream_json.get("choices") or [{}])[0].get("message") or {}).get("content")
            or ""
        )
        if response_text:
            live_report.update(live_id, delta_chars=len(response_text), delta_content=response_text)
    except (ValueError, AttributeError):
        pass
    final_calls = [
        ((call.get("function") or {}).get("name") or "", (call.get("function") or {}).get("arguments") or "")
        for choice in (upstream_json.get("choices") or []) if isinstance(upstream_json, dict)
        for call in ((choice.get("message") or {}).get("tool_calls") or [])
    ] if isinstance(upstream_json, dict) else []
    live_report.finish(
        live_id, status="done" if upstream.ok else "error", total_tokens=usage.get("completion_tokens"),
        status_code=upstream.status_code,
        error_detail=_upstream_error_detail(upstream) or _noop_tool_detail(final_calls),
    )
    _record_chat_metric(
        started=started, source=source, model=model,
        status=upstream.status_code, usage=usage, client_ip=client_ip, skip=caller_logged,
    )
    response = Response(
        json.dumps(upstream_json).encode('utf-8') if repaired_completion else upstream.content, status=upstream.status_code,
        content_type=upstream.headers.get("content-type", "application/json"),
    )
    model_stream_cancel.streams.finish(stream_id)
    response.headers["X-Hearth-Metrics-Recorded"] = "1"
    return response


@app.route("/<path:path>", methods=["GET", "POST"])
def passthrough(path):
    """Everything else (/v1/models, /api/v0/*, /v1/embeddings, etc.) — unmodified proxy."""
    try:
        upstream = requests.request(
            request.method, f"{LMSTUDIO_BASE}/{path}", params=request.args,
            data=request.get_data(), headers=_forward_headers(request.headers), timeout=30,
        )
    except requests.RequestException as exc:
        return Response(
            json.dumps({"error": {"message": f"LM Studio upstream unreachable: {exc}", "type": "server_error"}}),
            status=502,
            content_type="application/json",
        )
    return Response(
        upstream.content, status=upstream.status_code,
        content_type=upstream.headers.get("content-type", "application/octet-stream"),
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=LISTEN_PORT, threaded=True)
