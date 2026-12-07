"""Reverse-proxy shim between Caddy's :8450 LAN endpoint and Hearth-NPU (127.0.0.1:52630).

Reports live streaming activity and request metrics into Hearth's Live logs and Metrics
pages, matching `llamacpp_shim.py` / `lmstudio_shim.py` / `flm_tool_shim.py`, and strips
optional `hearth-npu/` model ID prefixes so clients can pass either `Qwen4-35B-A3B-NPU2`
or `hearth-npu/Qwen4-35B-A3B-NPU2`.

Runs as its own systemd --user unit (`hearth-npu-shim.service`) on 127.0.0.1:13310.
`wire_lmstudio_proxy.py hearth_npu` patches Caddy's live :8450 reverse_proxy upstream
from 52630 to 13310 via Caddy's :2019 admin API.
"""
from __future__ import annotations

import json
import queue
import re
import threading
import time
import uuid
from urllib.parse import urlsplit

import requests
from flask import Flask, Response, request

from hearth.backends import hearth_npu_client as hearth_npu
from hearth.backends.flm_tool_shim import (
    _live_content_event,
    _remove_streamed_content_prefix,
    _repair_streamed_textual_tool_calls,
    _repair_textual_tool_calls,
    _streamable_text_prefix,
)
from hearth.compat import (
    exact_file_content,
    exact_tool_contract,
    question_tool_compat,
    tool_argument_json,
    tool_name_contract,
)
from hearth.core import advice_disclaimer, live_report, npu_request_lock
from hearth.models import model_test_profiles
from hearth.storage import settings_store

LISTEN_PORT = 13310
DEFAULT_UPSTREAM = f"http://127.0.0.1:{hearth_npu.DEFAULT_PORT}"
_HOP_BY_HOP = {
    "connection", "keep-alive", "transfer-encoding",
    "content-encoding", "content-length", "host",
}

_KEEPALIVE_INTERVAL_SECONDS = 2.0


class _KeepaliveLineReader:
    """Iterate upstream SSE lines while yielding None periodically during long prefills."""

    _EOF = object()

    def __init__(self, resp, interval: float = _KEEPALIVE_INTERVAL_SECONDS):
        self._resp = resp
        self._interval = interval
        self._q: queue.Queue = queue.Queue()
        self._closed = False
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        try:
            for line in self._resp.iter_lines(chunk_size=1):
                if self._closed:
                    break
                if line is not None:
                    self._q.put(("line", line))
        except Exception as exc:
            if not self._closed:
                self._q.put(("err", exc))
        finally:
            self._q.put(("eof", self._EOF))

    def close(self) -> None:
        self._closed = True
        try:
            self._resp.close()
        except Exception:
            pass

    def __iter__(self):
        while True:
            try:
                kind, payload = self._q.get(timeout=self._interval)
            except queue.Empty:
                yield None
                continue
            if kind == "line":
                yield payload
            elif kind == "err":
                raise payload
            else:
                break


app = Flask(__name__)


def _upstream_base() -> str:
    url = hearth_npu.base_url()
    try:
        parsed = urlsplit(url)
        if parsed.port == LISTEN_PORT:
            return DEFAULT_UPSTREAM
    except ValueError:
        return DEFAULT_UPSTREAM
    return url or DEFAULT_UPSTREAM


def _forward_headers(headers) -> dict[str, str]:
    out = {}
    for key, value in headers.items():
        if key.lower() in _HOP_BY_HOP or key.lower() in {
            "x-hearth-agent-name", "x-hearth-agent-relay", "x-hearth-caller-logged",
        }:
            continue
        out[key] = value
    return out


def _caller_logged(headers) -> bool:
    return (
        headers.get("X-Hearth-Agent-Relay") == "1"
        or headers.get("X-Hearth-Caller-Logged") == "1"
    )


def _source_from_headers(headers) -> str:
    agent_name = (headers.get("X-Hearth-Agent-Name") or headers.get("x-hearth-agent-name") or "").strip()
    if agent_name and len(agent_name) <= 120 and not any(ord(c) < 32 for c in agent_name):
        return agent_name
    client = (headers.get("X-Hearth-Client") or headers.get("x-hearth-client") or "").strip().lower()
    if re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", client):
        return client
    ua = (headers.get("User-Agent") or "").lower()
    if "opencode" in ua:
        return "opencode"
    if "continue" in ua or "vscode" in ua or "code-" in ua or "vs code" in ua:
        return "vscode"
    return "lan"


def _client_ip(headers, remote_addr: str | None) -> str | None:
    forwarded = headers.get("X-Forwarded-For") or ""
    ip = forwarded.split(",", 1)[0].strip() if forwarded else ""
    return ip or remote_addr


def _message_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(item["text"]) for item in content if isinstance(item, dict) and item.get("text"))
    return ""


def _request_trace(body: dict) -> str:
    rows = []
    for message in body.get("messages") or []:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "unknown")
        text = _message_text(message.get("content"))
        if text:
            rows.append(f"{role}: {text}")
    return "\n".join(rows)[-4000:]


def _thinking_overrides() -> dict[str, bool]:
    try:
        data = json.loads(settings_store.get("hearth_npu_model_thinking_overrides") or "{}")
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): bool(v) for k, v in data.items() if isinstance(k, str)}


def _apply_model_defaults(body: dict) -> str:
    raw_model = str(body.get("model") or "").strip()
    resolved = hearth_npu.resolve_model(raw_model)
    if resolved and resolved != raw_model:
        body["model"] = resolved
    prefixed = f"hearth-npu/{resolved}" if resolved else ""
    if "enable_thinking" not in body:
        overrides = _thinking_overrides()
        if prefixed in overrides:
            body["enable_thinking"] = overrides[prefixed]
        elif resolved in overrides:
            body["enable_thinking"] = overrides[resolved]
    return prefixed if resolved else (raw_model or "hearth-npu")


def _extract_prompt_progress(obj: dict) -> dict | None:
    raw = obj.get("prompt_progress")
    if not isinstance(raw, dict):
        return None
    fields = ("processed", "cache", "total")
    if all(type(raw.get(k)) is int and raw[k] >= 0 for k in fields):
        return {k: raw[k] for k in fields}
    return None


def _extract_usage(obj: dict) -> tuple[int | None, int | None]:
    usage = obj.get("usage")
    if not isinstance(usage, dict):
        return None, None
    pt = usage.get("prompt_tokens")
    ct = usage.get("completion_tokens")
    return (
        int(pt) if isinstance(pt, int) else None,
        int(ct) if isinstance(ct, int) else None,
    )


def _extract_npu_stats(usage: dict | None, timings: dict | None) -> tuple[float | None, float | None, float | None]:
    """Return (tokens_per_sec, npu_percent, tops_used) from Hearth-NPU usage/timings."""
    tps = None
    npu_pct = None
    tops_used = None
    if isinstance(usage, dict):
        if isinstance(usage.get("decoding_speed_tps"), (int, float)) and usage["decoding_speed_tps"] > 0:
            tps = float(usage["decoding_speed_tps"])
        if isinstance(usage.get("npu_percent"), (int, float)):
            npu_pct = float(usage["npu_percent"])
        if isinstance(usage.get("tops_used"), (int, float)):
            tops_used = float(usage["tops_used"])
    if isinstance(timings, dict):
        if tps is None and isinstance(timings.get("decode_tok_per_s"), (int, float)) and timings["decode_tok_per_s"] > 0:
            tps = float(timings["decode_tok_per_s"])
        if npu_pct is None:
            wall_ms = float(timings.get("prefill_ms") or 0.0) + float(timings.get("decode_ms") or 0.0)
            npu_ms = float(timings.get("prefill_npu_kernel_ms") or 0.0) + float(timings.get("decode_npu_kernel_ms") or 0.0)
            if wall_ms > 0 and npu_ms > 0:
                npu_pct = round(min(100.0, (npu_ms / wall_ms) * 100.0), 1)
                tops_used = round((npu_pct / 100.0) * 50.0, 1)
    return tps, npu_pct, tops_used


def _ask_category(source: str) -> str:
    return "code" if source in ("opencode", "vscode", "vscode_continue") else "chat"


_load_lock = threading.Lock()
_NPU_REQUEST_LOCK = threading.Lock()

_TITLE_MESSAGE_RE = re.compile(r"<message>\s*(.*?)\s*</message>", re.S | re.I)
_TITLE_STOPWORDS = {
    "a", "an", "and", "at", "be", "can", "could", "do", "etc", "for", "from",
    "have", "help", "i", "in", "into", "is", "it", "me", "my", "of", "on", "or",
    "please", "so", "that", "the", "this", "to", "want", "we", "with", "would",
    "you",
}


def _is_opencode_title_request(body: dict, headers) -> bool:
    """Recognize OpenCode's concurrent background session-title prompt.

    OpenCode fires a second simultaneous `/v1/chat/completions` request right next to the
    user's first coding turn just to name the sidebar session. On a single-slot NPU server
    that looks like a duplicate concurrent request in Live Logs and stalls behind the main
    prefill on the NPU lock. Answering it locally keeps the NPU dedicated to real work.
    """
    if (_source_from_headers(headers) != "opencode"
            or _caller_logged(headers)
            or body.get("tools")
            or body.get("functions")
            or body.get("function_call")
            or body.get("response_format")):
        return False
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return False
    system_text = "\n".join(
        _message_text(m.get("content"))
        for m in messages
        if isinstance(m, dict) and str(m.get("role") or "").lower() == "system"
    ).lower()
    user_text = "\n".join(
        _message_text(m.get("content"))
        for m in messages
        if isinstance(m, dict) and str(m.get("role") or "").lower() == "user"
    )
    user_lower = user_text.lower()
    has_title_system = (
        "you name conversations" in system_text
        or ("reply with a title" in system_text and "past sessions" in system_text)
        or ("generate a" in system_text and "title" in system_text and "conversation" in system_text)
    )
    has_title_user = "reply with only the title" in user_lower or bool(_TITLE_MESSAGE_RE.search(user_text))
    return has_title_system and has_title_user


def _derive_opencode_title(body: dict) -> str:
    messages = body.get("messages") or []
    user_text = "\n".join(
        _message_text(m.get("content"))
        for m in messages
        if isinstance(m, dict) and str(m.get("role") or "").lower() == "user"
    )
    match = _TITLE_MESSAGE_RE.search(user_text)
    raw = (match.group(1) if match else user_text).strip()
    raw = re.sub(r"https?://\S+", "", raw)
    raw = re.sub(r"[`*_#>]+", " ", raw)
    first_line = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "")
    if re.fullmatch(r"(?:hi|hai|hello|hey|yo)[!.,\s]*", first_line, re.I):
        return "Greeting"
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9._/#-]*", first_line)
    picked = [tok for tok in tokens if tok.lower() not in _TITLE_STOPWORDS][:5]
    if len(picked) < 2:
        picked = tokens[:5]
    if not picked:
        return "New coding session"
    title = " ".join(picked).rstrip(".,:;!?")
    if title and title[0].islower():
        title = title[0].upper() + title[1:]
    return title[:60]


def _opencode_title_response(body: dict, model_label: str):
    title = _derive_opencode_title(body)
    headers = {
        "X-Hearth-Response-Source": "gateway-title",
        "X-Hearth-Metrics-Recorded": "1",
        "Cache-Control": "no-store",
    }
    req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    model_name = hearth_npu.resolve_model(str(body.get("model") or model_label))
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if not body.get("stream"):
        payload = {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": title},
                "finish_reason": "stop",
            }],
            "usage": usage,
        }
        return Response(json.dumps(payload), status=200, mimetype="application/json", headers=headers)

    def events():
        base = {"id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name}
        for delta, finish in (
            ({"role": "assistant", "content": ""}, None),
            ({"content": title}, None),
            ({}, "stop"),
        ):
            yield f"data: {json.dumps({**base, 'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]})}\n\n"
        options = body.get("stream_options")
        if isinstance(options, dict) and options.get("include_usage"):
            yield f"data: {json.dumps({**base, 'choices': [], 'usage': usage})}\n\n"
        yield "data: [DONE]\n\n"

    return Response(events(), status=200, mimetype="text/event-stream", headers=headers)


def _ensure_model_loaded(model_label: str) -> None:
    """Ensure the requested Hearth-NPU model is loaded at its configured/Settings context.

    Without this, direct OpenCode/Continue traffic arriving on :8450 while the model is
    unloaded (or loaded at a smaller window) would lazily load with the server default
    instead of the admin's configured ctx-size. Fail-soft when /v1/models is unreachable.
    """
    if not model_label:
        return
    prefixed = model_label if hearth_npu.owns_model(model_label) else f"hearth-npu/{hearth_npu.resolve_model(model_label)}"
    try:
        models = hearth_npu.list_models()
    except Exception:
        return
    entry = next((m for m in models if m.get("id") == prefixed), None)
    if entry is None:
        return
    desired = hearth_npu.load_context_for(prefixed, max_context=entry.get("max_context_length"))
    loaded_ctx = entry.get("loaded_context_length")
    if entry.get("state") == "loaded" and isinstance(loaded_ctx, int) and loaded_ctx >= desired:
        return
    with _load_lock:
        try:
            models = hearth_npu.list_models()
        except Exception:
            return
        entry = next((m for m in models if m.get("id") == prefixed), None)
        if entry is None:
            return
        desired = hearth_npu.load_context_for(prefixed, max_context=entry.get("max_context_length"))
        loaded_ctx = entry.get("loaded_context_length")
        if entry.get("state") == "loaded" and isinstance(loaded_ctx, int) and loaded_ctx >= desired:
            return
        hearth_npu.load_model(prefixed, context_length=desired)


def _proxy_chat(path: str):
    raw = request.get_data()
    try:
        body = json.loads(raw.decode("utf-8")) if raw else {}
    except (UnicodeDecodeError, json.JSONDecodeError):
        body = {}

    if not isinstance(body, dict):
        return _proxy_passthrough(path)

    body = advice_disclaimer.apply_body(body)
    model_label = _apply_model_defaults(body)
    client_body = body
    body = model_test_profiles.apply(body, "hearth_npu")
    if _is_opencode_title_request(body, request.headers):
        return _opencode_title_response(body, model_label)

    is_stream = bool(body.get("stream"))
    logged = _caller_logged(request.headers)
    source = _source_from_headers(request.headers)
    ip = _client_ip(request.headers, request.remote_addr)
    max_tokens = body.get("max_tokens") or body.get("max_completion_tokens")
    try:
        max_tokens = int(max_tokens) if max_tokens is not None else None
    except (TypeError, ValueError):
        max_tokens = None

    url = f"{_upstream_base()}/{path.lstrip('/')}"
    headers = _forward_headers(request.headers)
    headers["Content-Type"] = "application/json"
    trace = _request_trace(body)

    # Serialize NPU requests before registering Live Logs so concurrent arrivals never
    # spawn duplicate simultaneous `streaming` rows or contend on `/dev/accel/accel0`.
    _NPU_REQUEST_LOCK.acquire()
    cross_npu_lock = None
    handed_off = False
    try:
        cross_npu_lock = npu_request_lock.acquire()
        try:
            _ensure_model_loaded(model_label)
        except hearth_npu.HearthNpuError as exc:
            out_err = Response(json.dumps({"error": {"message": str(exc)}}), status=502, mimetype="application/json")
            out_err.headers["X-Hearth-Metrics-Recorded"] = "1"
            return out_err

        req_id = None
        if not logged:
            req_id = live_report.start(
                source=source,
                backend="hearth_npu",
                model=model_label,
                max_tokens=max_tokens,
                is_npu=True,
                request_content=trace,
            )

        start_ts = time.monotonic()

        if not is_stream:
            try:
                resp = requests.post(url, headers=headers, json=body, timeout=(10, 900))
            except requests.RequestException as exc:
                if req_id:
                    live_report.finish(req_id, status="error", status_code=502, error_detail=str(exc))
                if not logged:
                    live_report.record_metric(
                        source=source, backend="hearth_npu", model=model_label,
                        request_type="chat_completion", ask_category=_ask_category(source),
                        duration_ms=round((time.monotonic() - start_ts) * 1000.0, 1),
                        status=502, client_ip=ip, is_npu=True,
                    )
                out_err = Response(json.dumps({"error": {"message": str(exc)}}), status=502, mimetype="application/json")
                out_err.headers["X-Hearth-Metrics-Recorded"] = "1"
                return out_err
            pt, ct = None, None
            reply_text = ""
            decode_tps = npu_pct = tops_used = None
            repaired_completion = False
            upstream_json = None
            try:
                upstream_json = resp.json()
                if resp.status_code < 400 and isinstance(upstream_json, dict) and body.get("tools") and body.get("tool_choice") != "none":
                    for choice in upstream_json.get("choices") or []:
                        message = choice.get("message") or {}
                        if not message.get("tool_calls"):
                            clean, calls = _repair_textual_tool_calls(message.get("content") or "", body)
                            if calls:
                                message.update(content=clean or None, tool_calls=calls)
                                choice["finish_reason"] = "tool_calls"
                                repaired_completion = True
                    repaired_completion = tool_name_contract.repair_completion(upstream_json, body) or repaired_completion
                    repaired_completion = tool_argument_json.repair_completion(upstream_json) or repaired_completion
                    repaired_completion = exact_tool_contract.repair_completion(upstream_json, body) or repaired_completion
                    repaired_completion = exact_tool_contract.enforce_named_choice_completion(
                        upstream_json, client_body, relaxed=True
                    ) or repaired_completion
                    repaired_completion = question_tool_compat.repair_completion(upstream_json, body) or repaired_completion
                    repaired_completion = exact_file_content.repair_completion(upstream_json, body) or repaired_completion
                if isinstance(upstream_json, dict):
                    pt, ct = _extract_usage(upstream_json)
                    decode_tps, npu_pct, tops_used = _extract_npu_stats(
                        upstream_json.get("usage"), upstream_json.get("hearth_npu_timings")
                    )
                    choices = upstream_json.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        msg = choices[0].get("message") or {}
                        reply_text = str(msg.get("content") or "")
            except (ValueError, AttributeError):
                pass
            elapsed = max(1e-6, time.monotonic() - start_ts)
            total_toks = (pt or 0) + (ct or 0) if (pt is not None or ct is not None) else None
            if req_id:
                if reply_text:
                    live_report.update(req_id, delta_chars=len(reply_text), delta_content=reply_text)
                live_report.finish(
                    req_id,
                    status="done" if resp.status_code < 400 else "error",
                    total_tokens=ct or total_toks,
                    status_code=resp.status_code,
                )
            if not logged:
                live_report.record_metric(
                    source=source,
                    backend="hearth_npu",
                    model=model_label,
                    request_type="chat_completion",
                    ask_category=_ask_category(source),
                    duration_ms=round(elapsed * 1000.0, 1),
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    total_tokens=total_toks,
                    tokens_per_sec=round(decode_tps if decode_tps is not None else (ct / elapsed), 2) if ct else None,
                    tops_used=tops_used,
                    npu_percent=npu_pct,
                    status=int(resp.status_code),
                    client_ip=ip,
                    is_npu=True,
                )
            resp_bytes = (
                json.dumps(upstream_json).encode("utf-8")
                if repaired_completion and isinstance(upstream_json, dict)
                else resp.content
            )
            out = Response(resp_bytes, status=resp.status_code, content_type=resp.headers.get("Content-Type", "application/json"))
            out.headers["X-Hearth-Metrics-Recorded"] = "1"
            return out

        def stream_gen():
            prompt_tokens = None
            output_tokens = 0
            decode_tps = npu_pct = tops_used = None
            parts: list[str] = []
            status = "done"
            http_status = 200
            err_msg = None
            buffer_tools = bool(body.get("tools") and body.get("tool_choice") != "none")
            pending_tools: list[bytes] | None = [] if buffer_tools else None
            held_text = ""
            live_text = ""
            try:
                with requests.post(url, headers=headers, json=body, stream=True, timeout=(10, 900)) as resp:
                    http_status = resp.status_code
                    if resp.status_code >= 400:
                        status = "error"
                        err_msg = (resp.text or "")[:400]
                        yield resp.content
                        return
                    reader = _KeepaliveLineReader(resp)
                    try:
                        for line in reader:
                            if line is None:
                                if req_id and live_report.is_cancelled(req_id) is True:
                                    status = "cancelled"
                                    http_status = 499
                                    hearth_npu.cancel_active(model_label)
                                    reader.close()
                                    return
                                yield b": keepalive\n\n"
                                continue
                            text_line = line.decode("utf-8", errors="replace")
                            suppress_line = False
                            parsed_chunk = None
                            if text_line.startswith("data:"):
                                payload_str = text_line[5:].strip()
                                if payload_str and payload_str != "[DONE]":
                                    try:
                                        chunk = json.loads(payload_str)
                                        parsed_chunk = chunk if isinstance(chunk, dict) else None
                                        progress = _extract_prompt_progress(chunk) if isinstance(chunk, dict) else None
                                        if progress is not None:
                                            if req_id and live_report.update(
                                                req_id, delta_chars=0, prompt_progress=progress
                                            ) is True:
                                                status = "cancelled"
                                                http_status = 499
                                                hearth_npu.cancel_active(model_label)
                                                reader.close()
                                                return
                                            if not chunk.get("choices") and not chunk.get("usage") and not chunk.get("error"):
                                                suppress_line = True
                                        pt, ct = _extract_usage(chunk)
                                        if pt is not None:
                                            prompt_tokens = pt
                                        if ct is not None:
                                            output_tokens = ct
                                        t_tps, t_pct, t_tops = _extract_npu_stats(
                                            chunk.get("usage"), chunk.get("hearth_npu_timings")
                                        )
                                        if t_tps is not None:
                                            decode_tps = t_tps
                                        if t_pct is not None:
                                            npu_pct = t_pct
                                        if t_tops is not None:
                                            tops_used = t_tops
                                        choices = chunk.get("choices") or []
                                        if choices and isinstance(choices[0], dict):
                                            delta = choices[0].get("delta") or {}
                                            live_pieces: list[str] = []
                                            reasoning_piece = delta.get("reasoning_content") or delta.get("reasoning")
                                            if isinstance(reasoning_piece, str) and reasoning_piece:
                                                live_pieces.append(reasoning_piece)
                                            piece = delta.get("content")
                                            if isinstance(piece, str) and piece:
                                                live_pieces.append(piece)
                                            for tc in delta.get("tool_calls") or []:
                                                if not isinstance(tc, dict):
                                                    continue
                                                fn = tc.get("function") or {}
                                                fn_name = fn.get("name")
                                                fn_args = fn.get("arguments")
                                                if isinstance(fn_name, str) and fn_name:
                                                    live_pieces.append(f"[tool:{fn_name}] ")
                                                if isinstance(fn_args, str) and fn_args:
                                                    live_pieces.append(fn_args)
                                            if live_pieces:
                                                s_piece = "".join(live_pieces)
                                                parts.append(s_piece)
                                                output_tokens = max(output_tokens, len(parts))
                                                if req_id:
                                                    if live_report.update(req_id, delta_chars=len(s_piece), delta_content=s_piece) is True:
                                                        status = "cancelled"
                                                        http_status = 499
                                                        hearth_npu.cancel_active(model_label)
                                                        reader.close()
                                                        return
                                    except ValueError:
                                        pass
                            if suppress_line:
                                yield b": keepalive\n\n"
                                continue
                            wire_line = line + b"\n"
                            if pending_tools is None:
                                yield wire_line
                            else:
                                reasoning_only = False
                                if parsed_chunk is not None:
                                    c0 = (parsed_chunk.get("choices") or [{}])[0]
                                    if isinstance(c0, dict):
                                        d0 = c0.get("delta") or {}
                                        reasoning_only = bool(d0.get("reasoning_content") or d0.get("reasoning")) and not any(
                                            d0.get(k) for k in ("content", "tool_calls")
                                        ) and not c0.get("finish_reason")
                                if reasoning_only:
                                    yield wire_line + b"\n"
                                    continue
                                pending_tools.append(wire_line)
                                if parsed_chunk is not None:
                                    c0 = (parsed_chunk.get("choices") or [{}])[0]
                                    content_piece = ((c0.get("delta") or {}).get("content") or "") if isinstance(c0, dict) else ""
                                    if isinstance(content_piece, str) and content_piece:
                                        visible, held_text = _streamable_text_prefix(held_text + content_piece)
                                        if visible:
                                            yield _live_content_event(parsed_chunk, visible)
                                            live_text += visible
                        if pending_tools is not None:
                            textual = _repair_streamed_textual_tool_calls(pending_tools, body)
                            repaired = textual.splitlines(keepends=True) if textual else pending_tools
                            repaired = tool_name_contract.repair_sse(repaired, body)
                            repaired = tool_argument_json.repair_sse(repaired)
                            repaired = exact_tool_contract.repair_sse(repaired, body)
                            repaired = question_tool_compat.repair_sse(repaired, body)
                            repaired = exact_file_content.repair_sse(repaired, body)
                            repaired = exact_tool_contract.enforce_named_choice_sse(repaired, client_body, relaxed=True)
                            repaired = exact_file_content.repair_sse(repaired, body)
                            if live_text:
                                repaired = _remove_streamed_content_prefix(repaired, live_text)
                            yield from repaired
                    finally:
                        reader.close()
            except GeneratorExit:
                status = "cancelled"
                http_status = 499
                hearth_npu.cancel_active(model_label)
                raise
            except requests.RequestException as exc:
                status = "error"
                http_status = 502
                err_msg = str(exc)
            finally:
                try:
                    elapsed = max(1e-6, time.monotonic() - start_ts)
                    total_toks = (prompt_tokens or 0) + (output_tokens or 0) if (prompt_tokens is not None or output_tokens) else None
                    if req_id:
                        live_report.finish(
                            req_id,
                            status=status,
                            total_tokens=output_tokens or total_toks,
                            status_code=http_status,
                            error_detail=err_msg,
                        )
                    if not logged:
                        live_report.record_metric(
                            source=source,
                            backend="hearth_npu",
                            model=model_label,
                            request_type="chat_completion",
                            ask_category=_ask_category(source),
                            duration_ms=round(elapsed * 1000.0, 1),
                            prompt_tokens=prompt_tokens,
                            completion_tokens=output_tokens or None,
                            total_tokens=total_toks,
                            tokens_per_sec=round(decode_tps if decode_tps is not None else (output_tokens / elapsed), 2) if output_tokens else None,
                            tops_used=tops_used,
                            npu_percent=npu_pct,
                            status=int(http_status),
                            client_ip=ip,
                            is_npu=True,
                        )
                finally:
                    npu_request_lock.release(cross_npu_lock)
                    _NPU_REQUEST_LOCK.release()

        resp_stream = Response(stream_gen(), mimetype="text/event-stream")
        resp_stream.headers["Cache-Control"] = "no-cache, no-transform"
        resp_stream.headers["X-Accel-Buffering"] = "no"
        resp_stream.headers["X-Hearth-Metrics-Recorded"] = "1"
        handed_off = True
        return resp_stream
    finally:
        if not handed_off:
            npu_request_lock.release(cross_npu_lock)
            _NPU_REQUEST_LOCK.release()


def _proxy_passthrough(path: str):
    url = f"{_upstream_base()}/{path.lstrip('/')}"
    if request.query_string:
        url = f"{url}?{request.query_string.decode('utf-8', errors='replace')}"
    try:
        resp = requests.request(
            method=request.method,
            url=url,
            headers=_forward_headers(request.headers),
            data=request.get_data() if request.method not in ("GET", "HEAD") else None,
            timeout=(10, 120),
        )
    except requests.RequestException as exc:
        return Response(json.dumps({"error": {"message": str(exc)}}), status=502, mimetype="application/json")
    return Response(resp.content, status=resp.status_code, content_type=resp.headers.get("Content-Type", "application/json"))


@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    return _proxy_chat("v1/chat/completions")


@app.route("/", defaults={"path": ""}, methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
@app.route("/<path:path>", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
def catch_all(path: str):
    return _proxy_passthrough(path)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=LISTEN_PORT, threaded=True)
