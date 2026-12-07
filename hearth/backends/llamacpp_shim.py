"""Reverse-proxy shim between Caddy's :8448 LAN endpoint and llama.cpp's llama-server
(127.0.0.1:5016) — reports live streaming activity and request metrics into Hearth's
Live logs and Metrics pages, matching lmstudio_shim.py / lemonade_guard_shim.py /
flm_tool_shim.py.

Runs as its own systemd --user unit (llamacpp-shim.service) on 127.0.0.1:13309.
`wire_lmstudio_proxy.py llamacpp` patches Caddy's live :8448 reverse_proxy upstream
from 5016 to 13309 so OpenCode Desktop, Continue, and other LAN/Tailscale clients
appear in Live logs in real time with streaming token counts, reasoning/tool updates,
prompt progress (when reported), and request/response traces.
"""
from __future__ import annotations

import json
import re
import threading
import time
from urllib.parse import urlsplit

import requests
from flask import Flask, Response, request

from hearth.backends import llamacpp_client as llamacpp
from hearth.core import advice_disclaimer, live_report, model_stream_cancel
from hearth.storage import settings_store

LISTEN_PORT = 13309
DEFAULT_UPSTREAM = f"http://127.0.0.1:{llamacpp.DEFAULT_PORT}"
_HOP_BY_HOP = {
    "connection", "keep-alive", "transfer-encoding",
    "content-encoding", "content-length", "host",
}

app = Flask(__name__)


def _upstream_base() -> str:
    url = llamacpp.base_url()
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
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return " ".join(parts)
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
        if message.get("tool_calls"):
            rows.append(f"{role}: [tool calls: {len(message['tool_calls'])}]")
    return "\n".join(rows)[-4000:]


def _thinking_overrides() -> dict[str, bool]:
    try:
        data = json.loads(settings_store.get("llamacpp_model_thinking_overrides") or "{}")
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        str(k): v for k, v in data.items()
        if isinstance(k, str) and isinstance(v, bool)
    }


def _apply_thinking_override(body: dict, model: str) -> dict:
    if "enable_thinking" in body:
        return body
    existing_kwargs = body.get("chat_template_kwargs")
    if isinstance(existing_kwargs, dict) and "enable_thinking" in existing_kwargs:
        return body
    if _thinking_overrides().get(model) is False:
        kwargs = dict(existing_kwargs) if isinstance(existing_kwargs, dict) else {}
        kwargs["enable_thinking"] = False
        return {**body, "enable_thinking": False, "chat_template_kwargs": kwargs}
    return body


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


def _extract_prompt_progress(obj: dict) -> dict | None:
    raw = obj.get("prompt_progress")
    if not isinstance(raw, dict):
        return None
    fields = ("processed", "cache", "total")
    if all(type(raw.get(k)) is int and raw[k] >= 0 for k in fields):
        return {k: raw[k] for k in fields}
    return None


def _record_chat_metric(
    *, started: float, source: str, model: str,
    status: int, usage: dict | None, client_ip: str | None,
    skip: bool = False,
) -> None:
    if skip:
        return
    usage = usage or {}
    duration_ms = round((time.monotonic() - started) * 1000, 1)
    completion = usage.get("completion_tokens")
    tps = (
        round(completion / (duration_ms / 1000), 3)
        if isinstance(completion, (int, float)) and duration_ms > 0
        else None
    )
    if not isinstance(tps, (int, float)) or tps <= 0:
        tps = None
    ask_category = "code" if source in ("opencode", "vscode", "vscode_continue") else "chat"
    live_report.record_metric(
        source=source, backend="llamacpp", model=model,
        request_type="chat_completion", ask_category=ask_category,
        duration_ms=duration_ms,
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=completion,
        total_tokens=usage.get("total_tokens"),
        tokens_per_sec=tps, status=status, client_ip=client_ip, is_npu=False,
    )


@app.post("/_hearth/cancel/<stream_id>")
def cancel_stream(stream_id):
    if request.remote_addr not in ("127.0.0.1", "::1") or not re.fullmatch(r"[0-9a-f]{48}", stream_id):
        return "", 403
    model_stream_cancel.streams.cancel(stream_id)
    return "", 204


_load_lock = threading.Lock()


def _ensure_model_loaded(requested_model: str) -> None:
    """Ensure llama.cpp is serving the requested model at its configured/Settings context."""
    if not requested_model or requested_model == "unknown":
        return
    try:
        inventory = llamacpp.list_models()
    except Exception:
        return
    prefixed = requested_model if llamacpp.owns_model(requested_model) else f"llamacpp/{requested_model}"
    entry = next((m for m in inventory if m.get("id") in (requested_model, prefixed)), None)
    if entry is None:
        return
    desired = llamacpp.load_context_for(entry["id"], max_context=entry.get("max_context_length"))
    loaded_ctx = entry.get("loaded_context_length")
    if entry.get("state") == "loaded" and isinstance(loaded_ctx, int) and loaded_ctx >= desired:
        return
    with _load_lock:
        try:
            inventory = llamacpp.list_models()
        except Exception:
            return
        entry = next((m for m in inventory if m.get("id") in (requested_model, prefixed)), None)
        if entry is None:
            return
        desired = llamacpp.load_context_for(entry["id"], max_context=entry.get("max_context_length"))
        loaded_ctx = entry.get("loaded_context_length")
        if entry.get("state") == "loaded" and isinstance(loaded_ctx, int) and loaded_ctx >= desired:
            return
        llamacpp.load_model(entry["id"], context_length=desired)


@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    stream_id = request.headers.get("X-Hearth-Stream-ID")
    if stream_id and not re.fullmatch(r"[0-9a-f]{48}", stream_id):
        return "", 400
    model_stream_cancel.streams.begin(stream_id)
    started = time.monotonic()
    body = request.get_json(force=True, silent=True) or {}
    body = advice_disclaimer.apply_body(body)
    streamed = bool(body.get("stream"))
    if streamed:
        body["stream_options"] = {**(body.get("stream_options") or {}), "include_usage": True}

    source = _source_from_headers(request.headers)
    model = (body.get("model") or "").strip() or llamacpp.request_model_id() or "unknown"
    body = _apply_thinking_override(body, model)
    client_ip = _client_ip(request.headers, request.remote_addr)
    max_tokens = body.get("max_tokens") if body.get("max_tokens") is not None else body.get("max_completion_tokens")

    caller_logged = _caller_logged(request.headers)
    live_id = None if caller_logged else live_report.start(
        source=source, backend="llamacpp",
        model=model, max_tokens=max_tokens, is_npu=False,
        request_content=_request_trace(body),
    )

    try:
        _ensure_model_loaded(model)
    except llamacpp.LlamaCppError as exc:
        model_stream_cancel.streams.finish(stream_id)
        detail = str(exc)[:300]
        live_report.finish(live_id, status="error", error_detail=detail)
        _record_chat_metric(
            started=started, source=source, model=model,
            status=502, usage={}, client_ip=client_ip, skip=caller_logged,
        )
        return {"error": {"message": detail, "type": "server_error"}}, 502, {"X-Hearth-Metrics-Recorded": "1"}

    try:
        upstream = requests.post(
            f"{_upstream_base()}/v1/chat/completions",
            json=body,
            headers=_forward_headers(request.headers),
            stream=streamed,
            timeout=(10, 900),
        )
    except requests.RequestException as exc:
        model_stream_cancel.streams.finish(stream_id)
        detail = f"{type(exc).__name__}: {exc}"[:300]
        live_report.finish(live_id, status="error", error_detail=detail)
        status = 504 if isinstance(exc, requests.Timeout) else 502
        _record_chat_metric(
            started=started, source=source, model=model,
            status=status, usage={}, client_ip=client_ip, skip=caller_logged,
        )
        return {"error": {"message": f"llama.cpp upstream request failed: {exc}",
                          "type": "server_error"}}, status, {"X-Hearth-Metrics-Recorded": "1"}

    model_stream_cancel.streams.attach(stream_id, upstream)

    if streamed:
        def tee():
            usage = {}
            pending_chars = 0
            pending_content: list[str] = []
            reported_finish = False
            stream_error = None
            cancelled = False
            try:
                for raw_line in upstream.iter_lines(chunk_size=1):
                    wire_line = raw_line + b"\n" if raw_line else b"\n"
                    yield wire_line
                    if not raw_line.startswith(b"data: "):
                        continue
                    payload = raw_line[len(b"data: "):].strip()
                    if not payload or payload == b"[DONE]":
                        continue
                    try:
                        obj = json.loads(payload)
                    except (ValueError, TypeError):
                        continue
                    if not isinstance(obj, dict):
                        continue
                    if isinstance(obj.get("usage"), dict):
                        usage = obj["usage"]
                    progress = _extract_prompt_progress(obj)
                    if progress is not None:
                        if live_report.update(live_id, delta_chars=0, prompt_progress=progress) is True:
                            cancelled = True
                            break
                    choices = obj.get("choices") or []
                    if not choices or not isinstance(choices[0], dict):
                        continue
                    delta = choices[0].get("delta") or {}
                    if not isinstance(delta, dict):
                        continue
                    reasoning_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if isinstance(reasoning_piece, str) and reasoning_piece:
                        pending_chars += len(reasoning_piece)
                        pending_content.append(reasoning_piece)
                    content_piece = delta.get("content") or ""
                    if isinstance(content_piece, str) and content_piece:
                        pending_chars += len(content_piece)
                        pending_content.append(content_piece)
                    for tc in delta.get("tool_calls") or []:
                        if not isinstance(tc, dict):
                            continue
                        fn = tc.get("function") or {}
                        args = fn.get("arguments")
                        if isinstance(args, str) and args:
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
                live_report.finish(
                    live_id,
                    status="done" if upstream.ok else "error",
                    total_tokens=usage.get("completion_tokens"),
                    status_code=upstream.status_code,
                    error_detail=_upstream_error_detail(upstream),
                )
                _record_chat_metric(
                    started=started, source=source, model=model,
                    status=upstream.status_code, usage=usage, client_ip=client_ip, skip=caller_logged,
                )
                reported_finish = True
            except GeneratorExit:
                cancelled = True
                raise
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
                try:
                    upstream.close()
                except Exception:
                    pass
                if not reported_finish:
                    if pending_chars:
                        live_report.update(
                            live_id, delta_chars=pending_chars,
                            delta_content="".join(pending_content),
                        )
                    live_report.finish(
                        live_id,
                        status="cancelled" if cancelled else "error",
                        total_tokens=usage.get("completion_tokens"),
                        error_detail=None if cancelled else stream_error,
                    )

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
    try:
        upstream_json = upstream.json()
        if isinstance(upstream_json, dict):
            if isinstance(upstream_json.get("usage"), dict):
                usage = upstream_json["usage"]
            msg = ((upstream_json.get("choices") or [{}])[0].get("message") or {})
            pieces = []
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            if isinstance(reasoning, str) and reasoning:
                pieces.append(reasoning)
            content = msg.get("content") or ""
            if isinstance(content, str) and content:
                pieces.append(content)
            for tc in msg.get("tool_calls") or []:
                fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
                args = fn.get("arguments")
                if isinstance(args, str) and args:
                    pieces.append(f"[tool arguments] {args}")
            combined = "".join(pieces)
            if combined:
                live_report.update(live_id, delta_chars=len(combined), delta_content=combined)
    except (ValueError, AttributeError, IndexError, TypeError):
        pass

    live_report.finish(
        live_id,
        status="done" if upstream.ok else "error",
        total_tokens=usage.get("completion_tokens"),
        status_code=upstream.status_code,
        error_detail=_upstream_error_detail(upstream),
    )
    _record_chat_metric(
        started=started, source=source, model=model,
        status=upstream.status_code, usage=usage, client_ip=client_ip, skip=caller_logged,
    )
    model_stream_cancel.streams.finish(stream_id)
    response = Response(
        upstream.content,
        status=upstream.status_code,
        content_type=upstream.headers.get("content-type", "application/json"),
    )
    response.headers["X-Hearth-Metrics-Recorded"] = "1"
    return response


@app.route("/<path:path>", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
def passthrough(path):
    """Forward non-chat endpoints (/v1/models, /health, /props, /slots, etc.) unchanged."""
    try:
        upstream = requests.request(
            request.method,
            f"{_upstream_base()}/{path}",
            params=request.args,
            data=request.get_data(),
            headers=_forward_headers(request.headers),
            timeout=30,
        )
    except requests.RequestException as exc:
        return {"error": {"message": f"llama.cpp upstream request failed: {exc}",
                          "type": "server_error"}}, 502
    return Response(
        upstream.content,
        status=upstream.status_code,
        content_type=upstream.headers.get("content-type", "application/octet-stream"),
    )


def _keep_caddy_wired(interval: float = 30.0) -> None:
    """Keep Caddy's live :8448 upstream pointed at this shim even after a Caddy reload."""
    from hearth.backends import wire_lmstudio_proxy

    while True:
        try:
            wire_lmstudio_proxy.wire(llamacpp.DEFAULT_PORT, LISTEN_PORT, quiet_if_empty=True)
        except Exception:
            pass
        time.sleep(interval)


if __name__ == "__main__":
    threading.Thread(target=_keep_caddy_wired, daemon=True).start()
    app.run(host="127.0.0.1", port=LISTEN_PORT, threaded=True)
