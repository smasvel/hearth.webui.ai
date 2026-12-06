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
import re
import time
from urllib.parse import urlsplit

import requests
from flask import Flask, Response, request

from hearth.backends import hearth_npu_client as hearth_npu
from hearth.core import live_report
from hearth.storage import settings_store

LISTEN_PORT = 13310
DEFAULT_UPSTREAM = f"http://127.0.0.1:{hearth_npu.DEFAULT_PORT}"
_HOP_BY_HOP = {
    "connection", "keep-alive", "transfer-encoding",
    "content-encoding", "content-length", "host",
}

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
    if "enable_thinking" not in body:
        overrides = _thinking_overrides()
        prefixed = f"hearth-npu/{resolved}" if resolved else ""
        if prefixed in overrides:
            body["enable_thinking"] = overrides[prefixed]
        elif resolved in overrides:
            body["enable_thinking"] = overrides[resolved]
    return prefixed if resolved else (raw_model or "hearth-npu")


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


def _proxy_chat(path: str):
    raw = request.get_data()
    try:
        body = json.loads(raw.decode("utf-8")) if raw else {}
    except (UnicodeDecodeError, json.JSONDecodeError):
        body = {}

    if not isinstance(body, dict):
        return _proxy_passthrough(path)

    model_label = _apply_model_defaults(body)
    is_stream = bool(body.get("stream"))
    logged = _caller_logged(request.headers)
    source = _source_from_headers(request.headers)
    ip = _client_ip(request.headers, request.remote_addr)
    max_tokens = body.get("max_tokens") or body.get("max_completion_tokens")
    try:
        max_tokens = int(max_tokens) if max_tokens is not None else None
    except (TypeError, ValueError):
        max_tokens = None

    req_id = None
    trace = _request_trace(body)
    if not logged:
        req_id = live_report.start(
            source=source,
            backend="hearth_npu",
            model=model_label,
            max_tokens=max_tokens,
            is_npu=True,
            request_content=trace,
        )

    url = f"{_upstream_base()}/{path.lstrip('/')}"
    headers = _forward_headers(request.headers)
    headers["Content-Type"] = "application/json"
    start_ts = time.monotonic()

    if not is_stream:
        try:
            resp = requests.post(url, headers=headers, json=body, timeout=(10, 900))
        except requests.RequestException as exc:
            if req_id:
                live_report.finish(req_id, status="error", status_code=502, error_detail=str(exc))
            return Response(json.dumps({"error": {"message": str(exc)}}), status=502, mimetype="application/json")
        if req_id:
            pt, ct = None, None
            reply_text = ""
            decode_tps = None
            try:
                data = resp.json()
                pt, ct = _extract_usage(data)
                choices = data.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    msg = choices[0].get("message") or {}
                    reply_text = str(msg.get("content") or "")
                timings = data.get("hearth_npu_timings")
                if isinstance(timings, dict) and isinstance(timings.get("decode_tok_per_s"), (int, float)):
                    decode_tps = float(timings["decode_tok_per_s"])
            except ValueError:
                pass
            elapsed = max(1e-6, time.monotonic() - start_ts)
            total_toks = (pt or 0) + (ct or 0) if (pt is not None or ct is not None) else None
            live_report.finish(
                req_id,
                status="done" if resp.status_code < 400 else "error",
                total_tokens=total_toks,
                status_code=resp.status_code,
            )
            live_report.record_metric(
                source=source,
                backend="hearth_npu",
                model=model_label,
                request_type="chat",
                status="ok" if resp.status_code < 400 else "error",
                status_code=resp.status_code,
                duration_ms=round(elapsed * 1000.0, 1),
                prompt_tokens=pt,
                completion_tokens=ct,
                total_tokens=total_toks,
                tokens_per_second=round(decode_tps if decode_tps is not None else (ct / elapsed), 2) if ct else None,
                client_ip=ip,
                request_content=trace,
                response_content=reply_text[:4000],
            )
        return Response(resp.content, status=resp.status_code, content_type=resp.headers.get("Content-Type", "application/json"))

    def stream_gen():
        prompt_tokens = None
        output_tokens = 0
        decode_tps = None
        parts: list[str] = []
        status = "done"
        http_status = 200
        err_msg = None
        try:
            with requests.post(url, headers=headers, json=body, stream=True, timeout=(10, 900)) as resp:
                http_status = resp.status_code
                if resp.status_code >= 400:
                    status = "error"
                    err_msg = (resp.text or "")[:400]
                    yield resp.content
                    return
                for line in resp.iter_lines(chunk_size=1):
                    if line is None:
                        continue
                    text_line = line.decode("utf-8", errors="replace")
                    if text_line.startswith("data:"):
                        payload_str = text_line[5:].strip()
                        if payload_str and payload_str != "[DONE]":
                            try:
                                chunk = json.loads(payload_str)
                                pt, ct = _extract_usage(chunk)
                                if pt is not None:
                                    prompt_tokens = pt
                                if ct is not None:
                                    output_tokens = ct
                                timings = chunk.get("hearth_npu_timings")
                                if isinstance(timings, dict) and isinstance(timings.get("decode_tok_per_s"), (int, float)):
                                    decode_tps = float(timings["decode_tok_per_s"])
                                choices = chunk.get("choices") or []
                                if choices and isinstance(choices[0], dict):
                                    delta = choices[0].get("delta") or {}
                                    piece = delta.get("content")
                                    if piece:
                                        s_piece = str(piece)
                                        parts.append(s_piece)
                                        output_tokens = max(output_tokens, len(parts))
                                        if req_id:
                                            live_report.update(req_id, delta_chars=len(s_piece), delta_content=s_piece)
                            except ValueError:
                                pass
                    yield line + b"\n"
        except requests.RequestException as exc:
            status = "error"
            http_status = 502
            err_msg = str(exc)
        finally:
            if req_id:
                elapsed = max(1e-6, time.monotonic() - start_ts)
                total_toks = (prompt_tokens or 0) + (output_tokens or 0) if (prompt_tokens is not None or output_tokens) else None
                live_report.finish(
                    req_id,
                    status=status,
                    total_tokens=total_toks,
                    status_code=http_status,
                    error_detail=err_msg,
                )
                live_report.record_metric(
                    source=source,
                    backend="hearth_npu",
                    model=model_label,
                    request_type="chat",
                    status="ok" if status == "done" else "error",
                    status_code=http_status,
                    duration_ms=round(elapsed * 1000.0, 1),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=output_tokens or None,
                    total_tokens=total_toks,
                    tokens_per_second=round(decode_tps if decode_tps is not None else (output_tokens / elapsed), 2) if output_tokens else None,
                    client_ip=ip,
                    request_content=trace,
                    response_content="".join(parts)[:4000],
                )

    return Response(stream_gen(), mimetype="text/event-stream")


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
