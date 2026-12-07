"""In-memory registry of in-flight/just-finished chat generations, for a real-time
"what's generating right now" view on the metrics page (LM Studio dev-log style).

Active streams are RAM-only. Finished request/response traces are persisted in the local
PostgreSQL database for two days so an administrator can debug a request after a restart;
they are automatically deleted after that retention window.

The webui-chat worker and Hearth's agent model relay report streaming progress directly.
Lemonade, FastFlowLM, and LM Studio use their inline shims for other clients. Ordinary
LAN requests without an inline reporting shim remain invisible here; Caddy only sees
them after writing a completed access-log line.
"""

from __future__ import annotations

import itertools
import json
from email.utils import parsedate_to_datetime as _parse_http_date
from hearth.storage import database
import threading
import time

_lock = threading.Lock()
_active: dict[int, dict] = {}
_cancel_events: dict[int, threading.Event] = {}
_cancelled_ids: dict[int, float] = {}
_recent: list[dict] = []  # finished entries kept briefly so a fast reply doesn't just vanish

_LOCAL_UNLOADABLE_BACKENDS = frozenset({
    "lmstudio", "lm-studio", "lm_studio",
    "lemonade",
    "vllm",
    "kobold", "koboldcpp",
    "fastflowlm", "flm",
    "llamacpp", "llama.cpp", "llama-cpp",
    "hearth_npu", "hearth-npu",
    "q38rocm",
})
_CANCELLED_ID_TTL_SECONDS = 300.0

# Finished request/response traces remain available for debugging for two days, including
# across an ai-webui restart. Active streaming state remains RAM-only.
_RECENT_KEEP_SECONDS = 2 * 24 * 60 * 60
_RECENT_MAX = 5000
_TRACE_MAX_CHARS = 4000


def _completed_rate(tokens, duration):
    """Return a stable positive rate, hiding zero-rounded/no-usage estimates."""
    if not isinstance(tokens, (int, float)) or tokens <= 0 or duration <= 0:
        return None
    rate = round(tokens / duration, 1)
    return rate if rate > 0 else None



def _init_trace_store(*, recover_interrupted: bool = False) -> int:
    with database.connect() as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS developer_traces (
                   id BIGINT PRIMARY KEY, finished_at DOUBLE PRECISION NOT NULL, payload TEXT NOT NULL
               )"""
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_developer_traces_finished ON developer_traces(finished_at)")
        conn.execute("""CREATE TABLE IF NOT EXISTS provider_availability (
            provider TEXT NOT NULL, model TEXT NOT NULL, observed_at DOUBLE PRECISION NOT NULL,
            status INTEGER NOT NULL, next_available_at DOUBLE PRECISION, detail TEXT,
            PRIMARY KEY(provider, model))""")
        conn.execute("DELETE FROM developer_traces WHERE finished_at < %s", (time.time() - _RECENT_KEEP_SECONDS,))
        maximum = conn.execute("SELECT COALESCE(MAX(id), 0) FROM developer_traces").fetchone()[0]
        for row in conn.execute(
            "SELECT id, finished_at, payload FROM developer_traces ORDER BY id DESC LIMIT %s", (_RECENT_MAX,)
        ):
            try:
                entry = json.loads(row["payload"])
                elapsed = float(entry.pop("_elapsed_s", 0))
                if entry.get("status") == "streaming":
                    if not recover_interrupted:
                        continue
                    # Active rows are checkpointed when they start. If Hearth stopped
                    # before finish() ran, retain that trace as an interrupted request
                    # instead of silently losing it from the live log on restart.
                    started_at = entry.get("started_at") or row["finished_at"]
                    elapsed = max(0.0, time.time() - float(started_at))
                    entry["status"] = "error"
                    entry["error_detail"] = "Hearth restarted before this request finished."
                    entry["finished_at"] = time.time()
                    entry["tokens_per_sec"] = None
                    payload = dict(entry)
                    payload["_elapsed_s"] = elapsed
                    conn.execute(
                        "UPDATE developer_traces SET finished_at=%s, payload=%s WHERE id=%s",
                        (entry["finished_at"], json.dumps(payload), row["id"]),
                    )
                entry["started"] = time.monotonic() - elapsed
                entry["updated"] = time.monotonic()
                # Older saved rows do not contain a frozen rate. Reconstruct it once
                # from the persisted generation duration instead of aging it per poll.
                entry.setdefault("tokens_per_sec", _completed_rate(entry.get("tokens"), elapsed))
                _recent.append(entry)
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
        _recent.reverse()
        return int(maximum) + 1


_counter = itertools.count(_init_trace_store())


def recover_interrupted_requests() -> None:
    """Recover checkpoints only when the web service starts."""
    global _counter
    with _lock:
        _recent.clear()
        _counter = itertools.count(_init_trace_store(recover_interrupted=True))


def record_provider_availability(*, provider: str, model: str | None, status: int,
                                 retry_after: str | None = None, detail: str = '') -> None:
    """Persist provider exhaustion/rate-limit signal and any advertised reset time."""
    if provider != 'opencode':
        return
    if 200 <= status < 400:
        try:
            with database.connect() as conn:
                conn.execute("DELETE FROM provider_availability WHERE provider=%s AND model=%s",
                             (provider, (model or 'unknown')[:200]))
        except (OSError, database.Error):
            pass
        return
    if status not in (402, 429):
        return
    now = time.time()
    next_at = None
    if retry_after:
        try:
            next_at = now + max(0, float(retry_after))
        except (TypeError, ValueError):
            try:
                parsed = _parse_http_date(retry_after)
                next_at = parsed.timestamp()
            except (TypeError, ValueError, OverflowError):
                pass
    try:
        with database.connect() as conn:
            conn.execute("""INSERT INTO provider_availability
                (provider, model, observed_at, status, next_available_at, detail)
                VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT(provider,model) DO UPDATE SET
                observed_at=EXCLUDED.observed_at, status=EXCLUDED.status,
                next_available_at=EXCLUDED.next_available_at, detail=EXCLUDED.detail""",
                (provider, (model or 'unknown')[:200], now, int(status), next_at, (detail or '')[:500] or None))
    except (OSError, database.Error, TypeError, ValueError):
        pass


def provider_availability(provider: str = 'opencode') -> list[dict]:
    try:
        with database.connect() as conn:
            rows = conn.execute("SELECT * FROM provider_availability WHERE provider=%s ORDER BY observed_at DESC", (provider,)).fetchall()
        return [dict(row) for row in rows]
    except (OSError, database.Error):
        return []


def clear_all(*, owner_id: str | None = None) -> None:
    """Clear finished live-log entries and saved traces without hiding active work."""
    with _lock:
        with database.connect() as conn:
            if owner_id is None:
                conn.execute("DELETE FROM developer_traces WHERE NOT (id = ANY(%s))", (list(_active),))
            else:
                conn.execute("DELETE FROM developer_traces WHERE payload::jsonb->>'owner_id' = %s "
                             "AND NOT (id = ANY(%s))", (owner_id, list(_active)))
        _recent[:] = [entry for entry in _recent if owner_id is not None and entry.get("owner_id") != owner_id]


def _persist_finished(entry: dict) -> None:
    payload = dict(entry)
    payload["_elapsed_s"] = max(0, entry["updated"] - entry["started"])
    payload.pop("started", None)
    payload.pop("updated", None)
    payload.pop("cancel_callback", None)
    try:
        with database.connect() as conn:
            conn.execute(
                "INSERT INTO developer_traces(id, finished_at, payload) VALUES (%s, %s, %s) ON CONFLICT (id) DO UPDATE SET finished_at = EXCLUDED.finished_at, payload = EXCLUDED.payload",
                (entry["id"], entry["finished_at"], json.dumps(payload)),
            )
            conn.execute(
                "DELETE FROM developer_traces WHERE finished_at < %s",
                (time.time() - _RECENT_KEEP_SECONDS,),
            )
            conn.execute(
                """DELETE FROM developer_traces WHERE id NOT IN
                   (SELECT id FROM developer_traces ORDER BY id DESC LIMIT %s)""",
                (_RECENT_MAX,),
            )
    except (OSError, database.Error, TypeError, ValueError):
        pass


def _persist_started(entry: dict) -> None:
    """Checkpoint a request's initial state so a restart can report it as interrupted."""
    payload = dict(entry)
    payload["_elapsed_s"] = 0
    payload.pop("started", None)
    payload.pop("updated", None)
    try:
        with database.connect() as conn:
            conn.execute(
                "INSERT INTO developer_traces(id, finished_at, payload) VALUES (%s, %s, %s) "
                "ON CONFLICT (id) DO UPDATE SET finished_at=EXCLUDED.finished_at, payload=EXCLUDED.payload",
                (entry["id"], entry["started_at"], json.dumps(payload)),
            )
    except (OSError, database.Error, TypeError, ValueError):
        pass


def _normalize_trace_text(text: str | None) -> str:
    return " ".join((text or "").strip().split())


def _is_duplicate_active(
    existing: dict,
    *,
    source: str,
    backend: str,
    model: str,
    request_content: str | None,
    wall_now: float,
) -> bool:
    if existing.get("status") != "streaming":
        return False
    if (existing.get("backend") or "").lower() != (backend or "").lower():
        return False
    if (existing.get("model") or "").lower() != (model or "").lower():
        return False
    age = abs(wall_now - float(existing.get("started_at") or 0))
    if age > 5.0:
        return False
    existing_src = (existing.get("source") or "").lower()
    incoming_src = (source or "").lower()
    # Caller-side + inline-shim double reporting for model tests or webui chat.
    if existing_src in ("model-test", "model-tests") and incoming_src in ("model-test", "model-tests"):
        return True
    if existing_src == "webui-chat" and incoming_src in ("webui-chat", "lan"):
        return True
    existing_req = _normalize_trace_text(existing.get("request_content"))
    incoming_req = _normalize_trace_text(request_content)
    if existing_req and incoming_req:
        if existing_req == incoming_req:
            return True
        shorter, longer = (existing_req, incoming_req) if len(existing_req) <= len(incoming_req) else (incoming_req, existing_req)
        if len(shorter) >= 32 and shorter in longer:
            return True
    if existing_src == incoming_src and existing_req == incoming_req and age <= 1.5:
        return True
    return False


def start(
    *, source: str, backend: str, model: str, max_tokens: int | None = None,
    is_npu: bool = False, request_content: str | None = None, task_id: str | None = None,
    owner_id: str | None = None, deduplicate: bool = False,
) -> int | None:
    now = time.monotonic()
    wall_now = time.time()
    with _lock:
        if deduplicate:
            for existing in _active.values():
                if _is_duplicate_active(
                    existing,
                    source=source,
                    backend=backend,
                    model=model,
                    request_content=request_content,
                    wall_now=wall_now,
                ):
                    return None
        req_id = next(_counter)
        entry = {
            "id": req_id,
            "source": source,
            "task_id": task_id,
            "owner_id": owner_id,
            "backend": backend,
            "model": model,
            "max_tokens": max_tokens,
            "is_npu": is_npu,
            "tokens": 0,
            "chars": 0,
            "started": now,
            "started_at": wall_now,
            "first_token_at": None,
            "finished_at": None,
            "updated": now,
            "status": "streaming",
            "request_content": (request_content or "")[:_TRACE_MAX_CHARS] or None,
            "response_content": "",
            "response_truncated": False,
        }
        _active[req_id] = entry
        _cancel_events[req_id] = threading.Event()
        _persist_started(entry)
    return req_id


def update(req_id: int, *, delta_chars: int, delta_content: str | None = None, unowned_only=False, prompt_progress=None) -> None:
    with _lock:
        entry = _active.get(req_id)
        if entry is None or (unowned_only and entry.get("owner_id") is not None):
            return
        if isinstance(prompt_progress, dict):
            fields = ("processed", "cache", "total")
            if all(type(prompt_progress.get(k)) is int and prompt_progress[k] >= 0 for k in fields):
                entry["prompt_progress"] = {k: prompt_progress[k] for k in fields}
        if entry["first_token_at"] is None and delta_chars > 0:
            entry["first_token_at"] = time.time()
        entry["chars"] += delta_chars
        # No per-chunk token count from the backends mid-stream (only the final `usage`
        # object has it) - a ~4-chars-per-token estimate is what drives the live counter
        # and %-of-max-tokens bar; get_snapshot() below swaps in the real completion_tokens
        # once the request finishes.
        if delta_chars > 0:
            entry["tokens"] = max(1, entry["chars"] // 4)
        if delta_content:
            remaining = _TRACE_MAX_CHARS - len(entry["response_content"])
            if remaining > 0:
                entry["response_content"] += delta_content[:remaining]
            if len(delta_content) > remaining:
                entry["response_truncated"] = True
        entry["updated"] = time.monotonic()


def finish(
    req_id: int, *, status: str = "done", total_tokens: int | None = None,
    status_code: int | None = None, error_detail: str | None = None, unowned_only=False,
) -> None:
    with _lock:
        if unowned_only and (_active.get(req_id) or {}).get("owner_id") is not None:
            return
        was_cancelled = bool(_cancel_events.get(req_id) and _cancel_events[req_id].is_set())
        entry = _active.pop(req_id, None)
        _cancel_events.pop(req_id, None)
        if entry is None:
            return
        entry["status"] = "cancelled" if was_cancelled else status
        entry["updated"] = time.monotonic()
        entry["finished_at"] = time.time()
        entry["status_code"] = status_code
        entry["error_detail"] = (error_detail or "").strip()[:300] or None
        if total_tokens is not None:
            entry["tokens"] = total_tokens
        # Freeze throughput at completion; retained rows must not decay toward zero.
        entry["tokens_per_sec"] = _completed_rate(entry.get("tokens"), entry["updated"] - entry["started"])
        _recent.append(entry)
        cutoff = time.time() - _RECENT_KEEP_SECONDS
        while _recent and ((_recent[0].get("finished_at") or 0) < cutoff or len(_recent) > _RECENT_MAX):
            _recent.pop(0)
        # Serialize persistence with clear_all() so a completion racing with a reset
        # cannot write its trace back after the table has been cleared.
        _persist_finished(entry)


def is_cancelled(request_id: int) -> bool:
    """True when an active or recently-killed request has been marked cancelled."""
    now = time.monotonic()
    with _lock:
        ev = _cancel_events.get(request_id)
        if ev is not None and ev.is_set():
            return True
        ts = _cancelled_ids.get(request_id)
        if ts is not None:
            if now - ts <= _CANCELLED_ID_TTL_SECONDS:
                return True
            _cancelled_ids.pop(request_id, None)
        return False


def get_entry(request_id: int) -> dict | None:
    """Return metadata for an active, recent, or persisted live-log request."""
    with _lock:
        entry = _active.get(request_id)
        if entry is None:
            entry = next((row for row in reversed(_recent) if row.get("id") == request_id), None)
        if entry is not None:
            return {
                "id": entry.get("id"),
                "source": entry.get("source"),
                "backend": entry.get("backend"),
                "model": entry.get("model"),
                "status": entry.get("status"),
                "owner_id": entry.get("owner_id"),
                "is_npu": entry.get("is_npu", False),
            }
    try:
        with database.connect() as conn:
            row = conn.execute("SELECT payload FROM developer_traces WHERE id = %s", (request_id,)).fetchone()
        if not row:
            return None
        entry = json.loads(row["payload"])
        return {
            "id": entry.get("id", request_id),
            "source": entry.get("source"),
            "backend": entry.get("backend"),
            "model": entry.get("model"),
            "status": entry.get("status"),
            "owner_id": entry.get("owner_id"),
            "is_npu": entry.get("is_npu", False),
        }
    except (OSError, database.Error, TypeError, ValueError, json.JSONDecodeError):
        return None


def cancel(request_id: int, *, owner_id: str | None = None, allow_admin: bool = False) -> bool:
    """Request cancellation for an active stream (in-process or shim-reported)."""
    now = time.monotonic()
    callback = None
    force_finish_entry = None
    with _lock:
        event = _cancel_events.get(request_id)
        entry = _active.get(request_id)
        if event is None or entry is None:
            return False
        if not allow_admin and owner_id is not None and entry.get("owner_id") != owner_id:
            return False
        event.set()
        _cancelled_ids[request_id] = now
        # Prune expired cancel tombstones
        for old_id in [k for k, ts in _cancelled_ids.items() if now - ts > _CANCELLED_ID_TTL_SECONDS]:
            _cancelled_ids.pop(old_id, None)
        callback = entry.get("cancel_callback")
        if callback is None and entry.get("owner_id") is None:
            # Out-of-process shim stream: transition immediately to cancelled in Live Logs
            # while `_cancelled_ids` tells the shim to close its upstream connection.
            force_finish_entry = _active.pop(request_id, None)
            _cancel_events.pop(request_id, None)
            if force_finish_entry is not None:
                force_finish_entry["status"] = "cancelled"
                force_finish_entry["updated"] = now
                force_finish_entry["finished_at"] = time.time()
                force_finish_entry["error_detail"] = "Killed from Live logs."
                force_finish_entry["tokens_per_sec"] = _completed_rate(
                    force_finish_entry.get("tokens"),
                    force_finish_entry["updated"] - force_finish_entry["started"],
                )
                _recent.append(force_finish_entry)
                cutoff = time.time() - _RECENT_KEEP_SECONDS
                while _recent and ((_recent[0].get("finished_at") or 0) < cutoff or len(_recent) > _RECENT_MAX):
                    _recent.pop(0)
                _persist_finished(force_finish_entry)
    if callback:
        try:
            callback()
        except Exception:
            return False
    return True


def cancel_event(request_id: int) -> threading.Event:
    with _lock:
        return _cancel_events[request_id]


def set_cancel_callback(request_id: int, callback) -> None:
    with _lock:
        entry = _active.get(request_id)
        if entry is not None:
            entry["cancel_callback"] = callback


def snapshot(limit: int = 500, *, viewer_id: str | None = None, is_admin: bool = False) -> list[dict]:
    now = time.monotonic()
    with _lock:
        cutoff = time.time() - _RECENT_KEEP_SECONDS
        rows = [e for e in _recent if (e.get("finished_at") or 0) >= cutoff] + list(_active.values())
    out = []
    for e in rows:
        elapsed = (now - e["started"] if e.get("status") == "streaming"
                   else max(0, e["updated"] - e["started"]))
        # Active rows use a live estimate; completed rows keep the rate captured at
        # finish time. Suppress tiny estimates that would round to a misleading 0.0.
        tps = (_completed_rate(e.get("tokens"), elapsed) if e.get("status") == "streaming"
               else e.get("tokens_per_sec"))
        pct = None
        if e.get("max_tokens"):
            pct = min(100, round(e["tokens"] / e["max_tokens"] * 100))
        out.append({
            "id": e["id"],
            "source": e["source"],
            "task_id": e.get("task_id"),
            "backend": e["backend"],
            "model": e["model"],
            "is_npu": e.get("is_npu", False),
            "tokens": e["tokens"],
            "tokens_per_sec": tps,
            "pct": pct,
            "elapsed_s": round(elapsed, 1),
            "started_at": e.get("started_at"),
            "finished_at": e.get("finished_at"),
            "prompt_progress": e.get("prompt_progress"),
            "ttft_s": (
                round(e["first_token_at"] - e["started_at"], 3)
                if e.get("first_token_at") and e.get("started_at") else None
            ),
            "status": e["status"],
            "can_cancel": e.get("status") == "streaming" and (
                is_admin or (viewer_id is not None and e.get("owner_id") == viewer_id)
            ),
            "can_free_model": bool(
                is_admin
                and (e.get("backend") or "").strip().lower() in _LOCAL_UNLOADABLE_BACKENDS
                and (e.get("model") or "").strip()
            ),
            "status_code": e.get("status_code"),
            "error_detail": e.get("error_detail"),
            "response_truncated": e.get("response_truncated", False),
        })
    # Keep live INFO rows visible even when many newer requests finish while they stream;
    # otherwise a long-running active row can fall past the 500-row cap. Completed rows
    # remain in newest-event order and keep their snapshot values unchanged.
    out.sort(
        key=lambda r: (
            r.get("status") != "streaming",
            -(r.get("finished_at") or r.get("started_at") or 0),
        ),
    )
    return out[:max(1, min(int(limit), 500))]


def trace(request_id: int) -> dict | None:
    """Load one request's saved trace on demand instead of shipping thousands per poll."""
    with _lock:
        entry = next((row for row in _active.values() if row.get("id") == request_id), None)
        if entry is None:
            entry = next((row for row in reversed(_recent) if row.get("id") == request_id), None)
        if entry is not None:
            return {
                "request_content": entry.get("request_content"),
                "response_content": entry.get("response_content") or None,
                "response_truncated": entry.get("response_truncated", False),
            }
    with database.connect() as conn:
        row = conn.execute("SELECT payload FROM developer_traces WHERE id = %s", (request_id,)).fetchone()
    if not row:
        return None
    try:
        entry = json.loads(row["payload"])
    except (TypeError, json.JSONDecodeError):
        return None
    return {
        "request_content": entry.get("request_content"),
        "response_content": entry.get("response_content") or None,
        "response_truncated": entry.get("response_truncated", False),
    }


def npu_busy() -> bool:
    """True if any currently-streaming request (not a just-finished `_recent` one — this is
    "right now," not "in the last few seconds") is actually running on the NPU. Callers
    already tag each entry with `is_npu` at start() time (see live_report.py / the two LAN
    shims / app.py's webui-chat path) — this just answers the one question the metrics page's
    live NPU indicator needs, without every caller re-deriving it from the raw rows."""
    with _lock:
        return any(e.get("is_npu") for e in _active.values())
