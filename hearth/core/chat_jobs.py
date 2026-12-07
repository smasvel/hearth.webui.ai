"""Browser-independent chat jobs and per-account progress snapshots."""
from __future__ import annotations

import json
import queue
import socket
import threading
import time
import uuid

_stream_cancel_tls = threading.local()


def reasoning_from_delta(delta: dict) -> str:
    """Normalize the reasoning fields used by KoboldCpp and OpenCode streams."""
    for field in ("reasoning_content", "reasoning", "reasoning_text"):
        value = delta.get(field)
        if isinstance(value, str) and value:
            return value
    return ""


def close_http_response(resp) -> None:
    """Force-close a streaming requests.Response and its underlying socket immediately."""
    if resp is None:
        return
    # Shut down the underlying TCP/SSL socket first so a thread blocked in read()/iter_lines()
    # wakes up immediately instead of waiting for the backend to finish prompt prefill.
    try:
        raw = getattr(resp, "raw", None)
        conn = getattr(raw, "_connection", None)
        sock = getattr(conn, "sock", None)
        if sock is None:
            fp = getattr(raw, "_fp", None)
            fp_inner = getattr(fp, "fp", None)
            fp_raw = getattr(fp_inner, "raw", None)
            sock = getattr(fp_raw, "_sock", None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
    except Exception:
        pass
    try:
        resp.close()
    except Exception:
        pass


def register_active_response(resp) -> None:
    """Bind an active backend streaming Response to the current job's cancel hooks."""
    cancel_ev = getattr(_stream_cancel_tls, "cancel", None)
    register_fn = getattr(_stream_cancel_tls, "register_hook", None)
    if cancel_ev is not None and cancel_ev.is_set():
        close_http_response(resp)
        return
    if callable(register_fn):
        register_fn(lambda: close_http_response(resp))


def cancelable_lines(lines, cancel, *, on_cancel=None, register_hook=None):
    """Yield lines from `lines` without blocking indefinitely when `cancel` is set.

    Runs the backend generator on a daemon thread so cancelling a *waiting* request
    (during prompt prefill or slow model startup before the first token arrives)
    unblocks within ~100ms instead of hanging until the backend responds.
    """
    q: queue.Queue = queue.Queue(maxsize=64)
    stop_reader = threading.Event()
    active_responses: list = []

    def _register(fn):
        active_responses.append(fn)
        if callable(register_hook):
            register_hook(fn)

    def _fire_cancel():
        if callable(on_cancel):
            try:
                on_cancel()
            except Exception:
                pass
        for fn in list(active_responses):
            try:
                fn()
            except Exception:
                pass

    def _pump():
        _stream_cancel_tls.cancel = cancel
        _stream_cancel_tls.register_hook = _register
        try:
            for line in lines:
                if cancel.is_set() or stop_reader.is_set():
                    break
                while not (cancel.is_set() or stop_reader.is_set()):
                    try:
                        q.put(("line", line), timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except Exception as exc:
            if not (cancel.is_set() or stop_reader.is_set()):
                try:
                    q.put(("err", exc), timeout=0.2)
                except queue.Full:
                    pass
        finally:
            _stream_cancel_tls.cancel = None
            _stream_cancel_tls.register_hook = None
            if hasattr(lines, "close"):
                try:
                    lines.close()
                except Exception:
                    pass
            try:
                q.put(("eof", None), timeout=0.2)
            except queue.Full:
                pass

    reader = threading.Thread(target=_pump, daemon=True)
    reader.start()
    try:
        while True:
            if cancel.is_set():
                _fire_cancel()
                break
            try:
                kind, payload = q.get(timeout=0.1)
            except queue.Empty:
                continue
            if kind == "line":
                if cancel.is_set():
                    _fire_cancel()
                    break
                yield payload
            elif kind == "err":
                if cancel.is_set():
                    _fire_cancel()
                    break
                raise payload
            else:
                break
    finally:
        stop_reader.set()
        if cancel.is_set():
            _fire_cancel()


class ChatJob:
    def __init__(self, user_id, conversation_id, model, user_text, base_message_count, preserved_reply=None):
        self.user_id = user_id
        self.conversation_id = conversation_id
        self.id = uuid.uuid4().hex
        self.model = model
        self.user_text = user_text
        self.base_message_count = base_message_count
        self.preserved_reply = preserved_reply
        self.user_saved = False
        self.started_at = time.time()
        self.finished_at = None
        self.status = "running"
        self.content = ""
        self.reasoning = ""
        self.research_status = None
        self.error = None
        self.cancel = threading.Event()
        self._cancel_hooks = []
        self.lock = threading.RLock()

    def add_cancel_hook(self, fn):
        if not callable(fn):
            return
        run_now = False
        with self.lock:
            if self.cancel.is_set():
                run_now = True
            else:
                self._cancel_hooks.append(fn)
        if run_now:
            try:
                fn()
            except Exception:
                pass

    def request_stop(self):
        with self.lock:
            self.cancel.set()
            hooks = list(self._cancel_hooks)
        for fn in hooks:
            try:
                fn()
            except Exception:
                pass

    def set_research_status(self, status):
        with self.lock:
            self.research_status = status

    def snapshot(self):
        with self.lock:
            return {
                "id": self.id, "status": self.status, "model": self.model,
                "content": self.content, "reasoning": self.reasoning,
                "research_status": self.research_status,
                "error": self.error, "started_at": self.started_at,
                "user_text": self.user_text, "base_message_count": self.base_message_count,
                "preserved_reply": self.preserved_reply,
                "stop_requested": self.cancel.is_set(),
            }

    def consume(self, response):
        """Drain SSE even when every browser has left; saving happens in the producer."""
        buffer = ""
        for chunk in response.response:
            buffer += chunk.decode() if isinstance(chunk, bytes) else chunk
            events = buffer.split("\n\n")
            buffer = events.pop()
            for event in events:
                for line in event.splitlines():
                    if not line.startswith("data:"):
                        continue
                    try:
                        payload = json.loads(line[5:].strip())
                    except (ValueError, TypeError):
                        continue
                    with self.lock:
                        choices = payload.get("choices") or []
                        delta = (choices[0].get("delta") or {}) if choices else {}
                        self.content += delta.get("content") or ""
                        self.reasoning += reasoning_from_delta(delta)
                        self.content += payload.get("screenshots_markdown") or ""
                        if payload.get("error"):
                            self.error = str(payload["error"])


class JobRegistry:
    def __init__(self):
        self.lock = threading.RLock()
        self.jobs = {}

    def get(self, user_id, conversation_id):
        with self.lock:
            job = self.jobs.get(conversation_id)
            return job if job and job.user_id == user_id else None

    def start(self, user_id, conversation_id, model, user_text, base_message_count, run, preserved_reply=None):
        with self.lock:
            now = time.time()
            for key, old in list(self.jobs.items()):
                if old.finished_at and now - old.finished_at > 3600:
                    del self.jobs[key]
            old = self.jobs.get(conversation_id)
            if old and (old.user_id != user_id or old.status == "running"):
                raise ValueError("This conversation already has a response in progress.")
            job = ChatJob(user_id, conversation_id, model, user_text, base_message_count, preserved_reply)
            self.jobs[conversation_id] = job

        def worker():
            try:
                if not job.cancel.is_set():
                    run(job)
            except Exception as exc:
                with job.lock:
                    job.error = str(exc)
            finally:
                with job.lock:
                    job.status = "stopped" if job.cancel.is_set() else ("error" if job.error else "completed")
                    job.finished_at = time.time()

        threading.Thread(target=worker, daemon=True).start()
        return job


registry = JobRegistry()
