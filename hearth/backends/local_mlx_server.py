"""Lightweight local OpenAI-compatible HTTP server for Apple Silicon MLX models.

Supports two local model layouts under one unified OpenAI SSE interface:
  1. LookAtMyQuant packed / split-flash checkpoints (`runtime_mlx.Runtime`),
     such as `qwen4-packed-1-split` (hot experts in RAM + cold experts streamed
     from SSD so 35B MoE models fit on an 8 GB Mac).
  2. Standard Apple Silicon MLX checkpoints (`mlx_lm.load` + `stream_generate`).

Managed as a child subprocess by `hearth.backends.local_mlx_client` so unloading
terminates the worker process and returns 100% of Metal GPU / unified RAM to macOS.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator


_LOOKATMYQUANT_PREFIXES = (
    "qwen4-packed",
    "inkling",
    "turbo4",
    "opgraph",
)


def detect_model_kind(model_dir: Path) -> str:
    """Return 'lookatmyquant' for packed/split LookAtMyQuant repos, else 'mlx'."""
    manifest_path = model_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = {}
        fmt = str(manifest.get("format") or "").strip().lower()
        if any(fmt.startswith(prefix) for prefix in _LOOKATMYQUANT_PREFIXES):
            return "lookatmyquant"
        if "ram_weights_gb" in manifest and "flash_cold_gb" in manifest:
            return "lookatmyquant"
    if (model_dir / "lamq.json").is_file() or (model_dir / "artifact.json").is_file():
        return "lookatmyquant"
    return "mlx"


def read_max_context_length(model_dir: Path) -> int | None:
    """Extract max_position_embeddings from config.json when present."""
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, dict):
        return None
    candidates = [cfg]
    text_cfg = cfg.get("text_config")
    if isinstance(text_cfg, dict):
        candidates.insert(0, text_cfg)
    for section in candidates:
        for key in ("max_position_embeddings", "max_seq_len", "n_positions", "seq_length"):
            val = section.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val >= 512:
                return val
    return None


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Convert OpenAI-style chat messages (including content block lists) to plain text roles."""
    out: list[dict[str, str]] = []
    for raw in messages or []:
        if not isinstance(raw, dict):
            continue
        role = str(raw.get("role") or "user").strip() or "user"
        content = raw.get("content")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text") or ""))
            text = "\n".join(p for p in parts if p)
        elif content is None:
            text = ""
        else:
            text = str(content)
        out.append({"role": role, "content": text})
    return out


class ThinkStreamParser:
    """Incrementally separates `<think>...</think>` and `<|content_thinking|>...<|content_text|>`
    spans into reasoning vs content deltas, stripping model-turn control markers."""

    _OPEN_TAGS = ("<think>", "<|content_thinking|>")
    _CLOSE_TAGS = ("</think>", "<|content_text|>")
    _STRIP_TAGS = ("<|message_model|>", "<|end_turn|>", "<|end_message|>", "<|endoftext|>")

    def __init__(self, *, start_in_thinking: bool = False) -> None:
        self._in_thinking = start_in_thinking
        self._buf = ""

    def feed(self, text: str) -> list[tuple[str, str]]:
        """Consume a streamed text chunk and return `[('reasoning'|'content', delta), ...]`."""
        if not text:
            return []
        self._buf += text
        events: list[tuple[str, str]] = []
        while self._buf:
            for strip_tag in self._STRIP_TAGS:
                if strip_tag in self._buf:
                    self._buf = self._buf.replace(strip_tag, "")
            if not self._buf:
                break
            tags = self._CLOSE_TAGS if self._in_thinking else self._OPEN_TAGS
            kind = "reasoning" if self._in_thinking else "content"
            best_idx = -1
            best_tag = ""
            for tag in tags:
                idx = self._buf.find(tag)
                if idx != -1 and (best_idx == -1 or idx < best_idx):
                    best_idx = idx
                    best_tag = tag
            if best_idx != -1:
                if best_idx > 0:
                    events.append((kind, self._buf[:best_idx]))
                self._buf = self._buf[best_idx + len(best_tag):]
                self._in_thinking = not self._in_thinking
                if not self._in_thinking and self._buf.startswith("\n"):
                    self._buf = self._buf[1:]
                continue
            # Keep a trailing partial match of any active/strip tag buffered until the next chunk.
            hold = 0
            all_tags = tags + self._STRIP_TAGS
            for tag in all_tags:
                max_check = min(len(self._buf), len(tag) - 1)
                for n in range(max_check, 0, -1):
                    if tag.startswith(self._buf[-n:]):
                        if n > hold:
                            hold = n
                        break
            emit_len = len(self._buf) - hold
            if emit_len > 0:
                events.append((kind, self._buf[:emit_len]))
                self._buf = self._buf[emit_len:]
            break
        return events

    def flush(self) -> list[tuple[str, str]]:
        if not self._buf:
            return []
        kind = "reasoning" if self._in_thinking else "content"
        leftover = self._buf
        self._buf = ""
        return [(kind, leftover)]


def _parse_enable_thinking(payload: dict[str, Any]) -> bool:
    if isinstance(payload.get("enable_thinking"), bool):
        return payload["enable_thinking"]
    ctk = payload.get("chat_template_kwargs")
    if isinstance(ctk, dict) and isinstance(ctk.get("enable_thinking"), bool):
        return ctk["enable_thinking"]
    return True


def _prompt_starts_in_thinking(prompt_text: str) -> bool:
    tail = (prompt_text or "").rstrip()
    return tail.endswith("<think>")


class _BaseDriver:
    runtime_name: str = "mlx"

    def stream(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int | None,
        enable_thinking: bool,
        frequency_penalty: float | None,
        repetition_penalty: float | None,
        stop: list[str],
        cancel_event: threading.Event,
    ) -> Iterator[dict[str, Any]]:
        raise NotImplementedError


class LookAtMyQuantDriver(_BaseDriver):
    runtime_name = "lookatmyquant"

    def __init__(self, model_dir: Path) -> None:
        from runtime_mlx import Runtime

        self._rt = Runtime.load(str(model_dir))
        self._tokenizer = getattr(self._rt, "tokenizer", None)

    def _starts_thinking(self, messages: list[dict[str, str]], enable_thinking: bool) -> bool:
        if not enable_thinking or self._tokenizer is None:
            return False
        try:
            rendered = self._tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            return isinstance(rendered, str) and _prompt_starts_in_thinking(rendered)
        except Exception:
            return False

    def stream(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int | None,
        enable_thinking: bool,
        frequency_penalty: float | None,
        repetition_penalty: float | None,
        stop: list[str],
        cancel_event: threading.Event,
    ) -> Iterator[dict[str, Any]]:
        parser = ThinkStreamParser(start_in_thinking=self._starts_thinking(messages, enable_thinking))
        prompt_tokens = 0
        completion_tokens = 0
        finish_reason = "stop"
        acc_text = ""

        for chunk in self._rt.stream_chat(
            messages,
            max_tokens=max_tokens,
            thinking=enable_thinking,
            temp=max(0.0, float(temperature)),
            top_p=float(top_p) if top_p > 0 else 1.0,
            top_k=max(0, int(top_k)),
            seed=seed,
        ):
            if cancel_event.is_set():
                finish_reason = "cancelled"
                break
            if chunk.prompt_tokens:
                prompt_tokens = int(chunk.prompt_tokens)
            if chunk.generation_tokens:
                completion_tokens = int(chunk.generation_tokens)
            if chunk.finish_reason:
                finish_reason = str(chunk.finish_reason)
            piece = chunk.text or ""
            if piece and stop:
                acc_text += piece
                hit = next((s for s in stop if s and s in acc_text), None)
                if hit is not None:
                    cut = acc_text.index(hit) - (len(acc_text) - len(piece))
                    piece = piece[:max(0, cut)]
                    for kind, delta in parser.feed(piece):
                        yield {"kind": kind, "delta": delta}
                    finish_reason = "stop"
                    break
            for kind, delta in parser.feed(piece):
                yield {"kind": kind, "delta": delta}

        for kind, delta in parser.flush():
            yield {"kind": kind, "delta": delta}

        yield {
            "done": True,
            "finish_reason": finish_reason,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }


class MlxLmDriver(_BaseDriver):
    runtime_name = "mlx-lm"

    def __init__(self, model_dir: Path) -> None:
        import mlx_lm

        self._mlx_lm = mlx_lm
        self._model, self._tokenizer = mlx_lm.load(str(model_dir))

    def _format_prompt(self, messages: list[dict[str, str]], enable_thinking: bool) -> str:
        tok = self._tokenizer
        if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            try:
                rendered = tok.apply_chat_template(
                    list(messages),
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
                if isinstance(rendered, str):
                    return rendered
            except TypeError:
                rendered = tok.apply_chat_template(
                    list(messages),
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if isinstance(rendered, str):
                    return rendered
        lines = [f"{m['role']}: {m['content']}" for m in messages]
        lines.append("assistant:")
        return "\n".join(lines)

    def stream(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int | None,
        enable_thinking: bool,
        frequency_penalty: float | None,
        repetition_penalty: float | None,
        stop: list[str],
        cancel_event: threading.Event,
    ) -> Iterator[dict[str, Any]]:
        import mlx.core as mx
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        if seed is not None:
            mx.random.seed(int(seed))

        prompt = self._format_prompt(messages, enable_thinking)
        parser = ThinkStreamParser(start_in_thinking=_prompt_starts_in_thinking(prompt))
        sampler = make_sampler(
            temp=max(0.0, float(temperature)),
            top_p=float(top_p) if top_p > 0 else 0.0,
            top_k=max(0, int(top_k)),
        )
        lp_kwargs: dict[str, Any] = {}
        if repetition_penalty is not None and float(repetition_penalty) != 1.0:
            lp_kwargs["repetition_penalty"] = float(repetition_penalty)
        if frequency_penalty is not None and float(frequency_penalty) != 0.0:
            lp_kwargs["frequency_penalty"] = float(frequency_penalty)
        logits_processors = make_logits_processors(**lp_kwargs) if lp_kwargs else None

        prompt_tokens = 0
        completion_tokens = 0
        finish_reason = "stop"
        acc_text = ""

        gen_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "sampler": sampler,
        }
        if logits_processors:
            gen_kwargs["logits_processors"] = logits_processors

        for resp in self._mlx_lm.stream_generate(self._model, self._tokenizer, **gen_kwargs):
            if cancel_event.is_set():
                finish_reason = "cancelled"
                break
            prompt_tokens = int(getattr(resp, "prompt_tokens", prompt_tokens) or prompt_tokens)
            completion_tokens = int(getattr(resp, "generation_tokens", completion_tokens) or completion_tokens)
            if getattr(resp, "finish_reason", None):
                finish_reason = str(resp.finish_reason)
            piece = getattr(resp, "text", "") or ""
            if piece and stop:
                acc_text += piece
                hit = next((s for s in stop if s and s in acc_text), None)
                if hit is not None:
                    cut = acc_text.index(hit) - (len(acc_text) - len(piece))
                    piece = piece[:max(0, cut)]
                    for kind, delta in parser.feed(piece):
                        yield {"kind": kind, "delta": delta}
                    finish_reason = "stop"
                    break
            for kind, delta in parser.feed(piece):
                yield {"kind": kind, "delta": delta}

        for kind, delta in parser.flush():
            yield {"kind": kind, "delta": delta}

        yield {
            "done": True,
            "finish_reason": finish_reason,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }


class _ServerState:
    def __init__(self, model_id: str, model_dir: Path, context_length: int | None) -> None:
        self.model_id = model_id
        self.model_dir = model_dir
        self.max_context_length = read_max_context_length(model_dir)
        self.context_length = context_length or self.max_context_length or 32768
        if self.max_context_length and self.context_length > self.max_context_length:
            self.context_length = self.max_context_length
        self.status = "loading"
        self.error: str | None = None
        self.runtime_name = detect_model_kind(model_dir)
        self.driver: _BaseDriver | None = None
        self.gen_lock = threading.Lock()
        self.cancel_event = threading.Event()
        self.stop_worker = threading.Event()
        self.job_queue: queue.Queue = queue.Queue()
        self.server: ThreadingHTTPServer | None = None

    def worker_loop(self) -> None:
        """Load the model and execute all generations on one dedicated OS thread.

        MLX binds CPU/GPU streams per thread; loading and streaming on the same
        thread avoids cross-thread stream errors (e.g. `There is no Stream(cpu, 1)`).
        """
        try:
            kind = detect_model_kind(self.model_dir)
            if kind == "lookatmyquant":
                self.driver = LookAtMyQuantDriver(self.model_dir)
            else:
                self.driver = MlxLmDriver(self.model_dir)
            self.runtime_name = self.driver.runtime_name
            self.status = "ready"
            print(
                f"[hearth-local-mlx] Loaded {self.model_id} via {self.runtime_name} "
                f"(ctx={self.context_length})",
                flush=True,
            )
        except Exception as exc:
            self.status = "error"
            self.error = f"{type(exc).__name__}: {exc}"
            print(f"[hearth-local-mlx] Failed to load {self.model_id}: {self.error}", file=sys.stderr, flush=True)
            return

        while not self.stop_worker.is_set():
            try:
                job = self.job_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if job is None:
                break
            kwargs, out_q = job
            try:
                assert self.driver is not None
                for ev in self.driver.stream(**kwargs):
                    out_q.put(("event", ev))
            except Exception as exc:
                out_q.put(("error", exc))
            finally:
                out_q.put(("end", None))

    def stream_via_worker(self, **kwargs: Any) -> Iterator[dict[str, Any]]:
        out_q: queue.Queue = queue.Queue()
        self.job_queue.put((kwargs, out_q))
        while True:
            kind, payload = out_q.get()
            if kind == "event":
                yield payload
            elif kind == "error":
                raise payload
            else:
                break


def _make_handler(state: _ServerState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            body = self.rfile.read(length)
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                code = 200 if state.status in ("loading", "ready") else 500
                self._send_json(code, {
                    "status": state.status,
                    "model": state.model_id,
                    "runtime": state.runtime_name,
                    "context_length": state.context_length,
                    "max_context_length": state.max_context_length,
                    "error": state.error,
                    "pid": os.getpid(),
                })
                return
            if path == "/v1/models":
                data = []
                if state.status == "ready":
                    data.append({
                        "id": state.model_id,
                        "object": "model",
                        "owned_by": f"hearth-{state.runtime_name}",
                        "state": "loaded",
                        "loaded_context_length": state.context_length,
                        "max_context_length": state.max_context_length,
                    })
                self._send_json(200, {"object": "list", "data": data})
                return
            self._send_json(404, {"error": {"message": f"Unknown route: {path}"}})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/v1/cancel":
                state.cancel_event.set()
                self._send_json(200, {"cancelled": True})
                return
            if path == "/v1/shutdown":
                state.cancel_event.set()
                state.stop_worker.set()
                state.job_queue.put(None)
                self._send_json(200, {"ok": True})
                srv = state.server
                if srv is not None:
                    threading.Thread(target=srv.shutdown, daemon=True).start()
                return
            if path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": f"Unknown route: {path}"}})
                return
            if state.status != "ready" or state.driver is None:
                detail = state.error or f"Model is {state.status}."
                self._send_json(503, {"error": {"message": detail}})
                return
            try:
                payload = self._read_json()
            except ValueError as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON body: {exc}"}})
                return

            messages = normalize_messages(payload.get("messages") or [])
            if not messages:
                self._send_json(400, {"error": {"message": "'messages' must be a non-empty list"}})
                return

            stream = bool(payload.get("stream", False))
            max_tokens = payload.get("max_tokens")
            if not isinstance(max_tokens, int) or max_tokens <= 0:
                max_tokens = 4096
            temperature = float(payload.get("temperature", 0.7))
            top_p = float(payload.get("top_p", 0.95))
            top_k = int(payload.get("top_k", 0) or 0)
            seed = payload.get("seed")
            seed = int(seed) if isinstance(seed, int) else None
            enable_thinking = _parse_enable_thinking(payload)
            frequency_penalty = payload.get("frequency_penalty")
            repetition_penalty = payload.get("repetition_penalty") or payload.get("repeat_penalty")
            raw_stop = payload.get("stop")
            if isinstance(raw_stop, str):
                stop = [raw_stop]
            elif isinstance(raw_stop, list):
                stop = [str(s) for s in raw_stop if s]
            else:
                stop = []

            completion_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            with state.gen_lock:
                state.cancel_event.clear()
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    try:
                        usage = None
                        finish_reason = "stop"
                        for ev in state.stream_via_worker(
                            messages=messages,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            seed=seed,
                            enable_thinking=enable_thinking,
                            frequency_penalty=frequency_penalty,
                            repetition_penalty=repetition_penalty,
                            stop=stop,
                            cancel_event=state.cancel_event,
                        ):
                            if ev.get("done"):
                                usage = ev.get("usage")
                                finish_reason = str(ev.get("finish_reason") or "stop")
                                continue
                            delta_obj = (
                                {"reasoning_content": ev["delta"]}
                                if ev.get("kind") == "reasoning"
                                else {"content": ev["delta"]}
                            )
                            chunk = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": state.model_id,
                                "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                            }
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                            self.wfile.flush()

                        final_chunk: dict[str, Any] = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": state.model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        }
                        if usage:
                            final_chunk["usage"] = usage
                        self.wfile.write(f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        state.cancel_event.set()
                    except Exception as exc:
                        err_chunk = {"error": {"message": f"Generation failed: {exc}"}}
                        try:
                            self.wfile.write(f"data: {json.dumps(err_chunk)}\n\n".encode("utf-8"))
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                        except OSError:
                            pass
                    return

                # Non-streaming response
                content_parts: list[str] = []
                reasoning_parts: list[str] = []
                usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
                finish_reason = "stop"
                try:
                    for ev in state.stream_via_worker(
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        seed=seed,
                        enable_thinking=enable_thinking,
                        frequency_penalty=frequency_penalty,
                        repetition_penalty=repetition_penalty,
                        stop=stop,
                        cancel_event=state.cancel_event,
                    ):
                        if ev.get("done"):
                            usage = ev.get("usage") or usage
                            finish_reason = str(ev.get("finish_reason") or "stop")
                        elif ev.get("kind") == "reasoning":
                            reasoning_parts.append(ev["delta"])
                        else:
                            content_parts.append(ev["delta"])
                except Exception as exc:
                    self._send_json(500, {"error": {"message": f"Generation failed: {exc}"}})
                    return
                message: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
                if reasoning_parts:
                    message["reasoning_content"] = "".join(reasoning_parts)
                self._send_json(200, {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": state.model_id,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
                    "usage": usage,
                })

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hearth local Apple Silicon MLX model server")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5017)
    parser.add_argument("--context-length", type=int, default=None)
    args = parser.parse_args(argv)

    model_dir = Path(args.model_dir).expanduser().resolve()
    if not model_dir.is_dir():
        print(f"[hearth-local-mlx] Model directory not found: {model_dir}", file=sys.stderr, flush=True)
        return 2

    state = _ServerState(args.model_id, model_dir, args.context_length)

    class ReusableThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    server = ReusableThreadingHTTPServer((args.host, args.port), _make_handler(state))
    state.server = server

    def _handle_signal(_signum, _frame):
        state.cancel_event.set()
        state.stop_worker.set()
        state.job_queue.put(None)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    worker = threading.Thread(target=state.worker_loop, daemon=True)
    worker.start()

    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        state.stop_worker.set()
        state.job_queue.put(None)
        server.server_close()
    return 0 if state.status != "error" else 1


if __name__ == "__main__":
    raise SystemExit(main())
