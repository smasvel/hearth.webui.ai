"""Hearth-MTX command line and local OpenAI-compatible service."""

import argparse
import codecs
import json
import math
import struct
import sys
import time
import uuid
from pathlib import Path

from flask import Flask, Response, request

from chat import Renderer, StreamingToolCallParser
from engine import Model
from gguf import BLOCKS, weights
from packed import verify_projections
from sampling import Sampler
from service import Service, catalog, gguf_management, model_id


def failure(message, status=400):
    return {
        "error": {
            "message": str(message),
            "type": "invalid_request_error" if status < 500 else "server_error",
        }
    }, status


def responses(service, body, chat, active):
    model, context, name = service.model, service.context, service.name
    tools, thinking = [], False
    if chat:
        prompt, tools, thinking = Renderer(model).prompt(body)
    else:
        prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("Expected a text prompt")
    ids = model.codec.encode(prompt)
    limit = body.get("max_completion_tokens", body.get("max_tokens"))
    if limit is None or limit == -1:
        limit = min(4096, context - len(ids))
    if chat and type(limit) is int and limit > 0 and len(ids) < context:
        # OpenCode sends the configured output ceiling even near the context boundary.
        limit = min(limit, context - len(ids))
    if type(limit) is not int or limit <= 0 or not ids or len(ids) + limit > context:
        raise ValueError(
            f"Request needs {len(ids)} prompt tokens and {limit} output tokens, context is {context}"
        )
    sampler = Sampler(body, ids)
    stops = body.get("stop") or []
    if isinstance(stops, str):
        stops = [stops]
    if not isinstance(stops, list) or any(
        not isinstance(s, str) or not s for s in stops
    ):
        raise ValueError("Expected nonempty stop strings")
    ngram = int(body.get("ngram", 0))
    if not 0 <= ngram <= 64:
        raise ValueError("ngram must be 0 through 64")
    checkpoints = []
    if tools and "</tools>" in prompt:
        checkpoints.append(
            len(model.codec.encode(prompt.rsplit("</tools>", 1)[0] + "</tools>"))
        )
    stream = bool(body.get("stream"))
    base = {
        "id": active["id"],
        "model": name,
        "created": int(time.time()),
        "object": ("chat.completion.chunk" if stream else "chat.completion")
        if chat
        else "text_completion",
    }

    def result(delta, reason=None):
        choice = {"index": 0, "finish_reason": reason}
        if chat:
            choice["delta" if stream else "message"] = delta
        else:
            choice["text"] = delta.get("content", "")
        return dict(base, choices=[choice])

    def generate():
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        parser = StreamingToolCallParser(tools, start_in_think=thinking)
        stats, count, pending = {}, 0, ""
        message = {"role": "assistant", "content": ""}
        if stream and chat:
            yield result(message.copy())

        def emit(text, final=False):
            if not chat:
                if stream and text:
                    yield result({"content": text})
                else:
                    message["content"] += text
                return
            events = parser.feed(text)
            if final:
                events.extend(parser.finalize())
            for event in events:
                if event["kind"] == "tool_call":
                    call = event["tool_call"]
                    message.setdefault("tool_calls", []).append(call)
                    delta = {"tool_calls": [dict(call, index=event["index"])]}
                else:
                    key = (
                        "content" if event["kind"] == "content" else "reasoning_content"
                    )
                    delta = {key: event["text"]}
                    message[key] = message.get(key, "") + event["text"]
                if stream:
                    yield result(delta)

        start = time.monotonic()
        reason = "stop"
        for token in model.generate(
            ids,
            limit,
            stats,
            sampler=sampler,
            cancel=active["cancel"],
            prefix=service.prefix,
            progress=True,
            checkpoints=checkpoints,
            ngram=ngram,
        ):
            active["last"] = time.monotonic()
            if token is None:
                active["progress"] = {
                    "processed": stats["processed"],
                    "cache": stats["cached"],
                    "total": len(ids),
                }
                if stream:
                    yield dict(
                        base,
                        choices=[],
                        prompt_progress=active["progress"],
                    )
                continue
            count += 1
            pending += decoder.decode(model.codec.piece(token))
            hit = min((pending.index(s) for s in stops if s in pending), default=None)
            if hit is not None:
                pending = pending[:hit]
                break
            held = max(
                (
                    n
                    for s in stops
                    for n in range(1, min(len(s), len(pending) + 1))
                    if pending.endswith(s[:n])
                ),
                default=0,
            )
            split = len(pending) - held
            yield from emit(pending[:split])
            pending = pending[split:]
        else:
            if count == limit:
                reason = "length"
        yield from emit(pending + decoder.decode(b"", final=True), True)
        if parser.tool_call_count:
            reason = "tool_calls"
            message["content"] = message["content"] or None
        final = result({} if stream else message, reason)
        decode_ms = max(0.001, (time.monotonic() - start) * 1000 - stats["prefill_ms"])
        speed = round(1000 * count / decode_ms, 3)
        final["usage"] = {
            "prompt_tokens": len(ids),
            "completion_tokens": count,
            "total_tokens": len(ids) + count,
            "prompt_tokens_details": {"cached_tokens": stats["cached"]},
            "decoding_speed_tps": speed,
        }
        final["mtp"] = {key: stats[key] for key in ("drafted", "accepted")}
        final["hearth_mtx_timings"] = {
            "prefill_ms": stats["prefill_ms"],
            "decode_ms": decode_ms,
            "decode_tok_per_s": speed,
        }
        yield final

    return generate()


def create_app(model, name, context, **options):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
    service = Service(model, name, context, **options)

    @app.get("/health")
    @app.get("/v1/mtx/status")
    def health():
        active = service.active
        return {
            "status": "ok",
            "model": service.name if service.model else None,
            "active_request": active["id"] if active else None,
            "cache_entries": len(service.prefix.memory),
            "cache_slots": service.slots,
            "persistent_cache": bool(service.directory and service.slots),
            "device": service.model.backend.device if service.model else None,
            "context_length": service.context if service.model else None,
            "capabilities": {
                "tools": True,
                "reasoning": True,
                "prompt_progress": True,
                "cancel": True,
            },
            "prompt_progress": active.get("progress") if active else None,
        }

    @app.post("/v1/mtx/verify")
    def verify():
        with service.lock:
            if service.model is None:
                return failure("Load a model first", 409)
            result = verify_projections(service.model)
            if not result["relative_max_errors"]:
                return failure("No packed matrices in this runtime", 409)
            return result, 200 if result["ok"] else 503

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": list(service.inventory())}

    @app.post("/v1/cancel")
    def cancel():
        body = request.get_json(silent=True)
        if body is not None and not isinstance(body, dict):
            return failure("Expected JSON object")
        return {
            "ok": True,
            "cancelled": service.cancel(body or {}),
        }

    @app.post("/v1/delete")
    def delete():
        body = request.get_json(silent=True)
        if (
            not isinstance(body, dict)
            or not isinstance(body.get("model"), str)
            or not body["model"]
        ):
            return failure("An explicit model ID is required")
        if not service.lock.acquire(blocking=False):
            return failure(
                "Model server busy. Retry after the current operation finishes.", 409
            )
        try:
            count = service.delete(
                body["model"], request.headers.get("X-Hearth-Delete", "")
            )
            return {"ok": True, "deleted": body["model"], "part_count": count}
        except PermissionError as exc:
            return failure(exc, 403)
        except (ValueError, OSError) as exc:
            return failure(exc, 409)
        finally:
            service.lock.release()

    @app.post("/v1/load")
    @app.post("/v1/unload")
    def manage():
        body = request.get_json(silent=True) or {}
        if not isinstance(body, dict):
            return failure("Expected JSON object")
        target = model_id(body, service.name)
        service.refresh()
        if target not in service.paths:
            return failure("Unknown model", 404)
        if request.path.endswith("/unload"):
            service.cancel(body)
        with service.lock:
            if request.path.endswith("/unload"):
                unloaded = []
                if target == service.name and service.model:
                    service.model = None
                    service.prefix.memory.clear()
                    unloaded.append(target)
                return {"ok": True, "state": "not-loaded", "unloaded": unloaded}
            try:
                context = int(
                    body.get("context_length")
                    or body.get("ctx_size")
                    or body.get("n_ctx")
                    or service.default_context
                )
                service.load(target, context)
                return {
                    "ok": True,
                    "model": target,
                    "state": "loaded",
                    "loaded_context_length": service.context,
                }
            except (ValueError, TypeError, KeyError, OSError, struct.error) as exc:
                return failure(exc)

    @app.post("/v1/chat/completions")
    @app.post("/v1/completions")
    def complete():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return failure("Expected JSON object")
        chat = request.path.endswith("/chat/completions")
        service.lock.acquire()
        active = service.begin(("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex)

        def finish():
            if service.active is active:
                service.active = None
                service.lock.release()

        streaming = False
        try:
            target = model_id(body, service.name)
            service.refresh()
            if target not in service.paths:
                return failure("Unknown model", 404)
            if not service.model or target != service.name:
                service.load(target, service.default_context)
            active["model"] = target
            events = responses(service, body, chat, active)
            if not body.get("stream"):
                return next(events)

            def stream():
                try:
                    for ev in events:
                        yield "data: " + json.dumps(ev) + "\n\n"
                except (
                    ValueError,
                    KeyError,
                    TypeError,
                    RuntimeError,
                    OSError,
                    IndexError,
                    MemoryError,
                ) as exc:
                    yield "data: " + json.dumps(failure(exc, 503)[0]) + "\n\n"
                finally:
                    finish()
                yield "data: [DONE]\n\n"

            response = Response(
                stream(),
                mimetype="text/event-stream",
                headers={
                    "Cache-Control": "no-cache, no-transform",
                    "X-Accel-Buffering": "no",
                },
            )
            response.call_on_close(finish)
            streaming = True
            return response
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            return failure(exc)
        except (RuntimeError, OSError) as exc:
            return failure(exc, 503)
        finally:
            if not streaming:
                finish()

    return app


def main():
    parser = argparse.ArgumentParser(
        description="Hearth-MTX local GGUF inference and OpenAI-compatible chat"
    )
    parser.add_argument("-m", "--model", type=Path)
    parser.add_argument(
        "--device", choices=("auto", "numpy", "cpu", "metal"), default="auto"
    )
    parser.add_argument(
        "--opencode-config",
        action="store_true",
        help="Print a standalone OpenCode provider configuration and exit",
    )
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--mtp", choices=("auto", "off", "on"), default="auto")
    parser.add_argument(
        "--mtp-model",
        type=Path,
        help="Matching Qwen3.5 GGUF containing only the NextN block",
    )
    parser.add_argument("-p", "--prompt")
    parser.add_argument("-n", "--max-tokens", type=int, default=64)
    parser.add_argument("-c", "--context", type=int, default=2048)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5016)
    parser.add_argument("--parallel", type=int, choices=[1], default=1)
    parser.add_argument("-ngl", type=int, choices=[0], default=0)
    parser.add_argument("--models-dir", type=Path, action="append", default=[])
    parser.add_argument(
        "--cache-dir", type=Path, help="Persist prefixes under this private directory"
    )
    parser.add_argument("--cache-slots", type=int, choices=range(9), default=8)
    parser.add_argument("--stall-timeout", type=int, default=300)
    args = parser.parse_args()
    try:
        if args.mtp_model and args.models_dir:
            raise ValueError("Select a single trunk for --mtp-model")
        if args.context < 1 or args.stall_timeout < 0:
            raise ValueError("Invalid context or stall timeout")
        if not args.model and (
            args.inspect or args.prompt is not None or args.mtp_model
        ):
            raise ValueError("Supply -m for single-model operations")
        paths = catalog(args.model, args.models_dir)
        if not paths and not args.models_dir:
            raise ValueError("Supply -m or --models-dir containing GGUF files")
        name = next(iter(paths), "")
        if args.opencode_config:
            models = {}
            for key, path in paths.items():
                metadata, _ = weights(path, inspect=True)
                ctx = min(
                    args.context,
                    metadata.get(
                        metadata["general.architecture"] + ".context_length",
                        args.context,
                    ),
                )
                models[key] = {
                    "name": key,
                    "capabilities": {"tools": True},
                    "limit": {"context": ctx, "output": min(4096, max(1, ctx // 4))},
                }
            provider = {
                "name": "Hearth-MTX",
                "package": "aisdk:@ai-sdk/openai-compatible",
                "settings": {
                    "baseURL": f"http://127.0.0.1:{args.port}/v1",
                    "apiKey": "local",
                    "headerTimeout": 900000,
                    "chunkTimeout": 900000,
                },
                "models": models,
            }
            print(
                json.dumps(
                    {
                        "model": "hearth-mtx/" + name,
                        "providers": {"hearth-mtx": provider},
                    },
                    indent=2,
                )
            )
            return
        if args.inspect:
            meta, tensors = weights(args.model, inspect=True)
            print(
                json.dumps(
                    {
                        "architecture": meta["general.architecture"],
                        "tensors": len(tensors),
                        "tensor_types": sorted(
                            {kind for _, kind, _ in tensors.values()}
                        ),
                        "unsupported_types": sorted(
                            {kind for _, kind, _ in tensors.values()} - BLOCKS.keys()
                        ),
                        "expert_count": meta.get(
                            meta["general.architecture"] + ".expert_count", 0
                        ),
                        "float32_bytes": sum(
                            math.prod(t[0]) * 4 for t in tensors.values()
                        ),
                        "nextn": any(
                            k.endswith(".nextn.eh_proj.weight") for k in tensors
                        ),
                    }
                )
            )
            return
        model = (
            Model(args.model, args.mtp, args.mtp_model, args.device)
            if args.model
            else None
        )
        if args.prompt is not None:
            context = min(args.context, model.p["context_length"])
            ids = model.codec.encode(args.prompt)
            if len(ids) + args.max_tokens > context:
                raise ValueError("Context exceeded")
            stats = {}
            for token in model.generate(ids, args.max_tokens, stats):
                sys.stdout.buffer.write(model.codec.piece(token))
                sys.stdout.buffer.flush()
            print()
            print(json.dumps(stats), file=sys.stderr)
        else:
            app = create_app(
                model,
                name,
                args.context,
                paths=paths,
                roots=args.models_dir,
                model_path=args.model,
                options={
                    "device": args.device,
                    "mtp": args.mtp,
                    "mtp_model": args.mtp_model,
                },
                directory=args.cache_dir,
                slots=args.cache_slots,
                timeout=args.stall_timeout,
                delete_key=gguf_management.deletion_key(create=True),
            )
            del model
            app.run(host=args.host, port=args.port, threaded=True)
    except (ValueError, KeyError, OSError, struct.error, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
