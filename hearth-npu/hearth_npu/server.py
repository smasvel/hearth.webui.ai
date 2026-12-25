#!/usr/bin/env python3
"""OpenAI-compatible AMD NPU2 (AIE2P) inference backend server (FLM-style architecture)."""
from __future__ import annotations

import argparse
import faulthandler
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
import uuid

# Keep BLAS single-threaded so OpenBLAS/MKL worker pools never contend with our
# C++20 OpenMP AVX-512 VNNI thread pool (prevents 3x-10x prefill thrashing).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("BLIS_NUM_THREADS", "1")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

log = logging.getLogger("hearth_npu")
if not log.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(levelname)s [%(threadName)s] %(message)s"))
    log.addHandler(_handler)
log.setLevel(getattr(logging, os.environ.get("HEARTH_NPU_LOG_LEVEL", "INFO").upper(), logging.INFO))

from flask import Flask, Response, jsonify, request, stream_with_context

from hearth_npu import __version__
from hearth_npu.generic_engine import GenericNpuEngine
from hearth_npu.inkling2_engine import Inkling2NpuEngine
from hearth_npu.qwen4_engine import Qwen4AutoregressiveEngine
from hearth_npu.qwen4_layer import run_qwen4_layer_step, verify_qwen4_moe_block
from hearth_npu.runtime import NpuGemmEngine, discover_models, discover_q4nx_models
from hearth_npu.tool_parser import StreamingToolCallParser, extract_tool_calls_and_reasoning

SUPPORTED_ARCHITECTURES = frozenset({"qwen4exp", "qwen35", "dense_transformer", "inkling2_loop"})


def create_app(*, engine: NpuGemmEngine | None = None, models_dir=None, gguf_dirs=None) -> Flask:
    app = Flask("hearth-npu")
    npu = engine or NpuGemmEngine()
    qwen4_runners: dict[str, Qwen4AutoregressiveEngine | GenericNpuEngine] = {}

    # --- Request observability & stall watchdog --------------------------------
    # Tracks in-flight chat generations so we can see queue depth, log first-event
    # latency (lock wait + prefill start), dump thread stacks when a request makes
    # zero progress for a while, and optionally cancel truly stuck generations.
    active_lock = threading.Lock()
    active_requests: dict[str, dict] = {}
    wd_enabled = os.environ.get("HEARTH_NPU_WATCHDOG", "1") != "0"
    wd_interval = float(os.environ.get("HEARTH_NPU_WATCHDOG_INTERVAL_S", "30"))
    wd_warn_s = float(os.environ.get("HEARTH_NPU_WATCHDOG_WARN_S", "300"))
    wd_cancel_s = float(os.environ.get("HEARTH_NPU_WATCHDOG_CANCEL_S", "600"))
    wd_heartbeat_s = float(os.environ.get("HEARTH_NPU_WATCHDOG_HEARTBEAT_S", "300"))

    def _engine_busy(runner) -> str:
        """Non-blocking snapshot of engine/device busy state for diagnostics."""
        parts = []
        eng_lock = getattr(runner, "_lock", None)
        if eng_lock is not None:
            parts.append(f"engine_lock={'held' if eng_lock.locked() else 'free'}")
        gemm_lock = getattr(npu, "_lock", None)
        if gemm_lock is not None:
            parts.append(f"gemm_lock={'held' if gemm_lock.locked() else 'free'}")
        with active_lock:
            parts.append(f"inflight={len(active_requests)}")
        return " ".join(parts)

    def _register(req_id: str, model_id: str, runner, stream: bool) -> None:
        with active_lock:
            depth = sum(1 for a in active_requests.values() if a["model"] == model_id)
            active_requests[req_id] = {
                "model": model_id, "runner": runner, "stream": stream,
                "started": time.monotonic(), "last_progress": time.monotonic(),
                "events": 0, "warned": False, "cancelled": False, "depth": depth,
            }
        log.info("chat recv id=%s model=%s stream=%s queued_behind=%d %s",
                 req_id, model_id, stream, depth, _engine_busy(runner))

    def _touch(req_id: str) -> None:
        with active_lock:
            a = active_requests.get(req_id)
            if a is not None:
                a["last_progress"] = time.monotonic()
                a["events"] += 1

    def _is_cancelled(req_id: str) -> bool:
        with active_lock:
            a = active_requests.get(req_id)
            return bool(a is not None and a.get("cancelled"))

    def _finish(req_id: str, status: str = "ok") -> None:
        with active_lock:
            a = active_requests.pop(req_id, None)
        if a is None:
            return
        log.info("chat %s id=%s model=%s elapsed=%.1fs events=%d queued_behind=%d",
                 status, req_id, a["model"], time.monotonic() - a["started"], a["events"], a["depth"])

    def _watchdog() -> None:
        last_beat = time.monotonic()
        while True:
            time.sleep(wd_interval)
            now = time.monotonic()
            with active_lock:
                items = list(active_requests.items())
            # Heartbeat: periodic queue-depth / busy-state trace while anything is in flight,
            # so a stall leaves a timeline even before the warn threshold is reached.
            if items and (now - last_beat) >= wd_heartbeat_s:
                last_beat = now
                oldest_idle = max((now - a["last_progress"]) for _rid, a in items)
                stuck = [f"{rid}(idle {now - a['last_progress']:.0f}s,ev {a['events']})" for rid, a in items
                         if (now - a["last_progress"]) >= wd_warn_s]
                log.info("QUEUE HEARTBEAT inflight=%d oldest_idle=%.0fs%s", len(items), oldest_idle,
                         f" stalled={stuck}" if stuck else "")
            for rid, a in items:
                idle = now - a["last_progress"]
                if idle >= wd_warn_s and not a.get("warned"):
                    a["warned"] = True
                    rss_gb = 0.0
                    try:
                        with open("/proc/self/statm") as f:
                            rss_gb = int(f.read().split()[1]) * 4096 / (1024 ** 3)
                    except OSError:
                        pass
                    last_err = getattr(npu, "last_error", None)
                    log.warning("STALL WARN id=%s model=%s no-progress %.0fs events=%d queued_behind=%d rss=%.1fGB %s last_error=%s; dumping thread stacks",
                                rid, a["model"], idle, a["events"], a["depth"], rss_gb,
                                _engine_busy(a["runner"]), last_err)
                    faulthandler.dump_traceback(all_threads=True)
                # Cancel check runs on every tick (independent of the one-shot warn above).
                if wd_cancel_s > 0 and idle >= wd_cancel_s and not a.get("cancelled"):
                    a["cancelled"] = True
                    if a["events"] > 0:
                        # Generation started but made no progress: cancel inside the engine
                        # (sets _cancel_event + hearth_qwen4_set_cancel so C++ unwinds too).
                        log.error("WATCHDOG cancelling stuck generation id=%s model=%s (idle %.0fs, events=%d)",
                                  rid, a["model"], idle, a["events"])
                        try:
                            a["runner"].request_cancel()
                        except Exception as exc:
                            log.error("watchdog cancel failed for %s: %s", rid, exc)
                    else:
                        # Never produced an event: queued behind a stuck generation holding the
                        # engine lock. Don't touch the shared cancel flag (would hit whoever
                        # holds the lock); mark it so the request aborts as soon as it starts.
                        log.error("WATCHDOG marking never-started request for skip id=%s model=%s (idle %.0fs, queued behind stuck generation)",
                                  rid, a["model"], idle)

    if wd_enabled:
        threading.Thread(target=_watchdog, name="stall-watchdog", daemon=True).start()
        log.info("stall watchdog on: interval=%.0fs warn>%.0fs cancel>%.0fs heartbeat>%.0fs (env HEARTH_NPU_WATCHDOG*)",
                 wd_interval, wd_warn_s, wd_cancel_s, wd_heartbeat_s)

    def _get_runner(model_entry: dict) -> Qwen4AutoregressiveEngine | GenericNpuEngine | Inkling2NpuEngine:
        mid = model_entry["id"]
        runner = qwen4_runners.get(mid)
        if runner is None:
            arch = model_entry.get("architecture")
            gguf_path = model_entry.get("gguf_path")
            kwargs = {"gguf_path": Path(gguf_path)} if gguf_path else {"model_dir": Path(model_entry["path"])}
            if arch == "qwen4exp":
                runner = Qwen4AutoregressiveEngine(npu, **kwargs)
            elif arch == "inkling2_loop":
                runner = Inkling2NpuEngine(npu, **kwargs)
            else:
                runner = GenericNpuEngine(npu, **kwargs)
            qwen4_runners[mid] = runner
        return runner

    @app.get("/health")
    def health():
        return jsonify({
            "status": "ok",
            "service": "hearth-npu",
            "version": __version__,
            "npu": npu.status(),
        })

    @app.get("/v1/npu/status")
    def npu_status():
        return jsonify({
            "version": __version__,
            "npu": npu.status(),
            "models": discover_models(models_dir, gguf_dirs),
        })

    @app.post("/v1/npu/gemm_verify")
    def gemm_verify():
        payload = request.get_json(silent=True) or {}
        seed = int(payload.get("seed", 42))
        try:
            result = npu.run_bf16_gemm_verify(seed=seed)
            return jsonify(result), 200
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc), "npu": npu.status()}), 503

    @app.post("/v1/npu/gemm_8col_verify")
    def gemm_8col_verify():
        payload = request.get_json(silent=True) or {}
        seed = int(payload.get("seed", 42))
        try:
            result = npu.run_bf16_gemm_8col_verify(seed=seed)
            return jsonify(result), 200
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc), "npu": npu.status()}), 503

    @app.post("/v1/npu/q4k_expert_verify")
    def q4k_expert_verify():
        payload = request.get_json(silent=True) or {}
        layer = int(payload.get("layer", 0))
        expert = int(payload.get("expert", 0))
        proj = str(payload.get("proj", "gate"))
        seed = int(payload.get("seed", 42))
        try:
            result = npu.run_q4k_qwen4_expert_verify(layer=layer, expert=expert, proj=proj, seed=seed)
            return jsonify(result), 200
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc), "npu": npu.status()}), 503

    @app.post("/v1/npu/q8nx_verify")
    def q8nx_verify():
        payload = request.get_json(silent=True) or {}
        layer = int(payload.get("layer", 0))
        tensor = str(payload.get("tensor", "share_gate"))
        seed = int(payload.get("seed", 42))
        try:
            result = npu.run_q8nx_verify(layer=layer, tensor=tensor, seed=seed)
            return jsonify(result), 200
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc), "npu": npu.status()}), 503

    @app.post("/v1/npu/qwen4_moe_verify")
    def qwen4_moe_verify():
        payload = request.get_json(silent=True) or {}
        layer = int(payload.get("layer", 0))
        seed = int(payload.get("seed", 42))
        try:
            result = verify_qwen4_moe_block(npu, layer=layer, seed=seed)
            return jsonify(result), 200
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc), "npu": npu.status()}), 503

    @app.post("/v1/npu/qwen4_layer_step")
    def qwen4_layer_step():
        payload = request.get_json(silent=True) or {}
        layer = int(payload.get("layer", 0))
        token_id = int(payload.get("token_id", 151644))
        seed = int(payload.get("seed", 42))
        try:
            result = run_qwen4_layer_step(npu, layer=layer, token_id=token_id, seed=seed)
            return jsonify(result), 200
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc), "npu": npu.status()}), 503

    @app.post("/v1/npu/m6_verify")
    def m6_verify():
        payload = request.get_json(silent=True) or {}
        layer = int(payload.get("layer", 0))
        seed = int(payload.get("seed", 42))
        try:
            result = npu.run_m6_fast_verify(layer=layer, seed=seed)
            return jsonify(result), 200
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc), "npu": npu.status()}), 503

    @app.post("/v1/npu/m7_verify")
    def m7_verify():
        payload = request.get_json(silent=True) or {}
        layer = int(payload.get("layer", 0))
        seed = int(payload.get("seed", 42))
        try:
            result = npu.run_m7_verify(layer=layer, seed=seed)
            return jsonify(result), 200
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc), "npu": npu.status()}), 503

    def _enrich_usage(usage: dict, timings: dict) -> dict:
        out = dict(usage or {})
        if isinstance(timings, dict):
            decode_tps = timings.get("decode_tok_per_s")
            if isinstance(decode_tps, (int, float)) and decode_tps > 0:
                out["decoding_speed_tps"] = round(float(decode_tps), 3)
            wall_ms = float(timings.get("prefill_ms") or 0.0) + float(timings.get("decode_ms") or 0.0)
            npu_ms = float(timings.get("prefill_npu_kernel_ms") or 0.0) + float(timings.get("decode_npu_kernel_ms") or 0.0)
            if wall_ms > 0 and npu_ms > 0:
                npu_pct = round(min(100.0, (npu_ms / wall_ms) * 100.0), 1)
                tops_max = 50.0  # AMD Ryzen AI XDNA2 (AIE2P) peak INT8 TOPS
                out["npu_percent"] = npu_pct
                out["tops_max"] = tops_max
                out["tops_used"] = round((npu_pct / 100.0) * tops_max, 1)
        return out

    @app.get("/v1/models")
    def list_models():
        now = int(time.time())
        models = discover_models(models_dir, gguf_dirs)
        data = []
        for m in models:
            if m.get("architecture") not in SUPPORTED_ARCHITECTURES:
                continue
            runner = qwen4_runners.get(m["id"])
            is_loaded = bool(runner is not None and runner.is_loaded)
            loaded_ctx = runner.loaded_context_length if is_loaded and runner is not None else None
            max_ctx = m.get("max_context_length")
            rec_ctx = m.get("recommended_context_length")
            data.append({
                "id": m["id"],
                "object": "model",
                "created": now,
                "owned_by": "hearth-npu",
                "state": "loaded" if is_loaded else "not-loaded",
                "max_context_length": max_ctx,
                "recommended_context_length": rec_ctx,
                "loaded_context_length": loaded_ctx,
                "hearth_npu": {
                    "architecture": m["architecture"],
                    "format": m.get("format") or ("gguf" if m.get("gguf_path") else "q4nx"),
                    "size_gb": m["size_gb"],
                    "hidden_size": m["hidden_size"],
                    "num_hidden_layers": m["num_hidden_layers"],
                    "max_context_length": max_ctx,
                    "recommended_context_length": rec_ctx,
                    "loaded_context_length": loaded_ctx,
                    "npu_target": m["npu_target"],
                },
            })
        return jsonify({"object": "list", "data": data})

    @app.post("/v1/load")
    def load_model_endpoint():
        body = request.get_json(silent=True) or {}
        model_id = str(body.get("model") or body.get("model_name") or "").strip()
        if model_id.startswith("hearth-npu/"):
            model_id = model_id[len("hearth-npu/"):]
        models = {m["id"]: m for m in discover_models(models_dir, gguf_dirs)}
        if not model_id or model_id not in models:
            return jsonify({
                "ok": False,
                "error": {"message": f"Unknown model '{model_id}'. Available: {sorted(models.keys())}"},
            }), 404
        entry = models[model_id]
        if entry.get("architecture") not in SUPPORTED_ARCHITECTURES:
            return jsonify({
                "ok": False,
                "error": {"message": f"Architecture '{entry.get('architecture')}' is not supported for loading."},
            }), 501
        raw_ctx = body.get("context_length")
        if raw_ctx is None:
            raw_ctx = body.get("ctx_size")
        if raw_ctx is None:
            raw_ctx = body.get("n_ctx")
        ctx_int: int | None = None
        if raw_ctx is not None:
            if isinstance(raw_ctx, bool):
                return jsonify({"ok": False, "error": {"message": "context_length must be an integer."}}), 400
            try:
                ctx_int = int(raw_ctx)
            except (TypeError, ValueError):
                return jsonify({"ok": False, "error": {"message": "context_length must be an integer."}}), 400
        # Unload any other resident model first so only one model holds the NPU.
        for other_id, other_runner in list(qwen4_runners.items()):
            if other_id != model_id and other_runner.is_loaded:
                cancel_fn = getattr(other_runner, "request_cancel", None)
                if callable(cancel_fn):
                    cancel_fn()
                other_runner.close()
        runner = _get_runner(entry)
        if not runner.is_ready:
            return jsonify({
                "ok": False,
                "error": {"message": f"Model '{model_id}' is missing model.q4nx, config.json, or tokenizer.json."},
            }), 503
        try:
            info = runner.load(context_length=ctx_int)
            return jsonify({"ok": True, "model": model_id, "state": "loaded", **info}), 200
        except ValueError as exc:
            return jsonify({"ok": False, "error": {"message": str(exc)}}), 400
        except Exception as exc:
            return jsonify({"ok": False, "error": {"message": str(exc)}}), 503

    @app.post("/v1/cancel")
    def cancel_active_endpoint():
        body = request.get_json(silent=True) or {}
        model_id = str(body.get("model") or body.get("model_name") or "").strip()
        if model_id.startswith("hearth-npu/"):
            model_id = model_id[len("hearth-npu/"):]
        cancelled: list[str] = []
        for mid, runner in list(qwen4_runners.items()):
            if not model_id or mid == model_id:
                cancel_fn = getattr(runner, "request_cancel", None)
                if callable(cancel_fn):
                    cancel_fn()
                    cancelled.append(mid)
        return jsonify({"ok": True, "cancelled": cancelled}), 200

    @app.post("/v1/unload")
    def unload_model_endpoint():
        body = request.get_json(silent=True) or {}
        model_id = str(body.get("model") or body.get("model_name") or "").strip()
        if model_id.startswith("hearth-npu/"):
            model_id = model_id[len("hearth-npu/"):]
        # Signal any active generation to stop first so close() does not block waiting on _lock.
        matching = [
            (mid, runner)
            for mid, runner in list(qwen4_runners.items())
            if not model_id or mid == model_id
        ]
        for _mid, runner in matching:
            cancel_fn = getattr(runner, "request_cancel", None)
            if callable(cancel_fn):
                cancel_fn()
        unloaded: list[str] = []
        for mid, runner in matching:
            if runner.is_loaded:
                runner.close()
                unloaded.append(mid)
            qwen4_runners.pop(mid, None)
        # Release the XRT NPU pool whenever no model remains resident so FastFlowLM / Lemonade
        # can claim /dev/accel/accel0 without restarting hearth-npu.service.
        if not any(r.is_loaded for r in qwen4_runners.values()):
            npu.close()
        return jsonify({"ok": True, "unloaded": unloaded, "state": "not-loaded"}), 200

    @app.post("/v1/chat/completions")
    def chat_completions():
        body = request.get_json(silent=True) or {}
        model_id = str(body.get("model") or "").strip()
        if model_id.startswith("hearth-npu/"):
            model_id = model_id[len("hearth-npu/"):]
        models = {m["id"]: m for m in discover_models(models_dir, gguf_dirs)}
        if not model_id or model_id not in models:
            return jsonify({
                "error": {
                    "message": f"Unknown model '{model_id}'. Available: {sorted(models.keys())}",
                    "type": "invalid_request_error",
                }
            }), 404

        entry = models[model_id]
        if entry.get("architecture") not in SUPPORTED_ARCHITECTURES:
            return jsonify({
                "error": {
                    "message": (
                        f"Model '{model_id}' uses architecture '{entry.get('architecture')}'; "
                        f"Hearth-NPU currently supports {sorted(SUPPORTED_ARCHITECTURES)}."
                    ),
                    "type": "not_implemented_error",
                }
            }), 501

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return jsonify({
                "error": {
                    "message": "`messages` must be a non-empty list of chat message objects.",
                    "type": "invalid_request_error",
                }
            }), 400

        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 4096)
        enable_thinking = bool(body.get("enable_thinking", False))
        raw_temp = body.get("temperature")
        temperature = float(raw_temp) if raw_temp is not None else (0.6 if enable_thinking else 0.0)
        top_p = float(body.get("top_p", 0.95))
        top_k = int(body.get("top_k", 20))
        repetition_penalty = float(body.get("repetition_penalty", 1.05))
        frequency_penalty = float(body.get("frequency_penalty", 0.0))
        presence_penalty = float(body.get("presence_penalty", 0.0))
        seed = body.get("seed")
        seed_int = int(seed) if seed is not None else None
        tools = body.get("tools") if isinstance(body.get("tools"), list) else None
        tool_choice = body.get("tool_choice")
        active_tools = tools if (tools and tool_choice != "none") else None
        stream = bool(body.get("stream", False))

        runner = _get_runner(entry)
        if not runner.is_ready:
            return jsonify({
                "error": {
                    "message": f"Model '{model_id}' is missing model.q4nx, config.json, or tokenizer.json in {entry['path']}",
                    "type": "server_error",
                }
            }), 503

        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        _register(req_id, model_id, runner, stream)
        t_recv = time.monotonic()

        if stream:
            def _emit_parsed_events(parsed_events):
                for pev in parsed_events:
                    if pev["kind"] == "content":
                        delta_obj = {"content": pev["text"]}
                    elif pev["kind"] == "reasoning":
                        delta_obj = {"reasoning_content": pev["text"]}
                    elif pev["kind"] == "tool_call":
                        call = pev["tool_call"]
                        delta_obj = {
                            "tool_calls": [{
                                "index": pev["index"],
                                "id": call["id"],
                                "type": "function",
                                "function": call["function"],
                            }]
                        }
                    else:
                        continue
                    chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

            def sse_events():
                first_chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                }
                parser = StreamingToolCallParser(active_tools, start_in_think=enable_thinking)
                status = "interrupted"
                started = False
                gen = None
                try:
                    yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n"
                    gen = runner.stream_chat(
                        messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        repetition_penalty=repetition_penalty,
                        frequency_penalty=frequency_penalty,
                        presence_penalty=presence_penalty,
                        enable_thinking=enable_thinking,
                        seed=seed_int,
                        tools=active_tools,
                        tool_choice=tool_choice,
                    )
                    for ev in gen:
                        if not started:
                            started = True
                            log.info("chat start id=%s model=%s first-event after %.1fs (lock wait + prefill begin) %s",
                                     req_id, model_id, time.monotonic() - t_recv, _engine_busy(runner))
                        _touch(req_id)
                        # Deliver a completed generation even if the watchdog just marked
                        # it cancelled (done means all work is finished); abort otherwise.
                        if _is_cancelled(req_id) and ev["type"] != "done":
                            status = "cancelled"
                            log.warning("chat aborting watchdog-cancelled request id=%s model=%s after %.1fs",
                                        req_id, model_id, time.monotonic() - t_recv)
                            break
                        if ev["type"] == "progress":
                            prog_chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [],
                                "prompt_progress": {
                                    "processed": int(ev["processed"]),
                                    "cache": int(ev["cache"]),
                                    "total": int(ev["total"]),
                                },
                            }
                            yield f"data: {json.dumps(prog_chunk, ensure_ascii=False)}\n\n"
                        elif ev["type"] == "token":
                            yield from _emit_parsed_events(parser.feed(ev["text"]))
                        elif ev["type"] == "done":
                            yield from _emit_parsed_events(parser.finalize())
                            finish_reason = ev["finish_reason"]
                            if parser.tool_call_count > 0 and finish_reason in ("stop", "length"):
                                finish_reason = "tool_calls"
                            end_chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                                "usage": _enrich_usage(ev["usage"], ev["timings"]),
                                "hearth_npu_timings": ev["timings"],
                            }
                            yield f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n"
                    else:
                        status = "ok"
                except Exception as exc:
                    status = "error"
                    log.error("chat stream error id=%s model=%s: %s", req_id, model_id, exc)
                    err_chunk = {"error": {"message": str(exc), "type": "server_error"}}
                    yield f"data: {json.dumps(err_chunk, ensure_ascii=False)}\n\n"
                finally:
                    if gen is not None:
                        gen.close()
                    _finish(req_id, status)
                if status == "cancelled":
                    err_chunk = {"error": {"message": "Generation cancelled by stall watchdog (no progress).", "type": "server_error"}}
                    yield f"data: {json.dumps(err_chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            resp = Response(stream_with_context(sse_events()), mimetype="text/event-stream")
            resp.headers["Cache-Control"] = "no-cache, no-transform"
            resp.headers["X-Accel-Buffering"] = "no"
            return resp

        status = "interrupted"
        started = False
        gen = runner.stream_chat(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            enable_thinking=enable_thinking,
            seed=seed_int,
            tools=active_tools,
            tool_choice=tool_choice,
        )
        try:
            final_ev = None
            for ev in gen:
                if not started:
                    started = True
                    log.info("chat start id=%s model=%s first-event after %.1fs (lock wait + prefill begin) %s",
                             req_id, model_id, time.monotonic() - t_recv, _engine_busy(runner))
                _touch(req_id)
                # Deliver a completed generation even if the watchdog just marked
                # it cancelled (done means all work is finished); abort otherwise.
                if _is_cancelled(req_id) and ev["type"] != "done":
                    status = "cancelled"
                    log.warning("chat aborting watchdog-cancelled request id=%s model=%s after %.1fs",
                                req_id, model_id, time.monotonic() - t_recv)
                    break
                if ev["type"] == "done":
                    final_ev = ev
            else:
                status = "ok"
            if status == "cancelled":
                return jsonify({"error": {"message": "Generation cancelled by stall watchdog (no progress).", "type": "server_error"}}), 503
            assert final_ev is not None
            raw_text = final_ev["text"]
            if enable_thinking and "</think>" in raw_text and not raw_text.lstrip().startswith("<think>"):
                raw_text = "<think>" + raw_text
            content, reasoning, tool_calls = extract_tool_calls_and_reasoning(raw_text, active_tools)
            finish_reason = final_ev["finish_reason"]
            if tool_calls and finish_reason in ("stop", "length"):
                finish_reason = "tool_calls"
            assistant_msg: dict = {
                "role": "assistant",
                "content": content if content else (None if tool_calls else ""),
            }
            if reasoning:
                assistant_msg["reasoning_content"] = reasoning
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            return jsonify({
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": assistant_msg,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": _enrich_usage(final_ev["usage"], final_ev["timings"]),
                "hearth_npu_timings": final_ev["timings"],
            }), 200
        except ValueError as exc:
            status = "error"
            return jsonify({"error": {"message": str(exc), "type": "invalid_request_error"}}), 400
        except Exception as exc:
            status = "error"
            log.error("chat error id=%s model=%s: %s", req_id, model_id, exc)
            err_text = str(exc)
            if "VkResult -4" in err_text or "VK_ERROR_DEVICE_LOST" in err_text:
                prev_ctx = getattr(runner, "loaded_context_length", None)
                log.warning(
                    "Vulkan device lost on %s; reloading model (context=%s) to recover",
                    model_id, prev_ctx,
                )
                try:
                    runner.close()
                    runner.load(context_length=prev_ctx)
                    log.info("Recovered Vulkan device for %s", model_id)
                except Exception as rec_exc:
                    log.error("Vulkan recovery reload failed for %s: %s", model_id, rec_exc)
            return jsonify({"error": {"message": err_text, "type": "server_error"}}), 503
        finally:
            gen.close()
            _finish(req_id, status)

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Hearth-NPU OpenAI-compatible AMD NPU2 backend server.")
    parser.add_argument("--host", default=os.environ.get("HEARTH_NPU_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("HEARTH_NPU_PORT", "52630")))
    parser.add_argument("--models-dir", default=None, help="Directory with pre-converted Q4NX model folders")
    parser.add_argument(
        "--gguf-dir",
        action="append",
        dest="gguf_dirs",
        default=None,
        help="Additional directory to scan for directly loadable .gguf models (repeatable)",
    )
    args = parser.parse_args()
    app = create_app(models_dir=args.models_dir, gguf_dirs=args.gguf_dirs)
    app.run(host=args.host, port=args.port, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
