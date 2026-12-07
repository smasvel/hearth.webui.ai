#!/usr/bin/env python3
"""OpenAI-compatible AMD NPU2 (AIE2P) inference backend server (FLM-style architecture)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
import uuid

# Keep BLAS single-threaded so OpenBLAS/MKL worker pools never contend with our
# C++20 OpenMP AVX-512 VNNI thread pool (prevents 3x-10x prefill thrashing).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("BLIS_NUM_THREADS", "1")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

from flask import Flask, Response, jsonify, request, stream_with_context

from hearth_npu import __version__
from hearth_npu.generic_engine import GenericNpuEngine
from hearth_npu.qwen4_engine import Qwen4AutoregressiveEngine
from hearth_npu.qwen4_layer import run_qwen4_layer_step, verify_qwen4_moe_block
from hearth_npu.runtime import NpuGemmEngine, discover_q4nx_models
from hearth_npu.tool_parser import StreamingToolCallParser, extract_tool_calls_and_reasoning

SUPPORTED_ARCHITECTURES = frozenset({"qwen4exp", "qwen35", "dense_transformer"})


def create_app(*, engine: NpuGemmEngine | None = None, models_dir=None) -> Flask:
    app = Flask("hearth-npu")
    npu = engine or NpuGemmEngine()
    qwen4_runners: dict[str, Qwen4AutoregressiveEngine | GenericNpuEngine] = {}

    def _get_runner(model_entry: dict) -> Qwen4AutoregressiveEngine | GenericNpuEngine:
        mid = model_entry["id"]
        runner = qwen4_runners.get(mid)
        if runner is None:
            arch = model_entry.get("architecture")
            if arch == "qwen4exp":
                runner = Qwen4AutoregressiveEngine(npu, model_dir=Path(model_entry["path"]))
            else:
                runner = GenericNpuEngine(npu, model_dir=Path(model_entry["path"]))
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
            "models": discover_q4nx_models(models_dir),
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
        models = discover_q4nx_models(models_dir)
        data = []
        for m in models:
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
        models = {m["id"]: m for m in discover_q4nx_models(models_dir)}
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
        models = {m["id"]: m for m in discover_q4nx_models(models_dir)}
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
                yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n"
                parser = StreamingToolCallParser(active_tools, start_in_think=enable_thinking)
                try:
                    for ev in runner.stream_chat(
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
                    ):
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
                except Exception as exc:
                    err_chunk = {"error": {"message": str(exc), "type": "server_error"}}
                    yield f"data: {json.dumps(err_chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            resp = Response(stream_with_context(sse_events()), mimetype="text/event-stream")
            resp.headers["Cache-Control"] = "no-cache, no-transform"
            resp.headers["X-Accel-Buffering"] = "no"
            return resp

        try:
            final_ev = None
            for ev in runner.stream_chat(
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
            ):
                if ev["type"] == "done":
                    final_ev = ev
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
            return jsonify({"error": {"message": str(exc), "type": "invalid_request_error"}}), 400
        except Exception as exc:
            return jsonify({"error": {"message": str(exc), "type": "server_error"}}), 503

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Hearth-NPU OpenAI-compatible AMD NPU2 backend server.")
    parser.add_argument("--host", default=os.environ.get("HEARTH_NPU_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("HEARTH_NPU_PORT", "52630")))
    args = parser.parse_args()
    app = create_app()
    app.run(host=args.host, port=args.port, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
