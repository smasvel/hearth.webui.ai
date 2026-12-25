#!/usr/bin/env python3
"""Measure sustained Qwen4 generation on the local Hearth-NPU service."""
import argparse
import json
import os
import statistics
import subprocess
import time
import urllib.error
import urllib.request

MODEL = "Qwen4-35B-A3B-NPU2"
BASE = f"http://127.0.0.1:{int(os.getenv('HEARTH_NPU_PORT', '52630'))}/v1/"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(path, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=body, headers={"Content-Type": "application/json"})
    try:
        with HTTP.open(req, timeout=300) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{path} failed with HTTP {exc.code}: {exc.read(400).decode(errors='replace')}") from exc


def generate(prompt, limit):
    result = request("chat/completions", {
        "model": MODEL, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "stream": False, "max_tokens": limit,
    })
    if result["model"] != MODEL or not result["choices"][0]["message"]["content"]:
        raise RuntimeError("No text from the requested Qwen4 model")
    return result


def measure(label):
    result = generate("Write a detailed 500-word explanation of how a bicycle stays upright while moving.", 128)
    count = result["usage"]["completion_tokens"]
    metrics = result["hearth_npu_timings"]
    ms = metrics["decode_ms"]
    if count < 64 or ms <= 0:
        raise RuntimeError("Insufficient output to measure sustained generation")
    # The prompt's final forward pass already provided the first token's logits.
    rate = (count - 1) * 1000 / ms
    print(f"{label}  {metrics['backend']}  {rate:.2f} tokens/s  "
          f"({count - 1} decode steps in {ms:.1f} ms, prompt {metrics['prefill_ms']:.1f} ms)", flush=True)
    return rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restart", action="store_true",
                        help="Benchmark the loaded model first, restart the user service and restore its context.")
    args = parser.parse_args()
    models = {item["id"]: item for item in request("models")["data"]}
    if MODEL not in models:
        raise RuntimeError(f"{MODEL} is missing from Hearth-NPU")
    loaded = {name for name, item in models.items() if item["state"] == "loaded"}
    if loaded - {MODEL}:
        raise RuntimeError("Another Hearth-NPU model is active. Select Qwen4 first.")
    previous = None
    if args.restart:
        if MODEL in loaded:
            previous = measure("Before restart")
        subprocess.run(["systemctl", "--user", "restart", "hearth-npu.service"], check=True)
        for attempt in range(60):
            try:
                request("models")
                break
            except urllib.error.URLError:
                if attempt == 59:
                    raise
                time.sleep(0.5)
    params = {"model": MODEL, "context_length": models[MODEL]["loaded_context_length"]}
    info = request("load", params)
    print(f"Loaded {MODEL} using {info['backend']} at {info['loaded_context_length']} tokens", flush=True)
    check = generate("What is 2 + 2? Give the number only.", 12)
    if check["choices"][0]["message"]["content"].strip() != "4":
        raise RuntimeError("Unexpected arithmetic response. Check generation quality before benchmarking.")
    rates = [measure(f"Run {i+1}") for i in range(3)]
    median = statistics.median(rates)
    change = f", {median / previous:.2f}x the baseline" if previous else ""
    print(f"Median {median:.2f} tokens/s{change}. Target of 60 tokens/s {'met' if median >= 60 else 'missed'}.")
    if info["backend"] != "cpp_vulkan_gpu":
        raise RuntimeError("GPU decode is inactive. Check journalctl --user -u hearth-npu.service -n 50.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
