"""Measure loading, time to first token, and warm greedy decoding."""

import argparse
import json
import resource
import sys
import time

from engine import Model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--model", required=True)
    parser.add_argument(
        "--device", choices=["cpu", "metal", "numpy", "auto"], default="auto"
    )
    parser.add_argument("-p", "--prompt", default="1, 2, 3, 4, 5,")
    parser.add_argument("-n", "--tokens", type=int, default=32)
    args = parser.parse_args()
    start = time.perf_counter()
    model = Model(args.model, device=args.device)
    ids = model.codec.encode(args.prompt)
    loaded = time.perf_counter() - start
    enabled = model.mtp
    reference = None
    for model.mtp in [False, True] if enabled else [False]:
        stats = {}
        # Warm the mapped pages and Metal buffers before timing generation.
        list(model.generate(ids[:1], 3, stats))
        start = time.perf_counter()
        generated = model.generate(ids, args.tokens, stats)
        first = next(generated, None)
        ready = time.perf_counter()
        tokens = [] if first is None else [first, *generated]
        elapsed = time.perf_counter() - ready
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(
            json.dumps(
                dict(
                    device=model.backend.device,
                    mtp=model.mtp,
                    load_s=round(loaded, 3),
                    first_token_s=round(ready - start, 3),
                    tokens=len(tokens),
                    decode_tps=round(max(len(tokens) - 1, 0) / elapsed, 2),
                    peak_rss_mib=round(
                        peak / (1024**2 if sys.platform == "darwin" else 1024)
                    ),
                    **stats,
                )
            ),
            flush=True,
        )
        if reference is not None and tokens != reference:
            raise SystemExit("MTP output diverged from greedy decoding")
        reference = tokens


if __name__ == "__main__":
    main()
