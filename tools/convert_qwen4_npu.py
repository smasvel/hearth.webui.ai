#!/usr/bin/env python3
"""Convert a Qwen4 GGUF model (single or multi-shard) for AMD Ryzen AI NPU (FLM / Q4NX)
tailored to the current machine's detected hardware profile.

Examples:
  # Inspect the current AMD NPU profile and local Qwen4 GGUF conversion plan:
  .venv/bin/python tools/convert_qwen4_npu.py --auto --inspect

  # Convert auto-discovered Qwen4 GGUF using machine-tailored settings:
  .venv/bin/python tools/convert_qwen4_npu.py --auto -o ~/.config/flm/conversions/qwen4-35b-a3b-npu2

  # Fast smoke conversion of layers 0 and 3 (one linear-attn + one full-attn layer):
  .venv/bin/python tools/convert_qwen4_npu.py --auto -o /tmp/qwen4-smoke --layers 0,3 --no-globals --overwrite
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hearth.backends import qwen4_npu_converter as conv


def parse_layers_spec(spec: str | None) -> set[int] | None:
    if not spec:
        return None
    out: set[int] = set()
    for part in spec.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi or lo < 0:
                raise argparse.ArgumentTypeError(f"Invalid layer range: {tok}")
            out.update(range(lo, hi + 1))
        else:
            val = int(tok)
            if val < 0:
                raise argparse.ArgumentTypeError(f"Invalid layer index: {tok}")
            out.add(val)
    return out


def _has_conversion_deps() -> bool:
    return all(importlib.util.find_spec(pkg) is not None for pkg in ("numpy", "torch", "einops", "safetensors"))


def _maybe_reexec_into_converter_venv(argv: list[str]) -> int | None:
    """When running actual conversion without torch/safetensors, bridge to FLM_Q4NX_Converter's venv."""
    if os.environ.get("HEARTH_QWEN4_NPU_REEXEC") == "1" or _has_conversion_deps():
        return None
    if not conv.CONVERTER_PYTHON.is_file():
        return None
    env = os.environ.copy()
    env["HEARTH_QWEN4_NPU_REEXEC"] = "1"
    existing_pp = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), *([existing_pp] if existing_pp else [])])
    proc = subprocess.run([str(conv.CONVERTER_PYTHON), str(Path(__file__).resolve()), *argv], env=env)
    return int(proc.returncode)


def _print_plan_summary(plan: dict) -> None:
    mp = plan["machine_profile"]
    md = plan["model"]
    cfg = plan["conversion_settings"]
    cov = plan["tensor_coverage"]
    est = plan["estimates"]
    rt = plan["npu_runtime_status"]

    print("=== Current Machine Profile ===")
    print(f"  Host        : {mp['os_name']} ({mp['arch']}), RAM {mp['ram_gb']} GB, Swap {mp['swap_gb']} GB")
    print(f"  AMD NPU     : {mp['npu_platform']} ({mp['npu_cols']} cols), device={mp['npu_device']}, fw={mp['npu_fw_version']}")
    print(f"  FLM Runtime : {mp['flm_version'] or 'not installed'} (memlock_ok={mp['memlock_ok']})")
    print(f"  NPU Tiling  : {cfg['row_block_size']}x{cfg['col_block_size']} (2D={cfg['keep_block_in_2d']}), "
          f"expert_chunk={cfg['expert_chunk']}, ple_mode={cfg['ple_mode']}, ctx={cfg['recommended_ctx_len']}")

    print("\n=== Source Qwen4 GGUF ===")
    print(f"  Model       : {md['name']} (arch={md['architecture']}, shards={md['shard_count']}, {md['total_source_gb']} GB)")
    print(f"  Geometry    : {md['block_count']} layers, hidden={md['embedding_length']}, "
          f"experts={md['expert_count']} (top-{md['expert_used_count']}, ffn={md['expert_feed_forward_length']}), "
          f"attn_interval={md['full_attention_interval']}")
    print(f"  Tensors     : {cov['planned_source_tensors']}/{cov['total_source_tensors']} planned -> "
          f"{cov['planned_output_tensors']} outputs, unmapped={cov['unmapped_count']}")
    print(f"  Categories  : {cov['by_category']}")
    print(f"  Est. Output : model.q4nx ~{est['model_q4nx_gb']} GB, ple_sidecar ~{est['ple_sidecar_gb']} GB "
          f"(free disk: {est['output_free_gb']} GB, ok={est['disk_space_ok']})")

    print("\n=== AMD NPU Runtime Compatibility ===")
    print(f"  Core matches Qwen3.6-35B-A3B-NPU2 : {rt['core_geometry_matches_qwen36_35b_npu2']} "
          f"(xclbins present: {rt['xclbins_qwen36_35b_present']})")
    print(f"  Native Qwen4 xclbins installed    : {rt['xclbins_qwen4_native_present']}")
    print(f"  Qwen4 extra subsystems preserved  : {', '.join(rt['qwen4_extra_subsystems']) or 'none'}")
    print(f"  Direct `flm run` ready today      : {rt['direct_flm_run_ready']}")

    if mp["warnings"]:
        print("\n=== Notes / Warnings ===")
        for w in mp["warnings"]:
            print(f"  - {w}")


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description="Convert a Qwen4 GGUF model (single or multi-shard) for AMD Ryzen AI NPU according to the current machine profile."
    )
    parser.add_argument("source", nargs="?", help="Path to Qwen4 GGUF file (any shard) or directory containing shards")
    parser.add_argument("--auto", action="store_true", help="Auto-discover local Qwen4 GGUF in LM Studio / Hugging Face caches")
    parser.add_argument("-o", "--output", help="Output directory for converted Q4NX artifacts")
    parser.add_argument("--inspect", "--dry-run", dest="inspect", action="store_true",
                        help="Inspect machine profile, GGUF tensors, and conversion plan without writing files")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    parser.add_argument("--ple-mode", choices=("auto", "sidecar", "embed", "skip"), default="auto",
                        help="How to store Qwen4's ~10.8 GB PLE n-gram table (auto selects sidecar on <56 GB RAM)")
    parser.add_argument("--quant", choices=("auto", "q4_k", "q8_0"), default="auto",
                        help="Target NPU quantization layout (auto preserves Q4_K -> q4k_block_t and Q8_0 -> Q8NX)")
    parser.add_argument("--layers", help="Optional layer subset to convert (e.g. '0,3' or '0-3') for quick smoke tests")
    parser.add_argument("--no-globals", action="store_true", help="Skip global embeddings/lm_head/PLE (useful with --layers smoke tests)")
    parser.add_argument("--allow-no-npu", action="store_true", help="Allow building NPU2 artifacts on hosts without /dev/accel/accel0")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing non-empty output directory")
    args = parser.parse_args(raw_argv)

    source_path: Path | None = Path(args.source).expanduser() if args.source else None
    if source_path is None:
        if not args.auto:
            discovered = conv.discover_qwen4_ggufs()
            if not discovered:
                parser.error("Provide a Qwen4 GGUF path or pass --auto after downloading a Qwen4 GGUF.")
            source_path = discovered[0]
        else:
            discovered = conv.discover_qwen4_ggufs()
            if not discovered:
                print("No local Qwen4 GGUF models found under ~/.lmstudio/models or ~/.cache/huggingface/hub.", file=sys.stderr)
                return 2
            source_path = discovered[0]

    layers = parse_layers_spec(args.layers)
    out_dir = Path(args.output).expanduser() if args.output else (
        conv.DEFAULT_OUTPUT_ROOT / f"{source_path.parent.name.lower()}-npu2"
    )

    try:
        if args.inspect:
            profile = conv.detect_npu_machine_profile(out_dir)
            shard_set = conv.GgufShardSet.open(source_path)
            plan = conv.build_qwen4_conversion_plan(
                shard_set, profile, ple_mode=args.ple_mode, target_quant=args.quant,
                layers=layers, include_globals=not args.no_globals,
            )
            public_plan = {k: v for k, v in plan.items() if not k.startswith("_")}
            if args.json:
                print(json.dumps(public_plan, indent=2))
            else:
                _print_plan_summary(public_plan)
            return 0

        # Bridge to FLM_Q4NX_Converter venv automatically if torch/safetensors/einops aren't in current venv
        rc = _maybe_reexec_into_converter_venv(raw_argv)
        if rc is not None:
            return rc

        manifest = conv.convert_qwen4_to_npu(
            source_path,
            out_dir,
            ple_mode=args.ple_mode,
            target_quant=args.quant,
            layers=layers,
            include_globals=not args.no_globals,
            allow_no_npu=args.allow_no_npu,
            overwrite=args.overwrite,
            progress_cb=(lambda _m: None) if args.json else None,
        )
        if args.json:
            print(json.dumps(manifest, indent=2))
        else:
            _print_plan_summary(manifest)
            print(f"\nWritten model.q4nx : {manifest['output']['model_q4nx']} ({manifest['output']['model_q4nx_bytes']:,} bytes)")
            if manifest["output"]["ple_sidecar"]:
                print(f"Written PLE sidecar: {manifest['output']['ple_sidecar']} ({manifest['output']['ple_sidecar_bytes']:,} bytes)")
        return 0
    except conv.Qwen4NpuError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
