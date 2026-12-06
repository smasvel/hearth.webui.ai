#!/usr/bin/env python3
"""Compile Hearth-NPU's custom AIE2P (AMD XDNA2) BF16 32x32 tiled GEMM kernel into xclbin + insts.bin."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2Col1

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / ".venv" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
PEANO_DIR = SITE / "llvm-aie"
AIECC_BIN = SITE / "mlir_aie" / "bin" / "aiecc"


def build_mlir(obj_path: Path, n_tiles: int = 16) -> str:
    """Construct the MLIR-AIE IRON dataflow graph for streaming N 32x32 BF16 GEMM tiles on AIE2P."""
    tile_elems = 32 * 32
    total_elems = n_tiles * tile_elems
    tile_ty = np.ndarray[(tile_elems,), np.dtype[bfloat16]]
    tensor_ty = np.ndarray[(total_elems,), np.dtype[bfloat16]]

    of_a = ObjectFifo(tile_ty, name="in_a", depth=2)
    of_b = ObjectFifo(tile_ty, name="in_b", depth=2)
    of_c = ObjectFifo(tile_ty, name="out_c", depth=2)

    matmul_kernel = Kernel(
        "bf16_matmul_32x32",
        str(obj_path),
        [tile_ty, tile_ty, tile_ty],
    )

    def core_fn(in_a, in_b, out_c, kernel):
        for _ in range_(n_tiles):
            a = in_a.acquire(1)
            b = in_b.acquire(1)
            c = out_c.acquire(1)
            kernel(a, b, c)
            in_a.release(1)
            in_b.release(1)
            out_c.release(1)

    worker = Worker(
        core_fn,
        fn_args=[of_a.cons(), of_b.cons(), of_c.prod(), matmul_kernel],
    )

    def seq_fn(A, B, C, in_a_prod, in_b_prod, out_c_cons):
        in_a_prod.fill(A)
        in_b_prod.fill(B)
        out_c_cons.drain(C, wait=True)

    rt = Runtime(
        seq_fn,
        [tensor_ty, tensor_ty, tensor_ty, of_a.prod(), of_b.prod(), of_c.cons()],
    )

    program = Program(NPU2Col1(), rt, workers=[worker])
    module = program.resolve_program()
    return str(module)


def compile_kernel(out_dir: Path, n_tiles: int = 16) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    src_cc = ROOT / "kernels" / "bf16_gemm_tile.cc"
    obj_path = out_dir / "bf16_gemm_tile.o"
    mlir_path = out_dir / "bf16_gemm.mlir"

    clang_pp = PEANO_DIR / "bin" / "clang++"
    if not clang_pp.is_file():
        raise FileNotFoundError(f"Peano clang++ not found at {clang_pp}")
    if not AIECC_BIN.is_file():
        raise FileNotFoundError(f"aiecc not found at {AIECC_BIN}")

    print(f"[1/3] Compiling AIE2P compute tile kernel {src_cc.name} -> {obj_path.name} ...")
    subprocess.run(
        [
            str(clang_pp),
            "--target=aie2p-none-unknown-elf",
            "-O2",
            "-std=c++20",
            "-fstack-size-section",
            "-fno-exceptions",
            "-fno-rtti",
            "-c",
            str(src_cc),
            "-o",
            str(obj_path),
        ],
        check=True,
    )

    print(f"[2/3] Generating MLIR-AIE IRON module ({n_tiles} x 32x32 BF16 tiles on NPU2Col1) ...")
    mlir_text = build_mlir(obj_path, n_tiles=n_tiles)
    mlir_path.write_text(mlir_text, encoding="utf-8")

    print("[3/3] Lowering & packaging xclbin + NPU instruction sequence via aiecc ...")
    env = os.environ.copy()
    xrt_bin = ROOT / "third_party" / "xrt" / "usr" / "bin"
    xrt_lib = ROOT / "third_party" / "xrt" / "usr" / "lib" / "x86_64-linux-gnu"
    env["PATH"] = f"{SITE / 'mlir_aie' / 'bin'}:{PEANO_DIR / 'bin'}:{xrt_bin}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{xrt_lib}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    subprocess.run(
        [
            str(AIECC_BIN),
            f"--peano={PEANO_DIR}",
            "--get-xclbin",
            "--get-npu-insts",
            f"--output-dir={out_dir}",
            str(mlir_path),
        ],
        check=True,
        env=env,
    )

    xclbins = sorted(out_dir.glob("*.xclbin"))
    insts = sorted(out_dir.glob("*insts*.bin")) + sorted(out_dir.glob("*.bin"))
    if not xclbins:
        raise RuntimeError(f"aiecc did not produce an .xclbin in {out_dir}")
    if not insts:
        raise RuntimeError(f"aiecc did not produce an instruction .bin in {out_dir}")
    print(f"Built AIE2P kernel: xclbin={xclbins[0]} ({xclbins[0].stat().st_size:,} B), insts={insts[0]} ({insts[0].stat().st_size:,} B)")
    return xclbins[0], insts[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--out-dir", default=str(ROOT / "build" / "kernels"))
    parser.add_argument("--tiles", type=int, default=16, help="Number of 32x32 BF16 tiles per invocation")
    args = parser.parse_args()
    compile_kernel(Path(args.out_dir), n_tiles=args.tiles)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
