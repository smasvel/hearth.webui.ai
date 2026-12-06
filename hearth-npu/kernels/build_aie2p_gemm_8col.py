#!/usr/bin/env python3
"""Compile Hearth-NPU's 8-column vectorized AIE2P BF16 GEMM kernel (NPU2, 8 parallel compute tiles)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from ml_dtypes import bfloat16

from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2
from aie.iron.device.tile import Tile

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / ".venv" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
PEANO_DIR = SITE / "llvm-aie"
MLIR_AIE_DIR = SITE / "mlir_aie"
AIECC_BIN = MLIR_AIE_DIR / "bin" / "aiecc"

N_COLS = 8


def build_mlir(obj_path: Path, tiles_per_col: int = 16) -> str:
    """8-column parallel AIE2P dataflow: each column runs vectorized 32x32 BF16 GEMM independently."""
    tile_elems = 32 * 32
    col_elems = tiles_per_col * tile_elems
    total_elems = N_COLS * col_elems

    tile_ty = np.ndarray[(tile_elems,), np.dtype[bfloat16]]
    tensor_ty = np.ndarray[(total_elems,), np.dtype[bfloat16]]

    matmul_kernel = Kernel(
        "bf16_matmul_32x32_vec",
        str(obj_path),
        [tile_ty, tile_ty, tile_ty],
    )

    of_as = [ObjectFifo(tile_ty, name=f"in_a_{c}", depth=2) for c in range(N_COLS)]
    of_bs = [ObjectFifo(tile_ty, name=f"in_b_{c}", depth=2) for c in range(N_COLS)]
    of_cs = [ObjectFifo(tile_ty, name=f"out_c_{c}", depth=2) for c in range(N_COLS)]

    def core_fn(in_a, in_b, out_c, kernel):
        for _ in range_(tiles_per_col):
            a = in_a.acquire(1)
            b = in_b.acquire(1)
            c = out_c.acquire(1)
            kernel(a, b, c)
            in_a.release(1)
            in_b.release(1)
            out_c.release(1)

    workers = [
        Worker(
            core_fn,
            fn_args=[of_as[c].cons(), of_bs[c].cons(), of_cs[c].prod(), matmul_kernel],
            tile=Tile(c, 2),
        )
        for c in range(N_COLS)
    ]

    def seq_fn(A, B, C, *handles):
        a_prods = handles[0:N_COLS]
        b_prods = handles[N_COLS:2 * N_COLS]
        c_cons = handles[2 * N_COLS:3 * N_COLS]
        from aie.helpers.taplib import TensorAccessPattern

        for c in range(N_COLS):
            tap = TensorAccessPattern(
                tensor_dims=[total_elems],
                offset=c * col_elems,
                sizes=[col_elems],
                strides=[1],
            )
            a_prods[c].fill(A, tap=tap)
            b_prods[c].fill(B, tap=tap)
            c_cons[c].drain(C, tap=tap, wait=True)

    rt = Runtime(
        seq_fn,
        [
            tensor_ty, tensor_ty, tensor_ty,
            *[of_as[c].prod(tile=Tile(c, 0)) for c in range(N_COLS)],
            *[of_bs[c].prod(tile=Tile(c, 0)) for c in range(N_COLS)],
            *[of_cs[c].cons(tile=Tile(c, 0)) for c in range(N_COLS)],
        ],
    )

    program = Program(NPU2(), rt, workers=workers)
    return str(program.resolve_program())


def compile_kernel(out_dir: Path, tiles_per_col: int = 16) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    src_cc = ROOT / "kernels" / "bf16_gemm_vec_tile.cc"
    obj_path = out_dir / "bf16_gemm_vec_tile.o"
    mlir_path = out_dir / "bf16_gemm_8col.mlir"

    clang_pp = PEANO_DIR / "bin" / "clang++"
    print(f"[1/3] Compiling vectorized AIE2P kernel {src_cc.name} -> {obj_path.name} ...")
    subprocess.run(
        [
            str(clang_pp),
            "--target=aie2p-none-unknown-elf",
            "-O2",
            "-std=c++20",
            "-fstack-size-section",
            "-fno-exceptions",
            "-fno-rtti",
            "-D__AIE_API_AIE_ADF_HPP__",
            f"-I{MLIR_AIE_DIR / 'include'}",
            "-c",
            str(src_cc),
            "-o",
            str(obj_path),
        ],
        check=True,
    )

    total_tiles = N_COLS * tiles_per_col
    print(f"[2/3] Generating 8-column MLIR-AIE IRON module ({total_tiles} x 32x32 BF16 tiles on NPU2) ...")
    mlir_path.write_text(build_mlir(obj_path, tiles_per_col=tiles_per_col), encoding="utf-8")

    print("[3/3] Lowering & packaging 8-column xclbin + NPU instructions via aiecc ...")
    env = os.environ.copy()
    xrt_bin = ROOT / "third_party" / "xrt" / "usr" / "bin"
    xrt_lib = ROOT / "third_party" / "xrt" / "usr" / "lib" / "x86_64-linux-gnu"
    env["PATH"] = f"{MLIR_AIE_DIR / 'bin'}:{PEANO_DIR / 'bin'}:{xrt_bin}:{env.get('PATH', '')}"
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

    xclbin = out_dir / "aie.xclbin"
    insts = out_dir / "insts_main_sequence.bin"
    print(f"Built 8-col vectorized AIE2P GEMM: xclbin={xclbin} ({xclbin.stat().st_size:,} B), insts={insts} ({insts.stat().st_size:,} B)")
    return xclbin, insts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--out-dir", default=str(ROOT / "build" / "kernels_gemm_8col"))
    parser.add_argument("--tiles-per-col", type=int, default=16)
    args = parser.parse_args()
    compile_kernel(Path(args.out_dir), tiles_per_col=args.tiles_per_col)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
