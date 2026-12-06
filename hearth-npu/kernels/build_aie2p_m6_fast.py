#!/usr/bin/env python3
"""Milestone 6: Compile 1-BD Contiguous 32-Core (8x4) int16xint8 SIMD AIE2P Kernels.

Eliminates both BF16 inner-loop conversions AND multi-BD reclaim polling overhead:
  - `q4k_1024_fast`    (32 cores, 1024x2048 = 2 MoE experts/launch, 3 BDs/col!)
  - `q8nx_1024_fast`   (32 cores, 1024x2048, 10 1D BDs/col!)
  - `q8nx_gemm_m8_fast`(32 cores, 1024x2048 x M=8 batched prefill, 10 1D BDs/col!)
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from ml_dtypes import bfloat16

from aie.iron import Buffer, Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2
from aie.iron.device.tile import Tile
from aie.helpers.taplib import TensorAccessPattern

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / ".venv" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
PEANO_DIR = SITE / "llvm-aie"
MLIR_AIE_DIR = SITE / "mlir_aie"
AIECC_BIN = MLIR_AIE_DIR / "bin" / "aiecc"

N_COLS = 8
N_ROWS = 4


def build_q4k_1024_mlir(obj_path: Path) -> str:
    # 32 cores (8x4), 1 row-block (8 x 4736 = 37,888 B) per core -> 1024x2048 total!
    core_w_bytes = 8 * 4736                  # 37,888 B
    col_w_bytes = N_ROWS * core_w_bytes      # 151,552 B
    total_w_bytes = N_COLS * col_w_bytes     # 1,212,416 B (exact 2 MoE experts!)
    total_x_elems = 2048
    y_block_elems = 32
    col_y_elems = N_ROWS * y_block_elems     # 128
    total_y_elems = N_COLS * col_y_elems     # 1024

    x_ty = np.ndarray[(total_x_elems,), np.dtype[bfloat16]]
    w_core_ty = np.ndarray[(core_w_bytes,), np.dtype[np.int8]]
    w_col_ty = np.ndarray[(col_w_bytes,), np.dtype[np.int8]]
    w_total_ty = np.ndarray[(total_w_bytes,), np.dtype[np.int8]]
    y_block_ty = np.ndarray[(y_block_elems,), np.dtype[bfloat16]]
    y_col_ty = np.ndarray[(col_y_elems,), np.dtype[bfloat16]]
    y_total_ty = np.ndarray[(total_y_elems,), np.dtype[bfloat16]]

    k_run = Kernel("q4k_fast_gemv_8chunks", str(obj_path), [w_core_ty, x_ty, y_block_ty])

    of_xs = [ObjectFifo(x_ty, name=f"in_x_{c}", depth=1) for c in range(N_COLS)]
    of_w_shims = [ObjectFifo(w_col_ty, name=f"in_w_shim_{c}", depth=1) for c in range(N_COLS)]
    of_w_splits = [
        of_w_shims[c].cons().split(
            offsets=[r * core_w_bytes for r in range(N_ROWS)],
            obj_types=[w_core_ty] * N_ROWS,
            depths=[1] * N_ROWS,
            names=[f"in_w_{c}_{r}" for r in range(N_ROWS)],
            tile=Tile(c, 1),
        )
        for c in range(N_COLS)
    ]
    of_y_shims = [ObjectFifo(y_col_ty, name=f"out_y_shim_{c}", depth=1) for c in range(N_COLS)]
    of_y_joins = [
        of_y_shims[c].prod().join(
            offsets=[r * y_block_elems for r in range(N_ROWS)],
            obj_types=[y_block_ty] * N_ROWS,
            depths=[1] * N_ROWS,
            names=[f"out_y_{c}_{r}" for r in range(N_ROWS)],
            tile=Tile(c, 1),
        )
        for c in range(N_COLS)
    ]

    def core_fn(in_x, in_w, out_y, run_fn):
        x_t = in_x.acquire(1)
        w_t = in_w.acquire(1)
        y_t = out_y.acquire(1)
        run_fn(w_t, x_t, y_t)
        in_x.release(1)
        in_w.release(1)
        out_y.release(1)

    workers = [
        Worker(
            core_fn,
            fn_args=[of_xs[c].cons(), of_w_splits[c][r].cons(), of_y_joins[c][r].prod(), k_run],
            tile=Tile(c, 2 + r),
        )
        for c in range(N_COLS)
        for r in range(N_ROWS)
    ]

    def seq_fn(X, W, Y, *handles):
        x_prods = handles[0:N_COLS]
        w_prods = handles[N_COLS:2 * N_COLS]
        y_cons = handles[2 * N_COLS:3 * N_COLS]
        x_tap = TensorAccessPattern(tensor_dims=[total_x_elems], offset=0, sizes=[total_x_elems], strides=[1])
        for c in range(N_COLS):
            w_tap = TensorAccessPattern(
                tensor_dims=[total_w_bytes], offset=c * col_w_bytes, sizes=[col_w_bytes], strides=[1],
            )
            y_tap = TensorAccessPattern(
                tensor_dims=[total_y_elems], offset=c * col_y_elems, sizes=[col_y_elems], strides=[1],
            )
            x_prods[c].fill(X, tap=x_tap)
            w_prods[c].fill(W, tap=w_tap)
            y_cons[c].drain(Y, tap=y_tap, wait=True)

    rt = Runtime(
        seq_fn,
        [
            x_ty, w_total_ty, y_total_ty,
            *[of_xs[c].prod(tile=Tile(c, 0)) for c in range(N_COLS)],
            *[of_w_shims[c].prod(tile=Tile(c, 0)) for c in range(N_COLS)],
            *[of_y_shims[c].cons(tile=Tile(c, 0)) for c in range(N_COLS)],
        ],
    )
    return str(Program(NPU2(), rt, workers=workers).resolve_program())


def build_q8nx_1024_mlir(obj_path: Path, *, batch_m: int = 1) -> str:
    # 32 cores (8x4), 2 halves of 4 chunks (34,816 B each) per core -> 1024x2048 x M!
    half_w_bytes = 4 * 8704                  # 34,816 B
    core_w_bytes = 2 * half_w_bytes          # 69,632 B
    col_w_bytes = N_ROWS * core_w_bytes      # 278,528 B
    total_w_bytes = N_COLS * col_w_bytes     # 2,228,224 B

    x_half_elems = batch_m * 1024            # M=1: 1024 bf16 (2 KB), M=8: 8192 bf16 (16 KB)
    total_x_elems = 2 * x_half_elems         # M=1: 2048 bf16, M=8: 16384 bf16
    y_block_elems = batch_m * 32             # M=1: 32 bf16, M=8: 256 bf16
    col_y_elems = N_ROWS * y_block_elems
    total_y_elems = N_COLS * col_y_elems
    acc_elems = batch_m * 32

    x_half_ty = np.ndarray[(x_half_elems,), np.dtype[bfloat16]]
    x_total_ty = np.ndarray[(total_x_elems,), np.dtype[bfloat16]]
    w_half_ty = np.ndarray[(half_w_bytes,), np.dtype[np.int8]]
    w_bundle_ty = np.ndarray[(N_ROWS * half_w_bytes,), np.dtype[np.int8]]
    w_total_ty = np.ndarray[(total_w_bytes,), np.dtype[np.int8]]
    y_block_ty = np.ndarray[(y_block_elems,), np.dtype[bfloat16]]
    y_col_ty = np.ndarray[(col_y_elems,), np.dtype[bfloat16]]
    y_total_ty = np.ndarray[(total_y_elems,), np.dtype[bfloat16]]
    acc_ty = np.ndarray[(acc_elems,), np.dtype[np.float32]]

    if batch_m == 1:
        k_zero = Kernel("q8nx_fast_zero_acc32", str(obj_path), [acc_ty])
        k_half = Kernel("q8nx_fast_gemv_4chunks", str(obj_path), [w_half_ty, x_half_ty, acc_ty])
        k_store = Kernel("q8nx_fast_store_bf16_32", str(obj_path), [acc_ty, y_block_ty])
    else:
        k_zero = Kernel("q8nx_m8_zero_acc", str(obj_path), [acc_ty])
        k_half = Kernel("q8nx_m8_gemm_4chunks", str(obj_path), [w_half_ty, x_half_ty, acc_ty])
        k_store = Kernel("q8nx_m8_store_bf16", str(obj_path), [acc_ty, y_block_ty])

    of_xs = [ObjectFifo(x_half_ty, name=f"in_x_{c}", depth=1) for c in range(N_COLS)]
    of_w_shims = [ObjectFifo(w_bundle_ty, name=f"in_w_shim_{c}", depth=1) for c in range(N_COLS)]
    of_w_splits = [
        of_w_shims[c].cons().split(
            offsets=[r * half_w_bytes for r in range(N_ROWS)],
            obj_types=[w_half_ty] * N_ROWS,
            depths=[1] * N_ROWS,
            names=[f"in_w_{c}_{r}" for r in range(N_ROWS)],
            tile=Tile(c, 1),
        )
        for c in range(N_COLS)
    ]
    of_y_shims = [ObjectFifo(y_col_ty, name=f"out_y_shim_{c}", depth=1) for c in range(N_COLS)]
    of_y_joins = [
        of_y_shims[c].prod().join(
            offsets=[r * y_block_elems for r in range(N_ROWS)],
            obj_types=[y_block_ty] * N_ROWS,
            depths=[1] * N_ROWS,
            names=[f"out_y_{c}_{r}" for r in range(N_ROWS)],
            tile=Tile(c, 1),
        )
        for c in range(N_COLS)
    ]

    def core_fn(in_x, in_w, out_y, acc_buf, zero_fn, half_fn, store_fn):
        zero_fn(acc_buf)
        for _ in range_(2):
            x_t = in_x.acquire(1)
            w_t = in_w.acquire(1)
            half_fn(w_t, x_t, acc_buf)
            in_x.release(1)
            in_w.release(1)
        y_t = out_y.acquire(1)
        store_fn(acc_buf, y_t)
        out_y.release(1)

    workers = [
        Worker(
            core_fn,
            fn_args=[
                of_xs[c].cons(), of_w_splits[c][r].cons(), of_y_joins[c][r].prod(),
                Buffer(acc_ty, name=f"acc_{c}_{r}"), k_zero, k_half, k_store,
            ],
            tile=Tile(c, 2 + r),
        )
        for c in range(N_COLS)
        for r in range(N_ROWS)
    ]

    def seq_fn(X, W, Y, *handles):
        x_prods = handles[0:N_COLS]
        w_prods = handles[N_COLS:2 * N_COLS]
        y_cons = handles[2 * N_COLS:3 * N_COLS]
        x_tap = TensorAccessPattern(tensor_dims=[total_x_elems], offset=0, sizes=[total_x_elems], strides=[1])
        for c in range(N_COLS):
            x_prods[c].fill(X, tap=x_tap)
            # Emit 8 clean 1D contiguous BDs (4 cores x 2 halves) — NO 4092-B wrap limit, NO reclaim!
            for half_i in range(2):
                for r in range(N_ROWS):
                    off = c * col_w_bytes + r * core_w_bytes + half_i * half_w_bytes
                    w_tap = TensorAccessPattern(
                        tensor_dims=[total_w_bytes], offset=off, sizes=[half_w_bytes], strides=[1],
                    )
                    w_prods[c].fill(W, tap=w_tap)
            y_tap = TensorAccessPattern(
                tensor_dims=[total_y_elems], offset=c * col_y_elems, sizes=[col_y_elems], strides=[1],
            )
            y_cons[c].drain(Y, tap=y_tap, wait=True)

    rt = Runtime(
        seq_fn,
        [
            x_total_ty, w_total_ty, y_total_ty,
            *[of_xs[c].prod(tile=Tile(c, 0)) for c in range(N_COLS)],
            *[of_w_shims[c].prod(tile=Tile(c, 0)) for c in range(N_COLS)],
            *[of_y_shims[c].cons(tile=Tile(c, 0)) for c in range(N_COLS)],
        ],
    )
    return str(Program(NPU2(), rt, workers=workers).resolve_program())


TARGETS = {
    "q4k_1024_fast": ("q4k_fast_tile.cc", "build/kernels_q4k_1024_fast", lambda o: build_q4k_1024_mlir(o)),
    "q8nx_1024_fast": ("q8nx_fast_tile.cc", "build/kernels_q8nx_1024_fast", lambda o: build_q8nx_1024_mlir(o, batch_m=1)),
    "q8nx_gemm_m8_fast": ("q8nx_gemm_m8_tile.cc", "build/kernels_q8nx_gemm_m8_fast", lambda o: build_q8nx_1024_mlir(o, batch_m=8)),
}


def compile_target(name: str) -> None:
    cc_name, out_rel, mlir_builder = TARGETS[name]
    out_dir = ROOT / out_rel
    out_dir.mkdir(parents=True, exist_ok=True)
    src_cc = ROOT / "kernels" / cc_name
    obj_path = out_dir / (Path(cc_name).stem + ".o")
    mlir_path = out_dir / f"{name}.mlir"

    clang_pp = PEANO_DIR / "bin" / "clang++"
    print(f"[{name}] [1/3] Compiling {cc_name} ...")
    subprocess.run(
        [
            str(clang_pp),
            "--target=aie2p-none-unknown-elf",
            "-O2",
            "-std=c++20",
            "-fstack-size-section",
            "-fno-exceptions",
            "-fno-rtti",
            "-Wno-deprecated-declarations",
            "-D__AIE_API_AIE_ADF_HPP__",
            f"-I{MLIR_AIE_DIR / 'include'}",
            "-c",
            str(src_cc),
            "-o",
            str(obj_path),
        ],
        check=True,
    )

    print(f"[{name}] [2/3] Generating 1-BD 32-core IRON MLIR ...")
    mlir_path.write_text(mlir_builder(obj_path), encoding="utf-8")

    print(f"[{name}] [3/3] Lowering via aiecc (zero BD-reclaim!) ...")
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
    print(f"[{name}] BUILT (32 cores): xclbin={xclbin.stat().st_size:,} B, insts={insts.stat().st_size:,} B")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="*", choices=list(TARGETS.keys()))
    args = parser.parse_args()
    for t in (args.targets or list(TARGETS.keys())):
        compile_target(t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
