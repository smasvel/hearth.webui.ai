#!/usr/bin/env python3
"""Milestone 7: Compile 1-BD Contiguous 32-Core (8x4) Host-Pre-Quantized & `mmul<8,8,8>` AIE2P Kernels.

  - `q8nx_1024_m7`     (32 cores, 1024x2048 M=1, host-pre-quantized int16 X, 4-col unrolled SIMD)
  - `q8nx_gemm_m16_m7` (32 cores, 1024x2048 M=16 batched prefill, native `aie::mmul<8,8,8,int8,int8>` 512 MACs/cycle!)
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


def build_q8nx_m7_mlir(obj_path: Path, *, batch_m: int) -> str:
    half_w_bytes = 4 * 8704                  # 34,816 B
    core_w_bytes = 2 * half_w_bytes          # 69,632 B
    col_w_bytes = N_ROWS * core_w_bytes      # 278,528 B
    total_w_bytes = N_COLS * col_w_bytes     # 2,228,224 B

    if batch_m == 1:
        x_half_bytes = 2048 + 128            # 2,176 B (int16[1024] + float[32])
        fn_zero, fn_half, fn_store = "q8nx_m7_zero_acc32", "q8nx_m7_gemv_4chunks", "q8nx_m7_store_bf16_32"
    elif batch_m == 16:
        x_half_bytes = 16384 + 2048          # 18,432 B (int8[16*1024] + float[16*32])
        fn_zero, fn_half, fn_store = "q8nx_m16_zero_acc", "q8nx_m16_gemm_4chunks", "q8nx_m16_store_bf16"
    else:
        raise ValueError(f"Unsupported batch_m={batch_m}")

    total_x_bytes = 2 * x_half_bytes
    y_block_elems = batch_m * 32
    col_y_elems = N_ROWS * y_block_elems
    total_y_elems = N_COLS * col_y_elems
    acc_elems = batch_m * 32

    x_half_ty = np.ndarray[(x_half_bytes,), np.dtype[np.int8]]
    x_total_ty = np.ndarray[(total_x_bytes,), np.dtype[np.int8]]
    w_half_ty = np.ndarray[(half_w_bytes,), np.dtype[np.int8]]
    w_bundle_ty = np.ndarray[(N_ROWS * half_w_bytes,), np.dtype[np.int8]]
    w_total_ty = np.ndarray[(total_w_bytes,), np.dtype[np.int8]]
    y_block_ty = np.ndarray[(y_block_elems,), np.dtype[bfloat16]]
    y_col_ty = np.ndarray[(col_y_elems,), np.dtype[bfloat16]]
    y_total_ty = np.ndarray[(total_y_elems,), np.dtype[bfloat16]]
    acc_ty = np.ndarray[(acc_elems,), np.dtype[np.float32]]

    k_zero = Kernel(fn_zero, str(obj_path), [acc_ty])
    k_half = Kernel(fn_half, str(obj_path), [w_half_ty, x_half_ty, acc_ty])
    k_store = Kernel(fn_store, str(obj_path), [acc_ty, y_block_ty])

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
        x_tap = TensorAccessPattern(tensor_dims=[total_x_bytes], offset=0, sizes=[total_x_bytes], strides=[1])
        for c in range(N_COLS):
            x_prods[c].fill(X, tap=x_tap)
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
    "q8nx_1024_m7": ("q8nx_m7_tile.cc", "build/kernels_q8nx_1024_m7", lambda o: build_q8nx_m7_mlir(o, batch_m=1)),
    "q8nx_gemm_m16_m7": ("q8nx_gemm_m16_m7_tile.cc", "build/kernels_q8nx_gemm_m16_m7", lambda o: build_q8nx_m7_mlir(o, batch_m=16)),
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
    print(f"[{name}] SUCCESS: {xclbin} ({xclbin.stat().st_size} B), {insts} ({insts.stat().st_size} B)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="*", default=list(TARGETS.keys()))
    args = ap.parse_args()
    for name in args.targets:
        compile_target(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
