#!/usr/bin/env python3
"""Compile Hearth-NPU's 8-column AIE2P FLM Q8NX (32x256, 8704 B/chunk) GEMV kernels.

Supports compiling both shapes required across all 40 layers of Qwen4-35B-A3B:
  - `--shape 512x2048` (default -> build/kernels_q8nx_gemv_8col):
      16 row-blocks x 8 K-chunks = 1,114,112 B (k/v_proj, share_gate/up, tiled qkv/q/gate/ssm_out/o/lm_head)
  - `--shape 2048x512` (-> build/kernels_q8nx_down_8col):
      64 row-blocks x 2 K-chunks = 1,114,112 B (share_down_exps_proj)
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
CHUNK_BYTES = 8704          # exact FLM Q8NX (32x256): 512B BF16 scales + 8192B int8 quants


def build_mlir(obj_path: Path, *, row_blocks_per_col: int, k_chunks: int) -> str:
    x_chunk_elems = 256
    total_x_elems = k_chunks * x_chunk_elems
    col_w_bytes = row_blocks_per_col * k_chunks * CHUNK_BYTES
    total_w_bytes = N_COLS * col_w_bytes
    y_block_elems = 32
    col_y_elems = row_blocks_per_col * y_block_elems
    total_y_elems = N_COLS * col_y_elems

    x_chunk_ty = np.ndarray[(x_chunk_elems,), np.dtype[bfloat16]]
    x_total_ty = np.ndarray[(total_x_elems,), np.dtype[bfloat16]]
    w_chunk_ty = np.ndarray[(CHUNK_BYTES,), np.dtype[np.int8]]
    w_total_ty = np.ndarray[(total_w_bytes,), np.dtype[np.int8]]
    y_block_ty = np.ndarray[(y_block_elems,), np.dtype[bfloat16]]
    y_total_ty = np.ndarray[(total_y_elems,), np.dtype[bfloat16]]
    acc_ty = np.ndarray[(32,), np.dtype[np.float32]]

    k_zero = Kernel("q8nx_zero_acc32", str(obj_path), [acc_ty])
    k_chunk = Kernel("q8nx_gemv_chunk_32x256", str(obj_path), [w_chunk_ty, x_chunk_ty, acc_ty])
    k_store = Kernel("q8nx_store_bf16_32", str(obj_path), [acc_ty, y_block_ty])

    of_xs = [ObjectFifo(x_chunk_ty, name=f"in_x_{c}", depth=2) for c in range(N_COLS)]
    of_ws = [ObjectFifo(w_chunk_ty, name=f"in_w_{c}", depth=2) for c in range(N_COLS)]
    of_ys = [ObjectFifo(y_block_ty, name=f"out_y_{c}", depth=2) for c in range(N_COLS)]
    acc_bufs = [Buffer(acc_ty, name=f"acc_{c}") for c in range(N_COLS)]

    def core_fn(in_x, in_w, out_y, acc_buf, zero_fn, chunk_fn, store_fn):
        for _ in range_(row_blocks_per_col):
            zero_fn(acc_buf)
            for _ in range_(k_chunks):
                x_tile = in_x.acquire(1)
                w_tile = in_w.acquire(1)
                chunk_fn(w_tile, x_tile, acc_buf)
                in_x.release(1)
                in_w.release(1)
            y_tile = out_y.acquire(1)
            store_fn(acc_buf, y_tile)
            out_y.release(1)

    workers = [
        Worker(
            core_fn,
            fn_args=[
                of_xs[c].cons(), of_ws[c].cons(), of_ys[c].prod(),
                acc_bufs[c], k_zero, k_chunk, k_store,
            ],
            tile=Tile(c, 2),
        )
        for c in range(N_COLS)
    ]

    def seq_fn(X, W, Y, *handles):
        x_prods = handles[0:N_COLS]
        w_prods = handles[N_COLS:2 * N_COLS]
        y_cons = handles[2 * N_COLS:3 * N_COLS]

        x_tap = TensorAccessPattern(
            tensor_dims=[total_x_elems],
            offset=0,
            sizes=[row_blocks_per_col, total_x_elems],
            strides=[0, 1],
        )
        for c in range(N_COLS):
            w_tap = TensorAccessPattern(
                tensor_dims=[total_w_bytes],
                offset=c * col_w_bytes,
                sizes=[col_w_bytes],
                strides=[1],
            )
            y_tap = TensorAccessPattern(
                tensor_dims=[total_y_elems],
                offset=c * col_y_elems,
                sizes=[col_y_elems],
                strides=[1],
            )
            x_prods[c].fill(X, tap=x_tap)
            w_prods[c].fill(W, tap=w_tap)
            y_cons[c].drain(Y, tap=y_tap, wait=True)

    rt = Runtime(
        seq_fn,
        [
            x_total_ty, w_total_ty, y_total_ty,
            *[of_xs[c].prod(tile=Tile(c, 0)) for c in range(N_COLS)],
            *[of_ws[c].prod(tile=Tile(c, 0)) for c in range(N_COLS)],
            *[of_ys[c].cons(tile=Tile(c, 0)) for c in range(N_COLS)],
        ],
    )

    program = Program(NPU2(), rt, workers=workers)
    return str(program.resolve_program())


def compile_kernel(out_dir: Path, *, row_blocks_per_col: int, k_chunks: int) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    src_cc = ROOT / "kernels" / "q8nx_gemv_tile.cc"
    obj_path = out_dir / "q8nx_gemv_tile.o"
    rows = N_COLS * row_blocks_per_col * 32
    cols = k_chunks * 256
    mlir_path = out_dir / f"q8nx_{rows}x{cols}_8col.mlir"

    clang_pp = PEANO_DIR / "bin" / "clang++"
    print(f"[1/3] Compiling Q8NX AIE2P kernel {src_cc.name} -> {obj_path.name} ...")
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

    print(f"[2/3] Generating 8-column Q8NX ({rows}x{cols}) MLIR-AIE IRON module on NPU2 ...")
    mlir_path.write_text(
        build_mlir(obj_path, row_blocks_per_col=row_blocks_per_col, k_chunks=k_chunks),
        encoding="utf-8",
    )

    print(f"[3/3] Lowering & packaging Q8NX ({rows}x{cols}) xclbin + NPU instructions via aiecc ...")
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
    print(f"Built 8-col Q8NX GEMV ({rows}x{cols}): xclbin={xclbin} ({xclbin.stat().st_size:,} B), insts={insts} ({insts.stat().st_size:,} B)")
    return xclbin, insts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", choices=("512x2048", "2048x512"), default="512x2048")
    parser.add_argument("-o", "--out-dir", default=None)
    args = parser.parse_args()
    if args.shape == "512x2048":
        rb, kc = 2, 8
        default_out = ROOT / "build" / "kernels_q8nx_gemv_8col"
    else:
        rb, kc = 8, 2
        default_out = ROOT / "build" / "kernels_q8nx_down_8col"
    compile_kernel(Path(args.out_dir or default_out), row_blocks_per_col=rb, k_chunks=kc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
