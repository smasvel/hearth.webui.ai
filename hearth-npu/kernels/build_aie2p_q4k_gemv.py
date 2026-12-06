#!/usr/bin/env python3
"""Compile Hearth-NPU's 8-column AIE2P FLM Q4_K (32x256) GEMV kernel for Qwen4-35B-A3B MoE experts.

Computes y[512] = W_q4k[16, 8, 4736] @ x[2048] across all 8 AIE2P columns in parallel:
  - 8 columns x 2 row-blocks/col x 32 rows/block = 512 output rows (exact Qwen4 expert gate/up size!)
  - 8 K-chunks x 256 cols/chunk = 2048 input features (exact Qwen4 hidden_size!)
  - Reads raw `q4k_block_t` bytes directly from `Qwen4-35B-A3B-NPU2/model.q4nx` with zero host dequant!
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
ROW_BLOCKS_PER_COL = 2      # 2 * 32 = 64 output rows per column -> 8 * 64 = 512 total
K_CHUNKS = 8                # 8 * 256 = 2048 input columns
CHUNK_BYTES = 4736          # exact FLM q4k_block_t (32x256) size in bytes


def build_mlir(obj_path: Path) -> str:
    x_chunk_elems = 256
    total_x_elems = K_CHUNKS * x_chunk_elems                    # 2048 bf16
    col_w_bytes = ROW_BLOCKS_PER_COL * K_CHUNKS * CHUNK_BYTES   # 75,776 int8 per col
    total_w_bytes = N_COLS * col_w_bytes                        # 606,208 int8 total
    y_block_elems = 32
    col_y_elems = ROW_BLOCKS_PER_COL * y_block_elems            # 64 bf16 per col
    total_y_elems = N_COLS * col_y_elems                        # 512 bf16 total

    x_chunk_ty = np.ndarray[(x_chunk_elems,), np.dtype[bfloat16]]
    x_total_ty = np.ndarray[(total_x_elems,), np.dtype[bfloat16]]
    w_chunk_ty = np.ndarray[(CHUNK_BYTES,), np.dtype[np.int8]]
    w_total_ty = np.ndarray[(total_w_bytes,), np.dtype[np.int8]]
    y_block_ty = np.ndarray[(y_block_elems,), np.dtype[bfloat16]]
    y_total_ty = np.ndarray[(total_y_elems,), np.dtype[bfloat16]]
    acc_ty = np.ndarray[(32,), np.dtype[np.float32]]

    k_zero = Kernel("q4k_zero_acc32", str(obj_path), [acc_ty])
    k_chunk = Kernel("q4k_gemv_chunk_32x256", str(obj_path), [w_chunk_ty, x_chunk_ty, acc_ty])
    k_store = Kernel("q4k_store_bf16_32", str(obj_path), [acc_ty, y_block_ty])

    # Broadcast x_chunks from 1 shim DMA to all 8 columns (each column consumes K_CHUNKS x 256 bf16 per row-block)
    of_xs = [ObjectFifo(x_chunk_ty, name=f"in_x_{c}", depth=2) for c in range(N_COLS)]
    of_ws = [ObjectFifo(w_chunk_ty, name=f"in_w_{c}", depth=2) for c in range(N_COLS)]
    of_ys = [ObjectFifo(y_block_ty, name=f"out_y_{c}", depth=2) for c in range(N_COLS)]
    acc_bufs = [Buffer(acc_ty, name=f"acc_{c}") for c in range(N_COLS)]

    def core_fn(in_x, in_w, out_y, acc_buf, zero_fn, chunk_fn, store_fn):
        for _ in range_(ROW_BLOCKS_PER_COL):
            zero_fn(acc_buf)
            for _ in range_(K_CHUNKS):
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

        # Repeat X (2048 bf16) ROW_BLOCKS_PER_COL times into each column via 2D TAP (stride 0 on outer dim!)
        x_tap = TensorAccessPattern(
            tensor_dims=[total_x_elems],
            offset=0,
            sizes=[ROW_BLOCKS_PER_COL, total_x_elems],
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


def compile_kernel(out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    src_cc = ROOT / "kernels" / "q4k_gemv_tile.cc"
    obj_path = out_dir / "q4k_gemv_tile.o"
    mlir_path = out_dir / "q4k_gemv_8col.mlir"

    clang_pp = PEANO_DIR / "bin" / "clang++"
    print(f"[1/3] Compiling Q4_K AIE2P kernel {src_cc.name} -> {obj_path.name} ...")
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

    print("[2/3] Generating 8-column Qwen4 Q4_K (512x2048) MLIR-AIE IRON module on NPU2 ...")
    mlir_path.write_text(build_mlir(obj_path), encoding="utf-8")

    print("[3/3] Lowering & packaging Q4_K xclbin + NPU instructions via aiecc ...")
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
    print(f"Built 8-col Q4_K GEMV (512x2048): xclbin={xclbin} ({xclbin.stat().st_size:,} B), insts={insts} ({insts.stat().st_size:,} B)")
    return xclbin, insts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--out-dir", default=str(ROOT / "build" / "kernels_q4k_gemv_8col"))
    args = parser.parse_args()
    compile_kernel(Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
