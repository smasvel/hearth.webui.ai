#!/usr/bin/env python3
"""Compile Hearth-NPU's 16-core & 32-core (8x2 / 8x4) SIMD AIE2P kernels for Qwen4-35B-A3B.

Uses MemTile (`Tile(c, 1)`) `.split()` / `.join()` + hardware 4D Shim DMA TensorAccessPatterns
so all 16 or 32 AIE2P compute cores execute in parallel directly on unmodified `model.q4nx` weights
with zero host-side weight or output reordering!

Targets:
  - `q4k_512x2048`  (8 cols x 2 rows = 16 cores, 1 rb/core) -> build/kernels_q4k_gemv_8col
  - `q4k_2048x512`  (8 cols x 4 rows = 32 cores, 2 rb/core) -> build/kernels_q4k_down_8col
  - `q8nx_512x2048` (8 cols x 2 rows = 16 cores, 1 rb/core) -> build/kernels_q8nx_gemv_8col
  - `q8nx_2048x512` (8 cols x 4 rows = 32 cores, 2 rb/core) -> build/kernels_q8nx_down_8col
  - `q8nx_2048x2048`(8 cols x 4 rows = 32 cores, 2 rb/core) -> build/kernels_q8nx_2048_32core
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

SPECS = {
    "q4k_512x2048":   dict(fmt="q4k",  n_rows=2, rb_per_core=1, k_chunks=8, out="build/kernels_q4k_gemv_8col"),
    "q4k_2048x512":   dict(fmt="q4k",  n_rows=4, rb_per_core=2, k_chunks=2, out="build/kernels_q4k_down_8col"),
    "q4k_2048x2048":  dict(fmt="q4k",  n_rows=4, rb_per_core=2, k_chunks=8, out="build/kernels_q4k_2048_32core"),
    "q8nx_512x2048":  dict(fmt="q8nx", n_rows=2, rb_per_core=1, k_chunks=8, out="build/kernels_q8nx_gemv_8col"),
    "q8nx_2048x512":  dict(fmt="q8nx", n_rows=4, rb_per_core=2, k_chunks=2, out="build/kernels_q8nx_down_8col"),
    "q8nx_2048x2048": dict(fmt="q8nx", n_rows=4, rb_per_core=2, k_chunks=8, out="build/kernels_q8nx_2048_32core"),
}


def build_mlir(obj_path: Path, *, fmt: str, n_rows: int, rb_per_core: int, k_chunks: int) -> str:
    chunk_bytes = 4736 if fmt == "q4k" else 8704
    prefix = "q4k" if fmt == "q4k" else "q8nx"

    x_chunk_elems = 256
    total_x_elems = k_chunks * x_chunk_elems
    col_w_bytes = n_rows * rb_per_core * k_chunks * chunk_bytes
    total_w_bytes = N_COLS * col_w_bytes
    y_block_elems = 32
    col_y_elems = n_rows * rb_per_core * y_block_elems
    total_y_elems = N_COLS * col_y_elems

    x_chunk_ty = np.ndarray[(x_chunk_elems,), np.dtype[bfloat16]]
    x_total_ty = np.ndarray[(total_x_elems,), np.dtype[bfloat16]]
    w_chunk_ty = np.ndarray[(chunk_bytes,), np.dtype[np.int8]]
    w_bundle_ty = np.ndarray[(n_rows * chunk_bytes,), np.dtype[np.int8]]
    w_total_ty = np.ndarray[(total_w_bytes,), np.dtype[np.int8]]
    y_block_ty = np.ndarray[(y_block_elems,), np.dtype[bfloat16]]
    y_bundle_ty = np.ndarray[(n_rows * y_block_elems,), np.dtype[bfloat16]]
    y_total_ty = np.ndarray[(total_y_elems,), np.dtype[bfloat16]]
    acc_ty = np.ndarray[(32,), np.dtype[np.float32]]

    k_zero = Kernel(f"{prefix}_zero_acc32", str(obj_path), [acc_ty])
    k_chunk = Kernel(f"{prefix}_gemv_chunk_32x256", str(obj_path), [w_chunk_ty, x_chunk_ty, acc_ty])
    k_store = Kernel(f"{prefix}_store_bf16_32", str(obj_path), [acc_ty, y_block_ty])

    # Per-column X broadcast FIFO (1 Shim -> n_rows compute tiles)
    of_xs = [ObjectFifo(x_chunk_ty, name=f"in_x_{c}", depth=2) for c in range(N_COLS)]

    # Per-column W MemTile split FIFO (1 Shim -> MemTile(c, 1) -> n_rows compute tiles)
    of_w_shims = [ObjectFifo(w_bundle_ty, name=f"in_w_shim_{c}", depth=2) for c in range(N_COLS)]
    of_w_splits = [
        of_w_shims[c].cons().split(
            offsets=[r * chunk_bytes for r in range(n_rows)],
            obj_types=[w_chunk_ty] * n_rows,
            names=[f"in_w_{c}_{r}" for r in range(n_rows)],
            tile=Tile(c, 1),
        )
        for c in range(N_COLS)
    ]

    # Per-column Y MemTile join FIFO (n_rows compute tiles -> MemTile(c, 1) -> 1 Shim)
    of_y_shims = [ObjectFifo(y_bundle_ty, name=f"out_y_shim_{c}", depth=2) for c in range(N_COLS)]
    of_y_joins = [
        of_y_shims[c].prod().join(
            offsets=[r * y_block_elems for r in range(n_rows)],
            obj_types=[y_block_ty] * n_rows,
            names=[f"out_y_{c}_{r}" for r in range(n_rows)],
            tile=Tile(c, 1),
        )
        for c in range(N_COLS)
    ]

    def core_fn(in_x, in_w, out_y, acc_buf, zero_fn, chunk_fn, store_fn):
        for _ in range_(rb_per_core):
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

    workers = []
    for c in range(N_COLS):
        for r in range(n_rows):
            acc_buf = Buffer(acc_ty, name=f"acc_{c}_{r}")
            workers.append(
                Worker(
                    core_fn,
                    fn_args=[
                        of_xs[c].cons(),
                        of_w_splits[c][r].cons(),
                        of_y_joins[c][r].prod(),
                        acc_buf,
                        k_zero,
                        k_chunk,
                        k_store,
                    ],
                    tile=Tile(c, 2 + r),
                )
            )

    def seq_fn(X, W, Y, *handles):
        x_prods = handles[0:N_COLS]
        w_prods = handles[N_COLS:2 * N_COLS]
        y_cons = handles[2 * N_COLS:3 * N_COLS]

        if rb_per_core == 1:
            x_tap = TensorAccessPattern(
                tensor_dims=[total_x_elems],
                offset=0,
                sizes=[total_x_elems],
                strides=[1],
            )
        else:
            x_tap = TensorAccessPattern(
                tensor_dims=[total_x_elems],
                offset=0,
                sizes=[rb_per_core, total_x_elems],
                strides=[0, 1],
            )

        for c in range(N_COLS):
            # Hardware 4D strided Shim DMA interleave directly from unmodified model.q4nx layout:
            # host col c has shape (n_rows, rb_per_core, k_chunks, chunk_bytes)
            # stream order needed by MemTile split: (rb_per_core, k_chunks, n_rows, chunk_bytes)
            if rb_per_core == 1:
                w_tap = TensorAccessPattern(
                    tensor_dims=[total_w_bytes],
                    offset=c * col_w_bytes,
                    sizes=[k_chunks, n_rows, chunk_bytes],
                    strides=[chunk_bytes, k_chunks * chunk_bytes, 1],
                )
                y_tap = TensorAccessPattern(
                    tensor_dims=[total_y_elems],
                    offset=c * col_y_elems,
                    sizes=[col_y_elems],
                    strides=[1],
                )
            else:
                w_tap = TensorAccessPattern(
                    tensor_dims=[total_w_bytes],
                    offset=c * col_w_bytes,
                    sizes=[rb_per_core, k_chunks, n_rows, chunk_bytes],
                    strides=[k_chunks * chunk_bytes, chunk_bytes, rb_per_core * k_chunks * chunk_bytes, 1],
                )
                y_tap = TensorAccessPattern(
                    tensor_dims=[total_y_elems],
                    offset=c * col_y_elems,
                    sizes=[rb_per_core, n_rows, y_block_elems],
                    strides=[y_block_elems, rb_per_core * y_block_elems, 1],
                )
            x_prods[c].fill(X, tap=x_tap)
            w_prods[c].fill(W, tap=w_tap)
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

    program = Program(NPU2(), rt, workers=workers)
    return str(program.resolve_program())


def compile_target(name: str) -> tuple[Path, Path]:
    spec = SPECS[name]
    fmt = str(spec["fmt"])
    n_rows = int(spec["n_rows"])
    rb_per_core = int(spec["rb_per_core"])
    k_chunks = int(spec["k_chunks"])
    out_dir = ROOT / str(spec["out"])
    out_dir.mkdir(parents=True, exist_ok=True)

    src_cc = ROOT / "kernels" / (f"{fmt}_gemv_tile.cc")
    obj_path = out_dir / f"{fmt}_gemv_tile.o"
    mlir_path = out_dir / f"{name}_{N_COLS * n_rows}core.mlir"

    clang_pp = PEANO_DIR / "bin" / "clang++"
    print(f"[{name}] [1/3] Compiling SIMD {src_cc.name} -> {obj_path.name} ...")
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

    print(f"[{name}] [2/3] Generating {N_COLS}x{n_rows}={N_COLS * n_rows}-core MLIR-AIE IRON module on NPU2 ...")
    mlir_path.write_text(
        build_mlir(obj_path, fmt=fmt, n_rows=n_rows, rb_per_core=rb_per_core, k_chunks=k_chunks),
        encoding="utf-8",
    )

    print(f"[{name}] [3/3] Lowering & packaging xclbin + insts via aiecc ...")
    env = os.environ.copy()
    xrt_bin = ROOT / "third_party" / "xrt" / "usr" / "bin"
    xrt_lib = ROOT / "third_party" / "xrt" / "usr" / "lib" / "x86_64-linux-gnu"
    env["PATH"] = f"{MLIR_AIE_DIR / 'bin'}:{PEANO_DIR / 'bin'}:{xrt_bin}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{xrt_lib}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    subprocess.run(
        [
            str(AIECC_BIN),
            f"--peano={PEANO_DIR}",
            "--reclaim-runtime-bds",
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
    print(f"[{name}] BUILT ({N_COLS * n_rows} cores): xclbin={xclbin} ({xclbin.stat().st_size:,} B), insts={insts} ({insts.stat().st_size:,} B)")
    return xclbin, insts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="*", default=list(SPECS.keys()), choices=list(SPECS.keys()))
    args = parser.parse_args()
    for t in args.targets:
        compile_target(t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
