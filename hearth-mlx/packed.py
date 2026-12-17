"""Checked Python boundary for packed, memory-mapped matrix projections."""

import ctypes as ct
import sys
import weakref
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LIB = ROOT / "build" / "kernels.so"
KINDS = (1, 30, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14)


class Backend:
    def __init__(self, device):
        if device == "auto":
            device = "cpu" if LIB.is_file() else "numpy"
        self.device = device
        if device == "numpy":
            return
        if not LIB.is_file():
            raise ValueError("Run hearth-mlx/build.sh to compile the packed kernels")
        self.lib = ct.CDLL(str(LIB))
        self.lib.cpu_delta.argtypes = [ct.c_void_p] * 7 + [ct.c_int] * 4
        self.lib.cpu_delta.restype = None
        self.lib.cpu_dot.argtypes = [
            ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_int,
            ct.c_int,
            ct.c_int,
        ]
        if device == "metal":
            if sys.platform != "darwin":
                raise ValueError("Metal requires macOS")
            source = (ROOT / "packed.h").read_bytes() + (
                ROOT / "dot.metal"
            ).read_bytes()
            source += (ROOT / "decode.metal").read_bytes()
            self.lib.metal_init.argtypes = [ct.c_char_p]
            if self.lib.metal_init(source):
                raise ValueError("Could not initialize Metal kernels")
            self.lib.metal_upload.argtypes = [ct.c_void_p, ct.c_size_t]
            self.lib.metal_upload.restype = ct.c_void_p
            self.lib.metal_release.argtypes = [ct.c_void_p]
            self.lib.metal_release.restype = None
            self.lib.metal_dot.argtypes = self.lib.cpu_dot.argtypes

    def supports(self, shape, kind):
        return (
            self.device != "numpy"
            and len(shape) in (2, 3)
            and kind in KINDS
            and shape[-1] % 32 == 0
        )


class Matrix:
    def __init__(self, backend, shape, kind, raw):
        self.backend, self.shape, self.kind, self.raw = backend, shape, kind, raw
        self.buffer = None
        self.experts = {}
        import math

        from gguf import BLOCKS

        width, size = BLOCKS[kind]
        if (
            not backend.supports(shape, kind)
            or min(shape) < 1
            or max(shape) >= 2**30
            or shape[-1] % width
            or raw.dtype != np.uint8
            or not raw.flags.c_contiguous
            or raw.shape != (math.prod(shape) // width, size)
        ):
            raise ValueError("Invalid matrix dimensions")

    def __getitem__(self, index):
        if len(self.shape) == 3:
            if not 0 <= index < self.shape[0]:
                raise IndexError(index)
            if index not in self.experts:
                blocks = len(self.raw) // self.shape[0]
                self.experts[index] = Matrix(
                    self.backend,
                    self.shape[1:],
                    self.kind,
                    self.raw[index * blocks : (index + 1) * blocks],
                )
            return self.experts[index]
        from gguf import decode

        rows, cols = self.shape
        data = self.raw.reshape(rows, -1, self.raw.shape[-1])[index]
        return decode(data.reshape(-1, self.raw.shape[-1]), self.kind).reshape(
            data.shape[:-2] + (cols,)
        )

    def __matmul__(self, x):
        return self.project(x)

    def upload(self):
        lib = self.backend.lib
        if self.buffer is None:
            self.buffer = lib.metal_upload(self.raw.ctypes.data, self.raw.nbytes)
            if not self.buffer:
                raise MemoryError("Metal weight allocation failed")
            weakref.finalize(self, lib.metal_release, self.buffer)
        return self.buffer

    def project(self, x):
        rows, cols = self.shape
        x = np.ascontiguousarray(x, dtype=np.float32)
        if (
            x.ndim not in (1, 2)
            or x.shape[-1] != cols
            or not x.size
            or x.size >= 2**31
            or rows * (x.size // cols) >= 2**31
        ):
            raise ValueError(f"Invalid packed projection {self.shape} with {x.shape}")
        y = np.empty(x.shape[:-1] + (rows,), "f")
        lib = self.backend.lib
        if self.backend.device == "metal" and x.size <= 2 * cols:
            run, source = lib.metal_dot, self.upload()
        else:
            run, source = lib.cpu_dot, self.raw.ctypes.data
        if run(
            self.kind, source, x.ctypes.data, y.ctypes.data, rows, cols, x.size // cols
        ):
            raise RuntimeError("Packed projection failed")
        return y


def linear(w, x):
    return w.project(x) if isinstance(w, Matrix) else x @ w.T


def verify_projections(model):
    """Compare small slices of resident matrices with independent NumPy decoding."""
    from gguf import decode

    errors = {}
    rng = np.random.default_rng(0)
    for matrix in model.w.values():
        if not isinstance(matrix, Matrix) or matrix.kind in errors:
            continue
        if len(matrix.shape) == 3:
            matrix = matrix[0]
        rows, cols = matrix.shape
        count = min(rows, 8)
        raw = matrix.raw[: count * (len(matrix.raw) // rows)]
        sample = Matrix(model.backend, (count, cols), matrix.kind, raw)
        x = rng.standard_normal((2, cols), dtype=np.float32)
        reference = x @ decode(raw, matrix.kind).reshape(count, cols).T
        delta = np.max(np.abs(reference - sample.project(x)))
        errors[matrix.kind] = float(delta / max(float(np.max(np.abs(reference))), 1e-8))
    return {
        "device": model.backend.device,
        "relative_max_errors": errors,
        "ok": bool(errors) and all(e < 1e-4 for e in errors.values()),
    }
