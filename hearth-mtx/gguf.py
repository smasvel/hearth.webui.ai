"""Read GGUF v2/v3 metadata and memory-map tensor payloads."""

import math
import mmap
import re
import struct
from pathlib import Path

import numpy as np
import psutil

from packed import Backend, Matrix


def read(path):
    with Path(path).open("rb") as source:
        data = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)

    def unpack(fmt):
        fmt = "<" + fmt
        return struct.unpack(fmt, data.read(struct.calcsize(fmt)))

    def string():
        (length,) = unpack("Q")
        if length > len(data) - data.tell():
            raise ValueError("Truncated GGUF string")
        return data.read(length).decode()

    def value(kind):
        if kind == 8:
            return string()
        if kind == 9:
            element, n = unpack("IQ")
            if element == 9 or n > len(data) - data.tell():
                raise ValueError("Invalid GGUF array")
            return [value(element) for _ in range(n)]
        return unpack("BbHhIif?xxQqd"[kind])[0]

    magic, version, count, fields = unpack("4sIQQ")
    if magic != b"GGUF" or version not in (2, 3):
        raise ValueError("Expected little-endian GGUF v2/v3")
    meta = {string(): value(unpack("I")[0]) for _ in range(fields)}
    info = {}
    for _ in range(count):
        name = string()
        (rank,) = unpack("I")
        if not 1 <= rank <= 4:
            raise ValueError("Invalid tensor rank")
        shape = unpack("Q" * rank)[::-1]
        kind, offset = unpack("IQ")
        if name in info:
            raise ValueError(f"Duplicate tensor {name}")
        info[name] = (shape, kind, offset)
    alignment = meta.get("general.alignment", 32)
    if type(alignment) is not int or alignment < 1 or alignment & (alignment - 1):
        raise ValueError("Invalid GGUF alignment")
    start = (data.tell() + alignment - 1) // alignment * alignment
    return meta, info, data, start


# (values, bytes) per serialized quantization block.
BLOCKS = {
    0: (1, 4),
    1: (1, 2),
    30: (1, 2),
    2: (32, 18),
    3: (32, 20),
    6: (32, 22),
    7: (32, 24),
    8: (32, 34),
    10: (256, 84),
    11: (256, 110),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
}


def decode(raw, kind):
    """Expand rows of packed GGUF blocks into float32."""

    def half(i):
        return raw[:, i : i + 2].copy().view("<f2").astype("f")

    if kind == 30:
        return (raw.view("<u2").astype("<u4") << 16).view("<f4")
    if kind in (0, 1):
        return raw.view("<f4" if kind == 0 else "<f2").astype("f", copy=False)
    if kind == 8:
        return half(0) * raw[:, 2:].view("i1")
    if kind in (2, 3, 6, 7):
        packed = raw[:, -16:]
        levels = np.concatenate((packed & 15, packed >> 4), axis=1).astype("f")
        if kind in (6, 7):
            high = np.unpackbits(raw[:, -20:-16], axis=1, bitorder="little")
            levels += high * 16
        if kind in (2, 6):
            return half(0) * (levels - (8 if kind == 2 else 16))
        return half(0) * levels + half(2)
    if kind in (10, 11):
        # Four interleaved 2-bit planes per 128 weights.
        offset = 16 if kind == 10 else 32
        packed = raw[:, offset : offset + 64].reshape(-1, 2, 1, 32)
        planes = (packed >> np.array([0, 2, 4, 6], "B")[:, None]) & 3
        levels = planes.reshape(-1, 16, 16).astype("f")
        if kind == 10:
            factors = raw[:, :16]
            scale = half(80) * (factors & 15)
            bias = half(82) * (factors >> 4)
            return (levels * scale[:, :, None] - bias[:, :, None]).reshape(-1, 256)
        positive = np.unpackbits(raw[:, :32, None], axis=2, bitorder="little")
        levels -= 4 * (1 - positive.transpose(0, 2, 1).reshape(-1, 16, 16))
        low = raw[:, 96:104]
        low = np.hstack((low & 15, low >> 4))
        high = raw[:, None, 104:108] >> np.array([0, 2, 4, 6], "B")[:, None]
        signed = (low | ((high.reshape(-1, 16) & 3) << 4)).astype("f") - 32
        return (levels * (half(108) * signed)[:, :, None]).reshape(-1, 256)
    if kind == 14:
        low = raw[:, :128].reshape(-1, 2, 2, 32)
        low = np.concatenate((low & 15, low >> 4), axis=2)
        high = raw[:, 128:192].reshape(-1, 2, 1, 32)
        high = (high >> np.array([0, 2, 4, 6], "B")[:, None]) & 3
        levels = (low | (high << 4)).reshape(-1, 16, 16).astype("f") - 32
        scales = half(208) * raw[:, 192:208].view("i1")
        return (levels * scales[:, :, None]).reshape(-1, 256)
    # Q4_K and Q5_K share eight packed 6-bit scales and minima.
    a, b, c = np.split(raw[:, 4:16], 3, axis=1)
    scales = np.hstack((a & 63, (c & 15) | ((a >> 6) << 4))) * half(0)
    mins = np.hstack((b & 63, (c >> 4) | ((b >> 6) << 4))) * half(2)
    packed = raw[:, -128:].reshape(-1, 4, 32)
    levels = np.stack((packed & 15, packed >> 4), axis=2).reshape(-1, 8, 32)
    if kind == 13:
        levels |= ((raw[:, None, 16:48] >> np.arange(8, dtype="B")[:, None]) & 1) << 4
    return (levels * scales[:, :, None] - mins[:, :, None]).reshape(-1, 256)


def unpack_tensors(info, data, start, inspect, backend=None):
    tensors = {}
    for name, (shape, kind, offset) in info.items():
        if kind not in BLOCKS and inspect and start + offset < len(data):
            # Unknown encodings can still be listed; their byte lengths are unknown.
            continue
        if kind not in BLOCKS:
            raise ValueError(f"Unsupported GGUF type {kind} in {name}")
        width, size = BLOCKS[kind]
        count = math.prod(shape)
        if (
            not count
            or shape[-1] % width
            or start + offset + count // width * size > len(data)
        ):
            raise ValueError(f"Invalid or truncated tensor {name}")
        if inspect:
            continue
        raw = np.frombuffer(data, "B", count // width * size, start + offset).reshape(
            -1, size
        )
        if backend.supports(shape, kind):
            tensors[name] = Matrix(backend, shape, kind, raw)
            continue
        if kind == 0:
            tensors[name] = raw.view("<f4").reshape(shape)
            continue
        out = np.empty(count, "f")
        for i in range(0, len(raw), 8192):
            chunk = decode(raw[i : i + 8192], kind).ravel()
            out[i * width : i * width + chunk.size] = chunk
        tensors[name] = out.reshape(shape)
    return info if inspect else tensors


def weights(path, inspect=False, backend=None):
    backend = backend or Backend("numpy")
    path = Path(path)
    meta, info, data, start = read(path)
    total = meta.get("split.count", 1)
    if not 1 <= total <= 65535 or meta.get("split.no", 0) != 0:
        raise ValueError("Select the first GGUF shard")
    if not inspect and meta.get("general.architecture") not in (
        "llama",
        "qwen2",
        "qwen3",
        "qwen35",
        "qwen3moe",
        "qwen35moe",
    ):
        raise ValueError(
            "Unsupported architecture: " + str(meta.get("general.architecture"))
        )
    shards = [(info, data, start)]
    names = set(info)
    if total > 1:
        match = re.fullmatch(r"(.+)-(0+1)-of-(\d+)\.gguf", path.name)
        if not match or int(match[3]) != total:
            raise ValueError("Expected a numbered GGUF shard set")
        for i in range(1, total):
            part = path.with_name(
                f"{match[1]}-{i + 1:0{len(match[2])}}-of-{match[3]}.gguf"
            )
            fields, info, data, start = read(part)
            if (
                fields.get("split.no") != i
                or fields.get("split.count") != total
                or names & info.keys()
            ):
                raise ValueError(f"Inconsistent shard {part.name}")
            shards.append((info, data, start))
            names.update(info)
    if not names or meta.get("split.tensors.count", len(names)) != len(names):
        raise ValueError("Incomplete GGUF tensor set")
    # Validate every shard before allocating any float32 expansions.
    tensors = {}
    for info, data, start in shards:
        tensors.update(unpack_tensors(info, data, start, True))
    if not inspect:
        unsupported = {kind for _, kind, _ in tensors.values()} - BLOCKS.keys()
        if unsupported:
            raise ValueError(f"Unsupported GGUF types {sorted(unsupported)}")
        expanded = sum(
            math.prod(shape) * 4
            for shape, kind, _ in tensors.values()
            if kind and not backend.supports(shape, kind)
        )
        if expanded > psutil.virtual_memory().available:
            raise ValueError(
                f"Insufficient available RAM for {expanded / 2**30:.2f} GiB of expanded weights"
            )
        for info, data, start in shards:
            tensors.update(unpack_tensors(info, data, start, False, backend))
    return meta, tensors
