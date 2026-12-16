"""Bounded request checkpoints for attention and recurrent state."""

import hashlib
import os
from collections import OrderedDict
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np


class PrefixCache:
    def __init__(self, directory=None, slots=8, max_bytes=512 * 1024**2):
        self.directory = directory
        self.slots = slots
        self.max_bytes = max_bytes
        self.memory = OrderedDict()
        if directory:
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)

    def files(self):
        return (
            sorted(
                self.directory.glob("*.npz"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if self.directory
            else []
        )

    def remember(self, key, arrays):
        self.memory[key] = arrays
        self.memory.move_to_end(key)
        while (
            len(self.memory) > self.slots
            or sum(a.nbytes for entry in self.memory.values() for a in entry.values())
            > self.max_bytes
        ):
            self.memory.popitem(last=False)

    def save(self, ids, state):
        if not self.slots or len(ids) < 2:
            return
        tokens = np.asarray(ids, dtype="<i4")
        key = hashlib.sha256(tokens.tobytes()).hexdigest()
        if key in self.memory:
            self.memory.move_to_end(key)
            return
        # Avoid duplicating a large context only to evict it immediately.
        size = tokens.nbytes
        for layer in state:
            for values in layer.values():
                size += (
                    sum(v.nbytes for v in values)
                    if isinstance(values, list)
                    else values.nbytes
                )
                if size > self.max_bytes:
                    return
        arrays = {"ids": tokens}
        for i, layer in enumerate(state):
            for name, values in layer.items():
                arrays[f"{i}_{name}"] = np.array(values, copy=True)
        self.remember(key, arrays)
        if self.directory and key in self.memory:
            try:
                with NamedTemporaryFile(dir=self.directory, delete=False) as tmp:
                    np.savez(tmp, **arrays)
                os.replace(tmp.name, self.directory / (key + ".npz"))
                for old in self.files()[self.slots :]:
                    old.unlink(missing_ok=True)
            except OSError:
                if "tmp" in locals():
                    Path(tmp.name).unlink(missing_ok=True)

    def restore(self, ids, state):
        if not self.slots:
            return 0
        tokens = np.asarray(ids, dtype="<i4")
        best = 0
        selected = None
        for key in list(self.memory) + [
            p.stem for p in self.files() if p.stem not in self.memory
        ]:
            try:
                arrays = self.memory.get(key)
                if arrays is None:
                    with np.load(
                        self.directory / (key + ".npz"), allow_pickle=False
                    ) as data:
                        prefix = data["ids"]
                        if not best < len(prefix) <= len(ids) or not np.array_equal(
                            tokens[: len(prefix)], prefix
                        ):
                            continue
                        arrays = dict(data)
                prefix = arrays["ids"]
                if best < len(prefix) <= len(ids) and np.array_equal(
                    tokens[: len(prefix)], prefix
                ):
                    best, selected = len(prefix), (key, arrays)
            except (OSError, ValueError, KeyError, BadZipFile, EOFError):
                continue
        if not selected:
            return 0
        key, arrays = selected
        if self.directory:
            try:
                os.utime(self.directory / (key + ".npz"), None)
            except OSError:
                pass
        self.remember(key, arrays)
        for field, values in arrays.items():
            if field == "ids":
                continue
            index, name = field.split("_", 1)
            state[int(index)][name] = values.copy()
        # Keys include the following token because NextN consumes that embedding.
        return best - 1


def model_cache(paths, device, mtp, directory, slots):
    signature = [
        (str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths
    ]
    key = hashlib.sha256(repr((2, signature, device, mtp)).encode()).hexdigest()
    return PrefixCache(directory / key if directory else None, slots)
