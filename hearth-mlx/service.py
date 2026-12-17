"""One resident GGUF, a local catalog and serialized generation with live cancellation."""

import hmac
import re
import secrets
import sys
import threading
import time
from pathlib import Path

from engine import Model
from prefix import PrefixCache, model_cache

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hearth.backends import gguf_management, gguf_shards


def logical_name(stem):
    return re.sub(r"-0+1-of-\d+$", "", stem)


def model_id(body, default):
    value = body.get("model") or body.get("model_name") or default
    return logical_name(
        str(value)
        .removeprefix("hearth-mlx/")
        .removeprefix("llamacpp/")
        .removesuffix(".gguf")
    )


class Service:
    def __init__(
        self,
        model,
        name,
        context,
        *,
        paths=None,
        roots=None,
        model_path=None,
        options=None,
        directory=None,
        slots=8,
        timeout=300,
        delete_key=None,
    ):
        self.roots = list(roots or [])
        self.model_path = model_path
        self.paths = dict(paths) if paths is not None else ({name: None} if name else {})
        self.options = options or {}
        self.delete_key = delete_key
        self.challenge = secrets.token_hex(24)
        self.parents = {
            key: path.parent.resolve() for key, path in self.paths.items() if path
        }
        self.directory, self.slots = directory, slots
        self.timeout = timeout
        self.lock = threading.Lock()
        self.active = None
        self.default_context = context
        self.model, self.name, self.context = None, name, context
        self.prefix = PrefixCache(slots=0)
        if model is not None:
            self.install(model, name, context)

    def refresh(self):
        if not self.roots and self.model_path is None:
            return
        discovered = catalog(self.model_path, self.roots, strict=False)
        if self.model is not None and self.name and self.name in self.paths:
            discovered.setdefault(self.name, self.paths[self.name])
        self.paths = discovered
        self.parents = {
            key: path.parent.resolve() for key, path in self.paths.items() if path
        }
        if not self.name and self.paths:
            self.name = next(iter(self.paths))

    def install(self, model, name, context):
        path = self.paths[name]
        files = []
        for source in (path, self.options.get("mtp_model")):
            if source:
                match = re.fullmatch(r"(.+)-0+1-of-(\d+)\.gguf", source.name)
                if match:
                    files.extend(
                        sorted(
                            p
                            for p in source.parent.iterdir()
                            if p.name.startswith(match[1] + "-")
                            and p.name.endswith("-of-" + match[2] + ".gguf")
                        )
                    )
                else:
                    files.append(source)
        prefix = model_cache(
            files,
            model.backend.device,
            model.mtp,
            self.directory if files else None,
            self.slots,
        )
        self.name, self.model, self.context = (
            name,
            model,
            min(context, model.p["context_length"]),
        )
        self.prefix = prefix

    def inventory(self):
        self.refresh()
        for name, path in sorted(
            self.paths.copy().items(), key=lambda item: item[0] != self.name
        ):
            files = gguf_shards.local_shard_group(path) if path else []
            try:
                size = sum(part.stat().st_size for part in files)
            except FileNotFoundError:
                continue
            model = self.model if name == self.name else None
            ctx = self.context if model else None
            yield {
                "id": name,
                "object": "model",
                "owned_by": "hearth-mlx",
                "size_gb": round(size / 1e9, 2),
                "part_count": len(files),
                "deletable": bool(self.delete_key and files),
                "delete_challenge": self.challenge
                if self.delete_key and files
                else None,
                "state": "loaded" if model else "not-loaded",
                "loaded_context_length": ctx,
                "recommended_context_length": self.default_context,
                "max_context_length": model.p["context_length"] if model else None,
                "meta": {
                    "n_ctx": ctx,
                    "mtp": bool(model and model.mtp),
                    "device": model.backend.device if model else None,
                    "architecture": model.arch if model else None,
                },
            }

    def delete(self, name, proof):
        self.refresh()
        if not self.delete_key or not hmac.compare_digest(
            gguf_management.signature(self.delete_key, self.challenge, name), proof
        ):
            raise PermissionError("Hearth-MLX deletion authorization failed.")
        if name not in self.parents or name not in self.paths:
            raise ValueError("Unknown GGUF model.")
        if self.model and self.name == name:
            raise ValueError("Unload this model before deleting it.")
        count = gguf_management.delete_files(self.paths[name], [self.parents[name]])
        del self.paths[name]
        del self.parents[name]
        if self.name == name:
            self.name = next(iter(self.paths), "")
        return count

    def load(self, name, context):
        self.refresh()
        if context < 1:
            raise ValueError("Context must be positive")
        if name == self.name and self.model:
            self.context = min(context, self.model.p["context_length"])
        else:
            if self.paths[name] is None:
                raise ValueError("No model path configured")
            self.install(Model(self.paths[name], **self.options), name, context)

    def begin(self, request_id):
        event = threading.Event()
        active = {
            "id": request_id,
            "model": self.name,
            "cancel": event,
            "last": time.monotonic(),
        }
        self.active = active

        def watch():
            while self.active is active and not event.wait(min(self.timeout, 1)):
                if time.monotonic() - active["last"] > self.timeout:
                    event.set()

        if self.timeout > 0:
            threading.Thread(target=watch, daemon=True).start()
        return active

    def cancel(self, body):
        active = self.active
        if (
            active
            and model_id(body, self.name) == active["model"]
            and body.get("request_id", active["id"]) == active["id"]
        ):
            active["cancel"].set()
            return [active["model"]]
        return []


def catalog(path, roots, *, strict=True):
    paths = {logical_name(path.stem): path} if path else {}
    for root in roots:
        root_path = Path(root).expanduser()
        if not root_path.is_dir():
            continue
        for p in sorted(root_path.rglob("*.gguf")):
            low = p.name.lower()
            if (
                not p.is_file()
                or "mmproj" in low
                or low.startswith(("mtp-", "mtp_", "dflash-", "dflash_", "draft-", "draft_", "lora-", "lora_"))
                or any(tag in low for tag in ("-mtp-", "-dflash-", "-draft-", "-lora.", "_lora.", "-lora-", "_lora_", "imatrix"))
            ):
                continue
            shard = re.fullmatch(r"(.+)-(\d+)-of-\d+\.gguf", p.name)
            if shard and int(shard[2]) != 1:
                continue
            key = logical_name(p.stem)
            if key in paths and paths[key].resolve() != p.resolve():
                if strict:
                    raise ValueError(f"Ambiguous model name {p.stem}")
                continue
            paths[key] = p
    return paths
