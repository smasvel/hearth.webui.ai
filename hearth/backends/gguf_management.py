"""Disk operations shared by Hearth's two GGUF runtimes."""

import hmac
import os
import secrets
from pathlib import Path

from hearth.backends.gguf_shards import local_shard_group


def deletion_key(*, create=False):
    """Only local processes sharing the private key can authorize Hearth-MLX deletion."""
    configured = os.environ.get("HEARTH_MLX_DELETE_KEY")
    if configured:
        return configured.encode()
    path = Path(__file__).resolve().parents[2] / "data" / "mlx-delete.key"
    try:
        if create and not path.exists():
            path.parent.mkdir(exist_ok=True)
            try:
                with os.fdopen(
                    os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb"
                ) as out:
                    out.write(secrets.token_bytes(32))
            except FileExistsError:
                pass
        key = path.read_bytes()
        return key if len(key) == 32 else None
    except OSError:
        # Inference remains available on read-only installations.
        return None


def signature(key, challenge, name):
    return hmac.digest(
        key, f"delete-gguf\0{challenge}\0{name}".encode(), "sha256"
    ).hex()


def delete_files(path, roots):
    """Check the entire catalog-selected set before unlinking any part."""
    files = local_shard_group(path)
    if path not in files or path.suffix.lower() != ".gguf":
        raise ValueError("The primary GGUF is missing or invalid. Refresh Models.")
    for target in files:
        if not target.is_file() or not any(
            target.parent.resolve().is_relative_to(root.resolve())
            and target.resolve().is_relative_to(root.resolve())
            for root in roots
        ):
            raise ValueError(
                "Model file is missing or outside the configured model folders."
            )
    # Keep the first part discoverable for retries if a later part cannot be removed.
    for target in reversed(files):
        target.unlink()
    return len(files)
