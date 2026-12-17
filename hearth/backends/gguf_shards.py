"""Shared helpers for multi-part (split) GGUF models.

Large GGUF quantizations on Hugging Face are commonly split into multiple shard
files such as ``Model-Q4_K_M-00001-of-00003.gguf``,
``Model-Q4_K_M-00002-of-00003.gguf``, and ``Model-Q4_K_M-00003-of-00003.gguf``.
Hearth treats every split shard set as ONE single logical model everywhere:
- Search & download UI shows one model name, combined size across all parts, and
  the part count.
- Download workers fetch all file parts together with aggregate progress across
  the full set.
- Model listings, OpenCode configs, and delete operations operate on the single
  logical model (loading part 1, deleting all parts).
"""
from __future__ import annotations

import re
from pathlib import Path

# Matches "...-00001-of-00003.gguf" or "...-00001-of-00003" (3-5 digit counters).
SHARD_RE = re.compile(r"^(.*)-(\d{3,5})-of-(\d{3,5})(\.gguf)?$", re.I)


def parse_shard(name: str) -> tuple[str, int, int, int, str] | None:
    """Parse a split GGUF filename/id -> (base, index, total, width, ext) or None."""
    if not name:
        return None
    m = SHARD_RE.match(name.strip())
    if not m:
        return None
    base, idx_s, total_s, ext = m.group(1), m.group(2), m.group(3), m.group(4) or ""
    idx, total = int(idx_s), int(total_s)
    if total < 2 or idx < 1 or idx > total:
        return None
    return base, idx, total, len(total_s), ext


def is_shard_name(name: str) -> bool:
    return parse_shard(name) is not None


def is_secondary_shard(name: str) -> bool:
    """True when `name` is shard 2..N of a split GGUF set (anything after part 1)."""
    leaf = Path(name).name if "/" in name or "\\" in name else name
    parsed = parse_shard(leaf)
    return bool(parsed and parsed[1] > 1)


def strip_shard_suffix(name: str, *, keep_ext: bool = False) -> str:
    """Return a clean single model name with any `-00001-of-0000N` shard suffix removed.

    Handles bare filenames, stems, `backend/model`, `owner/repo::file.gguf`, and
    nested paths (`Q4_K_M/Model-00001-of-00003.gguf`).
    """
    raw = (name or "").strip()
    if not raw:
        return raw
    if "::" in raw:
        repo, _, rhs = raw.partition("::")
        return f"{repo}::{strip_shard_suffix(rhs, keep_ext=keep_ext)}"
    if "/" in raw:
        prefix, _, leaf = raw.rpartition("/")
        cleaned = strip_shard_suffix(leaf, keep_ext=keep_ext)
        return f"{prefix}/{cleaned}" if prefix else cleaned
    parsed = parse_shard(raw)
    if parsed:
        base, _idx, _total, _width, ext = parsed
        return f"{base}{ext}" if keep_ext and ext else base
    if not keep_ext and raw.lower().endswith(".gguf"):
        return raw[:-5]
    return raw


def expand_shard_paths(rel_path: str) -> list[str]:
    """Expand a shard path (part 1 or any part) into all ordered part paths 1..N."""
    raw = (rel_path or "").strip().lstrip("/")
    p = Path(raw)
    parsed = parse_shard(p.name)
    if not parsed:
        return [raw]
    base, _idx, total, width, ext = parsed
    ext = ext or ".gguf"
    parent = p.parent
    total_str = f"{total:0{width}d}"
    out: list[str] = []
    for i in range(1, total + 1):
        leaf = f"{base}-{i:0{width}d}-of-{total_str}{ext}"
        joined = (parent / leaf).as_posix() if str(parent) not in ("", ".") else leaf
        out.append(joined)
    return out


def local_shard_group(path: Path) -> list[Path]:
    """Return all local shard files belonging to the same split model as `path`."""
    parsed = parse_shard(path.name)
    if not parsed:
        return [path]
    base, _idx, total, width, ext = parsed
    ext = ext or ".gguf"
    total_str = f"{total:0{width}d}"
    shards = [
        path.parent / f"{base}-{i:0{width}d}-of-{total_str}{ext}"
        for i in range(1, total + 1)
    ]
    existing = [s for s in shards if s.is_file()]
    return existing or [path]


def local_shard_count(path: Path) -> int:
    parsed = parse_shard(path.name)
    if not parsed:
        return 1
    return parsed[2]


def group_hf_tree_shards(entries: list[dict]) -> list[dict]:
    """Collapse HF repo `/tree/main?recursive=true` GGUF entries into logical models.

    Each returned dict represents ONE single model quantization:
      - `path`: primary file path (shard 00001 for split sets)
      - `files`: ordered list of all file paths belonging to this model
      - `file_sizes`: {path: int_bytes}
      - `part_count`: number of file parts (>= 1)
      - `size`: combined total size in bytes across all parts
      - `display_name`: clean single name without shard suffix or `.gguf`
    """
    groups: dict[str, dict] = {}
    order: list[str] = []
    for entry in entries:
        if entry.get("type") != "file":
            continue
        path = str(entry.get("path") or "").strip()
        low = path.lower()
        leaf_low = Path(path).name.lower()
        if (
            not low.endswith(".gguf")
            or "mmproj" in low
            or leaf_low.startswith(("dflash-", "dflash_", "draft-", "draft_", "mtp-", "mtp_", "lora-", "lora_"))
            or any(tag in leaf_low for tag in ("-dflash-", "-draft-", "-mtp-", "-lora.", "_lora.", "-lora-", "_lora_", "imatrix"))
        ):
            continue
        size = int(entry.get("size") or (entry.get("lfs") or {}).get("size") or 0)
        p = Path(path)
        parsed = parse_shard(p.name)
        if parsed:
            base, idx, total, _width, _ext = parsed
            parent = "" if str(p.parent) in ("", ".") else p.parent.as_posix()
            key = f"{parent}/{base}::of-{total}".lower()
            display = base
        else:
            idx = 1
            total = 1
            key = path.lower()
            display = p.stem

        grp = groups.get(key)
        if grp is None:
            grp = {
                "key": key,
                "display_name": display,
                "expected_parts": total,
                "items": [],
            }
            groups[key] = grp
            order.append(key)
        grp["items"].append((idx, path, size))

    collapsed: list[dict] = []
    for key in order:
        grp = groups[key]
        items = sorted(grp["items"], key=lambda t: (t[0], t[1]))
        files = [t[1] for t in items]
        file_sizes = {t[1]: t[2] for t in items}
        total_size = sum(t[2] for t in items)
        part_count = max(len(files), grp["expected_parts"])
        collapsed.append({
            "path": files[0],
            "files": files,
            "file_sizes": file_sizes,
            "part_count": part_count,
            "size": total_size,
            "display_name": grp["display_name"],
        })
    # Drop tiny companion/adapter/patch GGUFs (e.g. 1.3 MB DenseOnly or LoRA files)
    # when the repo contains real multi-hundred-MB / multi-GB model quants.
    sized = sorted(g["size"] for g in collapsed if g["size"] > 0)
    if len(sized) >= 2:
        median_size = sized[len(sized) // 2]
        if median_size >= 250_000_000:
            floor = max(50_000_000, int(median_size * 0.05))
            filtered = [g for g in collapsed if g["size"] >= floor]
            if filtered:
                collapsed = filtered
    return collapsed


def collapse_split_model_entries(models: list[dict]) -> list[dict]:
    """Collapse any split-shard model dicts into one logical model per (backend, base id)."""
    by_key: dict[tuple[str, str], dict] = {}
    order: list[tuple[str, str]] = []
    for raw in models:
        m = dict(raw)
        raw_id = str(m.get("id") or "")
        if not raw_id:
            continue
        backend = str(m.get("backend") or "")
        parsed = parse_shard(raw_id.rpartition("/")[2])
        canonical_id = strip_shard_suffix(raw_id) if parsed else raw_id
        key = (backend, canonical_id.casefold())
        existing = by_key.get(key)
        if existing is None:
            if parsed:
                m["id"] = canonical_id
                m["part_count"] = max(int(m.get("part_count") or 1), parsed[2])
            by_key[key] = m
            order.append(key)
            continue
        # Merge duplicate shard record into the single model entry.
        if parsed:
            existing["part_count"] = max(int(existing.get("part_count") or 1), parsed[2])
        if m.get("state") == "loaded" and existing.get("state") != "loaded":
            existing["state"] = "loaded"
            if m.get("loaded_context_length"):
                existing["loaded_context_length"] = m["loaded_context_length"]
        # Sum sizes when separate per-shard records were returned by a backend.
        if isinstance(m.get("size_gb"), (int, float)) and isinstance(existing.get("size_gb"), (int, float)):
            if parsed and parsed[1] > 1:
                existing["size_gb"] = round(existing["size_gb"] + m["size_gb"], 2)
    return [by_key[k] for k in order]
