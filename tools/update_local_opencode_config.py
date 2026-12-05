"""Merge Hearth's live model limits into the desktop OpenCode config.

A conservative manual alternative to sync_opencode_config.py (the timer-driven full
refresh): this writes ~/.config/opencode/opencode.jsonc but updates only model
names/limits/capabilities from the current Hearth inventory, preserving local
credentials, settings, headers, agents, permissions, and custom providers. A
timestamped backup is written next to the config before any change.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hearth.core import help_data, model_names
from hearth.backends import gguf_shards, q38rocm_client

CONFIG_PATH = Path.home() / '.config/opencode/opencode.jsonc'


def _strip_jsonc(text: str) -> dict:
    import re
    raw = re.sub(r'("(?:\\.|[^"\\])*")|//[^\n]*|/\*.*?\*/',
                 lambda m: m.group(1) or '', text, flags=re.S)
    raw = re.sub(r'("(?:\\.|[^"\\])*")|,([\s]*[}\]])',
                 lambda m: m.group(1) or m.group(2), raw)
    return json.loads(raw)


def _generated_config() -> dict:
    config = json.loads(help_data.build()['opencode_config'])
    if q38rocm_client._MODEL_PATH.is_file():
        model = q38rocm_client._MODEL_NAME
        config.setdefault('provider', {})['q38rocm'] = {
            'npm': '@ai-sdk/openai-compatible',
            'name': 'q38rocm (this desktop)',
            'options': {'baseURL': q38rocm_client.base_url().rstrip('/') + '/v1',
                        'apiKey': q38rocm_client.api_key() or 'q38rocm-local'},
            'models': {model: {'name': model_names.dropdown_label(model, 'q38rocm'),
                               'limit': {'context': q38rocm_client.configured_context(),
                                         'output': q38rocm_client.configured_context() // 2}}},
        }
    return config


def _canonical_model_id(mid: str) -> str:
    leaf = mid.rpartition('/')[2]
    return gguf_shards.strip_shard_suffix(mid) if gguf_shards.is_shard_name(leaf) else mid


def merge(existing: dict, generated: dict) -> dict:
    """Refresh model entries only; leave every local setting and credential intact.

    Collapses split GGUF shard entries (`-00001-of-0000N`) into one single model
    name and drops stale/split-shard keys from Hearth-managed providers.
    """
    block_key = 'providers' if 'providers' in existing or 'provider' not in existing else 'provider'
    providers = existing.setdefault(block_key, {})
    for name, source in (generated.get('provider') or {}).items():
        target = providers.setdefault(name, {})
        existing_by_canonical = {}
        for old_id, old_entry in (target.get('models') or {}).items():
            if isinstance(old_entry, dict):
                existing_by_canonical.setdefault(_canonical_model_id(old_id), old_entry)
        reconciled = {}
        for raw_id, entry in (source.get('models') or {}).items():
            model_id = _canonical_model_id(raw_id)
            if model_id in reconciled:
                continue
            refreshed = {key: entry[key] for key in ('name', 'limit', 'capabilities')
                         if key in entry}
            merged_entry = dict(existing_by_canonical.get(model_id) or {})
            merged_entry.update(refreshed)
            reconciled[model_id] = merged_entry
        target['models'] = reconciled
    old_model = existing.get('model')
    if isinstance(old_model, str) and '/' in old_model:
        prov, _, mid = old_model.partition('/')
        clean_mid = _canonical_model_id(mid)
        if clean_mid in ((providers.get(prov) or {}).get('models') or {}):
            existing['model'] = f'{prov}/{clean_mid}'
    return existing


def main() -> int:
    try:
        generated = _generated_config()
    except Exception as exc:
        print(f'update-local-opencode-config: generation failed ({exc})', file=sys.stderr)
        return 1
    try:
        text = CONFIG_PATH.read_text()
    except FileNotFoundError:
        print(f'update-local-opencode-config: {CONFIG_PATH} not found', file=sys.stderr)
        return 1
    try:
        existing = _strip_jsonc(text)
    except ValueError as exc:
        print(f'update-local-opencode-config: invalid JSONC ({exc})', file=sys.stderr)
        return 1

    backup = CONFIG_PATH.with_name(CONFIG_PATH.name + '.before-hearth-sync-' + str(int(time.time())))
    shutil.copy2(CONFIG_PATH, backup)
    updated = merge(existing, generated)
    CONFIG_PATH.write_text(json.dumps(updated, indent=2) + '\n')
    print(f'Updated {CONFIG_PATH}; backup: {backup}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
