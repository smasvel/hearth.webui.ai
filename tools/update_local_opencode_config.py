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

from hearth.core import help_data
from hearth.backends import q38rocm_client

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
            'models': {model: {'name': model + ' (local RADV Vulkan)',
                               'limit': {'context': q38rocm_client.configured_context(),
                                         'output': q38rocm_client.configured_context() // 2}}},
        }
    return config


def merge(existing: dict, generated: dict) -> dict:
    """Refresh model entries only; leave every local setting and credential intact."""
    providers = existing.setdefault('providers', {})
    for name, source in (generated.get('provider') or {}).items():
        target = providers.setdefault(name, {})
        models = target.setdefault('models', {})
        for model_id, entry in (source.get('models') or {}).items():
            refreshed = {key: entry[key] for key in ('name', 'limit', 'capabilities')
                         if key in entry}
            if models.get(model_id):
                models[model_id].update(refreshed)
            else:
                models[model_id] = refreshed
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
