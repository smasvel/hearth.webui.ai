"""Refresh ~/.config/opencode/opencode.jsonc from Hearth's live backends.

Run manually or from deploy/opencode-config-sync.timer so the desktop OpenCode
config tracks current model context limits and formula-derived compaction budgets,
using help_data.configured_compaction_for_window(). The write is idempotent: an
unchanged config is left byte-for-byte alone (comments included), and a real change
leaves a timestamped .bak before an atomic replace.

The desktop app stores providers in the encoded format ("providers" with
package/settings); generated configs use the legacy format ("provider" with
npm/options). Both are merged in whichever format the local file already uses, so
hand-added desktop providers, permissions, and agents survive a refresh.

Only a short status line is printed — never the config itself, which carries API
keys (the service unit additionally discards stdout). Exit 0 always unless
generation itself fails; a backend hiccup must never kill a running desktop
OpenCode session by rewriting its config mid-flight.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hearth.core import help_data
from hearth.backends import q38rocm_client

CONFIG_PATH = Path.home() / '.config/opencode/opencode.jsonc'


def _strip_jsonc(text: str) -> dict:
    raw = re.sub(r'("(?:\\.|[^"\\])*")|//[^\n]*|/\*.*?\*/',
                 lambda m: m.group(1) or '', text, flags=re.S)
    raw = re.sub(r'("(?:\\.|[^"\\])*")|,([\s]*[}\]])',
                 lambda m: m.group(1) or m.group(2), raw)
    return json.loads(raw)


def _add_desktop_q38_provider(config: dict) -> None:
    """Expose the loopback-only q38rocm model to OpenCode on this desktop."""
    if not q38rocm_client._MODEL_PATH.is_file():
        return
    model = q38rocm_client._MODEL_NAME
    config.setdefault('provider', {})['q38rocm'] = {
        'npm': '@ai-sdk/openai-compatible',
        'name': 'q38rocm (this desktop)',
        'options': {
            'baseURL': q38rocm_client.base_url().rstrip('/') + '/v1',
            'apiKey': q38rocm_client.api_key() or 'q38rocm-local',
        },
        'models': {
            model: {
                'name': model + ' (local RADV Vulkan)',
                'limit': {'context': q38rocm_client.configured_context(),
                          'output': q38rocm_client.configured_context() // 2},
            },
        },
    }


def _to_encoded(provider: dict) -> dict:
    """Convert a generated legacy provider block into the desktop's encoded format."""
    options = provider.get('options') or {}
    settings = {key: options[key] for key in ('baseURL', 'apiKey') if key in options}
    timeout = options.get('timeout') or {}
    if 'headers' in timeout:
        settings['headerTimeout'] = timeout['headers']
    if 'chunk' in timeout:
        settings['chunkTimeout'] = timeout['chunk']
    encoded = {
        'package': 'aisdk:' + provider.get('npm', '@ai-sdk/openai-compatible'),
        'settings': settings,
        'models': provider.get('models') or {},
    }
    if provider.get('name'):
        encoded['name'] = provider['name']
    if options.get('headers'):
        encoded['headers'] = options['headers']
    if options.get('extraBody'):
        encoded['body'] = options['extraBody']
    return encoded


def _merge_encoded(existing: dict, generated: dict) -> dict:
    """Refresh provider limits/credentials inside the desktop's encoded config.

    Keeps each provider's package, display name, and any extra settings the desktop
    or the admin added; refreshes what drifts with backend state: endpoint, key,
    request headers/body, model limits, and the header-timeout budget.
    """
    merged = dict(existing)
    providers = dict(existing.get('providers') or {})
    for be, pdata in (generated.get('provider') or {}).items():
        options = pdata.get('options') or {}
        target = providers.get(be)
        if target is None:
            providers[be] = _to_encoded(pdata)
            continue
        target = dict(target)
        settings = dict(target.get('settings') or {})
        for key in ('baseURL', 'apiKey'):
            if key in options:
                settings[key] = options[key]
        timeout = options.get('timeout') or {}
        if 'headers' in timeout:
            settings['headerTimeout'] = timeout['headers']
        if 'chunk' in timeout:
            settings['chunkTimeout'] = timeout['chunk']
        target['settings'] = settings
        if options.get('headers'):
            target['headers'] = options['headers']
        if options.get('extraBody'):
            target['body'] = options['extraBody']
        models = dict(target.get('models') or {})
        for mid, mdata in (pdata.get('models') or {}).items():
            entry = dict(models.get(mid) or {})
            for key in ('name', 'limit', 'capabilities'):
                if key in mdata:
                    entry[key] = mdata[key]
            models[mid] = entry
        target['models'] = models
        providers[be] = target
    merged['providers'] = providers
    # Keep the current model only while it remains in the live catalog (same rule
    # as the legacy merge below).
    old_model = existing.get('model')
    old_provider, separator, old_model_id = str(old_model or '').partition('/')
    available_models = (providers.get(old_provider) or {}).get('models') or {}
    if separator and old_model_id in available_models:
        merged['model'] = old_model
    # The generated legacy block is fully represented in 'providers' now; keep a
    # legacy block only if the local file already had one of its own.
    if 'provider' not in existing:
        merged.pop('provider', None)
    generated_agents = generated.get('agent') or {}
    if generated_agents:
        merged['agents'] = {**(existing.get('agents') or {}), **generated_agents}
    if existing.get('default_agent'):
        merged['default_agent'] = existing['default_agent']
    if 'compaction' in generated:
        merged['compaction'] = generated['compaction']
    return merged


def _merge_legacy(existing: dict, config: dict) -> dict:
    # Keep the current model only while it remains in the live catalog. This
    # avoids pinning OpenCode to a removed model after Hearth refreshes providers.
    old_model = existing.get('model')
    old_provider, separator, old_model_id = str(old_model or '').partition('/')
    available_models = ((config.get('provider') or {}).get(old_provider) or {}).get('models') or {}
    if separator and old_model_id in available_models:
        config['model'] = old_model

    # Preserve custom agents and settings while refreshing generated provider data.
    existing_agents = existing.get('agent') or {}
    generated_agents = config.get('agent') or {}
    if existing_agents or generated_agents:
        config['agent'] = {**existing_agents, **generated_agents}
    default_agent = existing.get('default_agent')
    if default_agent:
        config['default_agent'] = default_agent
    for key, value in existing.items():
        if key not in {'$schema', 'model', 'provider', 'compaction', 'agent', 'default_agent'}:
            config.setdefault(key, value)
    for provider, value in (existing.get('provider') or {}).items():
        if provider not in (config.get('provider') or {}):
            config['provider'][provider] = value
    return config


def _write_config(text: str | None, generation: str) -> None:
    if text is not None:
        backup = CONFIG_PATH.with_name(CONFIG_PATH.name + '.bak-' +
                                       time.strftime('%Y%m%dT%H%M%S'))
        backup.write_text(text)
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp_path = tempfile.mkstemp(dir=CONFIG_PATH.parent, prefix='.opencode-sync-')
    try:
        with os.fdopen(handle, 'w') as tmp:
            tmp.write(generation)
        os.replace(tmp_path, CONFIG_PATH)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def main() -> int:
    try:
        config = json.loads(help_data.build()['opencode_config'])
        _add_desktop_q38_provider(config)
    except Exception:
        print('sync-opencode-config: generation failed; no file was changed',
              file=sys.stderr)
        return 0

    text = None
    try:
        text = CONFIG_PATH.read_text()
    except FileNotFoundError:
        pass
    existing = None
    if text is not None:
        try:
            existing = _strip_jsonc(text)
        except ValueError:
            pass  # Unparseable hand edit: replace it, backup first.

    if existing and isinstance(existing.get('providers'), dict):
        config = _merge_encoded(existing, config)
    elif existing:
        config = _merge_legacy(existing, config)

    providers = config.get('providers') or config.get('provider') or {}
    provider, _, model_id = str(config.get('model') or '').partition('/')
    window = ((providers.get(provider) or {}).get('models', {}).get(model_id) or {}) \
        .get('limit', {}).get('context')
    if isinstance(window, int) and window > 0:
        settings = help_data.compaction_settings()
        budgets = help_data.configured_compaction_for_window(
            window, keep_override=settings['keep_tokens'], buffer_override=settings['buffer'])
        config['compaction'] = {'auto': settings['auto'], 'keep': {'tokens': budgets['keep']},
                                'buffer': budgets['buffer']}

    # Never print the config itself: it carries provider API keys.
    status = (f"model={config.get('model')}, "
              f"keep={config.get('compaction', {}).get('keep', {}).get('tokens')}, "
              f"buffer={config.get('compaction', {}).get('buffer')}")
    if existing == config:
        print(f'sync-opencode-config: up-to-date ({status})')
        return 0
    generation = json.dumps(config, indent=2) + '\n'
    try:
        _write_config(text, generation)
    except OSError as exc:
        print(f'sync-opencode-config: write failed; no file was changed: {exc}',
              file=sys.stderr)
        return 0
    print(f'sync-opencode-config: wrote {CONFIG_PATH} ({status})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
