"""Refresh ~/.config/opencode/opencode.jsonc from Hearth's live backends.

Run manually or from deploy/opencode-config-sync.timer so the desktop OpenCode
config tracks current model context limits and formula-derived compaction budgets,
using help_data.configured_compaction_for_window(). The write is idempotent: an
unchanged config is left byte-for-byte alone (comments included), and a real change
leaves a timestamped .bak before an atomic replace. Older backups of the config are
pruned to the four most recent files.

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

import copy
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hearth.core import help_data, model_names
from hearth.backends import gguf_shards, q38rocm_client

CONFIG_PATH = Path.home() / '.config/opencode/opencode.jsonc'
_BACKUP_KEEP = 4


def _prune_backups() -> None:
    """Keep only the newest _BACKUP_KEEP timestamped backups beside the config.

    Covers this tool's .bak-* files as well as .backup-*/.before-* copies left by
    earlier tooling. Housekeeping must never fail a sync, so errors are swallowed.
    """
    try:
        backups = [path for pattern in ('.bak-*', '.backup-*', '.before-*')
                   for path in CONFIG_PATH.parent.glob(CONFIG_PATH.name + pattern)]
        backups.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        for old in backups[_BACKUP_KEEP:]:
            old.unlink(missing_ok=True)
    except OSError:
        pass


def _strip_jsonc(text: str) -> dict:
    raw = re.sub(r'("(?:\\.|[^"\\])*")|//[^\n]*|/\*.*?\*/',
                 lambda m: m.group(1) or '', text, flags=re.S)
    raw = re.sub(r'("(?:\\.|[^"\\])*")|,([\s]*[}\]])',
                 lambda m: m.group(1) or m.group(2), raw)
    return json.loads(raw)


def _add_desktop_q38_provider(config: dict) -> None:
    """Expose q38rocm on loopback only when Caddy (:8451) has not already routed it over Tailscale/LAN."""
    if 'q38rocm' in (config.get('provider') or {}):
        return
    if not q38rocm_client._MODEL_PATH.is_file():
        return
    model = q38rocm_client._MODEL_NAME
    config.setdefault('provider', {})['q38rocm'] = {
        'npm': '@ai-sdk/openai-compatible',
        'name': 'q38rocm (this desktop)',
        'options': {
            'baseURL': q38rocm_client.base_url().rstrip('/') + '/v1',
            'apiKey': q38rocm_client.api_key() or 'q38rocm-local',
            'headers': {'X-Hearth-Client': 'opencode'},
            'timeout': {
                'headers': help_data._LOCAL_HEADER_TIMEOUT_MS,
                'chunk': help_data._LOCAL_HEADER_TIMEOUT_MS,
            },
        },
        'models': {
            model: {
                'name': model_names.dropdown_label(model, 'q38rocm'),
                'limit': {'context': q38rocm_client.configured_context(),
                          'output': q38rocm_client.configured_context() // 2},
            },
        },
    }


def _canonical_model_id(mid: str) -> str:
    leaf = mid.rpartition('/')[2]
    return gguf_shards.strip_shard_suffix(mid) if gguf_shards.is_shard_name(leaf) else mid


def _reconcile_models(existing_models: dict, generated_models: dict) -> dict:
    """Replace a Hearth-managed provider's model map with canonical single-model entries.

    Collapses split GGUF shard entries (`-00001-of-0000N`) into one model name,
    drops stale/deleted models, and preserves any extra custom keys on surviving entries.
    """
    existing_by_canonical: dict[str, dict] = {}
    for old_id, old_entry in (existing_models or {}).items():
        if isinstance(old_entry, dict):
            existing_by_canonical.setdefault(_canonical_model_id(old_id), old_entry)
    models = {}
    for raw_mid, mdata in (generated_models or {}).items():
        mid = _canonical_model_id(raw_mid)
        if mid in models:
            continue
        entry = dict(existing_by_canonical.get(mid) or {})
        for key in ('name', 'limit', 'capabilities'):
            if key in mdata:
                entry[key] = mdata[key]
        models[mid] = entry
    return models


def _collapse_provider_models(models: dict) -> dict:
    """Collapse any split-shard keys in a non-Hearth provider block to single entries."""
    out = {}
    for raw_mid, mdata in (models or {}).items():
        mid = _canonical_model_id(raw_mid)
        if mid in out:
            continue
        entry = dict(mdata) if isinstance(mdata, dict) else mdata
        if isinstance(entry, dict) and isinstance(entry.get('name'), str):
            leaf = entry['name'].split(' (', 1)[0]
            if gguf_shards.is_shard_name(leaf.rpartition('/')[2]):
                entry['name'] = gguf_shards.strip_shard_suffix(leaf) + (
                    ' (' + entry['name'].split(' (', 1)[1] if ' (' in entry['name'] else ''
                )
        out[mid] = entry
    return out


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
        'models': _reconcile_models({}, provider.get('models') or {}),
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
        if not target.get('package'):
            target['package'] = 'aisdk:' + pdata.get('npm', '@ai-sdk/openai-compatible')
        old_name = target.get('name') or ''
        if pdata.get('name') and (
            not old_name
            or old_name.endswith(' via Caddy)')
            or old_name == 'q38rocm (this desktop)'
        ):
            target['name'] = pdata['name']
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
        target['models'] = _reconcile_models(target.get('models') or {}, pdata.get('models') or {})
        providers[be] = target
    for be, target in list(providers.items()):
        if be not in (generated.get('provider') or {}) and isinstance(target, dict) and isinstance(target.get('models'), dict):
            updated_target = dict(target)
            updated_target['models'] = _collapse_provider_models(target['models'])
            providers[be] = updated_target
    merged['providers'] = providers
    # Keep the current model only while it remains in the live catalog (same rule
    # as the legacy merge below), normalizing any split-shard suffix.
    old_model = existing.get('model')
    old_provider, separator, old_model_id = str(old_model or '').partition('/')
    clean_old_id = _canonical_model_id(old_model_id) if separator else ''
    available_models = (providers.get(old_provider) or {}).get('models') or {}
    if separator and clean_old_id in available_models:
        merged['model'] = f'{old_provider}/{clean_old_id}'
    # The generated legacy block is fully represented in 'providers' now; keep a
    # legacy block only if the local file already had one of its own.
    if 'provider' not in existing:
        merged.pop('provider', None)
    generated_agents = generated.get('agent') or {}
    if generated_agents:
        combined = {**(existing.get('agents') or {}), **generated_agents}
        # The admin's compaction model choice wins over the generated default.
        if (existing.get('agents') or {}).get('compaction'):
            combined['compaction'] = existing['agents']['compaction']
        merged['agents'] = combined
    if existing.get('default_agent'):
        merged['default_agent'] = existing['default_agent']
    if 'compaction' in generated:
        merged['compaction'] = generated['compaction']
    return merged


def _merge_legacy(existing: dict, config: dict) -> dict:
    # Keep the current model only while it remains in the live catalog. This
    # avoids pinning OpenCode to a removed model after Hearth refreshes providers.
    for be, pdata in (config.get('provider') or {}).items():
        if isinstance(pdata, dict) and isinstance(pdata.get('models'), dict):
            pdata['models'] = _reconcile_models({}, pdata['models'])
    old_model = existing.get('model')
    old_provider, separator, old_model_id = str(old_model or '').partition('/')
    clean_old_id = _canonical_model_id(old_model_id) if separator else ''
    available_models = ((config.get('provider') or {}).get(old_provider) or {}).get('models') or {}
    if separator and clean_old_id in available_models:
        config['model'] = f'{old_provider}/{clean_old_id}'

    # Preserve custom agents and settings while refreshing generated provider data.
    existing_agents = existing.get('agent') or {}
    generated_agents = config.get('agent') or {}
    if existing_agents or generated_agents:
        config['agent'] = {**existing_agents, **generated_agents}
        # The admin's compaction model choice wins over the generated default.
        if existing_agents.get('compaction'):
            config['agent']['compaction'] = existing_agents['compaction']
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


def _raise_compaction_output_budget(config: dict) -> None:
    """Give the dedicated compaction model room for long summaries.

    A long session's summary can exceed the default 8192-token advertised output
    cap ("Compaction summary reached the output token limit"), failing automatic
    compaction. Raise only the compaction agent's model to min(16384, context//4);
    every other model keeps its advertised budget.
    """
    agents = config.get('agents') or config.get('agent') or {}
    ref = (agents.get('compaction') or {}).get('model')
    if not isinstance(ref, str):
        return
    provider, _, model_id = ref.partition('/')
    model_id = model_id.split('#', 1)[0]
    if not provider or not model_id:
        return
    providers = config.get('providers') or config.get('provider') or {}
    entry = ((providers.get(provider) or {}).get('models') or {}).get(model_id)
    if not isinstance(entry, dict) or not isinstance(entry.get('limit'), dict):
        return
    limit = entry['limit']
    ctx = limit.get('context')
    if isinstance(ctx, int) and ctx > 0:
        budget = min(16384, ctx // 4)
        if not isinstance(limit.get('output'), int) or limit['output'] < budget:
            limit['output'] = budget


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
        _prune_backups()
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def main() -> int:
    try:
        config = json.loads(help_data.build()['opencode_config'])
        config = help_data.common_config(config)
        if 'hearth' not in config.get('provider', {}):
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

    original = copy.deepcopy(existing)
    if existing and 'hearth' in config.get('provider', {}):
        # Retire only Hearth's generated Caddy connections. Keep unrelated
        # providers and custom agent instructions intact.
        from urllib.parse import urlsplit
        removed = set()
        for section, options in [('providers', 'settings'), ('provider', 'options')]:
            providers = existing.get(section) or {}
            for name in set(providers).intersection(help_data._BACKENDS):
                item = providers[name]
                url = (item.get(options) or {}).get('baseURL') or ''
                managed_key = config['provider']['hearth']['options']['apiKey']
                if (managed_key and (item.get(options) or {}).get('apiKey') == managed_key
                        and urlsplit(url).port in set(help_data._DEFAULT_PORTS.values()) | {9443}):
                    removed.add(name)
                    del providers[name]
        for section in ('agents', 'agent'):
            for agent in (existing.get(section) or {}).values():
                if isinstance(agent, dict) and str(agent.get('model')).partition('/')[0] in removed:
                    agent['model'] = 'hearth/auto'
        if str(existing.get('model')).partition('/')[0] in removed:
            existing['model'] = 'hearth/auto'

    if existing and isinstance(existing.get('providers'), dict):
        config = _merge_encoded(existing, config)
    elif existing:
        config = _merge_legacy(existing, config)

    providers = config.get('providers') or config.get('provider') or {}
    if '--auto' in sys.argv[1:] and 'auto' in providers.get('hearth', {}).get('models', {}):
        config['model'] = 'hearth/auto'
    provider, _, model_id = str(config.get('model') or '').partition('/')
    window = ((providers.get(provider) or {}).get('models', {}).get(model_id) or {}) \
        .get('limit', {}).get('context')
    if isinstance(window, int) and window > 0:
        settings = help_data.compaction_settings()
        budgets = help_data.configured_compaction_for_window(
            window, keep_override=settings['keep_tokens'], buffer_override=settings['buffer'])
        config['compaction'] = {'auto': settings['auto'], 'keep': {'tokens': budgets['keep']},
                                'buffer': budgets['buffer']}

    _raise_compaction_output_budget(config)

    # Never print the config itself: it carries provider API keys.
    status = (f"model={config.get('model')}, "
              f"keep={config.get('compaction', {}).get('keep', {}).get('tokens')}, "
              f"buffer={config.get('compaction', {}).get('buffer')}")
    if original == config:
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
