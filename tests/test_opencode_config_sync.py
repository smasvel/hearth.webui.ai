"""Shared compaction formula and the desktop OpenCode config sync tool."""
import json
import unittest
from unittest.mock import patch

from hearth.core import help_data

BE, MODEL = 'lemonade', 'Muse-Glimmer-30B-GGUF'


class CompactionForWindowTests(unittest.TestCase):
    def test_65k_window_derives_keep_and_buffer_as_context_percentages(self):
        budgets = help_data.compaction_for_window(65536)
        self.assertEqual(budgets, {'keep': 59051, 'buffer': 5461})
        prompt_reserve = 65536 // 64
        self.assertLessEqual(budgets['keep'] + budgets['buffer'] + prompt_reserve, 65536)

    def test_large_windows_keep_and_buffer_scale_with_context(self):
        self.assertEqual(help_data.compaction_for_window(131072),
                         {'keep': 118102, 'buffer': 10922})

    def test_small_windows_use_the_same_percentages(self):
        for window, expected in ((8192, (7382, 682)), (32768, (29526, 2730))):
            with self.subTest(window=window):
                budgets = help_data.compaction_for_window(window)
                self.assertEqual((budgets['keep'], budgets['buffer']), expected)

    def test_configured_budgets_default_to_formula_and_bound_overrides(self):
        self.assertEqual(help_data.configured_compaction_for_window(65536),
                         {'keep': 59051, 'buffer': 5461})
        self.assertEqual(help_data.configured_compaction_for_window(
            65536, keep_override=12000, buffer_override=32000),
            {'keep': 12000, 'buffer': 16384})


class SyncConfigTests(unittest.TestCase):
    def test_hearth_mlx_advertises_openai_tool_capability(self):
        with patch.object(help_data.llamacpp, "uses_mlx", return_value=True):
            cfg = json.loads(help_data.build_opencode_config(
                "localhost", "{test_token}", help_data._DEFAULT_PORTS,
                {"llamacpp": ["llamacpp/tiny"]}, {}, network_label="Local"))
        provider = cfg["provider"]["llamacpp"]
        self.assertIn("Hearth-MLX", provider["name"])
        self.assertTrue(provider["models"]["llamacpp/tiny"]["capabilities"]["tools"])


    def _run(self, existing, generated, raw_text=None, seed_backups=0):
        """Run the sync against a temp config; return (stdout, written dict or None,
        list of backup file names). seed_backups pre-creates that many older
        .bak files with staggered January mtimes."""
        import io
        import os
        import sys as _sys
        import tempfile
        from pathlib import Path
        _sys.path.insert(0, str(Path(help_data.__file__).parents[1]))
        from tools import sync_opencode_config as sync
        _sys.path.pop(0)
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / 'opencode.jsonc'
            if raw_text is not None:
                config_path.write_text(raw_text)
            elif existing is not None:
                config_path.write_text(json.dumps(existing, indent=2))
            for i in range(seed_backups):
                seed = Path(directory) / f'opencode.jsonc.bak-2026010{i + 1}T000000'
                seed.write_text('{}')
                os.utime(seed, (1767225600 + i * 86400, 1767225600 + i * 86400))
            with patch.object(sync, 'CONFIG_PATH', config_path), \
                 patch.object(sync.help_data, 'build',
                              return_value={'opencode_config': json.dumps(generated)}), \
                 patch.object(sync.help_data, 'compaction_settings',
                              return_value={'auto': True, 'keep_tokens': None, 'buffer': None}):
                old_stdout = _sys.stdout
                _sys.stdout = io.StringIO()
                try:
                    sync.main()
                    output = _sys.stdout.getvalue()
                finally:
                    _sys.stdout = old_stdout
            written = None
            if config_path.exists():
                written = json.loads(config_path.read_text())
            backups = sorted(p.name for p in Path(directory).glob('opencode.jsonc.bak-*'))
            return output, written, backups

    def _generated(self, context=65536):
        return {'model': f'{BE}/{MODEL}',
                'provider': {BE: {'npm': '@ai-sdk/openai-compatible',
                                  'options': {'baseURL': 'https://203.0.113.10:8444/v1',
                                              'apiKey': '{from_test_user}',
                                              'timeout': {'headers': 900000}},
                                  'models': {MODEL: {
                                      'name': 'Muse-Glimmer-30B - Lemonade',
                                      'limit': {'context': context, 'output': 8192}}}}},
                'compaction': {'auto': True}}

    def test_generated_compaction_agent_added_with_raised_output_budget(self):
        generated = self._generated()
        generated['provider']['lmstudio'] = {
            'npm': '@ai-sdk/openai-compatible',
            'options': {'baseURL': 'https://203.0.113.10:8443/v1', 'apiKey': '{from_test_user}'},
            'models': {'qwen3.8-2b-distill': {
                'name': 'qwen3.8-2b-distill - LM Studio',
                'limit': {'context': 65536, 'output': 8192}}}}
        generated['agent'] = {'compaction': {'model': 'lmstudio/qwen3.8-2b-distill'}}
        _, result, _ = self._run({'model': f'{BE}/{MODEL}', 'providers': {}}, generated)
        self.assertEqual(result['agents']['compaction']['model'], 'lmstudio/qwen3.8-2b-distill')
        self.assertEqual(
            result['providers']['lmstudio']['models']['qwen3.8-2b-distill']['limit']['output'], 16384)
        self.assertEqual(result['providers'][BE]['models'][MODEL]['limit']['output'], 8192)

    def test_existing_compaction_choice_wins_and_gets_the_output_budget(self):
        generated = self._generated()
        generated['agent'] = {'compaction': {'model': 'lmstudio/qwen3.8-2b-distill'}}
        existing = {'model': f'{BE}/{MODEL}', 'providers': {},
                    'agents': {'compaction': {'model': f'{BE}/{MODEL}'}}}
        _, result, _ = self._run(existing, generated)
        self.assertEqual(result['agents']['compaction']['model'], f'{BE}/{MODEL}')
        self.assertEqual(result['providers'][BE]['models'][MODEL]['limit']['output'], 16384)

    def test_legacy_merge_preserves_existing_compaction_agent(self):
        generated = self._generated()
        generated['agent'] = {'compaction': {'model': 'lmstudio/qwen3.8-2b-distill'}}
        existing = {'model': f'{BE}/{MODEL}', 'provider': {},
                    'agent': {'compaction': {'model': 'lemonade/Custom'}}}
        _, result, _ = self._run(existing, generated)
        self.assertEqual(result['agent']['compaction']['model'], 'lemonade/Custom')

    def test_selected_model_and_compaction_are_derived_and_preserved(self):
        existing = {'model': f'{BE}/{MODEL}',
                    'agents': {'custom': {'mode': 'primary'}}}
        generated = self._generated()
        generated['model'] = 'lmstudio/other-model'
        _, result, _ = self._run(existing, generated)
        self.assertEqual(result['model'], f'{BE}/{MODEL}')
        self.assertIn('custom', result.get('agents', {}))
        self.assertEqual(result['compaction'],
                         {'auto': True, 'keep': {'tokens': 59051}, 'buffer': 5461})

    def test_idempotent_when_config_matches_generation(self):
        _, first, _ = self._run({'model': f'{BE}/{MODEL}'}, self._generated())
        output, second, backups = self._run(first, first)
        self.assertEqual(second, first)
        self.assertEqual(backups, [])
        self.assertIn('up-to-date', output)

    def test_changed_config_is_written_with_a_backup(self):
        existing = {'model': f'{BE}/{MODEL}',
                    'compaction': {'auto': True, 'keep': {'tokens': 525000}, 'buffer': '25%'}}
        output, result, backups = self._run(existing, self._generated())
        self.assertEqual(len(backups), 1)
        self.assertIn('wrote', output)
        self.assertEqual(result['compaction'],
                         {'auto': True, 'keep': {'tokens': 59051}, 'buffer': 5461})

    def test_real_change_prunes_backups_to_the_newest_four(self):
        _, result, backups = self._run({'model': f'{BE}/{MODEL}'}, self._generated(),
                                       seed_backups=6)
        self.assertEqual(result['model'], f'{BE}/{MODEL}')
        # Six old backups plus the new one: only the four most recent survive.
        self.assertEqual(len(backups), 4)
        for day in ('04', '05', '06'):
            self.assertIn(f'opencode.jsonc.bak-202601{day}T000000', backups)
        for day in ('01', '02', '03'):
            self.assertNotIn(f'opencode.jsonc.bak-202601{day}T000000', backups)

    def test_unparseable_hand_edit_is_replaced_after_backup(self):
        _, result, backups = self._run(None, self._generated(), raw_text='{not json')
        self.assertEqual(len(backups), 1)
        self.assertEqual(result['model'], f'{BE}/{MODEL}')

    def test_generation_failure_leaves_file_untouched(self):
        import io
        import sys as _sys
        import tempfile
        from pathlib import Path
        _sys.path.insert(0, str(Path(help_data.__file__).parents[1]))
        from tools import sync_opencode_config as sync
        _sys.path.pop(0)
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / 'opencode.jsonc'
            config_path.write_text('{"model": "keep/me"}')
            with patch.object(sync, 'CONFIG_PATH', config_path), \
                 patch.object(sync.help_data, 'build', side_effect=RuntimeError('backend down')):
                old_stderr = _sys.stderr
                _sys.stderr = io.StringIO()
                try:
                    self.assertEqual(sync.main(), 0)
                finally:
                    _sys.stderr = old_stderr
            self.assertEqual(config_path.read_text(), '{"model": "keep/me"}')

    def test_stdout_never_contains_api_keys(self):
        output, _, _ = self._run({'model': f'{BE}/{MODEL}'}, self._generated())
        self.assertNotIn('{from_test_user}', output)
        self.assertNotIn('baseURL', output)

    def test_encoded_desktop_format_is_preserved_and_refreshed(self):
        existing = {
            '$schema': 'https://opencode.ai/config.json',
            'model': f'{BE}/{MODEL}',
            'compaction': {'auto': True, 'keep': {'tokens': 525000}, 'buffer': '25%'},
            'providers': {BE: {
                'package': 'aisdk:@ai-sdk/openai-compatible',
                'name': 'Ryzen AI NPU (Tailscale via Caddy)',
                'settings': {'baseURL': 'https://100.x.y.z:8444/v1', 'apiKey': '{from_test_user}'},
                'headers': {'X-Hearth-Client': 'opencode'},
                'models': {MODEL: {'name': 'hand-edited display name',
                                   'limit': {'context': 4096, 'output': 2048}}},
            }},
            'permissions': {'bash': 'ask'},
            'agents': {'custom': {'mode': 'primary'}},
        }
        _, result, backups = self._run(existing, self._generated())
        self.assertEqual(len(backups), 1)
        provider = result['providers'][BE]
        # Encoded shape and hand-added pieces survive.
        self.assertEqual(provider['package'], 'aisdk:@ai-sdk/openai-compatible')
        self.assertEqual(provider['name'], 'Ryzen AI NPU (Tailscale via Caddy)')
        self.assertEqual(result['permissions'], {'bash': 'ask'})
        self.assertIn('custom', result['agents'])
        self.assertNotIn('provider', result)
        # Drifting backend state is refreshed.
        self.assertEqual(provider['models'][MODEL]['limit'], {'context': 65536, 'output': 8192})
        self.assertEqual(provider['settings']['baseURL'], 'https://203.0.113.10:8444/v1')
        self.assertEqual(provider['settings']['headerTimeout'], 900000)
        self.assertEqual(result['model'], f'{BE}/{MODEL}')
        self.assertEqual(result['compaction'],
                         {'auto': True, 'keep': {'tokens': 59051}, 'buffer': 5461})

    def test_encoded_merge_is_idempotent(self):
        existing = {
            'model': f'{BE}/{MODEL}',
            'providers': {BE: {
                'package': 'aisdk:@ai-sdk/openai-compatible',
                'settings': {'baseURL': 'https://203.0.113.10:8444/v1',
                             'apiKey': '{from_test_user}', 'headerTimeout': 900000},
                'models': {MODEL: {'name': 'Muse-Glimmer-30B - Lemonade',
                                   'limit': {'context': 65536, 'output': 8192}}},
            }},
        }
        _, first, _ = self._run(existing, self._generated())
        output, second, backups = self._run(first, first)
        self.assertEqual(second, first)
        self.assertEqual(backups, [])
        self.assertIn('up-to-date', output)

    def test_encoded_merge_adds_missing_provider_in_encoded_shape(self):
        existing = {'model': f'{BE}/{MODEL}', 'providers': {}}
        _, result, _ = self._run(existing, self._generated())
        provider = result['providers'][BE]
        self.assertEqual(provider['package'], 'aisdk:@ai-sdk/openai-compatible')
        self.assertEqual(provider['settings']['apiKey'], '{from_test_user}')
        self.assertEqual(provider['settings']['headerTimeout'], 900000)
        self.assertEqual(provider['models'][MODEL]['limit']['context'], 65536)

    def test_split_shard_models_collapse_to_single_model_in_opencode_config_and_sync(self):
        with patch.object(help_data.llamacpp, 'uses_mlx', return_value=False):
            cfg = json.loads(help_data.build_opencode_config(
                '203.0.113.10', '{from_test_user}', help_data._DEFAULT_PORTS,
                {'llamacpp': [
                    'llamacpp/Qwen4-35B-A3B-Q4_K_M-00001-of-00003',
                    'llamacpp/Qwen4-35B-A3B-Q4_K_M-00002-of-00003',
                    'llamacpp/Qwen4-35B-A3B-Q4_K_M-00003-of-00003',
                ]},
                {'llamacpp': ['llamacpp/Qwen4-35B-A3B-Q4_K_M-00001-of-00003']},
                ctx_by_model={('llamacpp', 'llamacpp/Qwen4-35B-A3B-Q4_K_M-00001-of-00003'): 65536},
            ))
        llama_models = cfg['provider']['llamacpp']['models']
        self.assertEqual(list(llama_models.keys()), ['llamacpp/Qwen4-35B-A3B-Q4_K_M'])
        self.assertEqual(llama_models['llamacpp/Qwen4-35B-A3B-Q4_K_M']['name'], 'Qwen4-35B-A3B-Q4_K_M - llama.cpp')
        self.assertEqual(cfg['model'], 'llamacpp/llamacpp/Qwen4-35B-A3B-Q4_K_M')

        # Existing desktop config with stale split-shard keys gets collapsed/pruned by both sync tools.
        existing = {
            'model': 'llamacpp/llamacpp/Qwen4-35B-A3B-Q4_K_M-00001-of-00003',
            'providers': {
                'llamacpp': {
                    'package': 'aisdk:@ai-sdk/openai-compatible',
                    'settings': {'baseURL': 'https://203.0.113.10:8448/v1', 'apiKey': '{from_test_user}'},
                    'models': {
                        'llamacpp/Qwen4-35B-A3B-Q4_K_M-00001-of-00003': {'name': 'part1', 'limit': {'context': 8192, 'output': 4096}},
                        'llamacpp/Qwen4-35B-A3B-Q4_K_M-00002-of-00003': {'name': 'part2', 'limit': {'context': 8192, 'output': 4096}},
                        'llamacpp/Qwen4-35B-A3B-Q4_K_M-00003-of-00003': {'name': 'part3', 'limit': {'context': 8192, 'output': 4096}},
                    },
                },
            },
        }
        _, synced, _ = self._run(existing, cfg)
        self.assertEqual(list(synced['providers']['llamacpp']['models'].keys()), ['llamacpp/Qwen4-35B-A3B-Q4_K_M'])
        self.assertEqual(synced['model'], 'llamacpp/llamacpp/Qwen4-35B-A3B-Q4_K_M')

        from tools import update_local_opencode_config as updater
        updated = updater.merge(json.loads(json.dumps(existing)), cfg)
        self.assertEqual(list(updated['providers']['llamacpp']['models'].keys()), ['llamacpp/Qwen4-35B-A3B-Q4_K_M'])
        self.assertEqual(updated['model'], 'llamacpp/llamacpp/Qwen4-35B-A3B-Q4_K_M')

    def test_tailscale_q38rocm_and_chunk_timeout_propagate_to_desktop_encoded_config(self):
        cfg = json.loads(help_data.build_opencode_config(
            '100.64.0.10', '{from_test_user}', help_data._DEFAULT_PORTS,
            {'q38rocm': ['q38rocm/Qwen3.8-27B-Q3_K_M'], 'hearth_npu': ['hearth-npu/Qwen4-35B-A3B-NPU2']},
            {}, network_label='Tailscale',
        ))
        existing = {
            'model': 'hearth_npu/hearth-npu/Qwen4-35B-A3B-NPU2',
            'providers': {
                'q38rocm': {
                    'name': 'q38rocm (this desktop)',
                    'settings': {'baseURL': 'http://127.0.0.1:8008/v1', 'apiKey': 'old'},
                    'models': {'Qwen3.8-27B-Q3_K_M': {'name': 'old', 'limit': {'context': 8192, 'output': 4096}}},
                },
                'hearth_npu': {
                    'package': 'aisdk:@ai-sdk/openai-compatible',
                    'name': 'Hearth-NPU (LAN via Caddy)',
                    'settings': {'baseURL': 'https://100.64.0.10:8450/v1', 'apiKey': '{from_test_user}'},
                    'models': {},
                },
            },
        }
        _, synced, _ = self._run(existing, cfg)
        q38 = synced['providers']['q38rocm']
        self.assertEqual(q38['package'], 'aisdk:@ai-sdk/openai-compatible')
        self.assertEqual(q38['settings']['baseURL'], 'https://100.64.0.10:8451/v1')
        self.assertEqual(q38['settings']['headerTimeout'], 900000)
        self.assertEqual(q38['settings']['chunkTimeout'], 900000)
        self.assertIn('Tailscale', q38['name'])
        npu = synced['providers']['hearth_npu']
        self.assertEqual(npu['name'], 'Hearth-NPU (Tailscale via Caddy)')
        self.assertEqual(npu['settings']['chunkTimeout'], 900000)


if __name__ == '__main__':
    unittest.main()
