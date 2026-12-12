from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from dotenv import dotenv_values
from tools import first_time_setup as setup


class FirstTimeSetupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / '.env.example').write_text('DATABASE_URL=\n')
        (self.root / 'agent_container').mkdir()
        (self.root / 'agent_container' / 'IMAGE_VERSION').write_text('2.1.2\n')
        (self.root / 'agent_container' / 'OPENCODE_VERSION').write_text('1.2.3\n')
        patcher = patch.object(setup, 'ROOT', self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_generates_matching_private_credentials_and_preserves_them(self):
        first = setup.prepare_environment(55435)
        original = (self.root / '.env.postgres').read_bytes()
        second = setup.prepare_environment(55436)
        self.assertEqual(first, second)
        self.assertEqual(original, (self.root / '.env.postgres').read_bytes())
        self.assertIn(':55435/', first['DATABASE_URL'])
        self.assertEqual(first['DATABASE_URL'], dotenv_values(self.root / '.env.postgres')['DATABASE_URL'])
        self.assertNotIn('FLASK_SECRET_KEY', first)
        for name in ('.env', '.env.postgres'):
            self.assertEqual((self.root / name).stat().st_mode & 0o777, 0o600)

    def test_conflicting_existing_database_is_not_rewired(self):
        setup.prepare_environment(55435)
        path = self.root / '.env'
        path.write_text('DATABASE_URL=postgresql://other/database\nFLASK_SECRET_KEY=existing\n')
        original = path.read_bytes()
        with self.assertRaisesRegex(RuntimeError, 'different databases'):
            setup.prepare_environment(55435)
        self.assertEqual(original, path.read_bytes())

    def test_existing_database_without_compose_config_is_not_replaced(self):
        (self.root / '.env').write_text('DATABASE_URL=postgresql://existing/database\n')
        with self.assertRaisesRegex(RuntimeError, 'no matching'):
            setup.prepare_environment(55435)
        self.assertFalse((self.root / '.env.postgres').exists())

    def test_detects_populated_sqlite_and_leaves_it_intact(self):
        (self.root / 'data').mkdir()
        path = self.root / 'data/chat_history.db'
        conn = sqlite3.connect(path)
        try:
            conn.executescript("CREATE TABLE old_data(value TEXT); INSERT INTO old_data VALUES('keep');")
        finally:
            conn.close()
        original = path.read_bytes()
        self.assertTrue(setup.has_sqlite_data())
        self.assertEqual(path.read_bytes(), original)

    def test_setup_initializes_database_settings_and_encrypted_session_key(self):
        from unittest.mock import patch
        env_path = self.root / '.env'
        env_path.write_text('DATABASE_URL=postgresql://test/db\nFLASK_SECRET_KEY=legacy-session-secret\n')
        reports = self.root / 'data' / 'model-test-runs'
        with patch.dict('os.environ', {'FLASK_SECRET_KEY': 'legacy-session-secret'}, clear=False), \
             patch('hearth.storage.database.DATA_DIR', self.root / 'data'), \
             patch('hearth.storage.database.init_schema') as init_schema, \
             patch('hearth.storage.users_store.init_db') as init_users, \
             patch('hearth.storage.users_store.count_users', return_value=2), \
             patch('hearth.agents.agent_store.init_db') as init_agents, \
             patch('hearth.storage.model_metadata_store.init_db'), \
             patch('hearth.storage.model_metadata_store.import_test_runs'), \
             patch('hearth.storage.model_metadata_store.migrate_registry_file'), \
             patch('hearth.storage.model_resource_warnings.init_db'), \
             patch('hearth.storage.settings_store.init_db') as init_settings, \
             patch('hearth.storage.settings_store.migrate_legacy_environment') as migrate_settings, \
             patch('hearth.storage.secret_store.get_or_create_flask_key', return_value='stable-key') as save_secret:
            self.assertEqual(setup.initialize_application_storage(), 2)
            self.assertNotIn('FLASK_SECRET_KEY', __import__('os').environ)
        init_schema.assert_called_once_with()
        init_users.assert_called_once_with()
        init_agents.assert_called_once_with()
        init_settings.assert_called_once_with()
        save_secret.assert_called_once_with('legacy-session-secret')
        migrate_settings.assert_called_once_with()
        self.assertNotIn('FLASK_SECRET_KEY', env_path.read_text())
        self.assertFalse(reports.exists())

    def test_canonical_ddl_creates_runtime_settings_and_app_secrets(self):
        schema = (Path(__file__).resolve().parents[1] / 'hearth/storage/database_schema.sql').read_text()
        self.assertIn('CREATE TABLE IF NOT EXISTS settings', schema)
        self.assertIn('CREATE TABLE IF NOT EXISTS app_secrets', schema)
        self.assertIn('CREATE TABLE IF NOT EXISTS agent_tasks', schema)
        self.assertIn('CREATE TABLE IF NOT EXISTS agent_workspace_files', schema)
        self.assertIn('CREATE TABLE IF NOT EXISTS model_test_catalog', schema)

    def test_model_test_catalog_sql_seed_matches_bank_and_loads_on_schema_init(self):
        from hearth.models import model_test_bank
        from hearth.storage import database, model_test_scenario_store
        seed_path = database.MODEL_TEST_CATALOG_SEED_PATH
        self.assertTrue(seed_path.is_file(), 'model_test_catalog_seed.sql must exist')
        self.assertEqual(seed_path.read_text(encoding='utf-8'), model_test_bank.render_catalog_seed_sql())
        with database.temporary_schema():
            rows = model_test_scenario_store.list_builtin_catalog()
        expected_count = len(model_test_bank.build_full_catalog()['scenarios'])
        self.assertGreaterEqual(expected_count, 2000)
        self.assertEqual(len(rows), expected_count)

    def test_empty_sqlite_has_no_data(self):
        (self.root / 'chat_history.db').touch()
        self.assertFalse(setup.has_sqlite_data())

    def test_service_handles_spaces_and_percent_specifiers(self):
        content = setup.service_text(Path('/home/user/AI Projects/100% hearth'))
        self.assertIn('WorkingDirectory=/home/user/AI Projects/100%% hearth', content)
        self.assertIn('"/home/user/AI Projects/100%% hearth/.venv/bin/python"', content)
        self.assertNotIn('/home/YOUR_USERNAME/', content)

    def test_agent_runtime_is_built_when_missing(self):
        with patch.object(setup.subprocess, 'run', side_effect=[
                setup.subprocess.CompletedProcess([], 1),
                setup.subprocess.CompletedProcess([], 0),
                setup.subprocess.CompletedProcess([], 0)]) as run:
            setup.install_agent_runtime()
        self.assertEqual(run.call_count, 3)
        self.assertEqual(run.call_args_list[1].args[0][:5],
                         ['docker', 'build', '--pull', '--tag', 'hearth-agent-opencode:2.1.2'])

    def test_agent_runtime_rebuild_option_refreshes_existing_image(self):
        with patch.object(setup.subprocess, 'run', side_effect=[
                setup.subprocess.CompletedProcess([], 0),
                setup.subprocess.CompletedProcess([], 0),
                setup.subprocess.CompletedProcess([], 0)]) as run:
            setup.install_agent_runtime(rebuild=True)
        self.assertEqual(run.call_count, 3)
        self.assertEqual(run.call_args_list[1].args[0][1], 'build')

    def test_invalid_port_fails_before_runtime_prompt(self):
        with patch('sys.argv', ['first_time_setup', '--postgres-port', '0']), \
             patch('tools.backend_installer.select_backends') as choose, \
             patch.object(setup.subprocess, 'run') as run:
            with self.assertRaises(SystemExit):
                setup.main()
        choose.assert_not_called()
        run.assert_not_called()

    def test_legacy_data_guard_runs_before_installation(self):
        with patch.object(setup, 'has_sqlite_data', return_value=True):
            with self.assertRaisesRegex(RuntimeError, 'Existing local database'):
                setup.validate_existing_installation()
        self.assertFalse((self.root / '.env').exists())
        self.assertFalse((self.root / '.env.postgres').exists())

    def test_service_rerun_restarts_to_apply_code_and_certificate(self):
        with patch.object(setup.Path, 'home', return_value=self.root), \
             patch.object(setup.subprocess, 'run') as run:
            setup.install_service()
        commands = [call.args[0] for call in run.call_args_list]
        self.assertIn(['systemctl', '--user', 'enable', 'ai-webui.service'], commands)
        self.assertIn(['systemctl', '--user', 'restart', 'ai-webui.service'], commands)

    def test_initial_download_requires_confirmation_and_machine_capacity(self):
        catalog = [{'id': 'Ornith-1.5-9B-GGUF', 'size_gb': 5.0, 'downloaded': False}]
        with patch('hearth.backends.lemonade_client.search_catalog', return_value=catalog), \
             patch('hearth.backends.lemonade_client.pull_catalog_model', return_value=iter([{'percent': 50}, {'done': True}])) as pull, \
             patch('hearth.storage.model_metadata_store.mark_model_downloaded') as record, \
             patch.object(setup.shutil, 'disk_usage', return_value=SimpleNamespace(free=12_000_000_000)), \
             patch.object(setup.psutil, 'virtual_memory', return_value=SimpleNamespace(available=12_000_000_000)):
            self.assertFalse(setup.offer_initial_model_download(lambda _: ''))
            pull.assert_not_called()
            self.assertTrue(setup.offer_initial_model_download(lambda _: 'y'))
            pull.assert_called_once_with('Ornith-1.5-9B-GGUF')
            record.assert_called_once_with('lemonade', 'Ornith-1.5-9B-GGUF')

    def test_initial_download_skips_when_disk_is_short(self):
        catalog = [{'id': 'Ornith-1.5-9B-GGUF', 'size_gb': 5.0, 'downloaded': False}]
        with patch('hearth.backends.lemonade_client.search_catalog', return_value=catalog), \
             patch('hearth.backends.lemonade_client.pull_catalog_model') as pull, \
             patch.object(setup.shutil, 'disk_usage', return_value=SimpleNamespace(free=5_000_000_000)), \
             patch.object(setup.psutil, 'virtual_memory', return_value=SimpleNamespace(available=12_000_000_000)):
            self.assertFalse(setup.offer_initial_model_download(lambda _: 'y'))
            pull.assert_not_called()


class EnsureCompactionModelTests(unittest.TestCase):
    def setUp(self):
        from hearth.backends import lmstudio_client as lms
        from hearth.core.help_data import COMPACTION_MODEL_KEY
        self.lms = lms
        self.key = COMPACTION_MODEL_KEY

    def test_skips_when_lms_absent(self):
        with patch.object(self.lms, 'LMS_CLI', '/nonexistent/lms'):
            self.assertFalse(setup.ensure_compaction_model())

    def test_already_downloaded_is_a_noop(self):
        import sys
        with patch.object(self.lms, 'LMS_CLI', sys.executable), \
             patch.object(self.lms, 'downloaded_model_keys', return_value={self.key}), \
             patch.object(self.lms, 'search_and_download',
                          side_effect=AssertionError('must not download')):
            self.assertTrue(setup.ensure_compaction_model())

    def test_downloads_when_missing(self):
        import sys
        with patch.object(self.lms, 'LMS_CLI', sys.executable), \
             patch.object(self.lms, 'downloaded_model_keys', side_effect=[set(), {self.key}]), \
             patch.object(self.lms, 'search_and_download',
                          return_value=iter(['downloading', 'done'])) as download, \
             patch.object(setup.shutil, 'disk_usage',
                          return_value=SimpleNamespace(free=64 * 1024**3)):
            self.assertTrue(setup.ensure_compaction_model())
            download.assert_called_once_with(self.key)

    def test_skips_when_disk_space_is_short(self):
        import sys
        with patch.object(self.lms, 'LMS_CLI', sys.executable), \
             patch.object(self.lms, 'downloaded_model_keys', return_value=set()), \
             patch.object(self.lms, 'search_and_download',
                          side_effect=AssertionError('must not download')), \
             patch.object(setup.shutil, 'disk_usage',
                          return_value=SimpleNamespace(free=1 * 1024**3)):
            self.assertFalse(setup.ensure_compaction_model())
