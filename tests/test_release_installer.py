import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from tools.release_installer import BACKENDS, choose_backend

ROOT = Path(__file__).resolve().parents[1]


class ReleaseInstallerBackendTests(unittest.TestCase):
    def test_platform_backend_choices(self):
        self.assertEqual(
            {key for key, *unused in BACKENDS.items() if "Windows" in BACKENDS[key][2]},
            {"lmstudio", "llamacpp", "kobold", "vllm"},
        )
        self.assertEqual(
            {key for key, *unused in BACKENDS.items() if "Darwin" in BACKENDS[key][2]},
            {"lmstudio", "llamacpp", "kobold", "vllm"},
        )
        self.assertEqual(
            {key for key, *unused in BACKENDS.items() if "Linux" in BACKENDS[key][2]},
            {"lmstudio", "llamacpp", "kobold", "vllm", "lemonade", "fastflowlm", "hearth_npu"},
        )

    def test_linux_can_select_npu_backend(self):
        answers = iter(["6", "http://127.0.0.1:52625"])
        with patch("builtins.print"):
            selected = choose_backend("Linux", lambda _prompt: next(answers))
        self.assertEqual(selected, ("fastflowlm", "http://127.0.0.1:52625"))

    def test_macos_offers_llamacpp_and_excludes_linux_only_runtimes(self):
        answers = iter(["2", ""])
        with patch("builtins.print") as output:
            selected = choose_backend("Darwin", lambda _prompt: next(answers))
        self.assertEqual(selected, ("llamacpp", "http://127.0.0.1:5016"))
        rendered = " ".join(str(call) for call in output.call_args_list)
        self.assertNotIn("FastFlowLM", rendered)
        self.assertNotIn("Lemonade", rendered)

    def test_windows_offers_lmstudio_and_llamacpp(self):
        answers = iter(["1", ""])
        with patch("builtins.print") as output:
            selected = choose_backend("Windows", lambda _prompt: next(answers))
        self.assertEqual(selected, ("lmstudio", "http://localhost:1234"))
        rendered = " ".join(str(call) for call in output.call_args_list)
        self.assertIn("llama.cpp", rendered)
        self.assertNotIn("FastFlowLM", rendered)


class ReleaseInstallerAutomationTests(unittest.TestCase):
    def test_invalid_port_fails_before_docker_or_prompt(self):
        from tools import release_installer
        with patch.object(release_installer, '_run') as run:
            with self.assertRaises(SystemExit):
                release_installer.install(['--postgres-port', '0'])
        run.assert_not_called()

    def test_docker_not_running_gives_clear_error(self):
        from tools import release_installer
        with patch.object(release_installer.platform, 'system', return_value='Darwin'), \
             patch.object(release_installer.shutil, 'which', return_value='/usr/local/bin/docker'), \
             patch.object(release_installer, '_run', side_effect=subprocess.CalledProcessError(1, ['docker', 'info'])):
            with self.assertRaises(SystemExit) as ctx:
                release_installer.install(['--backend', 'lmstudio', '--skip-backend-install', '--no-api-key'])
        self.assertIn('Docker is installed but not running', str(ctx.exception))

    def test_resolved_backend_equals_arguments_are_not_duplicated(self):
        from tools import release_installer
        args = ['--backend=lmstudio', '--backend-url=http://remote:1234',
                '--skip-backend-install', '--skip-browser', '--no-api-key']
        with patch.dict(os.environ, {'HEARTH_RELEASE_INSTALL_IN_VENV': '0'}), \
             patch.object(release_installer.platform, 'system', return_value='Linux'), \
             patch.object(release_installer.shutil, 'which', return_value='/usr/bin/docker'), \
             patch.object(release_installer, '_run'), \
             patch.object(release_installer.subprocess, 'run') as run:
            release_installer.install(args)
        forwarded = run.call_args.args[0]
        self.assertIn('--backend=lmstudio', forwarded)
        self.assertNotIn('--backend', forwarded)
        self.assertNotIn('--backend-url', forwarded)
        self.assertEqual(forwarded.count('--skip-backend-install'), 1)
        self.assertIn('--no-api-key', forwarded)

    def test_linux_browser_install_includes_system_dependencies(self):
        from tools import release_installer
        with patch.dict(os.environ, {'HEARTH_RELEASE_INSTALL_IN_VENV': '0'}), \
             patch.object(release_installer.platform, 'system', return_value='Linux'), \
             patch.object(release_installer.shutil, 'which', return_value='/usr/bin/docker'), \
             patch.object(release_installer, '_run') as run, \
             patch.object(release_installer.subprocess, 'run'):
            release_installer.install(['--backend', 'lmstudio', '--skip-backend-install', '--no-api-key'])
        browser = [call.args[0] for call in run.call_args_list if 'playwright' in call.args[0]]
        self.assertEqual(len(browser), 1)
        self.assertEqual(browser[0][-4:], ['playwright', 'install', '--with-deps', 'chromium'])

    def test_windows_uses_scripts_python_and_omits_linux_with_deps(self):
        from tools import release_installer
        with patch.dict(os.environ, {'HEARTH_RELEASE_INSTALL_IN_VENV': '0'}), \
             patch.object(release_installer.platform, 'system', return_value='Windows'), \
             patch.object(release_installer.shutil, 'which', return_value=r'C:\Program Files\Docker\docker.exe'), \
             patch.object(release_installer, '_run') as run, \
             patch.object(release_installer.subprocess, 'run') as reexec:
            release_installer.install(['--backend', 'llamacpp', '--skip-backend-install', '--no-api-key'])
        browser = [call.args[0] for call in run.call_args_list if 'playwright' in call.args[0]]
        self.assertEqual(len(browser), 1)
        self.assertEqual(browser[0][-3:], ['playwright', 'install', 'chromium'])
        self.assertNotIn('--with-deps', browser[0])
        self.assertTrue(reexec.call_args.args[0][0].replace('\\', '/').endswith('.venv/Scripts/python.exe'))

    def test_macos_skips_linux_agent_image_and_with_deps(self):
        from tools import release_installer
        with patch.dict(os.environ, {'HEARTH_RELEASE_INSTALL_IN_VENV': '0'}), \
             patch.object(release_installer.platform, 'system', return_value='Darwin'), \
             patch.object(release_installer.platform, 'machine', return_value='arm64'), \
             patch.object(release_installer.shutil, 'which', return_value='/usr/local/bin/docker'), \
             patch.object(release_installer, '_run') as run, \
             patch.object(release_installer.subprocess, 'run') as reexec:
            release_installer.install(['--backend', 'llamacpp', '--skip-backend-install', '--no-api-key'])
        browser = [call.args[0] for call in run.call_args_list if 'playwright' in call.args[0]]
        self.assertEqual(browser[0][-3:], ['playwright', 'install', 'chromium'])
        self.assertTrue(any('mlx-lm' in call.args[0] for call in run.call_args_list))
        self.assertTrue(any('hearth-mlx/build.sh' in str(call.args[0]) for call in run.call_args_list))
        self.assertTrue(reexec.call_args.args[0][0].endswith('.venv/bin/python'))

    def test_legacy_data_blocks_runtime_and_agent_installation(self):
        from tools import release_installer, first_time_setup, backend_installer
        with patch.dict(os.environ, {'HEARTH_RELEASE_INSTALL_IN_VENV': '1'}), \
             patch.object(release_installer.platform, 'system', return_value='Linux'), \
             patch.object(release_installer.shutil, 'which', return_value='/usr/bin/docker'), \
             patch.object(release_installer, '_run'), \
             patch.object(first_time_setup, 'validate_existing_installation', side_effect=RuntimeError('Existing local database')), \
             patch.object(first_time_setup, 'install_agent_runtime') as agent, \
             patch.object(backend_installer, 'install_backends') as runtime:
            with self.assertRaisesRegex(RuntimeError, 'Existing local database'):
                release_installer.install(['--backend', 'lmstudio', '--install-backends', 'lmstudio', '--no-api-key'])
        agent.assert_not_called()
        runtime.assert_not_called()

    def test_init_schema_reads_sql_files_with_explicit_utf8_encoding(self):
        """Windows defaults to cp1252; SQL seed with multilingual text must always specify UTF-8."""
        from hearth.storage import database
        source = Path(database.__file__).read_text(encoding='utf-8')
        self.assertIn("SCHEMA_PATH.read_text(encoding='utf-8')", source)
        self.assertIn("MODEL_TEST_CATALOG_SEED_PATH.read_text(encoding='utf-8')", source)
        # Confirm the actual seed SQL contains non-ASCII UTF-8 text and decodes cleanly as UTF-8
        seed_text = database.MODEL_TEST_CATALOG_SEED_PATH.read_text(encoding='utf-8')
        self.assertGreater(len(seed_text), 100_000)
        self.assertTrue(any(ord(ch) > 127 for ch in seed_text))

    def test_cross_platform_install_assets_exist(self):
        required = [
            'deploy/install-first-time.sh',
            'deploy/install-release.sh',
            'deploy/install-release.ps1',
            'deploy/start-hearth.sh',
            'deploy/start-hearth-mlx.sh',
            'deploy/start-hearth.ps1',
            'tools/release_installer.py',
            'tools/first_time_setup.py',
            'compose.yaml',
            'requirements.txt',
            '.env.example',
            'hearth/storage/database_schema.sql',
            'hearth/storage/model_test_catalog_seed.sql',
        ]
        for rel in required:
            self.assertTrue((ROOT / rel).is_file(), f'Missing cross-platform install asset: {rel}')


if __name__ == "__main__":
    unittest.main()
