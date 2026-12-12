"""Initialize a new Hearth installation without overwriting existing data or secrets."""
import argparse
import getpass
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys

import psutil

from dotenv import dotenv_values, set_key, unset_key

ROOT = Path(__file__).resolve().parents[1]


def install_agent_runtime(rebuild=False):
    version_path = ROOT / 'agent_container' / 'IMAGE_VERSION'
    if not version_path.is_file():
        raise RuntimeError('Agent runtime image version is missing.')
    version = version_path.read_text(encoding='utf-8').strip()
    if not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+', version):
        raise RuntimeError('Agent runtime image version is invalid.')
    image = 'hearth-agent-opencode:' + version
    opencode_version = (ROOT / 'agent_container' / 'OPENCODE_VERSION').read_text(encoding='utf-8').strip()
    if not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+', opencode_version):
        raise RuntimeError('OpenCode runtime version is invalid.')
    inspect = subprocess.run(['docker', 'image', 'inspect', image],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if inspect.returncode == 0 and not rebuild:
        print(f'Agent runtime image is already installed: {image}')
        return
    subprocess.run(['docker', 'build', '--pull', '--tag', image,
                    '--build-arg', 'OPENCODE_VERSION=' + opencode_version,
                    str(ROOT / 'agent_container')], check=True, cwd=ROOT)
    subprocess.run(['docker', 'image', 'inspect', image], check=True, stdout=subprocess.DEVNULL)
    print(f'Installed isolated agent runtime: {image}')
sys.path.insert(0, str(ROOT))


def write_private(path, content):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as handle:
        handle.write(content)


def prepare_environment(port):
    env_path = ROOT / '.env'
    postgres_path = ROOT / '.env.postgres'
    values = dotenv_values(env_path) if env_path.exists() else {}
    if values.get('DATABASE_URL') and not postgres_path.exists():
        raise RuntimeError('An existing DATABASE_URL has no matching .env.postgres. Restore that configuration; setup will not replace it.')
    if not postgres_path.exists():
        password = secrets.token_hex(32)
        write_private(postgres_path, f'POSTGRES_DB=hearth\nPOSTGRES_USER=hearth\nPOSTGRES_PASSWORD={password}\nPOSTGRES_PORT={port}\nDATABASE_URL=postgresql://hearth:{password}@127.0.0.1:{port}/hearth\n')
    postgres = dotenv_values(postgres_path)
    if not postgres.get('DATABASE_URL') or not postgres.get('POSTGRES_PASSWORD'):
        raise RuntimeError('.env.postgres is incomplete; restore its database URL and password.')
    database_url = str(postgres['DATABASE_URL']).strip().lower()
    if not database_url.startswith(('postgresql://', 'postgres://')):
        raise RuntimeError('.env.postgres must select PostgreSQL; Hearth does not support SQLite as its application database.')
    if values.get('DATABASE_URL') and values['DATABASE_URL'] != postgres['DATABASE_URL']:
        raise RuntimeError('.env and .env.postgres select different databases. Setup will not switch an existing installation.')
    if not env_path.exists():
        write_private(env_path, (ROOT / '.env.example').read_text(encoding='utf-8'))
    if not values.get('DATABASE_URL'):
        set_key(str(env_path), 'DATABASE_URL', postgres['DATABASE_URL'])
    # Older installers placed account names/password hashes in .env. Remove those
    # legacy account fields so PostgreSQL is the only source of user profile data.
    stored_values = dotenv_values(env_path)
    for key in ('ADMIN_USERNAME', 'ADMIN_PASSWORD_HASH'):
        if key in stored_values:
            unset_key(str(env_path), key)
    for path in (env_path, postgres_path):
        os.chmod(path, 0o600)
    return dotenv_values(env_path)


def has_sqlite_data():
    # Fresh setup must never silently strand an old installation's history.
    import sqlite3
    from contextlib import closing
    for path in (ROOT / 'chat_history.db', *(ROOT / 'data').glob('*.db')):
        if not path.exists() or not path.stat().st_size:
            continue
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
            for name, in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall():
                quoted = '"' + name.replace('"', '""') + '"'
                if conn.execute('SELECT 1 FROM ' + quoted + ' LIMIT 1').fetchone():
                    return True
    return False


def initialize_application_storage():
    """Apply the canonical PostgreSQL DDL and private application migrations."""
    from hearth.storage import database
    from hearth.agents import agent_store
    from hearth.storage import model_metadata_store
    from hearth.storage import model_resource_warnings
    from hearth.storage import secret_store
    from hearth.storage import settings_store
    from hearth.storage import users_store

    database.init_schema()
    users_store.init_db()
    agent_store.init_db()
    settings_store.init_db()
    model_metadata_store.init_db()
    model_resource_warnings.init_db()
    model_metadata_store.import_test_runs(database.DATA_DIR / 'model-test-runs')
    model_metadata_store.migrate_registry_file('kobold', Path.home() / '.config/koboldcpp/models.json')
    model_metadata_store.migrate_registry_file('vllm', Path.home() / '.config/vllm/models.json')
    model_metadata_store.backfill_model_display_names()
    # Persist the Flask signing key before deleting any legacy file copy. New installs
    # generate it here; direct app starts retain the same idempotent startup fallback.
    env_path = ROOT / '.env'
    legacy_session_key = os.environ.get('FLASK_SECRET_KEY')
    secret_store.get_or_create_flask_key(legacy_session_key)
    os.environ.pop('FLASK_SECRET_KEY', None)
    if env_path.exists() and 'FLASK_SECRET_KEY' in dotenv_values(env_path):
        unset_key(str(env_path), 'FLASK_SECRET_KEY')

    # Move legacy backend endpoints and encrypted API keys before the systemd service
    # is installed. This is idempotent and leaves an existing database value intact.
    settings_store.migrate_legacy_environment()
    return users_store.count_users()


def service_text(root):
    # ExecStart accepts quoted arguments; WorkingDirectory takes an unquoted
    # whole-line path. Both interpret percent specifiers.
    if '\n' in str(root) or '\r' in str(root):
        raise ValueError('The installation path must not contain newlines.')
    def quote(value):
        return '"' + str(value).replace('\\', '\\\\').replace('"', '\\"').replace('%', '%%') + '"'
    return f'''[Unit]
Description=Hearth local AI web UI
After=network.target

[Service]
WorkingDirectory={str(root).replace('%', '%%')}
ExecStart={quote(root / '.venv/bin/python')} {quote(root / 'app.py')}
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
'''


def install_service():
    directory = Path.home() / '.config/systemd/user'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'ai-webui.service'
    # Preserve customized services from earlier installations.
    if not path.exists():
        path.write_text(service_text(ROOT))
    subprocess.run(['systemctl', '--user', 'daemon-reload'], check=True)
    subprocess.run(['systemctl', '--user', 'enable', 'ai-webui.service'], check=True)
    # enable --now leaves an already-running service on its old code/certificate.
    subprocess.run(['systemctl', '--user', 'restart', 'ai-webui.service'], check=True)
    # Keep the user systemd manager active at boot before an interactive login,
    # so the app's enabled user service starts after a machine restart.
    subprocess.run(['loginctl', 'enable-linger', getpass.getuser()], check=True)


def offer_initial_model_download(input_fn=input):
    """Offer a catalog model before the app service starts, with local resource checks."""
    from hearth.backends import lemonade_client as lemonade

    model_id = 'Ornith-1.5-9B-GGUF'
    try:
        matches = lemonade.search_catalog(model_id)
    except lemonade.LemonadeError as exc:
        print(f'Lemonade is unavailable; skipping initial model download: {exc}')
        return False
    model = next((entry for entry in matches if entry['id'] == model_id), None)
    if not model:
        print(f'{model_id} is absent from the Lemonade catalog; use Downloads after setup.')
        return False
    if model['downloaded']:
        print(f'{model_id} is already downloaded.')
        return True
    size_gb = model.get('size_gb')
    if not isinstance(size_gb, (int, float)) or not math.isfinite(size_gb) or size_gb <= 0:
        print(f'Lemonade did not report a reliable size for {model_id}; use Downloads after setup.')
        return False
    # Lemonade may use a separate cache volume. This checks the installation user's
    # home filesystem; the server remains responsible for checking its own cache.
    free_bytes = shutil.disk_usage(Path.home()).free
    available_ram = psutil.virtual_memory().available
    required_bytes = math.ceil(size_gb * 1_000_000_000) + 2 * 1024**3
    print(f'Initial model: {model_id} ({size_gb:.2f} GB download).')
    print(f'Machine check: {free_bytes / 1e9:.1f} GB free on home filesystem; '
          f'{available_ram / 1e9:.1f} GB available RAM.')
    print(f'At 25 Mbps, the transfer alone takes about {math.ceil(size_gb * 8000 / 25 / 60)} minutes; '
          'your internet speed and server cache location may differ.')
    if free_bytes < required_bytes:
        print(f'Skipping download: need at least {required_bytes / 1e9:.1f} GB free including 2 GiB headroom.')
        return False
    if available_ram < size_gb * 1_000_000_000 + 1024**3:
        print('Skipping download: available RAM is below model size plus 1 GiB headroom.')
        return False
    try:
        answer = input_fn('Download this model before Hearth starts? [y/N]: ').strip().lower()
    except EOFError:
        answer = ''
    if answer not in ('y', 'yes'):
        print('Initial model download skipped. Use Downloads later.')
        return False
    print(f'Downloading {model_id}...')
    for progress in lemonade.pull_catalog_model(model_id):
        if progress.get('done'):
            break
        if progress.get('percent') is not None:
            print(f"  {progress.get('file') or model_id}: {progress['percent']}%", flush=True)
    else:
        raise RuntimeError(f'Lemonade did not confirm completion of {model_id}.')
    from hearth.storage import model_metadata_store
    model_metadata_store.mark_model_downloaded('lemonade', model_id)
    print(f'Downloaded {model_id}. Load it from Models after signing in.')
    return True


REQUIRED_MEDIA_MODELS = ('Whisper-Small', 'kokoro-v1', 'Anima-Turbo')


def ensure_compaction_model():
    """Best-effort install of the small LM Studio distill used by OpenCode compaction.

    Summaries run on this ~2 GB model instead of the session's (possibly NPU-slow)
    model. Skipped quietly when LM Studio/lms is absent; a failure never blocks setup
    (OpenCode then falls back to the session model for summaries).
    """
    from hearth.backends import lmstudio_client as lms
    from hearth.core.help_data import COMPACTION_MODEL_KEY

    if not (os.path.isfile(lms.LMS_CLI) and os.access(lms.LMS_CLI, os.X_OK)):
        print('LM Studio not installed; skipping the OpenCode compaction model.')
        return False
    keys = lms.downloaded_model_keys()
    if keys is None:
        print('LM Studio catalog unreadable; skipping the OpenCode compaction model.')
        return False
    if COMPACTION_MODEL_KEY in keys:
        print(f'{COMPACTION_MODEL_KEY} (OpenCode compaction) already downloaded.')
        return True
    # Q8_0 weights are ~2.1 GB; require room for the download plus headroom.
    free_bytes = shutil.disk_usage(Path.home()).free
    required_bytes = 5 * 1024**3
    if free_bytes < required_bytes:
        print(f'Skipping compaction model: need at least {required_bytes / 1e9:.1f} GB free.')
        return False
    print(f'Downloading {COMPACTION_MODEL_KEY} (~2 GB) for OpenCode compaction summaries...')
    for line in lms.search_and_download(COMPACTION_MODEL_KEY):
        print(f'  {line}', flush=True)
    keys = lms.downloaded_model_keys()
    if keys is None or COMPACTION_MODEL_KEY not in keys:
        raise RuntimeError(f'{COMPACTION_MODEL_KEY} not present in LM Studio after download.')
    print(f'Downloaded {COMPACTION_MODEL_KEY}; OpenCode compaction will use it automatically.')
    return True


def download_required_media_models():
    """Install all supported audio/image/video assets before completing setup."""
    from hearth.backends import lemonade_client as lemonade
    from hearth.backends import video_generation
    from hearth.storage import model_metadata_store

    try:
        lemonade.search_catalog(REQUIRED_MEDIA_MODELS[0])
    except Exception as exc:
        raise RuntimeError('Required Lemonade runtime is unavailable at ' + lemonade.base_url() + '.') from exc

    pending = []
    catalog_entries = {}
    for model_id in REQUIRED_MEDIA_MODELS:
        matches = lemonade.search_catalog(model_id)
        model = next((entry for entry in matches if entry.get('id') == model_id), None)
        if model is None:
            raise RuntimeError(f'Required media model {model_id} is missing from the Lemonade catalog.')
        catalog_entries[model_id] = model
        if not model.get('downloaded'):
            pending.append((model_id, model.get('size_gb')))
    video_entry = video_generation.model_inventory_entry()
    if not video_entry.get('assets_ready'):
        pending.append(('Wan 2.2 TI2V-5B Q4_K_S (diffusion model, VAE, and text encoder)',
                        video_entry.get('expected_size_gb', 7.5)))

    print('Required first-install media models: Whisper-Small, kokoro-v1, Anima-Turbo, and Wan 2.2.')
    if pending:
        known_bytes = sum(size * 1_000_000_000 for _, size in pending
                          if isinstance(size, (int, float)) and math.isfinite(size) and size > 0)
        free_bytes = shutil.disk_usage(Path.home()).free
        print(f'Pending downloads: {len(pending)}; estimated known download size: {known_bytes / 1e9:.1f} GB; '
              f'{free_bytes / 1e9:.1f} GB free on the home filesystem.')
        print('The required downloads start automatically; ensure the configured model cache has enough space.')

    for model_id in REQUIRED_MEDIA_MODELS:
        model = catalog_entries[model_id]
        if model.get('downloaded'):
            print(f'{model_id} already downloaded.')
            continue
        print(f'Downloading required model {model_id}...')
        completed = False
        for progress in lemonade.pull_catalog_model(model_id):
            if progress.get('done'):
                completed = True
                break
            if progress.get('percent') is not None:
                print(f"  {progress.get('file') or model_id}: {progress['percent']}%", flush=True)
        if not completed:
            raise RuntimeError(f'Lemonade did not confirm completion of required media model {model_id}.')
        model_metadata_store.mark_model_downloaded('lemonade', model_id)

    print('Downloading required Wan 2.2 video model assets...')
    paths = video_generation._download_model_files()
    missing = [path for path in paths if not path]
    if missing:
        raise RuntimeError('Wan 2.2 download finished without all required model files.')
    # Verify the CLI exists now, so the installer cannot complete with weights that
    # the installed Lemonade runtime cannot use.
    video_generation._find_sd_cli()
    print(f'Loading default image model {lemonade.IMAGE_MODEL_ID}...')
    lemonade.load_model(lemonade.IMAGE_MODEL_ID)
    print('Required audio, image, and video models are ready.')


def validate_existing_installation():
    existing = dotenv_values(ROOT / '.env')
    if not existing.get('DATABASE_URL') and has_sqlite_data():
        raise RuntimeError('Existing local database files contain data. Configure DATABASE_URL for your installation before running setup.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-service', action='store_true', help='Configure the app without installing or starting a user service')
    parser.add_argument('--postgres-port', type=int, default=55432, help='Host database port for a new configuration')
    parser.add_argument('--project-name', help='Optional separate Compose project name')
    parser.add_argument('--rebuild-agent-image', action='store_true',
                        help='Rebuild the isolated agent image even if it is already installed')
    parser.add_argument('--skip-model-download', '--skip-chat-model-download', dest='skip_model_download', action='store_true',
                        help='Skip the optional initial chat model; required audio, image, and video downloads still run')
    from tools import backend_installer
    backend_installer.add_arguments(parser, require_lemonade=True)
    args = parser.parse_args()
    if not 1 <= args.postgres_port <= 65535:
        parser.error('--postgres-port must be between 1 and 65535')
    if os.name != 'nt' and os.geteuid() == 0:
        parser.error('Run as your regular user, not sudo; use the host dependency installer for privileged packages.')
    if not args.no_service and not Path('/run/systemd/system').is_dir():
        parser.error('systemd is not running. Use --no-service and start Hearth manually.')
    if not shutil.which('docker'):
        raise RuntimeError('Run deploy/install-first-time.sh to install missing host dependencies first.')
    subprocess.run(['docker', 'info'], check=True, stdout=subprocess.DEVNULL)
    validate_existing_installation()
    backends = backend_installer.select_backends(args, require_lemonade=True)
    if 'lemonade' not in backends:
        raise RuntimeError('Lemonade is required for first-install audio, image, and video models. '
                           'Do not use --skip-backend-install; install it with --install-backends lemonade.')
    backend_installer.install_backends(backends)
    install_agent_runtime(args.rebuild_agent_image)
    values = prepare_environment(args.postgres_port)
    # This process must use the selected configuration even if the caller exported
    # a different URL for a previous development/test session.
    os.environ['DATABASE_URL'] = values['DATABASE_URL']
    compose = ['docker', 'compose', '--env-file', str(ROOT / '.env.postgres'), '-f', str(ROOT / 'compose.yaml')]
    if args.project_name:
        compose += ['--project-name', args.project_name]
    subprocess.run(compose + ['up', '-d', '--wait', 'postgres'], check=True, cwd=ROOT)
    user_count = initialize_application_storage()
    from hearth.core.local_tls import ensure_certificate
    ensure_certificate(ROOT / 'certs')
    download_required_media_models()
    if not args.skip_model_download:
        try:
            offer_initial_model_download()
        except Exception as exc:
            print(f'Optional initial chat model download failed: {exc}. Use Downloads after setup.')
    try:
        ensure_compaction_model()
    except Exception as exc:
        print(f'Compaction model setup failed: {exc}. OpenCode will summarize with the session model.')
    if user_count == 0:
        print('No users exist. The first page visit will prompt you to create the administrator account.')
    else:
        print('Existing user accounts preserved.')
    if not args.no_service:
        install_service()
    print('Setup complete. Open https://localhost:5443 and create the administrator account.'
          if not args.no_service else
          'Database ready. Start Hearth with .venv/bin/python app.py, then open it to create the administrator account.')


if __name__ == '__main__':
    main()
