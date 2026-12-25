"""Application settings stored in PostgreSQL and applied without restarting."""

from __future__ import annotations

from hearth.storage import database
from hearth.storage import secret_store
import os
from pathlib import Path
from dotenv import dotenv_values, unset_key

ROOT = Path(__file__).resolve().parents[2]

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

_LEGACY_ENV_SETTINGS = {
    'LMSTUDIO_BASE_URL': 'lmstudio_base_url', 'LMSTUDIO_API_KEY': 'lmstudio_api_key',
    'LEMONADE_BASE_URL': 'lemonade_base_url', 'LEMONADE_API_KEY': 'lemonade_api_key',
    'VLLM_BASE_URL': 'vllm_base_url', 'VLLM_API_KEY': 'vllm_api_key',
    'KOBOLD_BASE_URL': 'kobold_base_url', 'KOBOLD_API_KEY': 'kobold_api_key',
    'Q38ROCM_BASE_URL': 'q38rocm_base_url', 'Q38ROCM_API_KEY': 'q38rocm_api_key',
    'FASTFLOWLM_BASE_URL': 'fastflowlm_base_url', 'FASTFLOWLM_API_KEY': 'fastflowlm_api_key',
    'HEARTH_NPU_BASE_URL': 'hearth_npu_base_url', 'HEARTH_NPU_API_KEY': 'hearth_npu_api_key',
    'OPENCODE_API_BASE_URL': 'opencode_api_base_url', 'OPENCODE_API_KEY': 'opencode_api_key',
}
_SECRET_KEYS = {key for key in _LEGACY_ENV_SETTINGS.values() if key.endswith('_api_key')} | {
    'huggingface_token',
}


def clear_removed_media_api_credentials() -> None:
    """Delete retired Google media credentials and settings during app startup."""
    with _connect() as conn:
        conn.execute(
            "DELETE FROM settings WHERE key IN (%s, %s, %s)",
            ("gemini_image_api_key", "image_generation_provider", "gemini_image_resolution"),
        )


def _connect():
    return database.connect()


def init_db() -> None:
    with _connect() as conn:
        conn.execute(SCHEMA)
        conn.execute(
            "INSERT INTO settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO NOTHING",
            ("gateway_ip_policy", '{"mode":"all","ips":["127.0.0.1","::1"]}'),
        )
        # Preserve existing allowlists while ensuring local IPv4 and IPv6 clients
        # remain usable when restrictions are enabled.
        row = conn.execute(
            "SELECT value FROM settings WHERE key = %s", ("gateway_ip_policy",),
        ).fetchone()
        import json
        policy = json.loads(row["value"])
        if policy.get("mode") in ("all", "allowlist") and isinstance(policy.get("ips"), list):
            for local_ip in ("127.0.0.1", "::1"):
                if local_ip not in policy["ips"]:
                    policy["ips"].append(local_ip)
            conn.execute(
                "UPDATE settings SET value = %s WHERE key = %s",
                (json.dumps(policy), "gateway_ip_policy"),
            )


def get(key: str, default: str | None = None) -> str | None:
    with _connect() as conn:
        row = conn.execute("SELECT value FROM settings WHERE key = %s", (key,)).fetchone()
    if row is None:
        return default
    value = row['value']
    if key in _SECRET_KEYS and value.startswith('v1:'):
        return secret_store.decrypt_setting(value)
    return value


def set(key: str, value: str | None) -> None:
    """A None or empty value clears the setting, reverting to the built-in default."""
    with _connect() as conn:
        if value:
            conn.execute(
                "INSERT INTO settings (key, value) VALUES (%s, %s) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, secret_store.encrypt_setting(value) if key in _SECRET_KEYS else value),
            )
        else:
            conn.execute("DELETE FROM settings WHERE key = %s", (key,))


def migrate_legacy_environment() -> None:
    """Move legacy backend endpoint credentials from .env into PostgreSQL once."""
    if os.environ.get('HEARTH_SKIP_LEGACY_CONFIG_MIGRATION') == '1':
        return
    env_file = ROOT / '.env'
    with _connect() as conn:
        for env_name, setting_name in _LEGACY_ENV_SETTINGS.items():
            value = os.environ.get(env_name)
            if value:
                stored = value
                if setting_name in _SECRET_KEYS:
                    stored = secret_store.encrypt_setting(value)
                conn.execute(
                    'INSERT INTO settings (key, value) VALUES (%s, %s) '
                    'ON CONFLICT(key) DO NOTHING', (setting_name, stored),
                )
        # Upgrade API keys written by older versions in plaintext.
        for key in _SECRET_KEYS:
            row = conn.execute('SELECT value FROM settings WHERE key = %s', (key,)).fetchone()
            if row and not row['value'].startswith('v1:'):
                conn.execute('UPDATE settings SET value = %s WHERE key = %s',
                             (secret_store.encrypt_setting(row['value']), key))
    # Remove file/environment copies only after the database transaction committed.
    for env_name in _LEGACY_ENV_SETTINGS:
        os.environ.pop(env_name, None)
        if env_file.exists() and env_name in dotenv_values(env_file):
            unset_key(str(env_file), env_name)
