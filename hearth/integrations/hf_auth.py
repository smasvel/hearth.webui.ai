"""Secure Hugging Face credential helper backed by Hearth's encrypted PostgreSQL store.

Tokens are stored encrypted at rest in the `settings` table (`huggingface_token`,
AES-256-GCM via `secret_store`) and only sent to `huggingface.co` / `hf.co` hosts
for searching and downloading gated or private models.
"""
from __future__ import annotations

import os
from urllib.parse import urlsplit

import requests

from hearth.storage import settings_store

_HF_HOSTS = {
    "huggingface.co",
    "www.huggingface.co",
    "hf.co",
    "www.hf.co",
}


def is_hf_url(url: str) -> bool:
    """Return True only when `url` targets an official Hugging Face domain over HTTPS."""
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    return parsed.scheme == "https" and (host in _HF_HOSTS or host.endswith(".huggingface.co") or host.endswith(".hf.co"))


def get_token() -> str | None:
    """Return the stored Hugging Face access token (decrypted from PostgreSQL), if configured."""
    try:
        stored = (settings_store.get("huggingface_token") or "").strip()
        if stored:
            return stored
    except Exception:
        pass
    env_tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    return env_tok or None


def has_token() -> bool:
    return bool(get_token())


def get_username() -> str:
    try:
        return (settings_store.get("huggingface_username") or "").strip()
    except Exception:
        return ""


def token_hint(token: str | None = None) -> str:
    """Return a safe masked preview (e.g. `hf_••••1234`) without exposing the token."""
    tok = (token if token is not None else get_token()) or ""
    tok = tok.strip()
    if not tok:
        return ""
    if len(tok) <= 6:
        return "••••"
    prefix = tok[:3] if tok.startswith("hf_") else ""
    return f"{prefix}••••{tok[-4:]}"


def status_summary() -> dict:
    """Non-sensitive status dict safe to pass to templates and GET /api/settings."""
    tok = get_token()
    return {
        "configured": bool(tok),
        "token_hint": token_hint(tok) if tok else "",
        "username": get_username() if tok else "",
    }


def auth_headers(token: str | None = None, *, url: str | None = None) -> dict[str, str]:
    """Return Bearer header dict when a token is configured (and `url`, if given, is HF)."""
    if url is not None and not is_hf_url(url):
        return {}
    tok = (token if token is not None else get_token()) or ""
    tok = tok.strip()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def subprocess_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build a subprocess environment injecting `HF_TOKEN` when a DB token is stored."""
    env = dict(os.environ if base_env is None else base_env)
    tok = get_token()
    if tok:
        env["HF_TOKEN"] = tok
        env["HUGGING_FACE_HUB_TOKEN"] = tok
    return env


def verify_token(token: str | None = None, timeout: float = 8.0) -> tuple[bool, str, str | None]:
    """Validate a Hugging Face access token against `/api/whoami-v2`."""
    tok = (token if token is not None else get_token()) or ""
    tok = tok.strip()
    if not tok:
        return False, "Paste a Hugging Face access token first (from https://huggingface.co/settings/tokens).", None
    try:
        resp = requests.get(
            "https://huggingface.co/api/whoami-v2",
            headers={"Authorization": f"Bearer {tok}"},
            timeout=timeout,
        )
    except requests.RequestException as exc:
        return False, f"Could not reach Hugging Face: {exc}", None
    if resp.status_code in (401, 403):
        return False, "Hugging Face rejected the token (HTTP 401/403). Verify it has Read access.", None
    if resp.status_code >= 400:
        return False, f"Hugging Face returned HTTP {resp.status_code}.", None
    try:
        data = resp.json()
    except ValueError:
        return False, "Hugging Face returned an invalid response.", None
    username = str(data.get("name") or data.get("fullname") or "").strip() or None
    if username:
        return True, f"Authenticated with Hugging Face as @{username}. Gated models you have access to can now be downloaded.", username
    return True, "Authenticated with Hugging Face. Gated models you have access to can now be downloaded.", None
