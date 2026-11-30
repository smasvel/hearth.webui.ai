"""Local-only test credentials, loaded from the git-ignored `test-user` file.

No fixture passwords live in the repository. The file is a JSON mapping:

    {
      "login": {"username": "...", "password": "..."},
      "fixtures": {
        "fixture_password": "...",
        "test_password": "...",
        "admin_password_1": "...",
        "user_password_1": "...",
        "agent_password_1": "...",
        "different_password": "...",
        "wrong_fixture_password": "..."
      }
    }

Environment overrides (HEARTH_USER / HEARTH_PASSWORD) still take precedence for
login helpers. Missing fixture keys raise a clear error instead of falling back
to an in-code password.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_PATH = _ROOT / "test-user"
_cache: dict | None = None


def _data() -> dict:
    global _cache
    if _cache is None:
        if not _PATH.is_file():
            raise RuntimeError(
                "test-user is missing; create it with local-only login and fixture credentials."
            )
        try:
            _cache = json.loads(_PATH.read_text())
        except (ValueError, OSError) as exc:
            raise RuntimeError(f"Could not read test-user: {exc}") from exc
    return _cache


def fixture(name: str) -> str:
    """Return a named fixture password from the local test-user mapping."""
    value = (_data().get("fixtures") or {}).get(name)
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"test-user is missing fixture credential '{name}'.")
    return value


def login() -> tuple[str | None, str | None]:
    """Return (username, password) for live browser checks."""
    user = os.environ.get("HEARTH_USER")
    password = os.environ.get("HEARTH_PASSWORD")
    if password:
        return user, password
    entry = _data().get("login") or {}
    return user or entry.get("username"), password or entry.get("password")
