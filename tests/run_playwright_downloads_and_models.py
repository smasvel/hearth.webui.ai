"""Playwright regression suite for Hearth's Models and Downloads pages.

Run against a running Hearth instance:

    .venv/bin/python tests/run_playwright_downloads_and_models.py
"""
from __future__ import annotations

import os
import secrets
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app as hearth_app  # noqa: E402
from hearth.core.session_cookie import session_cookie_name  # noqa: E402
from hearth.storage import users_store  # noqa: E402

BASE_URL = os.environ.get("HEARTH_TEST_BASE_URL", "https://127.0.0.1:5443").rstrip("/")


def _admin_cookie() -> dict:
    users = users_store.list_users(page=1, per_page=100).get("users", [])
    user = next((u for u in users if u.get("role") == "admin"), users[0])
    serializer = hearth_app.app.session_interface.get_signing_serializer(hearth_app.app)
    if serializer is None:
        raise RuntimeError("Flask session signer is unavailable")
    cookie_val = serializer.dumps({
        "logged_in": True,
        "user_id": user["id"],
        "username": user["username"],
        "role": user["role"],
        "agentic_workflow_enabled": user.get("agentic_workflow_enabled", False),
        "last_activity": time.time(),
        "login_csrf_token": secrets.token_urlsafe(32),
    })
    parsed = urlparse(BASE_URL)
    return {
        "name": session_cookie_name(hearth_app.APP_PORT),
        "value": cookie_val,
        "domain": parsed.hostname or "127.0.0.1",
        "path": "/",
        "secure": parsed.scheme == "https",
    }


def main() -> None:
    cookie = _admin_cookie()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(ignore_https_errors=True)
        ctx.add_cookies([cookie])
        page = ctx.new_page()
        page_errors: list[str] = []
        server_errors: list[tuple[int, str]] = []
        page.on("pageerror", lambda e: page_errors.append(str(e)))
        page.on("response", lambda r: server_errors.append((r.status, r.url)) if r.status >= 500 else None)

        # 1. /models: unified Hearth-MLX section + GGUF runtime selector
        page.goto(f"{BASE_URL}/models", wait_until="networkidle", timeout=20000)
        page.wait_for_selector(".model-group h3", timeout=15000)
        headings = [el.inner_text().replace("\n", " ").strip() for el in page.locator(".model-group h3").all()]
        assert any("Hearth-MLX" in h for h in headings), f"Missing Hearth-MLX section: {headings}"
        assert not any("Apple MLX" in h for h in headings), f"Unexpected Apple MLX section: {headings}"
        selects = [
            [opt.inner_text().strip() for opt in sel.locator("option").all()]
            for sel in page.locator(".model-runtime-select").all()
        ]
        assert selects and ["Hearth-MLX", "llama.cpp"] in selects, f"Missing GGUF runtime select: {selects}"
        print(f"[PASS] /models headings={headings}, runtime_selects={len(selects)}")

        # 2. /downloads: empty search + Supported only returns real supported LLMs
        page.goto(f"{BASE_URL}/downloads", wait_until="networkidle", timeout=20000)
        page.check("#hf-supported-only")
        page.fill("#hf-search-input", "")
        with page.expect_response(lambda r: "/api/models/search" in r.url and "backend=huggingface" in r.url, timeout=20000):
            page.click("#hf-search-btn")
        page.wait_for_timeout(500)
        empty_sup_count = page.locator("#hf-results .model-card").count()
        assert empty_sup_count >= 5, f"Expected >= 5 supported models on empty search, got {empty_sup_count}"
        print(f"[PASS] /downloads empty search + Supported only: {empty_sup_count} cards")

        # 3. /downloads: qwen4 + Supported only includes LookAtMyQuant
        page.fill("#hf-search-input", "qwen4")
        with page.expect_response(lambda r: "/api/models/search" in r.url and "q=qwen4" in r.url, timeout=20000):
            page.click("#hf-search-btn")
        page.wait_for_timeout(500)
        q4_sup_count = page.locator("#hf-results .model-card").count()
        q4_txt = page.locator("#hf-results").inner_text()
        assert q4_sup_count >= 5 and "Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB" in q4_txt
        print(f"[PASS] /downloads qwen4 + Supported only: {q4_sup_count} cards")

        # 4. /downloads: Heretic-GGUF & Uncensored-GGUF show real sizes (no 0 MB / 113 MB)
        page.uncheck("#hf-supported-only")
        for repo, expected, bad in [
            ("synthetic0x/Qwen4-35B-A3B-Heretic-GGUF", "20.7 GB", "0 MB"),
            ("AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "23.1 GB", "113 MB"),
        ]:
            owner = repo.split("/")[0]
            page.fill("#hf-search-input", repo)
            with page.expect_response(lambda r, o=owner: "/api/models/search" in r.url and o in r.url, timeout=20000):
                page.click("#hf-search-btn")
            page.wait_for_timeout(500)
            txt = page.locator("#hf-results").inner_text()
            assert expected in txt and bad not in txt, f"{repo}: expected {expected}, not {bad}; got: {txt[:200]}"
            print(f"[PASS] /downloads {repo}: {expected}")

        # 5. /downloads: Search all (qwen4) returns results
        page.fill("#all-search-input", "qwen4")
        with page.expect_response(lambda r: "/api/models/search" in r.url and "backend=all" in r.url, timeout=20000):
            page.locator('button:has-text("Search all")').click()
        page.wait_for_timeout(500)
        all_count = page.locator("#all-results .model-card").count()
        assert all_count >= 10, f"Expected >= 10 cards in Search all, got {all_count}"
        print(f"[PASS] /downloads Search all (qwen4): {all_count} cards")

        assert not page_errors, f"JS page errors: {page_errors}"
        assert not server_errors, f"HTTP 5xx errors: {server_errors}"
        print("[PASS] 0 JS page errors, 0 HTTP 5xx errors")
        browser.close()


if __name__ == "__main__":
    main()
