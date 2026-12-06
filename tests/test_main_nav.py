"""All authenticated pages must render the unified slideable main navigation tabs."""
import contextlib
import re
import time
import unittest
from unittest.mock import patch

from hearth.storage import database, settings_store


ADMIN_TAB_ROUTES = (
    ("/", "Chat"),
    ("/agents", "Agents"),
    ("/agents/new", "Agents"),
    ("/agents/schedules", "Agents"),
    ("/agents/skills", "Agents"),
    ("/agents/sample-task", "Agents"),
    ("/models", "Models"),
    ("/model-tests", "Model tests"),
    ("/downloads", "Downloads"),
    ("/tools", "Tools"),
    ("/browse-history", "History"),
    ("/metrics", "Metrics"),
    ("/live-logs", "Live logs"),
    ("/quizzes", "Quizzes"),
    ("/users", "Users"),
    ("/settings", "Settings"),
    ("/dmv", "DMV"),
)

ALL_ADMIN_LABELS = (
    "Chat", "Agents", "Models", "Model tests", "Downloads", "Tools",
    "History", "Metrics", "Live logs", "Quizzes", "Users", "Settings", "DMV",
)


class MainNavigationTabsTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(database.temporary_schema())
        settings_store.init_db()
        import app
        self.users = {
            "admin": {"id": "admin", "username": "admin", "role": "admin", "agentic_workflow_enabled": True},
            "member": {"id": "member", "username": "member", "role": "user", "agentic_workflow_enabled": True},
        }
        self.stack.enter_context(patch.object(
            app.users_store, "get_user_by_id",
            side_effect=lambda uid: self.users.get(uid),
        ))
        self.stack.enter_context(patch.object(app.users_store, "get_chat_model", return_value=None))
        self.stack.enter_context(patch.object(
            app._agent_tasks, "get",
            return_value={"id": "sample-task", "owner": "admin", "shared_with": ["member"]},
        ))
        self.stack.enter_context(patch.object(
            app.help_data, "build",
            return_value={
                "flm_status": "", "lan_ip": "203.0.113.10", "tailscale_ip": None,
                "tailscale_dns_name": None, "tailscale_app_url": None, "tailscale_links": [],
                "tailscale_continue_yaml": None, "tailscale_opencode_config": None,
                "tailscale_ca_trust_commands": None, "lan_token": "",
                "ports": {"lmstudio": 8443, "lemonade": 8444, "vllm": 8445, "kobold": 8446, "fastflowlm": 8447, "llamacpp": 8448},
                "cert_filename": "hearth-ca.crt", "ca_cert": "", "ca_cert_ok": False,
                "ca_trust_commands": {"windows": "", "macos": "", "linux": ""},
                "continue_yaml": "", "opencode_config": "{}",
            },
        ))
        self.client = app.app.test_client()

    def _login(self, user_id: str, role: str):
        with self.client.session_transaction() as session:
            session.clear()
            session.update(
                logged_in=True, user_id=user_id, username=user_id, role=role,
                agentic_workflow_enabled=True, login_csrf_token="token", last_activity=time.time(),
            )

    def test_admin_sees_all_main_tabs_and_active_marker_on_every_page(self):
        self._login("admin", "admin")
        for path, expected_active in ADMIN_TAB_ROUTES:
            with self.subTest(path=path):
                res = self.client.get(path)
                self.assertEqual(res.status_code, 200)
                html = res.get_data(as_text=True)
                self.assertIn('class="main-nav-wrap"', html)
                self.assertIn("nav_tabs.js", html)
                nav_match = re.search(r'<nav class="console-tabs main-nav-tabs"[^>]*>(.*?)</nav>', html, re.S)
                self.assertIsNotNone(nav_match, f"main-nav-tabs missing on {path}")
                nav_html = nav_match.group(1)
                labels = re.findall(r'<a class="console-tab[^"]*"[^>]*>([^<]+)</a>', nav_html)
                self.assertEqual(tuple(labels), ALL_ADMIN_LABELS)
                active_labels = re.findall(r'<a class="console-tab active"[^>]*aria-current="page"[^>]*>([^<]+)</a>', nav_html)
                self.assertEqual(active_labels, [expected_active])

    def test_non_admin_sees_only_non_admin_tabs(self):
        self._login("member", "user")
        for path, expected_active in (("/", "Chat"), ("/agents", "Agents"), ("/dmv", "DMV")):
            with self.subTest(path=path):
                res = self.client.get(path)
                self.assertEqual(res.status_code, 200)
                html = res.get_data(as_text=True)
                nav_match = re.search(r'<nav class="console-tabs main-nav-tabs"[^>]*>(.*?)</nav>', html, re.S)
                self.assertIsNotNone(nav_match)
                labels = re.findall(r'<a class="console-tab[^"]*"[^>]*>([^<]+)</a>', nav_match.group(1))
                self.assertEqual(labels, ["Chat", "Agents", "DMV"])
                active_labels = re.findall(
                    r'<a class="console-tab active"[^>]*aria-current="page"[^>]*>([^<]+)</a>',
                    nav_match.group(1),
                )
                self.assertEqual(active_labels, [expected_active])

    def test_flm_converter_routes_removed(self):
        self._login("admin", "admin")
        self.assertEqual(self.client.get("/flm-converter").status_code, 404)
        self.assertEqual(self.client.get("/api/flm-converter").status_code, 404)


if __name__ == "__main__":
    unittest.main()
