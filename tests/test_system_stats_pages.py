"""CPU, RAM, disk, and temperature stats must appear on every authenticated page for admins only."""
import contextlib
import time
import unittest
from unittest.mock import patch

from hearth.storage import database, settings_store


ADMIN_PAGES = (
    "/",
    "/agents",
    "/agents/new",
    "/agents/schedules",
    "/agents/skills",
    "/agents/sample-task",
    "/models",
    "/model-tests",
    "/downloads",
    "/flm-converter",
    "/browse-history",
    "/metrics",
    "/live-logs",
    "/users",
    "/settings",
    "/quizzes",
    "/dmv",
)

NON_ADMIN_PAGES = (
    "/",
    "/dmv",
    "/agents",
    "/agents/sample-task",
)


class AdminSystemStatsPagesTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(database.temporary_schema())
        settings_store.init_db()
        import app
        self.app = app
        self.users = {
            "admin": {"id": "admin", "username": "admin", "role": "admin", "agentic_workflow_enabled": True},
            "member": {"id": "member", "username": "member", "role": "user", "agentic_workflow_enabled": True},
        }
        self.stack.enter_context(patch.object(
            app.users_store, "get_user_by_id",
            side_effect=lambda uid: self.users.get(uid),
        ))
        self.stack.enter_context(patch.object(
            app.users_store, "get_chat_model", return_value=None,
        ))
        self.stack.enter_context(patch.object(
            app._agent_tasks, "get",
            return_value={"id": "sample-task", "owner": "admin", "shared_with": ["member"]},
        ))
        self.stack.enter_context(patch.object(
            app.help_data, "build",
            return_value={
                "flm_status": "",
                "lan_ip": "203.0.113.10",
                "tailscale_ip": None,
                "tailscale_dns_name": None,
                "tailscale_app_url": None,
                "tailscale_links": [],
                "tailscale_continue_yaml": None,
                "tailscale_opencode_config": None,
                "tailscale_ca_trust_commands": None,
                "lan_token": "",
                "ports": {
                    "lmstudio": 8443,
                    "lemonade": 8444,
                    "vllm": 8445,
                    "kobold": 8446,
                    "fastflowlm": 8447,
                    "llamacpp": 8448,
                },
                "cert_filename": "hearth-ca.crt",
                "ca_cert": "",
                "ca_cert_ok": False,
                "ca_trust_commands": {"windows": "", "macos": "", "linux": ""},
                "continue_yaml": "",
                "opencode_config": "{}",
            },
        ))
        self.client = app.app.test_client()

    def _login(self, user_id: str, role: str):
        with self.client.session_transaction() as session:
            session.clear()
            session.update(
                logged_in=True,
                user_id=user_id,
                username=user_id,
                role=role,
                agentic_workflow_enabled=True,
                login_csrf_token="token",
                last_activity=time.time(),
            )

    def test_admin_sees_system_stats_on_every_authenticated_page(self):
        self._login("admin", "admin")
        for path in ADMIN_PAGES:
            with self.subTest(path=path):
                res = self.client.get(path)
                self.assertEqual(res.status_code, 200)
                html = res.get_data(as_text=True)
                for marker in (
                    'id="system-stats"',
                    'id="stat-cpu"',
                    'id="stat-ram"',
                    'id="stat-disk"',
                    'id="stat-temp"',
                    "system_stats.js",
                ):
                    self.assertIn(marker, html, f"{marker} missing on {path}")

    def test_non_admin_does_not_see_system_stats_or_script(self):
        self._login("member", "user")
        for path in NON_ADMIN_PAGES:
            with self.subTest(path=path):
                res = self.client.get(path)
                self.assertEqual(res.status_code, 200)
                html = res.get_data(as_text=True)
                self.assertNotIn('id="system-stats"', html)
                self.assertNotIn("system_stats.js", html)
        self.assertEqual(self.client.get("/api/system-stats").status_code, 403)

    def test_login_page_omits_system_stats(self):
        with self.client.session_transaction() as session:
            session.clear()
            session["role"] = "admin"  # stale role without logged_in must never expose stats
        res = self.client.get("/login")
        self.assertEqual(res.status_code, 200)
        html = res.get_data(as_text=True)
        self.assertNotIn('id="system-stats"', html)
        self.assertNotIn("system_stats.js", html)

    def test_system_stats_api_admin_only_and_includes_disk_size_and_temp(self):
        self._login("admin", "admin")
        res = self.client.get("/api/system-stats")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        for key in (
            "cpu_percent", "mem_used_gb", "mem_total_gb", "mem_percent",
            "disk_free_gb", "disk_total_gb", "disk_percent", "cpu_temp_c",
        ):
            self.assertIn(key, data)
        self.assertGreater(data["disk_total_gb"], 0)


if __name__ == "__main__":
    unittest.main()
