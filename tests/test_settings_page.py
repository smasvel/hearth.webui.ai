"""Tests for the organized Settings page grouping by features and backends."""
import contextlib
import re
import time
import unittest
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch

from hearth.storage import database, settings_store


class _SettingsDomParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.section_tabs = []
        self.section_panels = {}
        self.backend_tabs = []
        self.backend_panels = {}
        self.unlabeled_inputs = []
        self._label_depth = 0

    def handle_starttag(self, tag, attrs):
        attr_map = dict(attrs)
        elem_id = attr_map.get("id")
        if elem_id:
            self.ids.add(elem_id)
        if tag == "label":
            self._label_depth += 1
        if "data-settings-tab" in attr_map:
            self.section_tabs.append(attr_map["data-settings-tab"])
        if "data-settings-panel" in attr_map:
            self.section_panels[attr_map["data-settings-panel"]] = "hidden" in attr_map
        if "data-backend-tab" in attr_map:
            self.backend_tabs.append(attr_map["data-backend-tab"])
        if "data-backend-panel" in attr_map:
            self.backend_panels[attr_map["data-backend-panel"]] = "hidden" in attr_map
        if tag in ("input", "select", "textarea") and attr_map.get("type") != "hidden":
            if self._label_depth == 0 and not attr_map.get("aria-label") and not attr_map.get("aria-labelledby"):
                self.unlabeled_inputs.append(elem_id or tag)

    def handle_endtag(self, tag):
        if tag == "label" and self._label_depth > 0:
            self._label_depth -= 1


class SettingsPageOrganizationTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(database.temporary_schema())
        settings_store.init_db()
        import app
        self.stack.enter_context(patch.object(
            app.users_store, "get_user_by_id",
            side_effect=lambda uid: {"id": uid, "username": uid, "role": "admin"}))
        self.client = app.app.test_client()
        with self.client.session_transaction() as session:
            session.update(
                logged_in=True,
                user_id="admin",
                username="admin",
                role="admin",
                login_csrf_token="token",
                last_activity=time.time(),
            )

    def _render_settings(self):
        res = self.client.get("/settings")
        self.assertEqual(res.status_code, 200)
        html = res.get_data(as_text=True)
        parser = _SettingsDomParser()
        parser.feed(html)
        return html, parser

    def test_settings_grouped_by_feature_and_backend_tabs(self):
        html, dom = self._render_settings()
        expected_sections = ["backends", "chat-research", "opencode", "network", "services"]
        self.assertEqual(dom.section_tabs, expected_sections)
        self.assertEqual(list(dom.section_panels.keys()), expected_sections)
        # Only the first category tab is visible initially.
        self.assertFalse(dom.section_panels["backends"])
        for other in expected_sections[1:]:
            self.assertTrue(dom.section_panels[other], f"panel {other} should start hidden")

        expected_backends = [
            "lmstudio", "lemonade", "fastflowlm", "hearth_npu", "q38rocm",
            "llamacpp", "kobold", "vllm", "opencode", "huggingface",
        ]
        self.assertEqual(dom.backend_tabs, expected_backends)
        self.assertEqual(list(dom.backend_panels.keys()), expected_backends)
        self.assertFalse(dom.backend_panels["lmstudio"])
        for other in expected_backends[1:]:
            self.assertTrue(dom.backend_panels[other], f"backend panel {other} should start hidden")
        self.assertIn("Local backends", html)
        self.assertIn("Remote &amp; model hubs", html)

    def test_every_js_referenced_id_exists_and_inputs_are_labeled(self):
        _, dom = self._render_settings()
        js_text = Path("static/settings.js").read_text(encoding="utf-8")
        referenced_ids = set(re.findall(r'document\.getElementById\("([^"]+)"\)', js_text))
        missing = sorted(referenced_ids - dom.ids)
        self.assertEqual(missing, [], f"IDs referenced by settings.js missing from HTML: {missing}")
        self.assertEqual(
            dom.unlabeled_inputs, [],
            f"All visible settings inputs must have labels: {dom.unlabeled_inputs}",
        )


if __name__ == "__main__":
    unittest.main()
