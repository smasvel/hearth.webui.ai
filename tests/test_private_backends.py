import unittest
from tools import caddy_gateway_setup as setup
from tools.restrict_backend_listeners import restrict, loopback_sites


class PrivateListeners(unittest.TestCase):
    def test_existing_and_new_sites_bind_loopback(self):
        config = setup.render_caddyfile(["localhost"], setup.generate_tokens())
        self.assertEqual(config.count("bind 127.0.0.1"), len(setup.BACKENDS))
        legacy = config.replace("\tbind 127.0.0.1\n", "")
        self.assertEqual(loopback_sites(legacy), config)
        self.assertEqual(loopback_sites(config), config)

    def test_live_migration_preserves_other_sites(self):
        sites = {"npu": {"listen": [":8450"], "routes": [{"dial": "localhost:13310"}]},
                 "other": {"listen": [":8443"], "routes": [{"dial": "localhost:5443"}]}}
        self.assertEqual(restrict(sites), ["8450"])
        self.assertEqual(sites["npu"]["listen"], ["127.0.0.1:8450"])
        self.assertEqual(sites["other"]["listen"], [":8443"])
        self.assertEqual(restrict(sites), [])

    def test_remote_clients_receive_only_shared_provider(self):
        from hearth.core import help_data
        import json
        from unittest.mock import patch
        provider = {"options": {"baseURL": "https://example.invalid/v1"}, "models": {"auto": {}}}
        raw = json.dumps({"$schema": "", "model": "lmstudio/old", "compaction": {},
                          "provider": {"hearth": provider, "lmstudio": {}, "opencode": {}},
                          "agent": {"compaction": {"model": "lmstudio/old"}}})
        cached = {"ports": {}, "lan_ip": "localhost", "opencode_config": raw,
                  "tailscale_opencode_config": raw}
        with patch.object(help_data, "build", return_value=cached):
            data = help_data.client_settings(5443)
        self.assertNotIn("ports", data)
        for key in ("opencode_config", "tailscale_opencode_config"):
            config = json.loads(data[key])
            self.assertEqual(list(config["provider"]), ["hearth"])
            self.assertEqual(config["model"], "hearth/auto")
            self.assertNotIn("agent", config)
        self.assertEqual(cached["opencode_config"], raw)
        self.assertIn("https://localhost:5443/v1", data["opencode_config"])
        self.assertIn("https://example.invalid/v1", data["tailscale_opencode_config"])
