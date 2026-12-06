"""Unit tests for Hearth-NPU end-to-end backend, shim, Caddy, and Help/OpenCode wiring."""
from __future__ import annotations

import json
import unittest
from unittest import mock

from hearth.backends import hearth_npu_client, hearth_npu_shim, wire_lmstudio_proxy
from hearth.core import caddy_metrics, help_data, model_names


class HearthNpuIntegrationTests(unittest.TestCase):
    def test_client_owns_and_resolves_prefixed_model_ids(self):
        self.assertTrue(hearth_npu_client.owns_model("hearth-npu/Qwen4-35B-A3B-NPU2"))
        self.assertFalse(hearth_npu_client.owns_model("flm/Qwen4-35B-A3B-NPU2"))
        self.assertEqual(
            hearth_npu_client.resolve_model("hearth-npu/Qwen4-35B-A3B-NPU2"),
            "Qwen4-35B-A3B-NPU2",
        )
        self.assertEqual(
            hearth_npu_client.resolve_model("Qwen4-35B-A3B-NPU2"),
            "Qwen4-35B-A3B-NPU2",
        )

    def test_client_list_models_parses_openai_payload(self):
        fake_resp = mock.Mock()
        fake_resp.raise_for_status.return_value = None
        fake_resp.json.return_value = {
            "object": "list",
            "data": [
                {
                    "id": "Qwen4-35B-A3B-NPU2",
                    "hearth_npu": {
                        "architecture": "qwen4exp",
                        "size_gb": 20.84,
                        "npu_target": "aie2p",
                    },
                }
            ],
        }
        with mock.patch("hearth.backends.hearth_npu_client.requests.get", return_value=fake_resp):
            models = hearth_npu_client.list_models()
        self.assertEqual(len(models), 1)
        m = models[0]
        self.assertEqual(m["id"], "hearth-npu/Qwen4-35B-A3B-NPU2")
        self.assertEqual(m["state"], "loaded")
        self.assertEqual(m["size_gb"], 20.84)
        self.assertEqual(m["compatibility_type"], "q4nx")
        self.assertTrue(m["lan_compatible"])

    def test_model_names_formats_hearth_npu_labels(self):
        self.assertEqual(model_names.backend_label("hearth_npu"), "Hearth-NPU")
        self.assertEqual(
            model_names.dropdown_label("hearth-npu/Qwen4-35B-A3B-NPU2", "hearth_npu"),
            "Qwen4-35B-A3B-NPU2 - Hearth-NPU",
        )

    def test_caddy_metrics_and_help_data_map_port_8450_and_upstreams(self):
        self.assertEqual(caddy_metrics._PORT_BACKEND.get("8450"), "hearth_npu")
        self.assertEqual(help_data._DEFAULT_PORTS["hearth_npu"], 8450)
        self.assertEqual(help_data._UPSTREAM_BACKEND["52630"], "hearth_npu")
        self.assertEqual(help_data._UPSTREAM_BACKEND["13310"], "hearth_npu")

        cfg = json.loads(
            help_data.build_opencode_config(
                ip="192.0.2.10",
                token="tok123",
                ports={**help_data._DEFAULT_PORTS},
                chat_by_be={"hearth_npu": ["hearth-npu/Qwen4-35B-A3B-NPU2"]},
                loaded_by_be={"hearth_npu": ["hearth-npu/Qwen4-35B-A3B-NPU2"]},
            )
        )
        self.assertIn("hearth_npu", cfg["provider"])
        self.assertEqual(cfg["provider"]["hearth_npu"]["options"]["baseURL"], "https://192.0.2.10:8450/v1")
        self.assertIn("hearth-npu/Qwen4-35B-A3B-NPU2", cfg["provider"]["hearth_npu"]["models"])

    def test_shim_strips_prefix_and_records_metrics_for_json_chat(self):
        fake_upstream = mock.Mock()
        fake_upstream.status_code = 200
        fake_upstream.headers = {"Content-Type": "application/json"}
        payload = {
            "choices": [{"message": {"role": "assistant", "content": "4"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14},
            "hearth_npu_timings": {"decode_tok_per_s": 7.71},
        }
        fake_upstream.content = json.dumps(payload).encode("utf-8")
        fake_upstream.json.return_value = payload

        client = hearth_npu_shim.app.test_client()
        with (
            mock.patch("hearth.backends.hearth_npu_shim.requests.post", return_value=fake_upstream) as post_mock,
            mock.patch("hearth.backends.hearth_npu_shim.live_report.start", return_value=77) as start_mock,
            mock.patch("hearth.backends.hearth_npu_shim.live_report.finish") as finish_mock,
            mock.patch("hearth.backends.hearth_npu_shim.live_report.record_metric") as metric_mock,
        ):
            res = client.post(
                "/v1/chat/completions",
                json={
                    "model": "hearth-npu/Qwen4-35B-A3B-NPU2",
                    "messages": [{"role": "user", "content": "2+2"}],
                    "stream": False,
                },
                headers={"X-Hearth-Client": "opencode"},
            )
        self.assertEqual(res.status_code, 200)
        sent_json = post_mock.call_args.kwargs["json"]
        self.assertEqual(sent_json["model"], "Qwen4-35B-A3B-NPU2")
        start_mock.assert_called_once()
        self.assertEqual(start_mock.call_args.kwargs["backend"], "hearth_npu")
        finish_mock.assert_called_once()
        metric_mock.assert_called_once()
        self.assertEqual(metric_mock.call_args.kwargs["tokens_per_second"], 7.71)

    def test_wire_proxy_finds_hearth_npu_upstream_52630(self):
        cfg = {
            "srv0": {
                "routes": [
                    {"handle": [{"upstreams": [{"dial": "localhost:52630"}]}]}
                ]
            }
        }
        paths = list(wire_lmstudio_proxy.upstream_paths(cfg, port=52630))
        self.assertEqual(paths, ["/srv0/routes/0/handle/0/upstreams/0/dial"])


if __name__ == "__main__":
    unittest.main()
