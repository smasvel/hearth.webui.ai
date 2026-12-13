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
                    "state": "loaded",
                    "max_context_length": 1048576,
                    "recommended_context_length": 32768,
                    "loaded_context_length": 65536,
                    "hearth_npu": {
                        "architecture": "qwen4exp",
                        "size_gb": 20.84,
                        "npu_target": "aie2p",
                    },
                }
            ],
        }
        with (
            mock.patch("hearth.backends.hearth_npu_client.requests.get", return_value=fake_resp),
            mock.patch("hearth.backends.hearth_npu_client._local_q4nx_entries", return_value=[]),
            mock.patch("hearth.backends.hearth_npu_client.model_metadata_store.get_model_configured_context", return_value=None),
        ):
            models = hearth_npu_client.list_models()
        self.assertEqual(len(models), 1)
        m = models[0]
        self.assertEqual(m["id"], "hearth-npu/Qwen4-35B-A3B-NPU2")
        self.assertEqual(m["state"], "loaded")
        self.assertEqual(m["size_gb"], 20.84)
        self.assertEqual(m["max_context_length"], 1048576)
        self.assertEqual(m["loaded_context_length"], 65536)
        self.assertEqual(m["configured_context_length"], 65536)
        self.assertTrue(m["context_editable"])
        self.assertEqual(m["compatibility_type"], "q4nx")
        self.assertTrue(m["supports_tool_calling"])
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
        self.assertEqual(
            cfg["provider"]["hearth_npu"]["models"]["hearth-npu/Qwen4-35B-A3B-NPU2"]["capabilities"],
            {"tools": True},
        )

    def test_shim_strips_prefix_and_records_metrics_for_json_chat(self):
        fake_upstream = mock.Mock()
        fake_upstream.status_code = 200
        fake_upstream.headers = {"Content-Type": "application/json"}
        payload = {
            "choices": [{"message": {"role": "assistant", "content": "4"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14},
            "hearth_npu_timings": {
                "decode_tok_per_s": 7.71,
                "prefill_ms": 400.0,
                "decode_ms": 260.0,
                "prefill_npu_kernel_ms": 60.0,
                "decode_npu_kernel_ms": 72.0,
            },
        }
        fake_upstream.content = json.dumps(payload).encode("utf-8")
        fake_upstream.json.return_value = payload

        client = hearth_npu_shim.app.test_client()
        with (
            mock.patch.object(hearth_npu_shim, "_ensure_model_loaded"),
            mock.patch.object(hearth_npu_shim.npu_request_lock, "acquire", return_value="tok") as lock_acq,
            mock.patch.object(hearth_npu_shim.npu_request_lock, "release") as lock_rel,
            mock.patch("hearth.backends.hearth_npu_shim.requests.post", return_value=fake_upstream) as post_mock,
            mock.patch("hearth.backends.hearth_npu_shim.live_report.start", return_value=77) as start_mock,
            mock.patch("hearth.backends.hearth_npu_shim.live_report.update") as update_mock,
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
        self.assertEqual(res.headers.get("X-Hearth-Metrics-Recorded"), "1")
        sent_json = post_mock.call_args.kwargs["json"]
        self.assertEqual(sent_json["model"], "Qwen4-35B-A3B-NPU2")
        start_mock.assert_called_once()
        self.assertEqual(start_mock.call_args.kwargs["backend"], "hearth_npu")
        finish_mock.assert_called_once()
        metric_mock.assert_called_once()
        mk = metric_mock.call_args.kwargs
        self.assertEqual(mk["tokens_per_sec"], 7.71)
        self.assertEqual(mk["status"], 200)
        self.assertEqual(mk["request_type"], "chat_completion")
        self.assertEqual(mk["ask_category"], "code")
        self.assertTrue(mk["is_npu"])
        self.assertEqual(mk["npu_percent"], 20.0)
        self.assertEqual(mk["tops_used"], 10.0)
        lock_acq.assert_called_once()
        lock_rel.assert_called_once_with("tok")

    def test_shim_short_circuits_opencode_title_request_without_spawning_npu_call(self):
        client = hearth_npu_shim.app.test_client()
        title_body = {
            "model": "hearth-npu/Qwen4-35B-A3B-NPU2",
            "messages": [
                {
                    "role": "system",
                    "content": "You name conversations so the user can find them later in a list of past sessions. Reply with a title for it and nothing else.",
                },
                {
                    "role": "user",
                    "content": "Here is the first message of the conversation:\n\n<message>\nenhance the bricks game to have more colorful bricks and add esc key to exit\n</message>\n\nReply with only the title.",
                },
            ],
            "stream": False,
        }
        with (
            mock.patch("hearth.backends.hearth_npu_shim.requests.post") as post_mock,
            mock.patch("hearth.backends.hearth_npu_shim.live_report.start") as start_mock,
            mock.patch.object(hearth_npu_shim, "_ensure_model_loaded") as ensure_mock,
        ):
            res = client.post("/v1/chat/completions", json=title_body, headers={"X-Hearth-Client": "opencode"})
            res_stream = client.post(
                "/v1/chat/completions",
                json={**title_body, "stream": True},
                headers={"X-Hearth-Client": "opencode"},
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("X-Hearth-Response-Source"), "gateway-title")
        self.assertEqual(res.headers.get("X-Hearth-Metrics-Recorded"), "1")
        title = res.get_json()["choices"][0]["message"]["content"]
        self.assertIn("bricks", title.lower())
        self.assertEqual(res_stream.status_code, 200)
        self.assertEqual(res_stream.headers.get("X-Hearth-Response-Source"), "gateway-title")
        self.assertIn(b"data: [DONE]", res_stream.get_data())
        post_mock.assert_not_called()
        start_mock.assert_not_called()
        ensure_mock.assert_not_called()

    def test_client_load_and_unload_call_http_endpoints(self):
        fake_resp = mock.Mock()
        fake_resp.status_code = 200
        with (
            mock.patch("hearth.backends.hearth_npu_client.requests.post", return_value=fake_resp) as post_mock,
            mock.patch("hearth.backends.hearth_npu_client.model_metadata_store.get_model_configured_context", return_value=None),
        ):
            hearth_npu_client.load_model("hearth-npu/Qwen4-35B-A3B-NPU2")
            hearth_npu_client.load_model("hearth-npu/Qwen4-35B-A3B-NPU2", context_length=65536)
            hearth_npu_client.unload_model("hearth-npu/Qwen4-35B-A3B-NPU2")
        self.assertEqual(post_mock.call_count, 4)
        self.assertTrue(post_mock.call_args_list[0].args[0].endswith("/v1/load"))
        self.assertEqual(post_mock.call_args_list[0].kwargs["json"], {"model": "Qwen4-35B-A3B-NPU2"})
        self.assertEqual(
            post_mock.call_args_list[1].kwargs["json"],
            {"model": "Qwen4-35B-A3B-NPU2", "context_length": 65536},
        )
        self.assertTrue(post_mock.call_args_list[2].args[0].endswith("/v1/cancel"))
        self.assertEqual(post_mock.call_args_list[2].kwargs["json"], {"model": "Qwen4-35B-A3B-NPU2"})
        self.assertTrue(post_mock.call_args_list[3].args[0].endswith("/v1/unload"))
        self.assertEqual(post_mock.call_args_list[3].kwargs["json"], {"model": "Qwen4-35B-A3B-NPU2"})

    def test_wire_proxy_finds_hearth_npu_upstream_52630(self):
        cfg = {
            "srv0": {
                "routes": [
                    {"handle": [{"handler": "reverse_proxy", "upstreams": [{"dial": "localhost:52630"}]}]}
                ]
            }
        }
        paths = list(wire_lmstudio_proxy.upstream_paths(cfg, port=52630))
        self.assertEqual(paths, ["/srv0/routes/0/handle/0/upstreams/0/dial"])
        rp_paths = list(wire_lmstudio_proxy.reverse_proxy_paths(cfg))
        self.assertEqual(rp_paths, ["/srv0/routes/0/handle/0"])

    def test_host_profile_includes_hearth_npu_backend_without_error(self):
        from hearth.core import host_profile
        data = host_profile.detect_host_profile().to_dict()
        self.assertIn("hearth_npu", data["backends"])
        self.assertEqual(data["backends"]["hearth_npu"]["label"], "Hearth-NPU (XDNA2)")

    def test_configured_load_context_honors_settings_and_precedence(self):
        with (
            mock.patch("hearth.core.help_data.model_metadata_store.get_model_configured_context", return_value=None),
            mock.patch("hearth.core.help_data.settings_store.get", side_effect=lambda k, d=None: "65536" if k == "opencode_context_fallback" else d),
        ):
            self.assertEqual(help_data.configured_load_context("lemonade", "some-chat-model"), 65536)
            self.assertEqual(help_data.configured_load_context("lmstudio", "some-chat-model"), 65536)
            self.assertEqual(help_data.configured_load_context("hearth_npu", "hearth-npu/Qwen4-35B-A3B-NPU2"), 65536)
            self.assertEqual(help_data.configured_load_context("hearth_npu", "hearth-npu/Qwen4-35B-A3B-NPU2", max_context=32768), 32768)
            self.assertEqual(help_data.configured_load_context("lemonade", "embed", support_model=True), 4096)

        with (
            mock.patch("hearth.core.help_data.model_metadata_store.get_model_configured_context", return_value=131072),
            mock.patch("hearth.core.help_data.settings_store.get", side_effect=lambda k, d=None: "65536" if k == "opencode_context_fallback" else d),
        ):
            self.assertEqual(help_data.configured_load_context("hearth_npu", "hearth-npu/Qwen4-35B-A3B-NPU2"), 131072)
            self.assertEqual(help_data.configured_load_context("hearth_npu", "hearth-npu/Qwen4-35B-A3B-NPU2", explicit=16384), 16384)

    def test_lmstudio_shim_reloads_undersized_loaded_model_to_configured_context(self):
        from hearth.backends import lmstudio_shim
        models = [{"id": "qwen4-35b-a3b", "state": "loaded", "type": "llm",
                   "loaded_context_length": 8192, "max_context_length": 1048576}]
        with (
            mock.patch.object(lmstudio_shim.lms, "list_models", return_value=models),
            mock.patch.object(lmstudio_shim.lms, "load_context_for", return_value=65536),
            mock.patch.object(lmstudio_shim.lms, "load_parallel", return_value=1),
            mock.patch.object(lmstudio_shim.lms, "model_size_gb", return_value=10.0),
            mock.patch.object(lmstudio_shim.resource_guard, "check_available_memory", return_value=None),
            mock.patch.object(lmstudio_shim.lms, "unload_model") as unload_mock,
            mock.patch.object(lmstudio_shim.lms, "load_model") as load_mock,
        ):
            lmstudio_shim._ensure_model_loaded("qwen4-35b-a3b")
        unload_mock.assert_called_once_with("qwen4-35b-a3b")
        load_mock.assert_called_once_with("qwen4-35b-a3b", context_length=65536, parallel=1)

    def test_hearth_npu_shim_preloads_with_configured_context_before_chat(self):
        models = [{"id": "hearth-npu/Qwen4-35B-A3B-NPU2", "state": "not-loaded",
                   "loaded_context_length": None, "max_context_length": 1048576}]
        with (
            mock.patch.object(hearth_npu_shim.hearth_npu, "list_models", return_value=models),
            mock.patch.object(hearth_npu_shim.hearth_npu, "load_context_for", return_value=65536),
            mock.patch.object(hearth_npu_shim.hearth_npu, "load_model") as load_mock,
        ):
            hearth_npu_shim._ensure_model_loaded("hearth-npu/Qwen4-35B-A3B-NPU2")
        load_mock.assert_called_once_with("hearth-npu/Qwen4-35B-A3B-NPU2", context_length=65536)

    def test_llamacpp_shim_reloads_undersized_model_to_configured_context(self):
        from hearth.backends import llamacpp_shim
        models = [{"id": "llamacpp/Qwen4-35B-A3B-Q4_K_M", "state": "loaded",
                   "loaded_context_length": 4096, "max_context_length": 1048576}]
        with (
            mock.patch.object(llamacpp_shim.llamacpp, "list_models", return_value=models),
            mock.patch.object(llamacpp_shim.llamacpp, "load_context_for", return_value=65536),
            mock.patch.object(llamacpp_shim.llamacpp, "load_model") as load_mock,
        ):
            llamacpp_shim._ensure_model_loaded("llamacpp/Qwen4-35B-A3B-Q4_K_M")
        load_mock.assert_called_once_with("llamacpp/Qwen4-35B-A3B-Q4_K_M", context_length=65536)

    def test_hearth_npu_converter_q8nx_pack_and_dequant_roundtrip(self):
        import numpy as np
        from hearth.backends import hearth_npu_converter as conv

        rng = np.random.default_rng(123)
        w = rng.normal(0.0, 0.2, size=(64, 512)).astype(np.float32)
        packed = conv.pack_q8nx_np(w)
        self.assertEqual(packed.shape, (2, 2, 8704))
        u8 = packed.view(np.uint8)
        scales_u16 = u8[..., 0:512].copy().view(np.uint16).reshape(2, 2, 8, 32)
        scales = conv._bf16_u16_to_f32(scales_u16)
        quants = u8[..., 512:8704].view(np.int8).astype(np.float32).reshape(2, 2, 8, 32, 32)
        deq = (quants * scales[:, :, :, None, :]).transpose(0, 4, 1, 2, 3).reshape(64, 512)
        cos = float(np.sum(w * deq) / (np.linalg.norm(w) * np.linalg.norm(deq) + 1e-12))
        self.assertGreater(cos, 0.9998)

    def test_hearth_npu_converter_sanitize_output_name(self):
        from hearth.backends import hearth_npu_converter as conv
        self.assertEqual(conv.sanitize_output_name("Qwen3.8-2B Q8_0 / NPU2"), "Qwen3.8-2B-Q8_0-NPU2")
        self.assertEqual(conv.sanitize_output_name("..bad/../../name.."), "bad-name")

    def test_client_accepts_qwen35_and_dense_transformer_architectures(self):
        fake_resp = mock.Mock()
        fake_resp.raise_for_status.return_value = None
        fake_resp.json.return_value = {
            "object": "list",
            "data": [
                {
                    "id": "Qwen3.8-2B-Q8_0-NPU2",
                    "state": "not-loaded",
                    "max_context_length": 262144,
                    "hearth_npu": {"architecture": "qwen35", "size_gb": 2.4},
                },
                {
                    "id": "Llama-3-8B-NPU2",
                    "state": "not-loaded",
                    "max_context_length": 131072,
                    "hearth_npu": {"architecture": "dense_transformer", "size_gb": 8.5},
                },
            ],
        }
        with (
            mock.patch("hearth.backends.hearth_npu_client.requests.get", return_value=fake_resp),
            mock.patch("hearth.backends.hearth_npu_client._local_q4nx_entries", return_value=[]),
            mock.patch("hearth.backends.hearth_npu_client.model_metadata_store.get_model_configured_context", return_value=None),
        ):
            models = hearth_npu_client.list_models()
        self.assertEqual([m["id"] for m in models], [
            "hearth-npu/Qwen3.8-2B-Q8_0-NPU2",
            "hearth-npu/Llama-3-8B-NPU2",
        ])

    def test_client_list_models_surfaces_local_disk_models_before_service_restart(self):
        fake_resp = mock.Mock()
        fake_resp.raise_for_status.return_value = None
        fake_resp.json.return_value = {
            "object": "list",
            "data": [
                {
                    "id": "Qwen4-35B-A3B-NPU2",
                    "state": "loaded",
                    "max_context_length": 1048576,
                    "loaded_context_length": 65536,
                    "hearth_npu": {"architecture": "qwen4exp", "size_gb": 31.57},
                },
            ],
        }
        disk_entries = [
            {
                "id": "Qwen4-35B-A3B-NPU2",
                "architecture": "qwen4exp",
                "size_gb": 31.57,
                "max_context_length": 1048576,
                "recommended_context_length": 32768,
                "npu_target": "aie2p",
            },
            {
                "id": "Muse-Glimmer-30B-UD-Q4_K_XL-NPU2",
                "architecture": "dense_transformer",
                "size_gb": 29.0,
                "max_context_length": 131072,
                "recommended_context_length": 32768,
                "npu_target": "aie2p",
            },
        ]
        with (
            mock.patch("hearth.backends.hearth_npu_client.requests.get", return_value=fake_resp),
            mock.patch("hearth.backends.hearth_npu_client._local_q4nx_entries", return_value=disk_entries),
            mock.patch("hearth.backends.hearth_npu_client.model_metadata_store.get_model_configured_context", return_value=None),
        ):
            models = hearth_npu_client.list_models()
        self.assertEqual([m["id"] for m in models], [
            "hearth-npu/Qwen4-35B-A3B-NPU2",
            "hearth-npu/Muse-Glimmer-30B-UD-Q4_K_XL-NPU2",
        ])
        self.assertNotIn("loadable", models[0])
        self.assertIs(models[1]["loadable"], False)
        self.assertIn("restart hearth-npu.service", models[1]["load_error"])
        self.assertEqual(models[1]["max_context_length"], 131072)

    def test_shim_forwards_prompt_progress_and_emits_keepalive(self):
        sse_lines = [
            b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"Qwen4-35B-A3B-NPU2","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}',
            b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"Qwen4-35B-A3B-NPU2","choices":[],"prompt_progress":{"processed":512,"cache":256,"total":2048}}',
            b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"Qwen4-35B-A3B-NPU2","choices":[{"index":0,"delta":{"content":"Ready"},"finish_reason":null}]}',
            b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"Qwen4-35B-A3B-NPU2","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":2048,"completion_tokens":1,"total_tokens":2049}}',
            b"data: [DONE]",
        ]

        class _FakeResp:
            status_code = 200
            headers = {"Content-Type": "text/event-stream"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_lines(self, chunk_size=1):
                for ln in sse_lines:
                    yield ln

            def close(self):
                pass

        client = hearth_npu_shim.app.test_client()
        with (
            mock.patch.object(hearth_npu_shim, "_ensure_model_loaded"),
            mock.patch.object(hearth_npu_shim.requests, "post", return_value=_FakeResp()),
            mock.patch.object(hearth_npu_shim.live_report, "start", return_value=77),
            mock.patch.object(hearth_npu_shim.live_report, "update", return_value=False) as mock_update,
            mock.patch.object(hearth_npu_shim.live_report, "finish"),
            mock.patch.object(hearth_npu_shim.live_report, "record_metric"),
            mock.patch.object(hearth_npu_shim.npu_request_lock, "acquire", return_value=None),
            mock.patch.object(hearth_npu_shim.npu_request_lock, "release"),
        ):
            resp = client.post(
                "/v1/chat/completions",
                json={"model": "Qwen4-35B-A3B-NPU2", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            )
            body = resp.get_data(as_text=True)

        self.assertEqual(resp.status_code, 200)
        # Progress-only chunk is reported to Live Logs and converted into SSE keepalive for downstream SDKs
        mock_update.assert_any_call(
            77, delta_chars=0, prompt_progress={"processed": 512, "cache": 256, "total": 2048}
        )
        self.assertIn(": keepalive", body)
        self.assertNotIn('"prompt_progress"', body)
        self.assertIn('"content":"Ready"', body)

    def test_client_systemctl_auto_detects_user_vs_system_scope(self):
        import tempfile
        from pathlib import Path
        fake_ok = mock.Mock(returncode=0, stdout="active\n", stderr="")
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp)
            # Without ~/.config/systemd/user/hearth-npu.service -> system scope
            with (
                mock.patch("hearth.backends.hearth_npu_client.Path.home", return_value=fake_home),
                mock.patch.dict("os.environ", {}, clear=False),
                mock.patch("hearth.backends.hearth_npu_client.backend_broker_client.systemctl_via_broker", return_value=None) as mock_broker,
                mock.patch("hearth.backends.hearth_npu_client.subprocess.run", return_value=fake_ok) as mock_run,
            ):
                hearth_npu_client._systemctl("is-active")
                self.assertEqual(mock_broker.call_args.kwargs["scope"], "system")
                self.assertEqual(mock_run.call_args.args[0], ["systemctl", "is-active", "hearth-npu.service"])

            # With ~/.config/systemd/user/hearth-npu.service -> user scope (no sudo!)
            unit = fake_home / ".config" / "systemd" / "user" / "hearth-npu.service"
            unit.parent.mkdir(parents=True, exist_ok=True)
            unit.write_text("[Unit]\nDescription=test\n", encoding="utf-8")
            with (
                mock.patch("hearth.backends.hearth_npu_client.Path.home", return_value=fake_home),
                mock.patch("hearth.backends.hearth_npu_client.backend_broker_client.systemctl_via_broker", return_value=None) as mock_broker,
                mock.patch("hearth.backends.hearth_npu_client.subprocess.run", return_value=fake_ok) as mock_run,
            ):
                hearth_npu_client._systemctl("restart")
                self.assertEqual(mock_broker.call_args.kwargs["scope"], "user")
                self.assertEqual(mock_run.call_args.args[0], ["systemctl", "--user", "restart", "hearth-npu.service"])

    def test_tools_page_template_renders_hearth_npu_converter(self):
        import app as hearth_app
        from flask import session
        with hearth_app.app.test_request_context("/tools"):
            session["role"] = "admin"
            session["username"] = "admin"
            html = hearth_app.tools_page.__wrapped__()
        self.assertIn('id="tool-tab-hearth-npu-converter"', html)
        self.assertIn('id="npu-convert-source"', html)
        self.assertIn('id="npu-candidates-table"', html)
        self.assertIn("Hearth-NPU Converter", html)

    def test_client_delete_model_removes_owned_dir_and_protects_shared_flm(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            owned_root = Path(tmp) / "hearth-npu-models"
            model_dir = owned_root / "Custom-Test-NPU2"
            model_dir.mkdir(parents=True)
            (model_dir / "model.q4nx").write_bytes(b"Q4NX")

            with (
                mock.patch.dict("os.environ", {"HEARTH_NPU_MODELS_DIR": str(owned_root)}, clear=False),
                mock.patch("hearth.backends.hearth_npu_client.unload_model") as mock_unload,
            ):
                self.assertTrue(hearth_npu_client._is_owned_model_dir("Custom-Test-NPU2"))
                self.assertFalse(hearth_npu_client._is_owned_model_dir("../escape"))
                hearth_npu_client.delete_model("hearth-npu/Custom-Test-NPU2")
                self.assertFalse(model_dir.exists())
                mock_unload.assert_called_once_with("hearth-npu/Custom-Test-NPU2")

                with self.assertRaises(hearth_npu_client.HearthNpuError):
                    hearth_npu_client.delete_model("hearth-npu/Shared-FLM-Model")
                with self.assertRaises(hearth_npu_client.HearthNpuError):
                    hearth_npu_client.delete_model("hearth-npu/../escape")

    def test_settings_store_encrypts_hearth_npu_api_key(self):
        from hearth.storage import settings_store
        self.assertEqual(settings_store._LEGACY_ENV_SETTINGS.get("HEARTH_NPU_BASE_URL"), "hearth_npu_base_url")
        self.assertEqual(settings_store._LEGACY_ENV_SETTINGS.get("HEARTH_NPU_API_KEY"), "hearth_npu_api_key")
        self.assertIn("hearth_npu_api_key", settings_store._SECRET_KEYS)

    def test_downloads_template_and_broker_include_hearth_npu_and_llamacpp(self):
        from deploy import backend_broker
        from pathlib import Path
        self.assertIn("hearth-npu.service", backend_broker._DEFAULT_SERVICES)
        self.assertIn("llamacpp.service", backend_broker._DEFAULT_SERVICES)
        downloads_html = Path("templates/downloads.html").read_text(encoding="utf-8")
        self.assertIn("'hearth_npu'", downloads_html)
        self.assertIn('id="section-hearth-npu"', downloads_html)

    def test_restart_hearth_npu_and_service_status_track_jobs_and_live_scope(self):
        import contextlib
        import time as _time
        from hearth.storage import database, model_metadata_store, settings_store
        import app as hearth_app

        with contextlib.ExitStack() as stack:
            stack.enter_context(database.temporary_schema())
            settings_store.init_db()
            model_metadata_store.init_db()
            stack.enter_context(mock.patch.object(
                hearth_app.users_store, "get_user_by_id",
                side_effect=lambda uid: {"id": uid, "username": uid, "role": "admin"},
            ))
            client = hearth_app.app.test_client()
            with client.session_transaction() as sess:
                sess.update(
                    logged_in=True,
                    user_id="admin",
                    username="admin",
                    role="admin",
                    login_csrf_token="tok",
                    last_activity=_time.time(),
                )
            with (
                mock.patch.object(hearth_app.hearth_npu, "_systemctl", return_value="active\n") as mock_ctl,
                mock.patch.object(hearth_app.hearth_npu, "_service_scope", return_value="user"),
                mock.patch.object(hearth_app.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="true\n", stderr="")),
                mock.patch.object(hearth_app.requests, "get", return_value=mock.Mock(status_code=200)),
            ):
                res = client.post("/api/admin/restart-hearth-npu", headers={"X-CSRF-Token": "tok"})
                self.assertEqual(res.status_code, 200)
                payload = res.get_json()
                self.assertTrue(payload["hearth_npu"]["ok"])
                job_id = payload.get("_job_id")
                self.assertTrue(job_id)
                mock_ctl.assert_any_call("restart", timeout=120)

                job_res = client.get(f"/api/admin/restart-status/{job_id}")
                self.assertEqual(job_res.status_code, 200)
                job = job_res.get_json()
                self.assertEqual(job["scope"], "Hearth-NPU")
                self.assertEqual(job["status"], "done")
                self.assertEqual(job["progress"], 1)
                self.assertEqual(job["total"], 1)

                svc_res = client.get("/api/admin/service-status")
                self.assertEqual(svc_res.status_code, 200)
                svc_data = svc_res.get_json()
                by_name = {s["service"]: s for s in svc_data["services"]}
                self.assertIn("Hearth-NPU", by_name)
                self.assertEqual(by_name["Hearth-NPU"]["status"], "started")
                self.assertIn("user service active", by_name["Hearth-NPU"]["detail"])
                self.assertIn("LM Studio", by_name)
                self.assertEqual(by_name["LM Studio"]["status"], "started")
                self.assertIn("llama.cpp", by_name)
                self.assertTrue(any(j["id"] == job_id for j in svc_data["restart_jobs"]))

    def test_shim_apply_model_defaults_handles_explicit_enable_thinking(self):
        body = {
            "model": "hearth-npu/Qwen4-35B-A3B-NPU2",
            "enable_thinking": False,
            "messages": [{"role": "user", "content": "hi"}],
        }
        label = hearth_npu_shim._apply_model_defaults(body)
        self.assertEqual(label, "hearth-npu/Qwen4-35B-A3B-NPU2")
        self.assertEqual(body["model"], "Qwen4-35B-A3B-NPU2")
        self.assertIs(body["enable_thinking"], False)

    def test_shim_applies_advice_disclaimer_and_tool_repair(self):
        captured = {}

        class _FakeJsonResp:
            status_code = 200
            headers = {"Content-Type": "application/json"}

            def __init__(self, data):
                self._data = data
                self.content = json.dumps(data).encode("utf-8")

            def json(self):
                return json.loads(json.dumps(self._data))

        def fake_post(_url, *, headers=None, json=None, timeout=None, stream=False):
            captured["body"] = json
            return _FakeJsonResp({
                "id": "c1",
                "object": "chat.completion",
                "created": 1,
                "model": "Qwen4-35B-A3B-NPU2",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": '<tool_call>{"name":"get_weather","arguments":{"city":"Boston"}}</tool_call>',
                    },
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
            })

        client = hearth_npu_shim.app.test_client()
        with (
            mock.patch.object(hearth_npu_shim, "_ensure_model_loaded"),
            mock.patch.object(hearth_npu_shim.requests, "post", side_effect=fake_post),
            mock.patch.object(hearth_npu_shim.live_report, "start", return_value=None),
            mock.patch.object(hearth_npu_shim.live_report, "update", return_value=False),
            mock.patch.object(hearth_npu_shim.live_report, "finish"),
            mock.patch.object(hearth_npu_shim.live_report, "record_metric"),
            mock.patch.object(hearth_npu_shim.npu_request_lock, "acquire", return_value=None),
            mock.patch.object(hearth_npu_shim.npu_request_lock, "release"),
        ):
            resp = client.post(
                "/v1/chat/completions",
                headers={"X-Hearth-Caller-Logged": "1"},
                json={
                    "model": "hearth-npu/Qwen4-35B-A3B-NPU2",
                    "enable_thinking": False,
                    "messages": [{"role": "user", "content": "Use get_weather for Boston."}],
                    "tools": [{
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                        },
                    }],
                    "tool_choice": "auto",
                },
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["choices"][0]["finish_reason"], "tool_calls")
        tc = data["choices"][0]["message"]["tool_calls"]
        self.assertEqual(len(tc), 1)
        self.assertEqual(tc[0]["function"]["name"], "get_weather")
        # advice_disclaimer.apply_body injects the system disclaimer message
        self.assertTrue(any(m.get("role") == "system" for m in captured["body"]["messages"]))

    def test_model_test_failure_details_include_actual_output_reasoning_and_tokens(self):
        from tools import test_flm_model

        class _FakeResp:
            status_code = 200
            text = ""

            def raise_for_status(self):
                pass

            def json(self):
                return {
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Wrong answer: 42",
                            "reasoning_content": "Let me think step by step...",
                        },
                        "finish_reason": "length",
                    }],
                    "usage": {
                        "prompt_tokens": 30,
                        "completion_tokens": 512,
                        "total_tokens": 542,
                        "decoding_speed_tps": 8.4,
                    },
                }

        with (
            mock.patch.object(test_flm_model.requests, "post", return_value=_FakeResp()),
            mock.patch.object(test_flm_model, "_quiet", return_value=None),
        ):
            results = test_flm_model.run_suite(
                "hearth-npu/Qwen4-35B-A3B-NPU2",
                "http://127.0.0.1:13310/v1/chat/completions",
                suite="iq",
                only={("arithmetic", False)},
                backend="hearth_npu",
            )
        self.assertEqual(len(results), 1)
        res = results[0]
        self.assertFalse(res["passed"])
        fd = res.get("failure_details")
        self.assertIsInstance(fd, dict)
        self.assertIn("100", fd["expected"])
        self.assertIn("Wrong answer: 42", fd["actual_output"])
        self.assertIn("Let me think step by step", fd["reasoning"])
        self.assertEqual(fd["finish_reasons"], ["length"])
        self.assertEqual(fd["tokens"]["completion_tokens"], 512)
        self.assertEqual(fd["tokens"]["max_tokens"], 512)
        self.assertIn("max_tokens", fd["reason"])
        self.assertIn("Actual output:", res["detail"])
        self.assertIn("Reasoning:", res["detail"])

    def test_handoff_skips_unrelated_offline_backend_on_connection_refused(self):
        import app as webui_app

        with (
            mock.patch.object(webui_app.lms, "list_models", side_effect=webui_app.lms.LMStudioError(
                "Could not reach LM Studio server at http://localhost:1234: [Errno 111] Connection refused"
            )),
            mock.patch.object(webui_app.lemonade, "list_models", return_value=[]),
            mock.patch.object(webui_app.vllm, "list_models", return_value=[]),
            mock.patch.object(webui_app.kobold, "list_models", return_value=[]),
            mock.patch.object(webui_app.q38rocm, "list_models", return_value=[]),
            mock.patch.object(webui_app.llamacpp, "list_models", return_value=[]),
            mock.patch.object(webui_app.fastflowlm, "list_models", return_value=[]),
            mock.patch.object(webui_app.hearth_npu, "list_models", return_value=[
                {"id": "hearth-npu/Muse-Glimmer-30B-UD-Q4_K_XL-NPU2", "state": "not-loaded", "type": "llm", "size_gb": 28.7}
            ]),
        ):
            unloaded = webui_app._unload_reasoning_models_before_load("hearth-npu/Muse-Glimmer-30B-UD-Q4_K_XL-NPU2")
            self.assertEqual(unloaded, [])
            # Loading a model owned by the offline backend itself must still raise.
            with self.assertRaises(RuntimeError):
                webui_app._unload_reasoning_models_before_load("qwen3-8b")


if __name__ == "__main__":
    unittest.main()
