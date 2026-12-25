import unittest
from unittest.mock import Mock, patch

import app
from hearth.backends import auto_gateway as gateway


class AutoGatewayTests(unittest.TestCase):
    def setUp(self):
        self.client = app.app.test_client()
        self.headers = {"Authorization": "Bearer local"}
        self.body = {"model": gateway.ALIAS, "messages": [{"role": "user", "content": "hi"}]}
        self.enterContext(patch.object(gateway.help_data, "parse_caddyfile",
                                       return_value={"tokens": {"lan": "local"}}))
        self.loads = self.enterContext(patch.object(gateway, "recent_loads", return_value=[]))
        self.backends = {name: Mock() for name in ("hearth_npu", "llamacpp", "opencode")}
        for client in self.backends.values():
            client.list_models.return_value = []
        self.enterContext(patch.object(app, "_CHAT_CLIENTS", self.backends))

    def test_auth_before_inventory(self):
        for headers in ({}, {"Authorization": "Bearer wrong"}):
            self.assertEqual(self.client.get("/v1/models", headers=headers).status_code, 401)
            self.assertEqual(self.client.post("/v1/chat/completions", headers=headers, json=self.body).status_code, 401)
        self.loads.assert_not_called()

    def test_live_switch_fallback_and_no_implicit_cloud(self):
        def models():
            return self.client.get("/v1/models", headers=self.headers).json["data"]
        npu = {"id": "hearth-npu/Q", "state": "loaded"}
        cpp = {"id": "cpp", "state": "loaded"}
        self.backends["hearth_npu"].list_models.return_value = [npu]
        self.backends["llamacpp"].list_models.return_value = [cpp]
        self.backends["opencode"].list_models.return_value = [{"id": "remote", "state": "loaded"}]
        self.loads.return_value = [("hearth_npu", "hearth-npu/q")]
        self.assertEqual(models()[0]["active_model"], npu["id"])
        self.loads.return_value.insert(0, ("llamacpp", "cpp"))
        self.assertEqual(models()[0]["backend"], "llamacpp")
        self.backends["llamacpp"].list_models.side_effect = ConnectionError()
        self.assertEqual(models()[0]["backend"], "hearth_npu")
        npu["type"] = "embeddings"
        self.assertEqual(models(), [])
        self.assertEqual(self.client.post("/v1/chat/completions", headers=self.headers,
                                          json=self.body).status_code, 503)
        self.backends["opencode"].list_models.assert_not_called()
        self.loads.return_value.insert(0, ("opencode", "remote"))
        self.assertEqual(models()[0]["backend"], "opencode")

    @patch.object(gateway.requests, "post")
    def test_stream_and_json(self, post):
        npu = self.backends["hearth_npu"]
        npu.list_models.return_value = [{"id": "hearth-npu/Q", "state": "loaded"}]
        npu.base_url.return_value = "http://localhost:52630"
        npu.api_key.return_value = None
        for stream, data in [(True, b"data: [DONE]\n\n"), (False, b'{"choices":[]}')]:
            upstream = Mock(status_code=200, headers={"Content-Type": "text/event-stream" if stream else "application/json"})
            upstream.iter_content.return_value = iter([data])
            post.return_value = upstream
            body = dict(self.body, stream=stream, tools=[], temperature=0)
            with self.client.post("/v1/chat/completions", headers=self.headers, json=body) as r:
                self.assertEqual(r.data, data)
                self.assertEqual(r.headers["X-Hearth-Backend"], "hearth_npu")
            upstream.close.assert_called_once()
            self.assertEqual(post.call_args.kwargs["json"], dict(body, model="Q"))
            self.assertNotIn("Authorization", post.call_args.kwargs["headers"])
            self.assertFalse(post.call_args.kwargs["allow_redirects"])

    def test_generated_opencode_provider(self):
        import json
        from hearth.core import help_data
        with patch.object(help_data.zen, "api_key", return_value=None), \
             patch.object(help_data.settings_store, "get", side_effect=lambda k, default=None: default):
            cfg = json.loads(help_data.build_opencode_config(
                "localhost", "local", help_data._DEFAULT_PORTS, {}, {},
                gateway_url="https://example.invalid:5443"))
        self.assertEqual(cfg["model"], "hearth/auto")
        provider = cfg["provider"]["hearth"]
        self.assertEqual(provider["options"]["baseURL"], "https://example.invalid:5443/v1")
        self.assertTrue(provider["models"]["auto"]["capabilities"]["tools"])

    @patch.object(gateway.requests, "post")
    def test_opencode_tool_round_trip(self, post):
        npu = self.backends["hearth_npu"]
        npu.list_models.return_value = [{"id": "hearth-npu/Q", "state": "loaded"}]
        npu.base_url.return_value = "http://localhost:52630"
        npu.api_key.return_value = None
        tool = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
        call = {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        body = dict(self.body, model="auto", tools=[tool], tool_choice="auto", stream=True)
        headers = {**self.headers, "X-Hearth-Client": "opencode"}
        for chunk in (b'data: {"choices":[{"delta":{"tool_calls":[{"id":"call_1"}]}}]}\n\n',
                      b'data: [DONE]\n\n'):
            post.return_value = Mock(status_code=200, headers={"Content-Type": "text/event-stream"})
            post.return_value.iter_content.return_value = iter([chunk])
            with self.client.post("/v1/chat/completions", headers=headers, json=body) as response:
                self.assertEqual(response.data, chunk)
            self.assertEqual(post.call_args.kwargs["json"], dict(body, model="Q"))
            self.assertEqual(post.call_args.kwargs["headers"]["X-Hearth-Client"], "opencode")
            self.assertEqual(post.call_args.args[0], "http://127.0.0.1:13310/v1/chat/completions")
            body["messages"].extend([{"role": "assistant", "tool_calls": [call]},
                                     {"role": "tool", "tool_call_id": "call_1", "content": "blue"}])

    @patch.object(gateway.requests, "post")
    def test_all_backends_forward_parallel_tools_choices_and_results(self, post):
        from urllib.parse import urlsplit
        from contextlib import ExitStack
        tool = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
        calls = [{"id": f"call_{i}", "type": "function",
                  "function": {"name": "lookup", "arguments": "{}"}} for i in range(2)]
        history = [*self.body["messages"], {"role": "assistant", "content": None, "tool_calls": calls},
                   *[{"role": "tool", "tool_call_id": call["id"], "content": "ok"} for call in calls]]
        routes = {"hearth_npu": (52630, 13310), "lmstudio": (1234, 13307),
                  "fastflowlm": (52625, 52626), "lemonade": (13305, 13306),
                  "llamacpp": (5016, 13309), "vllm": (8000, 8000), "q38rocm": (8008, 8008),
                  "kobold": (5001, 13308), "opencode": (443, 443), "mlx": (1234, 5100)}
        for route, (port, expected) in routes.items():
            with self.subTest(route=route), ExitStack() as stack:
                backend = "lmstudio" if route == "mlx" else route
                client = Mock()
                client.base_url.return_value = f"http://127.0.0.1:{port}"
                client.api_key.return_value = None
                models = [{"id": "demo", "state": "loaded"}]
                client.list_models.return_value = client.list_models_or_local.return_value = models
                self.loads.return_value = [(backend, "demo")]
                stack.enter_context(patch.object(app, "_CHAT_CLIENTS", {backend: client}))
                stack.enter_context(patch.object(app.lms.local_mlx_client, "active_model_info",
                    return_value={"model": "demo", "port": 5100} if route == "mlx" else None))
                stack.enter_context(patch.object(app.llamacpp, "external_mlx", return_value=False))
                for module in (app.llamacpp, app.q38rocm):
                    stack.enter_context(patch.object(module, "request_model_id", return_value="demo"))
                from hearth.backends import kobold_tool_shim
                stack.enter_context(patch.object(kobold_tool_shim, "should_use_shim", return_value=True))
                stack.enter_context(patch.object(kobold_tool_shim, "start_server", return_value="http://127.0.0.1:13308"))
                stack.enter_context(patch.object(app.zen, "base_url", return_value="https://example.invalid:443"))
                for choice in ("auto", "required", "none", {"type": "function", "function": {"name": "lookup"}}):
                    for stream in (True, False):
                        body = dict(self.body, messages=history, tools=[tool], tool_choice=choice,
                                    parallel_tool_calls=True, stream=stream)
                        payload = b'data: [DONE]\n\n' if stream else b'{"choices":[]}'
                        post.return_value = Mock(status_code=200, headers={})
                        post.return_value.iter_content.return_value = iter([payload])
                        with self.client.post("/v1/chat/completions", headers=self.headers, json=body) as r:
                            self.assertEqual(r.data, payload)
                        self.assertEqual(urlsplit(post.call_args.args[0]).port, expected)
                        self.assertEqual(post.call_args.kwargs["json"], dict(body, model="demo"))
