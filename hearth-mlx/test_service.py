"""OpenCode wire protocol, cancellation, sampling and prefix reuse."""

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from engine import Model
from packed import LIB, ROOT
from prefix import PrefixCache
from sampling import Sampler
from server import create_app
from service import catalog

TOOL = {
    "type": "function",
    "function": {
        "name": "read",
        "parameters": {
            "type": "object",
            "properties": {
                "filePath": {"type": "string"},
                "offset": {"type": "integer"},
            },
        },
    },
}
REQUEST = {
    "messages": [
        {"role": "user", "content": [{"type": "text", "text": "Read note.txt"}]}
    ],
    "tools": [TOOL],
    "max_tokens": 300,
}
XML = "<tool_call><function=read><parameter=filePath>note.txt</parameter><parameter=offset>2</parameter></function></tool_call>"
JSON_CALL = '<tool_call>{"name":"read","arguments":{"filePath":"notes.md"}}</tool_call>'
URL = "/v1/chat/completions"


class Scripted:
    """Split every byte across a separate token to exercise partial XML and Unicode."""

    arch = "qwen35"
    backend = SimpleNamespace(device="cpu")
    mtp = False
    output = ""

    def __init__(self):
        self.meta = {}
        self.p = {"context_length": 8192}
        self.codec = SimpleNamespace(
            ids={},
            tokens=["."],
            bos=None,
            eos=0,
            encode=self.encode,
            piece=lambda token: bytes([token]),
        )

    def encode(self, text):
        if "assistant: " in text:
            self.prompt = text
        return list(text.encode())

    def generate(self, ids, limit, stats, *, cancel, **kwargs):
        stats.update(cached=0, processed=len(ids), prefill_ms=0, drafted=0, accepted=0)
        yield None
        if cancel.is_set():
            raise InterruptedError("cancelled")
        yield from self.output.encode()[:limit]


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.model = Scripted()
        self.app = create_app(self.model, "local", 8192, timeout=0)
        self.client = self.app.test_client()

    def test_history_and_typed_call(self):
        self.model.output = "<think>plan</think>" + XML
        result = self.client.post(URL, json=REQUEST).json["choices"][0]
        self.assertEqual(result["finish_reason"], "tool_calls")
        msg = result["message"]
        self.assertEqual(msg["reasoning_content"], "plan")
        call = msg["tool_calls"][0]
        self.assertEqual(
            json.loads(call["function"]["arguments"]),
            {"filePath": "note.txt", "offset": 2},
        )
        self.model.output = "orchid"
        body = dict(
            REQUEST,
            messages=[
                *REQUEST["messages"],
                msg,
                {"role": "tool", "tool_call_id": call["id"], "content": "orchid"},
            ],
        )
        self.assertEqual(self.client.post(URL, json=body).status_code, 200)
        self.assertIn("orchid", self.model.prompt)
        self.assertIn("filePath", self.model.prompt)

    def test_opencode_build_tools(self):
        for name, args in [
            ("edit", {"path": "note.txt", "oldString": "a", "newString": "b"}),
            ("glob", {"pattern": "*.md"}),
            ("grep", {"pattern": "setup"}),
            ("shell", {"command": "pwd"}),
        ]:
            tool = {
                "type": "function",
                "function": {"name": name, "parameters": {"type": "object"}},
            }
            self.model.output = (
                "<tool_call>"
                + json.dumps({"name": name, "arguments": args})
                + "</tool_call>"
            )
            response = self.client.post(
                URL,
                json=dict(
                    REQUEST,
                    tools=[TOOL, tool],
                    tool_choice={"type": "function", "function": {"name": name}},
                ),
            )
            choice = response.json["choices"][0]
            self.assertEqual(choice["finish_reason"], "tool_calls")
            call = choice["message"]["tool_calls"][0]["function"]
            self.assertEqual(call["name"], name)
            self.assertEqual(json.loads(call["arguments"]), args)

    def test_stream_tools(self):
        self.model.output = "✓" + XML + JSON_CALL
        response = self.client.post(URL, json=dict(REQUEST, stream=True))
        chunks = response.data.decode().splitlines()
        self.assertIn("data: [DONE]", chunks)
        events = [json.loads(line[6:]) for line in chunks if line.startswith("data: {")]
        self.assertTrue(any("prompt_progress" in ev for ev in events))
        choices = [ev["choices"][0] for ev in events if ev["choices"]]
        calls = [
            c["delta"]["tool_calls"][0] for c in choices if "tool_calls" in c["delta"]
        ]
        self.assertEqual([c["index"] for c in calls], [0, 1])
        self.assertNotEqual(calls[0]["id"], calls[1]["id"])
        self.assertEqual(choices[-1]["finish_reason"], "tool_calls")
        self.assertEqual("".join(c["delta"].get("content", "") for c in choices), "✓")

    def test_none_unknown_and_stop(self):
        self.model.output = XML
        result = self.client.post(URL, json=dict(REQUEST, tool_choice="none")).json
        self.assertNotIn("tool_calls", result["choices"][0]["message"])
        self.model.output = XML.replace("function=read", "function=other")
        self.assertNotIn(
            "tool_calls",
            self.client.post(URL, json=REQUEST).json["choices"][0]["message"],
        )
        self.model.output = "hello STOP rest"
        result = self.client.post(URL, json=dict(REQUEST, stop=["STOP"])).json
        self.assertEqual(result["choices"][0]["message"]["content"], "hello ")

    def test_cancel_and_disconnect(self):
        response = self.client.post(
            URL, json=dict(REQUEST, stream=True), buffered=False
        )
        client = self.app.test_client()
        self.assertEqual(
            client.post("/v1/cancel", json={"model": "other"}).json["cancelled"], []
        )
        self.assertEqual(
            client.post("/v1/cancel", json={}).json["cancelled"], ["local"]
        )
        self.assertIn(b"cancelled", response.data)
        response.close()
        response = self.client.post(
            URL, json=dict(REQUEST, stream=True), buffered=False
        )
        response.close()
        self.assertIsNone(client.get("/health").json["active_request"])
        self.assertEqual(client.post(URL, json=REQUEST).status_code, 200)

    def test_invalid_input(self):
        for body in [
            dict(
                REQUEST, tool_choice={"type": "function", "function": {"name": "other"}}
            ),
            dict(REQUEST, top_p=2),
            dict(REQUEST, messages=[]),
        ]:
            self.assertEqual(self.client.post(URL, json=body).status_code, 400)
        self.assertEqual(
            self.client.post(URL, json=dict(REQUEST, model="missing")).status_code, 404
        )

    def test_cache_lru_disk_and_copy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = PrefixCache(root, slots=2)
            for ids in [[1, 2], [2, 3], [2, 3, 4]]:
                cache.save(ids, [{"state": np.ones(3), "k": [np.ones(2)]}])
            self.assertEqual(len(list(root.glob("*.npz"))), 2)
            fresh = PrefixCache(root, slots=2)
            state = [{}]
            self.assertEqual(fresh.restore([2, 3, 4, 5], state), 2)
            state[0]["state"][0] = 8
            fresh.restore([2, 3, 4, 5], state)
            self.assertEqual(state[0]["state"][0], 1)
            self.assertEqual(fresh.restore([1, 2], [{}]), 0)

    @unittest.skipUnless((ROOT / "build" / "qwen.gguf").exists(), "optional Qwen3.5")
    def test_mtp_cache_with_tool_history(self):
        self.check_tool_cache({})

    @unittest.skipUnless(
        sys.platform == "darwin"
        and LIB.exists()
        and (ROOT / "build" / "qwen.gguf").exists(),
        "Metal Qwen fixture required",
    )
    def test_metal_cache_with_tool_history(self):
        self.check_tool_cache({"device": "metal", "mtp": "off"})

    def check_tool_cache(self, options):
        path = ROOT / "build" / "qwen.gguf"
        with tempfile.TemporaryDirectory() as temp:
            api = create_app(
                None,
                "qwen",
                2048,
                paths=catalog(path, []),
                directory=Path(temp),
                options=options,
            )
            client = api.test_client()
            self.assertIsNone(client.get("/health").json["model"])
            self.assertEqual(
                client.post("/v1/load", json={"model": "qwen"}).status_code, 200
            )
            if client.get("/health").json["device"] != "numpy":
                self.assertTrue(client.post("/v1/mlx/verify").json["ok"])
            body = {
                "model": "hearth-mlx/qwen",
                "tools": [TOOL],
                "messages": [
                    {"role": "user", "content": "Use the read tool to open README.md."}
                ],
                "max_tokens": 65,
            }
            first = client.post(URL, json=body).json["choices"][0]
            self.assertEqual(first["finish_reason"], "tool_calls")
            call = first["message"]["tool_calls"][0]
            self.assertEqual(call["function"]["name"], "read")
            self.assertEqual(
                json.loads(call["function"]["arguments"])["filePath"], "README.md"
            )
            client.post("/v1/unload", json={})
            body["messages"].extend(
                [
                    first["message"],
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": "The project is Hearth.",
                    },
                ]
            )
            body["max_tokens"] = 5
            result = client.post(URL, json=body).json
            self.assertGreater(
                result["usage"]["prompt_tokens_details"]["cached_tokens"], 0
            )

    def test_catalog_delete_is_authenticated_and_model_specific(self):
        import secrets

        from service import gguf_management

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            files = [root / f"sample-{i:05}-of-00002.gguf" for i in (1, 2)]
            keep = root / "keep.gguf"
            for path in [*files, keep]:
                path.write_bytes(b"test")
            key = secrets.token_bytes(32)
            client = create_app(
                self.model, "keep", 8192, paths=catalog(None, [root]), delete_key=key
            ).test_client()
            models = client.get("/v1/models").json["data"]
            entry = next(m for m in models if m["id"] == "sample")
            self.assertEqual(entry["part_count"], 2)

            def remove(name, sign_as):
                proof = gguf_management.signature(
                    key, entry["delete_challenge"], sign_as
                )
                return client.post(
                    "/v1/delete",
                    json={"model": name},
                    headers={"X-Hearth-Delete": proof},
                )

            self.assertEqual(
                client.post("/v1/delete", json={"model": "sample"}).status_code, 403
            )
            self.assertEqual(remove("sample", "keep").status_code, 403)
            self.assertEqual(remove("../sample", "../sample").status_code, 409)
            self.assertEqual(remove("keep", "keep").status_code, 409)
            self.assertTrue(all(p.exists() for p in files))
            self.assertEqual(remove("sample", "sample").json["part_count"], 2)
            self.assertFalse(any(p.exists() for p in files))
            self.assertTrue(keep.exists())
            self.assertEqual(
                [m["id"] for m in client.get("/v1/models").json["data"]], ["keep"]
            )

    def test_inventory_refreshes_newly_downloaded_gguf(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            client = create_app(
                None, "", 8192, paths={}, roots=[root]
            ).test_client()
            self.assertEqual(client.get("/v1/models").json["data"], [])
            added = root / "owner" / "repo" / "fresh-Q4_K_M.gguf"
            added.parent.mkdir(parents=True)
            added.write_bytes(b"GGUF")
            self.assertEqual(
                [m["id"] for m in client.get("/v1/models").json["data"]],
                ["fresh-Q4_K_M"],
            )

    def test_seed_and_penalty(self):
        body = {"temperature": 1, "seed": 42, "top_k": 2, "top_p": 0.99}
        a, b = Sampler(body, []), Sampler(body, [])
        self.assertEqual(
            [a.choose(np.ones(3)) for _ in range(20)],
            [b.choose(np.ones(3)) for _ in range(20)],
        )
        self.assertEqual(
            Sampler({"presence_penalty": 2}, [1]).choose(np.array([1.0, 2.0])), 0
        )

    @unittest.skipUnless(
        (ROOT / "build" / "stories.gguf").exists(), "optional TinyStories"
    )
    def test_cache_and_lifecycle(self):
        path = ROOT / "build" / "stories.gguf"
        with tempfile.TemporaryDirectory() as temp:
            client = create_app(
                Model(path),
                "stories",
                512,
                paths=catalog(path, []),
                directory=Path(temp),
            ).test_client()
            body = {"prompt": "Once upon a time", "max_tokens": 12, "ngram": 2}
            first = client.post("/v1/completions", json=body).json
            self.assertEqual(
                client.post("/v1/unload", json={}).json["unloaded"], ["stories"]
            )
            self.assertEqual(
                client.post(
                    "/v1/load", json={"model_name": "llamacpp/stories", "n_ctx": 256}
                ).json["loaded_context_length"],
                256,
            )
            second = client.post("/v1/completions", json=body).json
            self.assertGreater(
                second["usage"]["prompt_tokens_details"]["cached_tokens"], 0
            )
            self.assertEqual(first["choices"], second["choices"])
            cancel = threading.Event()
            cancel.set()
            with self.assertRaises(InterruptedError):
                list(Model(path).generate([1, 2], 3, {}, cancel=cancel))


if __name__ == "__main__":
    unittest.main()
