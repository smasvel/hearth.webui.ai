"""Trace persistence must commit writes and release database connections."""
from pathlib import Path
from hearth.storage import database
import tempfile
import time
import unittest
from unittest.mock import patch

from hearth.core import live_requests


class TraceStorageTests(unittest.TestCase):
    def setUp(self):
        self.scope = database.temporary_schema()
        self.scope.__enter__()
        self.addCleanup(self.scope.__exit__, None, None, None)
        self.connections = []
        original_connect = database.connect

        def connect(*args, **kwargs):
            conn = original_connect(*args, **kwargs)
            self.connections.append(conn)
            return conn

        for patcher in (patch.object(live_requests, '_recent', []),
                        patch.object(database, 'connect', side_effect=connect)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def assert_connections_closed(self):
        self.assertTrue(self.connections)
        self.assertTrue(all(conn.closed for conn in self.connections))

    def test_initialize_and_persist_survive_reopen(self):
        self.assertEqual(live_requests._init_trace_store(), 1)
        now = time.monotonic()
        live_requests._persist_finished({'id': 7, 'started': now - 2,
            'updated': now, 'finished_at': time.time(), 'response_content': 'saved'})
        self.assertEqual(live_requests._init_trace_store(), 8)
        self.assertEqual(live_requests._recent[-1]['response_content'], 'saved')
        self.assert_connections_closed()

    def test_unfinished_trace_is_recovered_as_interrupted(self):
        live_requests._init_trace_store()
        live_requests._persist_started({
            "id": 7, "status": "streaming", "started_at": time.time() - 2,
            "request_content": "saved request", "tokens": 0,
        })
        self.assertEqual(live_requests._init_trace_store(), 8)
        self.assertEqual(live_requests._recent, [])
        self.assertEqual(live_requests._init_trace_store(recover_interrupted=True), 8)
        entry = live_requests._recent[-1]
        self.assertEqual(entry["status"], "error")
        self.assertIn("restarted", entry["error_detail"])
        self.assertEqual(entry["request_content"], "saved request")
        self.assertIsNotNone(entry["finished_at"])
        self.assert_connections_closed()

    def test_reset_preserves_active_checkpoint_and_removes_finished_trace(self):
        live_requests._init_trace_store()
        now = time.monotonic()
        live_requests._persist_finished({
            "id": 6, "started": now, "updated": now, "finished_at": time.time(),
        })
        live_requests._persist_started({
            "id": 7, "status": "streaming", "started_at": time.time(),
        })
        with patch.object(live_requests, "_active", {7: {"id": 7}}):
            live_requests.clear_all()

        self.assertEqual(live_requests._init_trace_store(recover_interrupted=True), 8)
        self.assertEqual([row["id"] for row in live_requests._recent], [7])
        self.assert_connections_closed()

    def test_failed_persistence_closes_connection(self):
        live_requests._init_trace_store()
        now = time.monotonic()
        live_requests._persist_finished({'id': 2, 'started': now,
            'updated': now, 'finished_at': time.time(), 'invalid': object()})
        self.assert_connections_closed()
        self.assertEqual(live_requests._init_trace_store(), 1)

    def test_failed_initialization_closes_connection(self):
        with self.assertRaises(database.Error):
            with patch.object(live_requests, '_RECENT_MAX', object()):
                live_requests._init_trace_store()
        self.assert_connections_closed()


class LiveLogsKillAndFreeTests(unittest.TestCase):
    def setUp(self):
        import app as hearth_app
        self.app_mod = hearth_app
        self.scope = database.temporary_schema()
        self.scope.__enter__()
        self.addCleanup(self.scope.__exit__, None, None, None)
        for patcher in (
            patch.object(live_requests, '_active', {}),
            patch.object(live_requests, '_cancel_events', {}),
            patch.object(live_requests, '_cancelled_ids', {}),
            patch.object(live_requests, '_recent', []),
            patch.object(
                self.app_mod.users_store,
                'get_user_by_id',
                side_effect=lambda uid: {'id': uid, 'username': 'admin', 'role': 'admin'},
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        live_requests._init_trace_store()
        self.client = self.app_mod.app.test_client()
        with self.client.session_transaction() as sess:
            sess.update(
                logged_in=True,
                user_id="admin-1",
                username="admin",
                role="admin",
                login_csrf_token="test-csrf",
                last_activity=time.time(),
            )
        self.csrf_headers = {"X-CSRF-Token": "test-csrf"}

    def test_admin_snapshot_exposes_kill_and_free_for_all_backends(self):
        npu_id = live_requests.start(
            source="opencode", backend="hearth_npu", model="hearth-npu/Qwen4-35B-A3B-NPU2", is_npu=True,
        )
        zen_id = live_requests.start(
            source="webui-chat", backend="opencode", model="opencode/minimax-m2.5", owner_id="other-user",
        )
        done_id = live_requests.start(
            source="opencode", backend="lmstudio", model="qwen3.5-35b-a3b",
        )
        live_requests.finish(done_id, status="done", total_tokens=42)

        resp = self.client.get("/api/metrics/live")
        self.assertEqual(resp.status_code, 200)
        by_id = {row["id"]: row for row in resp.get_json()["rows"]}

        self.assertTrue(by_id[npu_id]["can_cancel"])
        self.assertTrue(by_id[npu_id]["can_free_model"])
        self.assertTrue(by_id[zen_id]["can_cancel"])
        self.assertFalse(by_id[zen_id]["can_free_model"])
        self.assertFalse(by_id[done_id]["can_cancel"])
        self.assertTrue(by_id[done_id]["can_free_model"])

    def test_kill_shim_request_marks_cancelled_and_signals_internal_shim_routes(self):
        req_id = live_requests.start(
            source="opencode", backend="hearth_npu", model="hearth-npu/Qwen4-35B-A3B-NPU2", is_npu=True,
        )
        with patch.object(self.app_mod.hearth_npu, "cancel_active", return_value=True) as mock_cancel:
            resp = self.client.post(
                f"/api/metrics/live/{req_id}/cancel",
                json={"free_model": False},
                headers=self.csrf_headers,
            )
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.get_json()["cancelled"])
        mock_cancel.assert_called_once_with("hearth-npu/Qwen4-35B-A3B-NPU2")

        entry = live_requests.get_entry(req_id)
        self.assertEqual(entry["status"], "cancelled")
        self.assertTrue(live_requests.is_cancelled(req_id))

        shim_client = self.app_mod.app.test_client()
        upd = shim_client.post(
            "/api/internal/live/update",
            json={"id": req_id, "delta_chars": 4, "delta_content": "test"},
            environ_base={"REMOTE_ADDR": "127.0.0.1"},
        )
        self.assertEqual(upd.status_code, 200)
        self.assertTrue(upd.get_json()["cancelled"])

        chk = shim_client.get(
            f"/api/internal/live/cancelled/{req_id}",
            environ_base={"REMOTE_ADDR": "127.0.0.1"},
        )
        self.assertEqual(chk.status_code, 200)
        self.assertTrue(chk.get_json()["cancelled"])

    def test_kill_and_free_model_cancels_and_unloads(self):
        req_id = live_requests.start(
            source="opencode", backend="hearth_npu", model="hearth-npu/Qwen4-35B-A3B-NPU2", is_npu=True,
        )
        with patch.object(self.app_mod.hearth_npu, "cancel_active", return_value=True) as mock_cancel, \
             patch.object(self.app_mod.hearth_npu, "unload_model") as mock_unload:
            resp = self.client.post(
                f"/api/metrics/live/{req_id}/cancel",
                json={"free_model": True},
                headers=self.csrf_headers,
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["ok"])
        self.assertTrue(data["cancelled"])
        self.assertTrue(data["freed"])
        mock_cancel.assert_called_once_with("hearth-npu/Qwen4-35B-A3B-NPU2")
        mock_unload.assert_called_once_with("hearth-npu/Qwen4-35B-A3B-NPU2")

    def test_free_model_dispatches_across_all_local_backends_and_rejects_remote(self):
        cases = [
            ("hearth_npu", "hearth-npu/Qwen4-35B-A3B-NPU2", self.app_mod.hearth_npu, "hearth-npu/Qwen4-35B-A3B-NPU2"),
            ("lmstudio", "qwen3.5-35b-a3b", self.app_mod.lms, "qwen3.5-35b-a3b"),
            ("lemonade", "Qwen3-Coder-Next-GGUF", self.app_mod.lemonade, "Qwen3-Coder-Next-GGUF"),
            ("fastflowlm", "flm/qwen3:4b", self.app_mod.fastflowlm, "flm/qwen3:4b"),
            ("llamacpp", "llamacpp/qwen3", self.app_mod.llamacpp, "llamacpp/qwen3"),
            ("kobold", "kobold/qwen3", self.app_mod.kobold, "kobold/qwen3"),
            ("vllm", "vllm/qwen3", self.app_mod.vllm, "vllm/qwen3"),
            ("q38rocm", "q38rocm/qwen3.8", self.app_mod.q38rocm, "q38rocm/qwen3.8"),
        ]
        for backend, model, client_mod, expected_arg in cases:
            req_id = live_requests.start(source="opencode", backend=backend, model=model)
            live_requests.finish(req_id, status="done", total_tokens=10)
            with patch.object(client_mod, "unload_model") as mock_unload:
                resp = self.client.post(
                    f"/api/metrics/live/{req_id}/free-model",
                    json={},
                    headers=self.csrf_headers,
                )
            self.assertEqual(resp.status_code, 200, msg=f"Failed for backend={backend}: {resp.get_data(as_text=True)}")
            self.assertTrue(resp.get_json()["freed"])
            mock_unload.assert_called_once_with(expected_arg)

        zen_id = live_requests.start(source="webui-chat", backend="opencode", model="opencode/minimax-m2.5")
        live_requests.finish(zen_id, status="done", total_tokens=5)
        resp = self.client.post(
            f"/api/metrics/live/{zen_id}/free-model",
            json={},
            headers=self.csrf_headers,
        )
        self.assertEqual(resp.status_code, 409)

    def test_cancelable_lines_unblocks_waiting_backend_and_closes_active_response(self):
        import threading
        from unittest.mock import Mock
        from hearth.core import chat_jobs

        cancel = threading.Event()
        fake_resp = Mock()
        fake_resp.raw = None
        entered = threading.Event()
        release = threading.Event()
        on_cancel_called = threading.Event()

        def slow_waiting_backend():
            chat_jobs.register_active_response(fake_resp)
            entered.set()
            # Simulate a backend blocked indefinitely in prompt prefill before token 1.
            release.wait(timeout=10.0)
            yield "data: should-never-arrive"

        def trigger_cancel():
            entered.wait(timeout=2.0)
            cancel.set()

        t = threading.Thread(target=trigger_cancel, daemon=True)
        t.start()
        t0 = time.monotonic()
        collected = list(chat_jobs.cancelable_lines(
            slow_waiting_backend(),
            cancel,
            on_cancel=on_cancel_called.set,
        ))
        elapsed = time.monotonic() - t0
        release.set()
        t.join(timeout=2.0)

        self.assertEqual(collected, [])
        self.assertLess(elapsed, 1.5)
        self.assertTrue(on_cancel_called.is_set())
        fake_resp.close.assert_called()

    def test_conversation_stop_triggers_chat_job_cancel_hooks_for_hearth_npu(self):
        from unittest.mock import Mock
        from hearth.core import chat_jobs

        job = chat_jobs.ChatJob("admin-1", "conv-stop-1", "hearth-npu/Qwen4-35B-A3B-NPU2", "hi", 0)
        abort_hook = Mock()
        job.add_cancel_hook(abort_hook)
        with patch.object(self.app_mod.chat_store, "get_conversation", return_value={"id": "conv-stop-1"}), \
             patch.object(chat_jobs.registry, "get", return_value=job):
            resp = self.client.post(
                "/api/conversations/conv-stop-1/generation/stop",
                headers=self.csrf_headers,
            )
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(job.cancel.is_set())
        abort_hook.assert_called_once()


if __name__ == '__main__':
    unittest.main()
