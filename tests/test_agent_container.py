"""Regressions for isolated agent container recovery."""
import tempfile
import http.client
import socket
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

from hearth.agents import agent_container
from hearth.agents.agent_container import ContainerOpenCode, _ModelProxy
from tools import test_credentials


class AgentContainerTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.client = ContainerOpenCode(Path(self.tempdir.name) / 'runtime')

    def test_lowercase_docker_missing_object_is_reported_as_missing_container(self):
        with patch.object(self.client, '_make_proxy'), patch.object(
            self.client, '_docker', side_effect=RuntimeError(
                'Docker agent runtime failed: error: no such object: hearth-agent-fixture')):
            with self.assertRaisesRegex(RuntimeError, 'isolated agent container is missing'):
                self.client._endpoint('hearth-agent-fixture', {'model_proxy': {}})

    def test_other_docker_inspect_errors_are_preserved(self):
        with patch.object(self.client, '_make_proxy'), patch.object(
            self.client, '_docker', side_effect=RuntimeError('Docker daemon is unavailable')):
            with self.assertRaisesRegex(RuntimeError, 'Docker daemon is unavailable'):
                self.client._endpoint('hearth-agent-fixture', {'model_proxy': {}})

    def test_new_container_uses_assignment_thinking_choice(self):
        job = {'id': 'c'*32, 'owner': 'fixture', 'title': 'Check', 'enable_thinking': False,
               'model': {'providerID': 'lmstudio', 'id': 'fixture-model'}}
        provider = {'options': {}, 'models': {'fixture-model': {'limit': {'context': 16384}}}}
        proxy = Mock(info={'socket_path': '/fixture/model.sock'})
        with patch.object(self.client, '_ensure_image'), \
             patch.object(self.client, '_host_provider', return_value=({'enable_thinking': True}, provider, {'token': 'test-token'})), \
             patch('hearth.agents.agent_container.agent_store.get_runtime', return_value=None), \
             patch.object(self.client, '_make_proxy', return_value=proxy), \
             patch.object(self.client, '_write_runtime'), \
             patch.object(self.client, '_start_container',
                          side_effect=lambda name, info, *args: info.update(port=4096)) as start, \
             patch('hearth.agents.agent_container._EndpointOpenCode') as endpoint, \
             patch.object(self.client, '_sync_to_container'):
            endpoint.return_value.call.return_value = {'data': {'id': 'new-session'}}
            self.client.create(job)
        config = start.call_args.args[1]['opencode_config']
        self.assertFalse(config['provider']['lmstudio']['options']['extraBody']['chat_template_kwargs']['enable_thinking'])
        self.assertFalse(config['provider']['lmstudio']['options']['extraBody']['enable_thinking'])

    def test_host_provider_normalizes_object_timeout_to_integer_ms(self):
        host_cfg = {
            'provider': {
                'hearth_npu': {
                    'npm': '@ai-sdk/openai-compatible',
                    'name': 'Hearth-NPU',
                    'options': {
                        'baseURL': 'https://127.0.0.1:8450/v1',
                        'apiKey': '<test-key>',
                        'timeout': {'headers': 900000, 'chunk': 900000},
                    },
                    'models': {
                        'hearth-npu/Qwen4-35B-A3B-NPU2': {
                            'name': 'Qwen4-35B-A3B-NPU2 - Hearth-NPU',
                            'limit': {'context': 100000, 'output': 8192},
                        },
                    },
                },
            },
        }
        with patch('hearth.agents.agent_container.parse_jsonc', return_value=host_cfg):
            _cfg, provider, _proxy = self.client._host_provider(
                'hearth_npu', 'hearth-npu/Qwen4-35B-A3B-NPU2',
                Path(self.tempdir.name) / 'model.sock', 'Test agent',
            )
        self.assertEqual(provider['options']['timeout'], 900000)
        self.assertTrue(provider['models']['hearth-npu/Qwen4-35B-A3B-NPU2']['capabilities']['tools'])

    def test_opencode_skills_are_mounted_before_service_start(self):
        task_dir = Path(self.tempdir.name) / 'task'
        task_dir.mkdir()
        (task_dir / 'opencode-skills').mkdir()
        info = {'task_id': 'a' * 32, 'password': test_credentials.fixture("test_password"),
                'opencode_config': {}}
        self.client._docker = Mock(side_effect=['', '127.0.0.1:43123'])
        with patch('hearth.agents.agent_container.requests.get', return_value=Mock(ok=True)), \
             patch.object(self.client, '_write_runtime'):
            self.client._start_container('hearth-agent-fixture', info, task_dir)
        run_args = self.client._docker.call_args_list[0].args
        self.assertIn(
            f'type=bind,src={task_dir / "opencode-skills"},dst=/home/node/.config/opencode/skills,readonly',
            run_args,
        )

    def test_resume_replaces_session_with_stale_thinking_setting(self):
        job = {'id': 'c'*32, 'model': {'providerID': 'lmstudio', 'id': 'fixture'},
               'enable_thinking': False, 'session_id': 'hearth-agent-'+'c'*24+'::old'}
        info = {'tool_policy_version': 'native-tools-v1', 'opencode_config': {'provider': {
            'lmstudio': {'options': {'extraBody': {'chat_template_kwargs': {'enable_thinking': True}}}}}}}
        with patch.object(self.client, '_read_runtime', return_value=info), \
             patch.object(self.client, 'create', return_value='fresh') as create, \
             patch.object(self.client, 'snapshot') as snapshot:
            self.assertEqual(self.client.resume(job), 'fresh')
        create.assert_called_once_with(job)
        snapshot.assert_not_called()

    def test_resume_refreshes_lmstudio_session_missing_native_thinking_flag(self):
        job = {'id': 'c'*32, 'model': {'providerID': 'lmstudio', 'id': 'fixture'},
               'enable_thinking': True, 'session_id': 'hearth-agent-'+'c'*24+'::old'}
        info = {'tool_policy_version': 'native-tools-v1', 'opencode_config': {'provider': {
            'lmstudio': {'options': {'extraBody': {'chat_template_kwargs': {'enable_thinking': True}}}}}}}
        with patch.object(self.client, '_read_runtime', return_value=info), \
             patch.object(self.client, 'create', return_value='fresh') as create:
            self.assertEqual(self.client.resume(job), 'fresh')
        create.assert_called_once_with(job)

    def test_resume_refreshes_session_with_object_timeout(self):
        job = {'id': 'c'*32, 'model': {'providerID': 'hearth_npu', 'id': 'hearth-npu/Qwen4-35B-A3B-NPU2'},
               'enable_thinking': True, 'session_id': 'hearth-agent-'+'c'*24+'::old'}
        info = {
            'tool_policy_version': agent_container.TOOL_POLICY_VERSION,
            'model_proxy': {
                'agent_prompt_version': agent_container.AGENT_PROMPT_VERSION,
            },
            'opencode_config': {'provider': {
                'hearth_npu': {'options': {
                    'timeout': {'headers': 900000, 'chunk': 900000},
                    'extraBody': {'enable_thinking': True, 'chat_template_kwargs': {'enable_thinking': True}},
                }},
            }},
        }
        with patch.object(self.client, '_read_runtime', return_value=info), \
             patch('hearth.agents.agent_container.agent_store.get_project_archive', return_value=None), \
             patch('hearth.agents.agent_container.agent_store.get_research_credentials', return_value={}), \
             patch.object(self.client, '_skill_bundle', return_value=[]), \
             patch.object(self.client, 'create', return_value='fresh') as create:
            info['model_proxy']['skill_bundle_hash'] = agent_container.hashlib.sha256(b'[]').hexdigest()
            info['model_proxy']['research_providers_hash'] = agent_container.hashlib.sha256(b'[]').hexdigest()
            info['model_proxy']['research_credentials_hash'] = agent_container.hashlib.sha256(b'{}').hexdigest()
            self.assertEqual(self.client.resume(job), 'fresh')
        create.assert_called_once_with(job)

    def test_resume_updates_agent_name_header_for_live_logs(self):
        name = 'hearth-agent-' + 'c' * 24
        session_id = f'{name}::old'
        job = {'id': 'c'*32, 'owner': 'fixture', 'assignee': 'Research analyst',
               'model': {'providerID': 'hearth_npu', 'id': 'hearth-npu/Qwen4-35B-A3B-NPU2'},
               'enable_thinking': True, 'session_id': session_id}
        info = {
            'tool_policy_version': agent_container.TOOL_POLICY_VERSION,
            'model_proxy': {
                'agent_prompt_version': agent_container.AGENT_PROMPT_VERSION,
                'skill_bundle_hash': agent_container.hashlib.sha256(b'[]').hexdigest(),
                'research_providers_hash': agent_container.hashlib.sha256(b'[]').hexdigest(),
                'research_credentials_hash': agent_container.hashlib.sha256(b'{}').hexdigest(),
                'headers': {'X-Hearth-Agent-Name': 'Chat task agent'},
            },
            'opencode_config': {'provider': {
                'hearth_npu': {'options': {
                    'timeout': 900000,
                    'extraBody': {'enable_thinking': True, 'chat_template_kwargs': {'enable_thinking': True}},
                }},
            }},
        }
        live_proxy = Mock(info={'headers': {'X-Hearth-Agent-Name': 'Chat task agent'}})
        self.client._proxies[name] = live_proxy
        with patch.object(self.client, '_read_runtime', return_value=info), \
             patch('hearth.agents.agent_container.agent_store.get_project_archive', return_value=None), \
             patch('hearth.agents.agent_container.agent_store.get_research_credentials', return_value={}), \
             patch.object(self.client, '_skill_bundle', return_value=[]), \
             patch.object(self.client, '_write_runtime') as write_runtime, \
             patch.object(self.client, 'snapshot'), \
             patch.object(self.client, '_sync_to_container'):
            self.assertEqual(self.client.resume(job), session_id)
        self.assertEqual(info['model_proxy']['headers']['X-Hearth-Agent-Name'], 'Research analyst')
        self.assertEqual(live_proxy.info['headers']['X-Hearth-Agent-Name'], 'Research analyst')
        write_runtime.assert_called_once_with(name, info)

    def test_relay_forwards_small_sse_tool_deltas_before_upstream_finishes(self):
        release = threading.Event()
        progressed = threading.Event()
        line = b'data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"read","arguments":"{}"}}]}}]}\r\n'

        class Upstream(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *_args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Connection', 'close')
                self.end_headers()
                self.wfile.write(line+b'\n')
                self.wfile.flush()
                release.wait(5)
                self.wfile.write(b'data: [DONE]\n\n')
                self.close_connection = True

        upstream = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
        thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        thread.start()
        relay = _ModelProxy({'socket_path': str(Path(self.tempdir.name)/'model.sock'),
                             'token': 'fixture', 'task_id': 'task-fixture',
                             'base_url': f'http://127.0.0.1:{upstream.server_port}/v1'})
        connection = http.client.HTTPConnection('localhost', timeout=2)
        try:
            with patch('hearth.agents.agent_container.live_requests.start', return_value=1) as start, \
                 patch('hearth.agents.agent_container.live_requests.update', side_effect=lambda *args, **kwargs: progressed.set()), \
                 patch('hearth.agents.agent_container.live_requests.finish'):
                relay.start()
                connection.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                connection.sock.settimeout(2)
                connection.sock.connect(relay.info['socket_path'])
                connection.request('POST', '/v1/chat/completions', body='{"stream":true}',
                                   headers={'Authorization': 'Bearer fixture', 'Content-Type': 'application/json'})
                response = connection.getresponse()
                self.assertEqual(response.readline(), line)
                self.assertEqual(response.readline(), b'\n')
                self.assertTrue(progressed.wait(1), 'Tool argument deltas must count as model progress')
                self.assertEqual(start.call_args.kwargs['task_id'], 'task-fixture')
                release.set()
                response.read()
        finally:
            release.set()
            connection.close()
            relay.close()
            upstream.shutdown()
            upstream.server_close()
            thread.join(2)

    def test_interrupt_closes_only_its_active_agent_model_stream(self):
        started = threading.Event()
        closed = threading.Event()
        response = Mock(status_code=200, ok=True, headers={'Content-Type': 'text/event-stream'})

        def chunks(_size):
            started.set()
            closed.wait(2)
            if False:
                yield b''

        response.iter_content.side_effect = chunks
        response.close.side_effect = closed.set
        name = 'hearth-agent-fixture'
        relay = _ModelProxy({'socket_path': str(Path(self.tempdir.name)/'interrupt.sock'),
                             'token': 'fixture', 'task_id': 'task-fixture', 'provider_id': 'lmstudio',
                             'base_url': 'http://127.0.0.1:1234/v1'})
        connection = http.client.HTTPConnection('localhost', timeout=2)
        try:
            with patch('hearth.agents.agent_container.requests.request', return_value=response), \
                 patch('hearth.agents.agent_container.live_requests.start', return_value=1), \
                 patch('hearth.agents.agent_container.live_requests.finish'), \
                 patch.object(self.client, '_split', return_value=(name, 'session', {})), \
                 patch.object(self.client, '_endpoint') as endpoint:
                relay.start()
                self.client._proxies[name] = relay
                connection.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                connection.sock.settimeout(2)
                connection.sock.connect(relay.info['socket_path'])
                connection.request('POST', '/v1/chat/completions', body='{"stream":true}',
                                   headers={'Authorization': 'Bearer fixture', 'Content-Type': 'application/json'})
                self.assertEqual(connection.getresponse().status, 200)
                self.assertTrue(started.wait(1))
                self.client.interrupt(name + '::session')
                endpoint.return_value.interrupt.assert_called_once_with('session')
                self.assertTrue(closed.wait(1), 'Interrupt must close the active upstream response')
        finally:
            connection.close()
            relay.close()


if __name__ == '__main__':
    unittest.main()


class OpenCodeAuthFallbackTests(unittest.TestCase):
    def setUp(self):
        agent_container._opencode_auth_cache.update(plan=None, loaded_at=0.0, key=None)

    def test_invalid_cli_credential_is_rejected_for_agent_relay(self):
        exported = [{'integrationID': 'opencode-go', 'active': True,
                     'value': {'type': 'key', 'key': 'stale-cli-key'}}]
        with patch.object(agent_container.subprocess, 'run',
                          return_value=Mock(stdout=__import__('json').dumps(exported))), \
             patch.object(agent_container.requests, 'get', return_value=Mock(status_code=401)):
            self.assertIsNone(agent_container._saved_opencode_auth_key('go'))
