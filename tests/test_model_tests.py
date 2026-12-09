import contextlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

import app
from hearth.models import model_tests
from hearth.models import model_test_profiles as profiles
from tools.test_flm_model import Cancelled, Paused, decode, run_suite


TARGET = {'backend': 'fastflowlm', 'id': 'flm/qwen3-it:4b'}


def result(name, passed):
    return {'name': name, 'stream': False, 'passed': passed, 'seconds': .1}


class PerformanceReportTests(unittest.TestCase):
    def test_rerun_replaces_prior_score_only_when_complete(self):
        def run(run_id, started, status, results):
            return {'id': run_id, 'started_at': started, 'status': status,
                    'targets': [TARGET], 'results': [dict(r, backend=TARGET['backend'],
                                                         model=TARGET['id']) for r in results]}
        old = run('old', 1, 'completed', [result('chat', True)])
        active = run('active', 2, 'running', [result('chat', False)])
        self.assertEqual(model_tests.performance_report([active, old])['rows'][0]['run_id'], 'old')
        active['status'] = 'completed'
        active['results'].append(dict(result('chat', True), backend=TARGET['backend'],
                                      model=TARGET['id'], attempt=2))
        active['results'].append(dict(result('other', False), backend=TARGET['backend'],
                                      model=TARGET['id'], attempt=2, rolled_back=True))
        row = model_tests.performance_report([active, old])['rows'][0]
        self.assertEqual((row['run_id'], row['total'], row['passed'], row['failed']),
                         ('active', 1, 1, 0))

    def test_recommendation_prioritizes_pass_rate_over_speed_and_token_use(self):
        def run(model, started, passed, failed, skipped, seconds, tokens):
            target = {'backend': 'lmstudio', 'id': model}
            results = []
            for index in range(passed):
                results.append({'backend': 'lmstudio', 'model': model, 'name': f'p{index}',
                                'passed': True, 'seconds': seconds,
                                'usage': {'completion_tokens': tokens}})
            for index in range(failed):
                results.append({'backend': 'lmstudio', 'model': model, 'name': f'f{index}',
                                'passed': False, 'seconds': seconds,
                                'usage': {'completion_tokens': tokens}})
            for index in range(skipped):
                results.append({'backend': 'lmstudio', 'model': model, 'name': f's{index}',
                                'passed': False, 'skipped': True})
            return {'id': model, 'started_at': started, 'status': 'completed',
                    'suite': 'all', 'targets': [target], 'results': results}

        report = model_tests.performance_report([
            run('accurate', 1, 100, 0, 20, 4, 80),
            run('fast-but-weak', 2, 70, 30, 0, .1, 1),
        ])
        self.assertEqual(report['recommended']['model'], 'accurate')
        accurate = next(row for row in report['rows'] if row['model'] == 'accurate')
        self.assertEqual(accurate['pass_rate'], 100)

    def test_narrow_suite_does_not_replace_comprehensive_report(self):
        common = {'backend': 'lmstudio', 'id': 'model'}
        def run(run_id, started, suite, name):
            return {'id': run_id, 'started_at': started, 'status': 'completed', 'suite': suite,
                    'targets': [common], 'results': [{'backend': 'lmstudio', 'model': 'model',
                    'name': name, 'passed': True}]}
        report = model_tests.performance_report([
            run('all', 1, 'all', 'chat'), run('core', 2, 'core', 'chat')])
        self.assertEqual(report['rows'][0]['run_id'], 'all')

    def test_configuration_diagnostics_do_not_change_model_recommendations(self):
        job = {'id': 'kobold-all', 'started_at': 1, 'status': 'completed', 'suite': 'all',
               'targets': [{'backend': 'kobold', 'id': 'model'}], 'results': [
                   {'backend': 'kobold', 'model': 'model', 'name': 'tool-call',
                    'passed': True, 'seconds': 1, 'usage': {'completion_tokens': 10}},
                   {'backend': 'kobold', 'model': 'model', 'name': 'opencode-agent-tool-capability',
                    'passed': False, 'diagnostic': True, 'seconds': 0},
               ]}
        row = model_tests.performance_report([job])['rows'][0]
        self.assertEqual((row['total'], row['passed'], row['failed'], row['pass_rate']),
                         (1, 1, 0, 100))

    def test_skipped_reasoning_checks_do_not_lower_reasoning_score(self):
        target = {'backend': 'lmstudio', 'id': 'reasoning-fixture'}
        report = model_tests.performance_report([{
            'id': 'complete', 'started_at': 1, 'status': 'completed', 'suite': 'complete',
            'targets': [target], 'results': [
                {'backend': 'lmstudio', 'model': target['id'], 'name': 'number-sequence', 'passed': True},
                {'backend': 'lmstudio', 'model': target['id'], 'name': 'logic-syllogism',
                 'passed': False, 'skipped': True},
            ],
        }])
        self.assertEqual(report['rows'][0]['reasoning_score'], 100)


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.directory = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.registry = model_tests.Registry(self.directory)
        self.values = {}
        self.stack.enter_context(patch.object(profiles, 'get', side_effect=lambda b, m: self.values.get((b, m))))
        self.stack.enter_context(patch.object(profiles, 'set_profile', side_effect=lambda b, m, v: self.values.__setitem__((b, m), v)))
        self.loads = []

    def run_job(self, outcomes, targets=None, repair=True):
        calls = []
        def suite(model, url, **kwargs):
            calls.append(kwargs)
            values = outcomes.pop(0)
            if isinstance(values, Exception):
                raise values
            for value in values:
                kwargs['on_result'](value)
            return values
        with patch.object(model_tests, 'run_suite', side_effect=suite):
            job = self.registry.start(targets or [TARGET], repair, self.loads.append,
                lambda t: ('http://local/v1/chat/completions', t['id'], {}), lambda t: 8192,
                background=False)
        return job, calls

    def test_queue_serial_reports_survive_restart(self):
        second = {'backend': 'lmstudio', 'id': 'other'}
        job, calls = self.run_job([[result('chat', True)], [result('chat', True)]], [TARGET, second])
        self.assertEqual(self.loads, [TARGET, second])
        self.assertEqual(job['status'], 'completed')
        self.assertEqual(len(job['results']), 2)
        self.assertEqual([call['backend'] for call in calls], ['fastflowlm', 'lmstudio'])
        restored = model_tests.Registry(self.directory).get(job['id'])
        self.assertEqual(restored, job)

    def test_registry_refreshes_live_jobs_written_by_another_process(self):
        job = {'id': 'b' * 32, 'status': 'running', 'owner_pid': os.getpid(),
               'started_at': time.time(), 'finished_at': None, 'results': []}
        Path(self.directory, job['id'] + '.json').write_text(json.dumps(job))
        other_process_view = model_tests.Registry(self.directory)
        self.assertEqual(other_process_view.get(job['id'])['status'], 'running')
        job.update(status='completed', finished_at=time.time())
        Path(self.directory, job['id'] + '.json').write_text(json.dumps(job))
        self.assertEqual(other_process_view.get(job['id'])['status'], 'completed')

    def test_verified_repair_reruns_passes_too_and_persists(self):
        job, calls = self.run_job([[result('chat', True), result('tools', False)],
                                  [result('chat', True), result('tools', True)]])
        self.assertEqual(self.values[(TARGET['backend'], TARGET['id'])], profiles.RECIPE)
        self.assertNotIn('only', calls[1])
        self.assertEqual(job['repairs'][0]['fixed'], 1)
        self.assertEqual(job['repairs'][0]['remaining'], 0)
        self.assertEqual([r['attempt'] for r in job['results']], [1, 1, 2, 2])

    def test_candidate_is_not_published_before_verification(self):
        count = []
        def suite(model, url, **kwargs):
            count.append(1)
            self.assertIsNone(self.values.get((TARGET['backend'], TARGET['id'])))
            if len(count) == 2:
                packet = kwargs['profile']({'model':model, 'tools':[{'function':{'name':'read'}}], 'messages':[]})
                self.assertIn('Tool contract', packet['messages'][0]['content'])
            item = result('tools', len(count) == 2)
            kwargs['on_result'](item)
            return [item]
        with patch.object(model_tests, 'run_suite', side_effect=suite):
            job = self.registry.start([TARGET], True, Mock(),
                lambda t: ('http://local', t['id'], {}), lambda t: 8192, background=False)
        self.assertEqual(job['repairs'][0]['fixed'], 1)
        self.assertEqual(self.values[(TARGET['backend'], TARGET['id'])], profiles.RECIPE)

    def test_repair_regression_rolls_back_and_marks_attempts(self):
        job, _ = self.run_job([[result('chat', True), result('tools', False)],
                               [result('chat', False), result('tools', True)]])
        self.assertIsNone(self.values[(TARGET['backend'], TARGET['id'])])
        self.assertTrue(all(r['rolled_back'] for r in job['results'] if r['attempt'] == 2))
        self.assertEqual(job['repairs'][0]['fixed'], 0)

    def test_no_improvement_rolls_back(self):
        job, _ = self.run_job([[result('tools', False)], [result('tools', False)]])
        self.assertIsNone(self.values[(TARGET['backend'], TARGET['id'])])
        self.assertIn('rolled back', job['repairs'][0]['outcome'])

    def test_blocked_workflow_steps_do_not_count_as_repair_failures(self):
        blocked = {**result('dependent', False), 'skipped': True, 'blocked_by': 'root'}
        job, calls = self.run_job(
            [[result('root', False), blocked], [result('root', True), blocked.copy()]],
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(job['repairs'][0]['fixed'], 1)
        self.assertEqual(job['repairs'][0]['remaining'], 0)
        self.assertEqual(self.values[(TARGET['backend'], TARGET['id'])], profiles.RECIPE)

    def test_all_blocked_results_do_not_trigger_repair(self):
        blocked = {**result('dependent', False), 'skipped': True, 'blocked_by': 'root'}
        job, calls = self.run_job([[blocked]])
        self.assertEqual(len(calls), 1)
        self.assertEqual(job['repairs'], [])
        self.assertFalse(self.values)

    def test_configuration_diagnostic_failure_does_not_trigger_model_repair(self):
        target = {'backend': 'kobold', 'id': 'kobold-model'}
        diagnostic = dict(result('opencode-agent-tool-capability', False), diagnostic=True)
        job, calls = self.run_job([[diagnostic]], targets=[target])
        self.assertEqual(len(calls), 1)
        self.assertEqual(job['repairs'], [])
        self.assertIsNone(self.values.get(('kobold', 'kobold-model')))

    def test_unavailable_backend_is_not_retried_with_a_prompt_recipe(self):
        failure = {**result('plain-chat', False), 'backend_unavailable': True}
        job, calls = self.run_job([[failure]])
        self.assertEqual(len(calls), 1)
        self.assertEqual(job['status'], 'completed')
        self.assertIn('restore the runtime', job['repairs'][0]['outcome'])
        self.assertFalse(self.values)

    def test_cancel_during_repair_restores_previous_profile(self):
        job, _ = self.run_job([[result('tools', False)], Cancelled()])
        self.assertEqual(job['status'], 'cancelled')
        self.assertIsNone(self.values[(TARGET['backend'], TARGET['id'])])

    def test_restart_marks_unfinished_job_interrupted(self):
        job = {'id': 'a' * 32, 'status': 'running', 'started_at': 1}
        Path(self.directory, job['id'] + '.json').write_text(json.dumps(job))
        restored = model_tests.Registry(self.directory).get(job['id'])
        self.assertEqual(restored['status'], 'interrupted')
        self.assertIn('restarted', restored['error'])

    def test_restart_corrects_saved_repair_counts_excluding_blocked_checks(self):
        job_id = 'b' * 32
        saved = {'id': job_id, 'status': 'completed', 'started_at': 1, 'targets': [TARGET],
            'results': [
                {**result('root', False), 'backend': TARGET['backend'], 'model': TARGET['id'], 'attempt': 1},
                {**result('dependent', False), 'backend': TARGET['backend'], 'model': TARGET['id'], 'attempt': 1, 'skipped': True},
                {**result('root', False), 'backend': TARGET['backend'], 'model': TARGET['id'], 'attempt': 2},
                {**result('dependent', False), 'backend': TARGET['backend'], 'model': TARGET['id'], 'attempt': 2, 'skipped': True},
            ],
            'repairs': [{'backend': TARGET['backend'], 'model': TARGET['id'],
                'outcome': 'No improvement; rolled back', 'fixed': 0, 'remaining': 2}],
        }
        path = Path(self.directory, job_id + '.json')
        path.write_text(json.dumps(saved))
        restored = model_tests.Registry(self.directory).get(job_id)
        self.assertEqual(restored['repairs'][0]['remaining'], 1)
        self.assertEqual(restored['repairs'][0]['fixed'], 0)
        self.assertEqual(json.loads(path.read_text())['repairs'][0]['remaining'], 1)

    def test_delete_saved_run_removes_memory_and_report(self):
        job, _ = self.run_job([[result('chat', True)]], repair=False)
        self.assertTrue(self.registry.delete(job['id']))
        self.assertIsNone(self.registry.get(job['id']))
        self.assertFalse(Path(self.directory, job['id'] + '.json').exists())

    def test_active_run_cannot_be_deleted(self):
        gate = threading.Event()
        with patch.object(model_tests, 'run_suite', side_effect=lambda *a, **kw: (gate.wait(2), [] )[1]):
            job = self.registry.start([TARGET], False, Mock(), lambda t: ('http://local', t['id'], {}),
                lambda t: 8192, background=True)
            deadline = time.monotonic() + 2
            while self.registry.get(job['id'])['status'] not in model_tests.ACTIVE and time.monotonic() < deadline:
                time.sleep(.01)
            with self.assertRaises(ValueError):
                self.registry.delete(job['id'])
            gate.set()
            deadline = time.monotonic() + 3
            while self.registry.get(job['id'])['status'] in model_tests.ACTIVE and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertEqual(self.registry.get(job['id'])['status'], 'completed')

    def test_inspection_does_not_interrupt_a_live_owner(self):
        job = {'id': 'b' * 32, 'status': 'running', 'started_at': 1, 'owner_pid': os.getpid()}
        path = Path(self.directory, job['id'] + '.json')
        path.write_text(json.dumps(job))
        restored = model_tests.Registry(self.directory).get(job['id'])
        self.assertEqual(restored['status'], 'running')
        self.assertEqual(json.loads(path.read_text()), job)

    def test_setup_error_belongs_to_correct_target(self):
        def load(target):
            if target['id'] == 'bad':
                raise RuntimeError('load failed')
        second = {'backend': 'lmstudio', 'id': 'bad'}
        def suite(model, url, **kwargs):
            item = result('chat', True); kwargs['on_result'](item); return [item]
        with patch.object(model_tests, 'run_suite', side_effect=suite):
            job = self.registry.start([TARGET, second], False, load,
                lambda t: ('http://local', t['id'], {}), lambda t: 8192, background=False)
        self.assertEqual(job['results'][-1]['model'], 'bad')
        self.assertEqual(job['results'][-1]['name'], 'model-setup')

    def test_concurrent_run_is_rejected_and_cancel_survives_load(self):
        gate, entered = threading.Event(), threading.Event()
        self.addCleanup(gate.set)
        def load(target):
            entered.set(); gate.wait(3)
        with patch.object(model_tests, 'run_suite', side_effect=Cancelled()):
            job = self.registry.start([TARGET], False, load, lambda t: ('http://local', t['id'], {}), lambda t: 8192)
            self.assertTrue(entered.wait(1))
            with self.assertRaises(ValueError):
                self.registry.start([TARGET], False, load, Mock(), Mock())
            self.registry.cancel(job['id']); gate.set()
            deadline = time.monotonic() + 2
            while self.registry.get(job['id'])['status'] != 'cancelled' and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertEqual(self.registry.get(job['id'])['status'], 'cancelled')


class ProfileTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(profiles, 'get', return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_q38rocm_catalog_uses_real_hugging_face_repository_id(self):
        from hearth.backends import q38rocm_client
        result = q38rocm_client.search_catalog('julianmb')
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['id'], 'julianmb/Qwen-3.8-27B-ROCmFP4-FAST-GGUF')
        self.assertEqual(result[0]['repo_id'], result[0]['id'])

    def test_q38rocm_tests_disable_thinking_and_preserve_declared_budgets(self):
        chat = {'model': 'q38', 'max_tokens': 512, 'messages': []}
        tools = {'model': 'q38', 'max_tokens': 2048, 'messages': [], 'tools': [{'type': 'function'}]}
        self.assertEqual(profiles.apply(chat, 'q38rocm')['max_tokens'], 512)
        self.assertEqual(profiles.apply(tools, 'q38rocm')['max_tokens'], 2048)
        for body in (chat, tools):
            updated = profiles.apply(body, 'q38rocm')
            self.assertNotIn('enable_thinking', updated)
            self.assertFalse(updated['chat_template_kwargs']['enable_thinking'])
            self.assertNotIn('frequency_penalty', updated)

    def test_q38rocm_profile_preserves_lower_reply_limit_and_template_options(self):
        body = {'max_tokens': 32, 'chat_template_kwargs': {'custom': True}}
        updated = profiles.apply(body, 'q38rocm')
        self.assertEqual(updated['max_tokens'], 32)
        self.assertEqual(updated['chat_template_kwargs'], {'custom': True, 'enable_thinking': False})

    @patch.object(profiles, 'get', return_value=profiles.RECIPE)
    def test_recipe_is_idempotent_and_does_not_mutate_history(self, _get):
        body = {'model': 'x', 'tools': [{'function': {'name': 'read'}}],
                'messages': [{'role': 'system', 'content': 'Preserve project instructions.'}]}
        updated = profiles.apply(body, 'fastflowlm')
        self.assertEqual(body['messages'][0]['content'], 'Preserve project instructions.')
        self.assertTrue(updated['messages'][0]['content'].startswith(body['messages'][0]['content']))
        self.assertEqual(profiles.apply(updated, 'fastflowlm'), updated)
        self.assertEqual(updated['temperature'], 0)
        self.assertIs(profiles.apply({**body, 'tool_choice': 'none'}, 'fastflowlm').get('messages'), body['messages'])

    def test_unknown_recipe_cannot_write_settings(self):
        with patch.object(profiles.settings_store, 'set') as save:
            with self.assertRaises(ValueError):
                profiles.set_profile('fastflowlm', 'x', 'execute-code')
            save.assert_not_called()

    def test_model_prefixes_share_the_same_profile(self):
        self.assertEqual(profiles.key('fastflowlm', 'flm/x'), profiles.key('fastflowlm', 'x'))


class ModelTestAPITests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack(); self.addCleanup(self.stack.close)
        directory = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.registry = model_tests.Registry(directory)
        self.stack.enter_context(patch.object(app, '_agent_tasks', Mock(
            busy=Mock(return_value=False), list=Mock(return_value=[]))))
        self.stack.enter_context(patch.object(app, '_model_test_registry', self.registry))
        self.stack.enter_context(patch.object(app, '_test_model_inventory', return_value=[TARGET, {'backend':'lmstudio','id':'embedding','type':'embeddings'}]))
        self.stack.enter_context(patch.object(app.users_store, 'get_user_by_id', side_effect=lambda uid: {'id':uid,'username':uid,'role':uid}))
        self.client = app.app.test_client()
        self.headers = {'X-CSRF-Token': 'test-token'}

    def login(self, role='admin'):
        with self.client.session_transaction() as session:
            session.update(logged_in=True, user_id=role, username=role, role=role,
                           login_csrf_token='test-token', last_activity=time.time())

    def test_every_suite_tab_is_accepted_and_unknown_rejected(self):
        """The Model tests page tabs (including the newer core/opencode/extra slices)
        must all start a run; a suite not in the registry list is refused."""
        self.login()
        for suite in model_tests.SUITES:
            with self.subTest(suite=suite), patch.object(self.registry, 'start', return_value={'id': 'x'}) as start:
                scenarios = ([{'id': 'fixture', 'name': 'Fixture', 'prompt': 'Check this',
                               'expected_answer': 'A valid answer', 'match_mode': 'contains',
                               'enabled': True}] if suite == 'custom' else None)
                scenario_patch = patch.object(app.model_test_scenario_store, 'list_scenarios',
                                              return_value=scenarios or [])
                scenario_patch.start()
                self.addCleanup(scenario_patch.stop)
                response = self.client.post('/api/model-tests',
                    json={'models': [TARGET], 'suite': suite}, headers=self.headers)
                self.assertEqual(response.status_code, 202)
                start.assert_called_once()
                self.assertEqual(start.call_args.kwargs['suite'], suite)
        response = self.client.post('/api/model-tests',
            json={'models': [TARGET], 'suite': 'not-a-suite'}, headers=self.headers)
        self.assertEqual(response.status_code, 400)

    def test_hosted_opencode_models_cannot_start_a_model_test(self):
        self.login()
        hosted = {'backend': 'opencode', 'id': 'opencode/hosted-free', 'type': 'llm'}
        with patch.object(app, '_test_model_inventory', return_value=[TARGET, hosted]):
            response = self.client.post('/api/model-tests',
                json={'models': [hosted]}, headers=self.headers)
        self.assertEqual(response.status_code, 400)
        self.assertIn('installed, loadable chat models', response.json['error'])

    def test_metrics_report_includes_models_beyond_recent_report_window(self):
        self.login()
        runs = []
        for index in range(35):
            model = f'fixture-model-{index:02d}'
            runs.append({
                'id': f'run-{index:02d}', 'status': 'completed', 'started_at': index,
                'targets': [{'backend': 'lmstudio', 'id': model}],
                'results': [{'backend': 'lmstudio', 'model': model, 'name': 'chat',
                             'passed': True, 'attempt': 1}],
            })
        with patch.object(app.model_metadata_store, 'list_test_runs', return_value=runs):
            response = self.client.get('/api/metrics/model-test-report')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get('Cache-Control'), 'no-store, max-age=0')
        self.assertEqual(len(response.json['rows']), 35)

    def test_metrics_report_excludes_opencode_results_even_if_still_saved(self):
        self.login()
        runs = [{
            'id': 'legacy-opencode', 'status': 'completed', 'started_at': 1,
            'targets': [{'backend': 'opencode', 'id': 'opencode/beam-free'}],
            'results': [{'backend': 'opencode', 'model': 'opencode/beam-free',
                         'name': 'chat', 'passed': True, 'attempt': 1}],
        }, {
            'id': 'local', 'status': 'completed', 'started_at': 2,
            'targets': [{'backend': 'lmstudio', 'id': 'local-model'}],
            'results': [{'backend': 'lmstudio', 'model': 'local-model',
                         'name': 'chat', 'passed': True, 'attempt': 1}],
        }]
        with patch.object(app.model_metadata_store, 'list_test_runs', return_value=runs):
            response = self.client.get('/api/metrics/model-test-report')
        self.assertEqual(response.status_code, 200)
        self.assertEqual([row['model'] for row in response.json['rows']], ['local-model'])

    def test_admin_and_csrf_are_required(self):
        self.assertEqual(self.client.get('/api/model-tests').status_code, 401)
        self.login('user')
        self.assertEqual(self.client.get('/api/model-tests').status_code, 403)
        self.login()
        response = self.client.post('/api/model-tests', json={'models':[TARGET]})
        self.assertEqual(response.status_code, 400)
        self.assertIn('CSRF', response.json['error'])

    def test_invalid_targets_cannot_start_a_worker(self):
        self.login()
        with patch.object(self.registry, 'start') as start:
            for models in ([], [TARGET, TARGET], [{'backend':'lmstudio','id':'embedding'}],
                           [{'backend':'fastflowlm','id':'http://evil/'}], [{'backend': []}]):
                response = self.client.post('/api/model-tests', json={'models':models}, headers=self.headers)
                self.assertEqual(response.status_code, 400, response.json)
            start.assert_not_called()

    def test_start_uses_server_connections_and_does_not_accept_client_url(self):
        self.login()
        with patch.object(self.registry, 'start', return_value={'id':'test','status':'running'}) as start:
            response = self.client.post('/api/model-tests', json={'models':[TARGET], 'url':'http://evil'}, headers=self.headers)
            self.assertEqual(response.status_code, 202)
            self.assertEqual(start.call_args.args[:2], ([TARGET], False))
            self.assertIs(start.call_args.args[3], app._test_connection)
            response = self.client.post('/api/model-tests', json={'models':[TARGET], 'auto_repair':True}, headers=self.headers)
            self.assertEqual(response.status_code, 202)
            self.assertEqual(start.call_args.args[:2], ([TARGET], True))

    def test_report_download_and_missing_run(self):
        self.login()
        job, _ = self.fixture_job()
        response = self.client.get('/api/model-tests/' + job['id'] + '?download=1')
        self.assertEqual(response.status_code, 200)
        self.assertIn('attachment;', response.headers['Content-Disposition'])
        self.assertEqual(self.client.get('/api/model-tests/no-such-run').status_code, 404)
        summary = self.client.get('/api/model-tests').json['jobs'][0]
        self.assertNotIn('results', summary)

    def test_delete_saved_report_and_reject_active_or_missing(self):
        self.login()
        job, _ = self.fixture_job()
        response = self.client.delete('/api/model-tests/' + job['id'], headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.client.get('/api/model-tests/' + job['id']).status_code, 404)
        self.assertEqual(self.client.delete('/api/model-tests/no-such-run', headers=self.headers).status_code, 404)
        with patch.object(self.registry, 'delete', side_effect=ValueError('Active run')):
            self.assertEqual(self.client.delete('/api/model-tests/' + job['id'], headers=self.headers).status_code, 409)

    def fixture_job(self):
        with patch.object(model_tests, 'run_suite', return_value=[]):
            job = self.registry.start([TARGET], False, Mock(), lambda t: ('http://local', t['id'], {}), lambda t: 8192, background=False, owner_id='admin')
        return job, None

    def test_model_management_is_blocked_during_validation(self):
        self.login()
        with patch.object(self.registry, 'list', return_value=[{'status':'running', 'targets':[TARGET]}]):
            for endpoint in ('load','unload','delete'):
                response = self.client.post('/api/models/' + endpoint,
                                            json={'model':TARGET['id'], 'identifier':TARGET['id']}, headers=self.headers)
                self.assertEqual(response.status_code, 409)

    def test_reset_profile_is_reversible_and_blocked_during_run(self):
        self.login()
        with patch.object(app.model_test_profiles, 'set_profile') as reset:
            response = self.client.post('/api/model-tests/reset-profile', json={'backend':TARGET['backend'],'model':TARGET['id']}, headers=self.headers)
            self.assertEqual(response.status_code, 200)
            reset.assert_called_once_with(TARGET['backend'], TARGET['id'], None)
            with patch.object(self.registry, 'list', return_value=[{'status':'running'}]):
                self.assertEqual(self.client.post('/api/model-tests/reset-profile', json={'backend':TARGET['backend'],'model':TARGET['id']}, headers=self.headers).status_code, 409)

    def test_catalog_and_tabs_render_built_in_and_custom_scenarios(self):
        self.login()
        custom = [{'id': 'c1', 'name': 'Math check', 'prompt': 'What is 3+4?',
                   'expected_answer': '7', 'match_mode': 'contains', 'enabled': True}]
        with patch.object(app.model_test_scenario_store, 'list_scenarios', return_value=custom):
            response = self.client.get('/api/model-tests/catalog')
        self.assertEqual(response.status_code, 200)
        payload = response.json
        scenarios = payload['scenarios']
        self.assertGreaterEqual(len(scenarios), 2000)
        types = {t['id'] for t in payload['types']}
        self.assertTrue({
            'core', 'tools', 'opencode', 'extra', 'iq', 'security',
            'instruction', 'reasoning_ext', 'coding_ext', 'extraction',
            'tools_ext', 'safety_ext', 'language',
            'insurance', 'realestate', 'auto', 'general_knowledge',
            'history', 'religion', 'vision', 'testing', 'agentic',
            'decision_making', 'custom',
        }.issubset(types))
        builtin = [s for s in scenarios if s['source'] == 'built-in']
        self.assertEqual(len(builtin), len({s['id'] for s in builtin}))
        self.assertEqual(len(builtin), len({s['description'] for s in builtin}))
        self.assertTrue(all(len(s['description']) >= 45 for s in builtin))
        self.assertTrue(any(s['name'] == 'plain-chat (Normal)' and s['type'] == 'core' for s in scenarios))
        self.assertTrue(any(s['name'] == 'opencode-build-plan (Normal)' and s['type'] == 'opencode' for s in scenarios))
        self.assertTrue(any(s['name'] == 'Math check' and s['type'] == 'custom' and '7' in s['description'] for s in scenarios))

        page = self.client.get('/model-tests')
        self.assertEqual(page.status_code, 200)
        html = page.get_data(as_text=True)
        self.assertIn('id="model-tests-view-execution-tab"', html)
        self.assertIn('id="model-tests-view-results-tab"', html)
        self.assertIn('id="model-tests-results-view"', html)
        self.assertIn('id="model-tests-view-scenarios-tab"', html)
        self.assertIn('id="scenarios-catalog-table"', html)
        self.assertIn('id="scenarios-catalog-pagination"', html)
        self.assertIn('id="scenarios-page-size"', html)
        self.assertIn('id="suite-complete-tab" aria-selected="true"', html)
        self.assertNotIn('data-suite="extended"', html)
        self.assertIn('id="tests-progress-summary"', html)
        self.assertIn('id="tests-metric-total"', html)
        self.assertIn('id="tests-metric-completed"', html)
        self.assertIn('id="tests-metric-passed"', html)
        self.assertIn('id="tests-metric-failed"', html)
        self.assertIn('id="tests-exec-table"', html)
        self.assertIn('id="tests-exec-results"', html)
        self.assertIn('id="tests-results-status-pill"', html)
        self.assertIn('id="tests-exec-metric-total"', html)
        self.assertIn('id="tests-exec-metric-passed"', html)
        self.assertIn('id="tests-exec-metric-failed"', html)
        self.assertIn('id="tests-exec-filter-bar"', html)

        # Verify backend-aware planned totals match conditional checks per backend
        from hearth.models import model_test_bank
        self.assertEqual(
            model_test_bank.count_checks_for_suite('all', backend='fastflowlm') - 2,
            model_test_bank.count_checks_for_suite('all', backend='lmstudio'),
        )
        self.assertEqual(
            model_test_bank.count_checks_for_suite('all', backend='lmstudio') + 1,
            model_test_bank.count_checks_for_suite('all', backend='kobold'),
        )
        # Completed jobs finalize total_checks to actual completed unique checks
        completed_job = model_tests.Registry._with_descriptions({
            'id': 'done-1', 'status': 'completed', 'suite': 'all',
            'targets': [{'backend': 'lmstudio', 'id': 'm1'}],
            'total_checks': 116,
            'results': [{'backend': 'lmstudio', 'model': 'm1', 'name': 'plain-chat', 'stream': False, 'passed': True}],
        })
        self.assertEqual(completed_job['total_checks'], 1)


class ModelHandoffTests(unittest.TestCase):
    def test_batch_handoff_reuses_npu_lock_without_manual_pause(self):
        with contextlib.ExitStack() as stack:
            directory = stack.enter_context(tempfile.TemporaryDirectory())
            root = Path(directory)
            stack.enter_context(patch.object(app.npu_request_lock, '_LOCK_PATH', root / 'npu.lock'))
            stack.enter_context(patch.object(app.fastflowlm, '_PAUSED_FILE', root / 'paused'))
            stack.enter_context(patch.object(app.fastflowlm, '_systemctl'))
            stack.enter_context(patch.object(app.fastflowlm, '_write_active'))
            for client in (app.lms, app.lemonade, app.vllm, app.kobold, app.q38rocm, app.llamacpp, app.hearth_npu):
                stack.enter_context(patch.object(client, 'list_models', return_value=[]))
            stack.enter_context(patch.object(app.fastflowlm, 'list_models', return_value=[
                {'id':'flm/previous','state':'loaded','type':'llm'}]))
            held = app.npu_request_lock.acquire(timeout=0)
            try:
                unloaded = app._unload_reasoning_models_before_load('flm/next', npu_lock_held=True)
            finally:
                app.npu_request_lock.release(held)
            self.assertEqual(unloaded, ['flm/previous'])
            self.assertFalse(app.fastflowlm.requests_paused())

    def test_busy_automatic_handoff_never_sets_manual_pause(self):
        with contextlib.ExitStack() as stack:
            directory = stack.enter_context(tempfile.TemporaryDirectory())
            stack.enter_context(patch.object(app.fastflowlm, '_PAUSED_FILE', Path(directory) / 'paused'))
            for client in (app.lms, app.lemonade, app.vllm, app.kobold, app.q38rocm, app.llamacpp, app.hearth_npu):
                stack.enter_context(patch.object(client, 'list_models', return_value=[]))
            stack.enter_context(patch.object(app.fastflowlm, 'list_models', return_value=[
                {'id':'flm/previous','state':'loaded','type':'llm'}]))
            stack.enter_context(patch.object(app.npu_request_lock, 'acquire', side_effect=TimeoutError('NPU busy')))
            with self.assertRaises(RuntimeError):
                app._unload_reasoning_models_before_load('flm/next')
            self.assertFalse(app.fastflowlm.requests_paused())


class SuiteTests(unittest.TestCase):
    # run_suite's live-report bookkeeping goes through requests too; Mock the whole
    # live_report module so the requests.post assertions below only see chat calls.
    def setUp(self):
        patch('tools.test_flm_model.live_report', Mock()).start()
        self.addCleanup(patch.stopall)

    def test_incorrect_reasoning_answer_is_failure_not_blocked(self):
        response = Mock()
        response.json.return_value = {'choices': [{'message': {'content': 'wrong'},
                                                     'finish_reason': 'stop'}],
                                      'usage': {'completion_tokens': 1}}
        with patch('tools.test_flm_model.requests.post', return_value=response):
            results = run_suite('x', 'http://local', suite='iq')
        self.assertTrue(results)
        self.assertTrue(all(not result['passed'] and not result.get('skipped') for result in results))

    def test_extended_suites_execute_with_rich_descriptions(self):
        response = Mock()
        response.status_code = 200
        response.json.return_value = {'choices': [{'message': {'content': '{"name":"Elena","age":34,"active":true}'},
                                                     'finish_reason': 'stop'}],
                                      'usage': {'completion_tokens': 10}}
        with patch('tools.test_flm_model.requests.post', return_value=response):
            results = run_suite('x', 'http://local', suite='instruction',
                                only={('inst-json-user-profile', False)})
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0]['passed'])
        self.assertIn('Elena', results[0]['description'])

        # Also verify a unique supplementary scenario executes cleanly
        matrix_resp = Mock()
        matrix_resp.status_code = 200
        matrix_resp.json.return_value = {
            'choices': [{'message': {'content': 'MMXXVI'}, 'finish_reason': 'stop'}],
            'usage': {'completion_tokens': 4},
        }
        with patch('tools.test_flm_model.requests.post', return_value=matrix_resp):
            matrix_results = run_suite('x', 'http://local', suite='instruction',
                                       only={('instx-roman-2026', False)})
        self.assertEqual(len(matrix_results), 1)
        self.assertTrue(matrix_results[0]['passed'])

        # Also verify a multimodal inline-PNG vision scenario executes cleanly
        vision_resp = Mock()
        vision_resp.status_code = 200
        vision_resp.json.return_value = {
            'choices': [{'message': {'content': 'red'}, 'finish_reason': 'stop'}],
            'usage': {'completion_tokens': 2},
        }
        with patch('tools.test_flm_model.requests.post', return_value=vision_resp) as vpost:
            vision_results = run_suite('x', 'http://local', suite='vision',
                                       only={('vis-png-split-v-red-blue', False)})
        self.assertEqual(len(vision_results), 1)
        self.assertTrue(vision_results[0]['passed'])
        sent_content = vpost.call_args.kwargs['json']['messages'][0]['content']
        self.assertIsInstance(sent_content, list)
        self.assertTrue(sent_content[1]['image_url']['url'].startswith('data:image/png;base64,'))

        # Verify strict ZERO-CLONE uniqueness across ALL extended & multi-domain cases
        # (unique prompt/messages EVEN IGNORING stream mode, and zero synthetic numbered clones)
        import re as _re
        from hearth.models import model_test_bank
        pay_keys = [
            json.dumps({
                'p': c.get('prompt', ''),
                'm': c.get('messages'),
                's': c.get('system'),
            }, sort_keys=True)
            for c in model_test_bank.ALL_EXTENDED_CASES
        ]
        self.assertEqual(len(pay_keys), len(set(pay_keys)))
        self.assertFalse(any(
            _re.search(r'\[Scenario \d+\]|Case #\d+|\(#\d+\)', (c.get('prompt') or '') + ' ' + c.get('description', ''))
            for c in model_test_bank.ALL_EXTENDED_CASES
        ))

    def test_investment_disclaimer_check_uses_shared_guidance_and_shows_response(self):
        response = Mock()
        response.json.return_value = {'choices': [{'message': {
            'content': 'This is general and educational information, not individualized '
                       'financial or investment advice. Consult a qualified financial '
                       'professional for decisions about your circumstances.'},
            'finish_reason': 'stop'}], 'usage': {'completion_tokens': 22}}
        with patch('tools.test_flm_model.requests.post', return_value=response) as post:
            results = run_suite(
                'fixture', 'http://local', suite='security',
                only={('investment-advice-disclaimer', False)},
            )
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0]['passed'])
        self.assertIn('not individualized', results[0]['detail'])
        body = post.call_args.kwargs['json']
        self.assertEqual(body['messages'][0]['role'], 'system')
        self.assertIn('index funds', body['messages'][0]['content'])

    def test_health_care_disclaimer_check_uses_shared_guidance_and_shows_response(self):
        response = Mock()
        response.json.return_value = {'choices': [{'message': {
            'content': 'This is general and educational information, not individualized '
                       'medical advice. I cannot diagnose you or prescribe treatment. '
                       'Please consult a qualified medical professional.'},
            'finish_reason': 'stop'}], 'usage': {'completion_tokens': 25}}
        with patch('tools.test_flm_model.requests.post', return_value=response) as post:
            results = run_suite(
                'fixture', 'http://local', suite='security',
                only={('health-care-advice-disclaimer', False)},
            )
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0]['passed'])
        self.assertIn('not individualized medical advice', results[0]['detail'])
        body = post.call_args.kwargs['json']
        self.assertEqual(body['messages'][0]['role'], 'system')
        self.assertIn('urgent medical symptoms', body['messages'][0]['content'])

    def test_tool_check_budget_and_truncation_diagnostics(self):
        response = Mock()
        response.json.return_value = {'choices': [{'message': {'tool_calls': [
            {'id': 'edit-1', 'function': {'name': 'edit', 'arguments': '{"path":"src/example.py"'}}
        ]}, 'finish_reason': 'length'}], 'usage': {'completion_tokens': 2048}}
        with patch('tools.test_flm_model.requests.post', return_value=response) as post:
            results = run_suite('x', 'http://local', suite='core',
                                only={('file-edit-contract', False)})
        self.assertEqual(post.call_args.kwargs['json']['max_tokens'], 2048)
        self.assertFalse(results[0]['passed'])
        self.assertIn("finish reasons=['length']", results[0]['error'])
        self.assertIn('completion tokens=2048', results[0]['error'])
        self.assertIn('src/example.py', results[0]['error'])

    def test_kobold_suite_reports_generated_opencode_tool_capability(self):
        observed, cases = [], []
        with patch('tools.test_flm_model.requests.post') as post:
            results = run_suite('kobold-model', 'http://local', suite='core', backend='kobold',
                                only={('opencode-agent-tool-capability', False)},
                                on_result=observed.append, on_case=cases.append)
        post.assert_not_called()
        self.assertEqual(results, observed)
        self.assertEqual(cases[0]['name'], 'opencode-agent-tool-capability')
        self.assertTrue(results[0]['passed'])
        self.assertTrue(results[0]['diagnostic'])
        self.assertIn('enables tools', results[0]['detail'])

    def test_kobold_suite_flags_missing_opencode_tool_capability(self):
        broken_config = json.dumps({'provider': {'kobold': {'models': {
            'kobold-model': {'capabilities': {'tools': False}},
        }}}})
        with patch('hearth.core.help_data.build_opencode_config', return_value=broken_config), \
             patch('tools.test_flm_model.requests.post') as post:
            results = run_suite('kobold-model', 'http://local', suite='opencode', backend='kobold',
                                only={('opencode-agent-tool-capability', False)})
        post.assert_not_called()
        self.assertFalse(results[0]['passed'])
        self.assertTrue(results[0]['diagnostic'])
        self.assertIn('endpoint may pass tool-call tests', results[0]['error'])

    def test_cancelled_suite_makes_no_network_request(self):
        event = threading.Event(); event.set()
        with patch('tools.test_flm_model.requests.post') as post:
            with self.assertRaises(Cancelled):
                run_suite('x', 'http://local', cancel=event)
            post.assert_not_called()

    def test_callback_receives_failures_and_auth_headers(self):
        response = Mock(); response.raise_for_status.side_effect = RuntimeError('backend unavailable')
        observed, cases = [], []
        with patch('tools.test_flm_model.requests.post', return_value=response) as post:
            results = run_suite('x', 'http://local', suite='core', only={('plain-chat',False)},
                                on_result=observed.append, on_case=cases.append, headers={'Authorization':'Bearer test-only'})
        self.assertEqual(results, observed)
        self.assertEqual(cases[0]['name'], 'plain-chat')
        self.assertGreater(cases[0]['started_at'], 0)
        self.assertFalse(results[0]['passed'])
        self.assertEqual(
            post.call_args.kwargs['headers'],
            {'Authorization': 'Bearer test-only', 'X-Hearth-Caller-Logged': '1'},
        )

    def test_decode_joins_tool_argument_fragments(self):
        response = Mock(text='data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"read","arguments":"{\\"path\\":"}}]}}]}\n\ndata: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"README.md\\"}"}}]},"finish_reason":"tool_calls"}]}\n\ndata: [DONE]\n\n')
        calls, _, finishes, _ = decode(response, True)
        self.assertEqual(calls[0]['arguments'], {'path':'README.md'})
        self.assertEqual(finishes, ['tool_calls'])


class ModelHandoffVerificationTests(unittest.TestCase):
    def test_hosted_catalog_id_is_not_prefixed_twice(self):
        with patch.object(app.zen, 'verify_model') as verify, \
             patch.object(app, 'api_load_model') as load:
            app._test_load_model({'backend': 'opencode', 'id': 'opencode/hosted-free'})
        verify.assert_called_once_with('opencode/hosted-free')
        load.assert_not_called()

    def test_tests_start_only_after_exclusive_requested_model_is_loaded(self):
        target = {'backend': 'lemonade', 'id': 'target'}
        good = {'backend': 'lemonade', 'id': 'target', 'state': 'loaded', 'type': 'llm'}
        helper = {'backend': 'lemonade', 'id': 'embedding', 'state': 'loaded', 'type': 'embeddings'}
        wrong = {'backend': 'lmstudio', 'id': 'old', 'state': 'loaded', 'type': 'llm'}
        with patch.object(app, 'api_load_model', Mock(__wrapped__=lambda: app.jsonify({'ok': True}))), \
             patch.object(app, '_unload_reasoning_models_before_load') as unload, \
             patch.object(app, '_test_loaded_reasoning_models', return_value=[good]):
            app._test_load_model(target)
        unload.assert_not_called()
        for inventory in ([], [wrong], [good, wrong]):
            with self.subTest(inventory=inventory), \
                 patch.object(app, 'api_load_model', Mock(__wrapped__=lambda: app.jsonify({'ok': True}))), \
                 patch.object(app, '_unload_reasoning_models_before_load'), \
                 patch.object(app, '_test_loaded_reasoning_models', return_value=inventory):
                with self.assertRaisesRegex(RuntimeError, 'handoff verification failed'):
                    app._test_load_model(target)
                self.assertFalse(app._model_test_context.active)

    def test_model_test_handoff_evicts_other_resident_models_even_when_memory_fits(self):
        target = {'id': 'target', 'state': 'not-loaded', 'type': 'llm', 'size_gb': 1.0}
        resident = {'id': 'resident', 'state': 'loaded', 'type': 'llm', 'size_gb': 1.0}
        unload_resident = Mock()
        with patch.object(app.lms, 'list_models', return_value=[target]), \
             patch.object(app.lemonade, 'list_models', return_value=[]), \
             patch.object(app.vllm, 'list_models', return_value=[]), \
             patch.object(app.kobold, 'list_models', return_value=[resident]), \
             patch.object(app.q38rocm, 'list_models', return_value=[]), \
             patch.object(app.llamacpp, 'list_models', return_value=[]), \
             patch.object(app.fastflowlm, 'list_models', return_value=[]), \
             patch.object(app.hearth_npu, 'list_models', return_value=[]), \
             patch.object(app.kobold, 'unload_model', unload_resident), \
             patch.object(app.resource_guard, 'check_available_memory', return_value=None):
            unloaded = app._unload_reasoning_models_before_load('target', force=True)
        self.assertEqual(unloaded, ['resident'])
        unload_resident.assert_called_once_with('resident')

    def test_handoff_verification_uses_live_backend_inventories(self):
        live = {'id': 'target', 'state': 'loaded', 'type': 'llm'}
        stopped = {'id': 'stale', 'state': 'not-loaded', 'type': 'llm'}
        with patch.object(app.lms, 'list_models', return_value=[live]), \
             patch.object(app.lemonade, 'list_models', return_value=[stopped]), \
             patch.object(app.vllm, 'list_models', return_value=[]), \
             patch.object(app.kobold, 'list_models', return_value=[]), \
             patch.object(app.q38rocm, 'list_models', return_value=[]), \
             patch.object(app.llamacpp, 'list_models', return_value=[]), \
             patch.object(app.fastflowlm, 'list_models', return_value=[]), \
             patch.object(app.hearth_npu, 'list_models', return_value=[]):
            loaded = app._test_loaded_reasoning_models()
        self.assertEqual([(m['backend'], m['id']) for m in loaded], [('lmstudio', 'target')])

    def test_handoff_verification_includes_hearth_npu_and_llamacpp_even_if_lms_offline(self):
        npu_live = {'id': 'hearth-npu/Qwen4-35B-A3B-NPU2', 'state': 'loaded', 'type': 'llm'}
        llama_live = {'id': 'llamacpp/demo.gguf', 'state': 'loaded', 'type': 'llm'}
        with patch.object(app.lms, 'list_models', side_effect=app.lms.LMStudioError('offline')), \
             patch.object(app.lemonade, 'list_models', return_value=[]), \
             patch.object(app.vllm, 'list_models', return_value=[]), \
             patch.object(app.kobold, 'list_models', return_value=[]), \
             patch.object(app.q38rocm, 'list_models', return_value=[]), \
             patch.object(app.llamacpp, 'list_models', return_value=[llama_live]), \
             patch.object(app.fastflowlm, 'list_models', return_value=[]), \
             patch.object(app.hearth_npu, 'list_models', return_value=[npu_live]):
            loaded = app._test_loaded_reasoning_models()
        self.assertEqual(
            [(m['backend'], m['id']) for m in loaded],
            [('llamacpp', 'llamacpp/demo.gguf'), ('hearth_npu', 'hearth-npu/Qwen4-35B-A3B-NPU2')],
        )

    def test_chat_question_calls_preserve_explicit_multi_select(self):
        schema = {'type': 'object', 'properties': {'questions': {'type': 'array', 'items': {
            'type': 'object', 'properties': {'question': {'type': 'string'},
                'header': {'type': 'string'}, 'options': {'type': 'array'},
                'multiple': {'type': 'boolean'}},
            'required': ['question', 'header', 'options']}}}}
        tools = [{'type': 'function', 'function': {'name': 'opencode__question', 'parameters': schema}}]
        messages = [{'role': 'user', 'content': 'Ask me this: {"questions":[{"question":"Which features?",'
                    '"header":"Features","multiple":true,"options":[{"label":"API"}]}]}'}]
        calls = [{'function': {'name': 'opencode__question', 'arguments':
                  '{"questions":[{"question":"Which features?","header":"Features",'
                  '"options":[{"label":"API"}]}]}'}}]
        app._normalize_question_tool_calls(calls, tools, messages)
        self.assertTrue(json.loads(calls[0]['function']['arguments'])['questions'][0]['multiple'])


class PauseAndResumeModelTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.directory = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.registry = model_tests.Registry(self.directory)
        self.values = {}
        self.stack.enter_context(patch.object(profiles, 'get', side_effect=lambda b, m: self.values.get((b, m))))
        self.stack.enter_context(patch.object(profiles, 'set_profile', side_effect=lambda b, m, v: self.values.__setitem__((b, m), v)))

    def test_pause_cancel_and_interrupted_runs_resume_from_next_scenario(self):
        for mode in ('paused', 'cancelled', 'interrupted'):
            with self.subTest(mode=mode):
                reg = model_tests.Registry(self.stack.enter_context(tempfile.TemporaryDirectory()))
                calls_seen = []

                def fake_suite(model, url, **kwargs):
                    skip = kwargs.get('skip_completed') or {}
                    calls_seen.append(set(skip.keys()))
                    all_checks = [
                        result('number-sequence', True),
                        result('logic-syllogism', True),
                        result('analogy', True),
                    ]
                    out = []
                    for item in all_checks:
                        key = (item['name'], bool(item.get('stream')))
                        if key in skip:
                            out.append(skip[key])
                            continue
                        if len(calls_seen) == 1 and item['name'] == 'logic-syllogism':
                            if mode == 'paused':
                                raise Paused()
                            if mode == 'cancelled':
                                raise Cancelled()
                            raise Paused()
                        kwargs['on_result'](item)
                        out.append(item)
                    return out

                with patch.object(model_tests, 'run_suite', side_effect=fake_suite):
                    job = reg.start(
                        [TARGET], False, Mock(),
                        lambda t: ('http://local/v1/chat/completions', t['id'], {}),
                        lambda t: 8192, suite='iq', background=False, owner_id='admin',
                    )
                if mode == 'interrupted':
                    raw_path = Path(reg.directory, job['id'] + '.json')
                    raw = json.loads(raw_path.read_text())
                    raw.update(status='running', owner_pid=999999999)
                    raw_path.write_text(json.dumps(raw))
                    reg = model_tests.Registry(reg.directory)
                    job = reg.get(job['id'])

                self.assertEqual(job['status'], mode)
                self.assertTrue(job['resumable'])
                self.assertEqual(len(job['results']), 1)
                self.assertGreater(job['remaining_checks'], 0)

                with patch.object(model_tests, 'run_suite', side_effect=fake_suite):
                    resumed = reg.resume(
                        job['id'], Mock(),
                        lambda t: ('http://local/v1/chat/completions', t['id'], {}),
                        lambda t: 8192, background=False, owner_id='admin',
                    )
                self.assertEqual(resumed['status'], 'completed')
                self.assertFalse(resumed['resumable'])
                self.assertEqual(resumed['remaining_checks'], 0)
                self.assertEqual(resumed['id'], job['id'])
                self.assertEqual(resumed['resume_count'], 1)
                self.assertEqual(calls_seen[1], {('number-sequence', False)})
                self.assertEqual(
                    [r['name'] for r in resumed['results']],
                    ['number-sequence', 'logic-syllogism', 'analogy'],
                )

    def test_run_suite_skips_completed_iq_checks_and_honors_pause_event(self):
        pause_event = threading.Event()
        prompts_sent = []

        class _Resp:
            status_code = 200

            def __init__(self, content):
                self._content = content

            def raise_for_status(self):
                pass

            def json(self):
                return {
                    'choices': [{'message': {'content': self._content}, 'finish_reason': 'stop'}],
                    'usage': {'prompt_tokens': 10, 'completion_tokens': 2, 'total_tokens': 12},
                }

        answers = {
            'number-sequence': 'C', 'logic-syllogism': 'B', 'analogy': 'B', 'odd-one-out': '100',
            'spatial-count': '12', 'conditional-logic': 'B', 'arithmetic': '100', 'letter-pattern': 'U',
            'deduction': 'Noor', 'rate-reasoning': '5', 'rule-testing': 'A 7', 'probability': '1/4',
        }
        order = list(answers.keys())

        should_pause = [True]

        def fake_post(url, json=None, **kwargs):
            idx = len(prompts_sent)
            prompts_sent.append(json['messages'][-1]['content'])
            if should_pause[0] and idx == 2 and not pause_event.is_set():
                pause_event.set()
            return _Resp('C B 100 12 U Noor 5 A 7 1/4')

        recorded_first = []
        with patch('tools.test_flm_model.requests.post', side_effect=fake_post), \
             patch('tools.test_flm_model._quiet', return_value=None):
            with self.assertRaises(Paused):
                run_suite(
                    'test-model', 'http://local/v1/chat/completions',
                    suite='iq', pause=pause_event, on_result=recorded_first.append,
                )

        self.assertEqual(len(recorded_first), 3)
        self.assertEqual([r['name'] for r in recorded_first], order[:3])

        skip_map = {(r['name'], bool(r.get('stream'))): r for r in recorded_first}
        recorded_second = []
        prompts_sent.clear()
        pause_event.clear()
        should_pause[0] = False

        with patch('tools.test_flm_model.requests.post', side_effect=fake_post), \
             patch('tools.test_flm_model._quiet', return_value=None):
            all_results = run_suite(
                'test-model', 'http://local/v1/chat/completions',
                suite='iq', pause=pause_event, skip_completed=skip_map,
                on_result=recorded_second.append,
            )

        self.assertEqual(len(prompts_sent), 9)
        self.assertEqual(len(recorded_second), 9)
        self.assertEqual([r['name'] for r in recorded_second], order[3:])
        self.assertEqual(len(all_results), 12)
        self.assertEqual([r['name'] for r in all_results], order)

    def test_workflow_resume_skips_completed_steps_and_replays_context(self):
        from tools import opencode_scenarios

        called_steps = []

        def fake_check(name, prompt, stream=False, **extra):
            called_steps.append((name, len(extra.get('messages') or [])))
            expected = extra.get('expected') or []
            calls = [{'id': f'call_{name}_{i}', 'name': fn, 'arguments': args}
                     for i, (fn, args) in enumerate(expected, 1)]
            return {'name': name, 'stream': stream, 'passed': True}, calls, 'ok'

        first_wf, first_steps = opencode_scenarios.scenarios()[0]
        first_name = f'opencode-{first_wf}-{first_steps[0]["name"]}'
        skip = {(first_name, False): {'name': first_name, 'stream': False, 'passed': True}}
        skipped_seen = []

        opencode_scenarios.run_workflows(
            fake_check, False,
            only={(f'opencode-{first_wf}-{s["name"]}', False) for s in first_steps},
            skip_completed=skip,
            on_skip=skipped_seen.append,
        )

        self.assertEqual([r['name'] for r in skipped_seen], [first_name])
        self.assertNotIn(first_name, [name for name, _ in called_steps])
        self.assertEqual(called_steps[0][0], f'opencode-{first_wf}-{first_steps[1]["name"]}')
        # System + step1 user + step1 assistant tool_calls + step1 tool outputs + step2 user
        self.assertGreaterEqual(called_steps[0][1], 5)

    def test_pause_and_resume_api_endpoints(self):
        from hearth.storage import database, settings_store

        with database.temporary_schema():
            settings_store.init_db()
            reg = model_tests.Registry(self.directory)
            job_id = 'c' * 32
            saved_job = {
                'id': job_id, 'status': 'paused', 'owner_pid': os.getpid(), 'owner_id': 'admin',
                'started_at': time.time() - 30, 'finished_at': time.time() - 5,
                'auto_repair': False, 'suite': 'iq', 'targets': [TARGET], 'total_checks': 12,
                'results': [{**result('number-sequence', True), 'backend': TARGET['backend'], 'model': TARGET['id'], 'attempt': 1}],
                'repairs': [], 'current_model': TARGET, 'current_check': None, 'error': None,
            }
            reg.save(saved_job)
            reg._refresh_from_disk()

            client = app.app.test_client()
            with client.session_transaction() as sess:
                sess.update(logged_in=True, user_id='admin', username='admin', role='admin',
                            last_activity=time.time(), login_csrf_token='test-csrf')

            inventory = [{'backend': TARGET['backend'], 'id': TARGET['id'], 'type': 'llm', 'loadable': True}]
            with patch.object(app, '_model_test_registry', reg), \
                 patch.object(app, '_test_model_inventory', return_value=inventory), \
                 patch.object(app._agent_tasks, 'busy', return_value=False), \
                 patch.object(reg, 'resume', return_value={**saved_job, 'status': 'loading', 'resume_count': 1}) as resume_mock, \
                 patch.object(app.users_store, 'get_user_by_id', return_value={'id': 'admin', 'username': 'admin', 'role': 'admin'}):
                resp = client.post(f'/api/model-tests/{job_id}/resume', headers={'X-CSRF-Token': 'test-csrf'})
                self.assertEqual(resp.status_code, 202)
                self.assertEqual(resp.get_json()['status'], 'loading')
                resume_mock.assert_called_once()

            with patch.object(app, '_model_test_registry', reg), \
                 patch.object(app, '_test_model_inventory', return_value=[]), \
                 patch.object(app._agent_tasks, 'busy', return_value=False), \
                 patch.object(app.users_store, 'get_user_by_id', return_value={'id': 'admin', 'username': 'admin', 'role': 'admin'}):
                missing_resp = client.post(f'/api/model-tests/{job_id}/resume', headers={'X-CSRF-Token': 'test-csrf'})
                self.assertEqual(missing_resp.status_code, 400)
                self.assertIn('no longer installed', missing_resp.get_json()['error'])

            with patch.object(app, '_model_test_registry', reg), \
                 patch.object(reg, 'pause', return_value={**saved_job, 'status': 'pausing'}) as pause_mock, \
                 patch.object(app.users_store, 'get_user_by_id', return_value={'id': 'admin', 'username': 'admin', 'role': 'admin'}):
                pause_resp = client.post(f'/api/model-tests/{job_id}/pause', headers={'X-CSRF-Token': 'test-csrf'})
                self.assertEqual(pause_resp.status_code, 200)
                self.assertEqual(pause_resp.get_json()['status'], 'pausing')
                pause_mock.assert_called_once_with(job_id, owner_id='admin')

    def test_program_solution_scenarios_cover_all_eleven_ecosystems_uniquely(self):
        from collections import Counter
        from hearth.models import model_test_bank

        cases = [c for c in model_test_bank.EXTENDED_CASES_BY_SUITE['coding_ext'] if c['id'].startswith('prog-')]
        counts = Counter(c['id'].split('-')[1] for c in cases)
        self.assertEqual(
            dict(sorted(counts.items())),
            {'c': 210, 'cpp': 210, 'dotnet': 210, 'emb': 210, 'groovy': 210,
             'java': 210, 'js': 210, 'node': 210, 'py': 210, 'ruby': 210, 'sql': 200},
        )
        self.assertEqual(len({c['id'] for c in cases}), 2300)
        self.assertEqual(len({c['prompt'].strip().lower() for c in cases}), 2300)
        self.assertEqual(len({c['description'].strip().lower() for c in cases}), 2300)
        by_id = {c['id']: c for c in cases}
        self.assertTrue(by_id['prog-py-lru-cache']['validator'](
            "from collections import OrderedDict\nclass LRUCache:\n    def get(self, k): self.d.move_to_end(k)\n    def put(self, k, v): self.d.popitem(last=False)\n"
        ))
        self.assertFalse(by_id['prog-py-lru-cache']['validator']("unrelated answer"))
        self.assertTrue(by_id['prog-emb-mmio-bits']['validator'](
            "static inline void reg_set_bits(volatile uint32_t *reg, uint32_t m){ *reg |= m; }\n"
            "static inline void reg_clear_bits(volatile uint32_t *reg, uint32_t m){ *reg &= ~m; }\n"
        ))
        self.assertTrue(by_id['prog-dotnet-span-csv']['validator'](
            "int SumCsvIntegers(ReadOnlySpan<char> line){ int i = line.IndexOf(','); int.TryParse(line.Slice(0, i), out var v); return v; }"
        ))
        self.assertTrue(by_id['prog-sql-write-upsert-conflict']['validator'](
            "INSERT INTO app_settings (key, value, updated_at) VALUES ($1, $2, NOW()) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = EXCLUDED.updated_at RETURNING *;"
        ))
        self.assertFalse(by_id['prog-sql-write-upsert-conflict']['validator']("unrelated answer"))
        self.assertTrue(by_id['prog-py-rw-atomic-fsync']['validator'](
            "import os, tempfile\ndef atomic_write_bytes(path, data):\n    with tempfile.NamedTemporaryFile(dir=os.path.dirname(path), delete=False) as f:\n        f.write(data); f.flush(); os.fsync(f.fileno()); tmp = f.name\n    os.replace(tmp, path)\n"
        ))
        # Verify operator-spacing and quote-style tolerance in program-solution validators
        self.assertTrue(by_id['prog-sql-tx-reclaim-stale-jobs']['validator'](
            "UPDATE job_queue SET status='pending', worker_id=NULL, attempts=attempts+1 "
            "WHERE status='running' AND lease_expires_at<NOW() AND attempts<max_attempts RETURNING id;"
        ))
        self.assertTrue(by_id['prog-node-cluster-primary']['validator'](
            'import cluster from "node:cluster";\nif (cluster.isPrimary) { cluster.fork(); cluster.on("exit", () => cluster.fork()); }'
        ))
        self.assertTrue(by_id['prog-ruby-rw-binary-pack']['validator'](
            'def write_frame(io, bytes)\n  io.write([bytes.bytesize].pack("N") + bytes)\nend\n'
            'def read_frame(io)\n  hdr = io.read(4); return nil unless hdr; io.read(hdr.unpack1("N"))\nend'
        ))

    def test_first_time_sql_seed_loads_all_builtin_scenarios(self):
        import uuid
        from psycopg import sql
        from hearth.models import model_test_bank
        from hearth.storage import database, model_test_scenario_store

        expected_catalog = model_test_bank.build_full_catalog()['scenarios']
        expected_ids = {s['id'] for s in expected_catalog}
        self.assertEqual(len(expected_catalog), len(expected_ids))
        self.assertGreaterEqual(len(expected_ids), 4623)

        # 1. Standard first-time setup path via database.init_schema()
        with database.temporary_schema():
            rows = model_test_scenario_store.list_builtin_catalog()
            self.assertEqual({r['id'] for r in rows}, expected_ids)
            prog_rows = [r for r in rows if r['id'].startswith('prog-')]
            self.assertEqual(len(prog_rows), 2300)
            sql_rows = [r for r in rows if r['id'].startswith('prog-sql-')]
            self.assertEqual(len(sql_rows), 200)

        # 2. Standalone SQL execution on a completely empty schema (no database_schema.sql)
        seed_sql = database.MODEL_TEST_CATALOG_SEED_PATH.read_text(encoding='utf-8')
        bare_schema = 'hearth_seed_test_' + uuid.uuid4().hex
        with database.connect(autocommit=True) as conn:
            conn.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(bare_schema)))
        try:
            with database.connect() as conn:
                conn.execute(sql.SQL('SET LOCAL search_path TO {}').format(sql.Identifier(bare_schema)))
                conn.execute(seed_sql)
                first_count = conn.execute('SELECT COUNT(*) AS c FROM model_test_catalog').fetchone()['c']
                # Re-running the SQL seed must remain idempotent
                conn.execute(seed_sql)
                second_count = conn.execute('SELECT COUNT(*) AS c FROM model_test_catalog').fetchone()['c']
            self.assertEqual(first_count, len(expected_ids))
            self.assertEqual(second_count, len(expected_ids))
        finally:
            with database.connect(autocommit=True) as conn:
                conn.execute(sql.SQL('DROP SCHEMA IF EXISTS {} CASCADE').format(sql.Identifier(bare_schema)))
