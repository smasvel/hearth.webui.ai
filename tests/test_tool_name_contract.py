"""Tool-call names must match the tools the client offered.

Live gap (Inkling 2 Mini model test, file-edit-contract): only `edit` was offered, but
the model called `bash`. OpenCode rejects unknown tool names.
"""
import json
import unittest

from hearth.compat import tool_name_contract as tnc


def _tools(*names):
    return {'tools': [{'type': 'function', 'function': {'name': n, 'parameters': {}}} for n in names]}


def _completion(*calls, finish='tool_calls'):
    return {'choices': [{'index': 0, 'finish_reason': finish, 'message': {
        'role': 'assistant', 'content': None,
        'tool_calls': [{'id': f'c{i}', 'type': 'function',
                        'function': {'name': n, 'arguments': a}} for i, (n, a) in enumerate(calls)]}}]}


def _sse(*deltas, finish=None):
    lines = []
    for i, delta in enumerate(deltas):
        fin = finish if i == len(deltas) - 1 else None
        event = {'choices': [{'index': 0, 'delta': delta, 'finish_reason': fin}]}
        lines.append(b'data: ' + json.dumps(event).encode() + b'\n')
    lines.append(b'data: [DONE]\n')
    return lines


class CanonicalNameTests(unittest.TestCase):
    def test_offered_names_pass_through(self):
        self.assertEqual(tnc.canonical_name('edit', {'edit'}), 'edit')

    def test_case_and_quotes_are_normalized(self):
        self.assertEqual(tnc.canonical_name('"Edit"', {'edit'}), 'edit')

    def test_shell_aliases_map_to_the_offered_name(self):
        self.assertEqual(tnc.canonical_name('bash', {'shell'}), 'shell')
        self.assertEqual(tnc.canonical_name('execute', {'bash'}), 'bash')

    def test_unmappable_name_is_none(self):
        self.assertIsNone(tnc.canonical_name('bash', {'edit'}))


class CompletionTests(unittest.TestCase):
    def test_alias_is_renamed_to_the_offered_tool(self):
        payload = _completion(('bash', '{"command":"ls"}'))
        body = _tools('shell')
        self.assertTrue(tnc.repair_completion(payload, body))
        self.assertEqual(payload['choices'][0]['message']['tool_calls'][0]['function']['name'], 'shell')

    def test_unoffered_call_is_dropped_and_turn_stops(self):
        payload = _completion(('bash', '{"command":"cat src/invoice.py"}'))
        self.assertTrue(tnc.repair_completion(payload, _tools('edit')))
        choice = payload['choices'][0]
        self.assertNotIn('tool_calls', choice['message'])
        self.assertEqual(choice['finish_reason'], 'stop')

    def test_mixed_turn_keeps_the_offered_call(self):
        payload = _completion(('bash', '{}'), ('edit', '{"path":"a"}'))
        self.assertTrue(tnc.repair_completion(payload, _tools('edit')))
        calls = payload['choices'][0]['message']['tool_calls']
        self.assertEqual([c['function']['name'] for c in calls], ['edit'])
        self.assertEqual(payload['choices'][0]['finish_reason'], 'tool_calls')

    def test_no_tools_offered_leaves_the_response_alone(self):
        payload = _completion(('bash', '{}'))
        self.assertFalse(tnc.repair_completion(payload, {'messages': []}))
        self.assertEqual(payload['choices'][0]['message']['tool_calls'][0]['function']['name'], 'bash')

    def test_valid_offered_call_is_unchanged(self):
        payload = _completion(('edit', '{"path":"a"}'))
        self.assertFalse(tnc.repair_completion(payload, _tools('edit')))


class StreamTests(unittest.TestCase):
    def test_alias_is_renamed_across_fragments(self):
        lines = _sse(
            {'tool_calls': [{'index': 0, 'function': {'name': 'bash', 'arguments': ''}}]},
            {'tool_calls': [{'index': 0, 'function': {'arguments': '{"command":"ls"}'}}]},
            finish='tool_calls')
        out = tnc.repair_sse(lines, _tools('shell'))
        first = json.loads(out[0][6:])
        self.assertEqual(first['choices'][0]['delta']['tool_calls'][0]['function']['name'], 'shell')

    def test_unoffered_stream_call_is_removed_and_finish_fixed(self):
        lines = _sse(
            {'tool_calls': [{'index': 0, 'function': {'name': 'bash', 'arguments': ''}}]},
            {'tool_calls': [{'index': 0, 'function': {'arguments': '{"command":"ls"}'}}]},
            finish='tool_calls')
        out = tnc.repair_sse(lines, _tools('edit'))
        events = [json.loads(line[6:]) for line in out if line.startswith(b'data: {')]
        for event in events:
            self.assertNotIn('tool_calls', event['choices'][0]['delta'])
        self.assertEqual(events[-1]['choices'][0]['finish_reason'], 'stop')

    def test_done_marker_and_text_lines_pass_through(self):
        lines = _sse({'content': 'hi'}, finish='stop')
        self.assertEqual(tnc.repair_sse(lines, _tools('edit')), lines)


if __name__ == '__main__':
    unittest.main()
