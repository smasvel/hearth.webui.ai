"""Lemonade loads must fit the requested KV cache in available RAM.

Live report: 'llama-server crashed during loading' for Inkling 2 Mini Astral at 65,536
tokens on a CPU backend. The check refuses a window that cannot fit and names the
largest one that does, instead of letting llama-server die mid-load.
"""
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hearth.backends import gguf_header
from hearth.backends import lemonade_client as lemonade


def _write_gguf(path, pairs):
    def string(text):
        raw = text.encode()
        return struct.pack('<Q', len(raw)) + raw
    body = b''
    for key, kind, value in pairs:
        body += string(key) + struct.pack('<I', kind)
        if kind == 4:
            body += struct.pack('<I', value)
        elif kind == 8:
            body += string(value)
        elif kind == 9:
            element, items = value
            body += struct.pack('<IQ', element, len(items))
            body += b''.join(struct.pack('<I', item) for item in items)
    Path(path).write_bytes(b'GGUF' + struct.pack('<I', 3) + struct.pack('<QQ', 0, len(pairs)) + body)


class KvBytesTests(unittest.TestCase):
    def test_per_token_cost_matches_layers_heads_and_head_size(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'm.gguf'
            _write_gguf(path, [
                ('arch.block_count', 4, 2),
                ('arch.attention.head_count', 9, (4, (4, 4))),
                ('arch.attention.head_count_kv', 9, (4, (2, 2))),
                ('arch.attention.key_length', 4, 128),
                ('arch.attention.value_length', 4, 128),
                ('arch.embedding_length', 4, 512),
            ])
            # 2 layers x 2 kv heads x (128 + 128) x 2 bytes
            self.assertEqual(gguf_header.kv_bytes_per_token(str(path)), 2 * 2 * 256 * 2)

    def test_unreadable_file_is_unknown_not_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / 'bad.gguf'
            bad.write_bytes(b'not gguf')
            self.assertIsNone(gguf_header.kv_bytes_per_token(str(bad)))


class ContextFitTests(unittest.TestCase):
    """KV 1,000 bytes per token, no overhead: a window of N tokens needs 1,000 * N bytes."""

    def _refusal(self, context, available_bytes):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'model.gguf'
            path.write_bytes(b'\0' * 1_000_000)
            with patch.object(lemonade, '_get_checkpoint', return_value='org/repo:model.gguf'), \
                 patch.object(lemonade, '_local_gguf_path', return_value=str(path)), \
                 patch.object(gguf_header, 'kv_bytes_per_token', return_value=1000), \
                 patch.object(lemonade, '_CONTEXT_LOAD_OVERHEAD_BYTES', 0), \
                 patch.object(lemonade.psutil, 'virtual_memory') as vm:
                vm.return_value.available = available_bytes
                return lemonade.context_memory_refusal('m', context)

    def test_fitting_context_is_allowed(self):
        # 1,000 * 8192 = 8,192,000 bytes needed
        self.assertIsNone(self._refusal(8192, 10_000_000))

    def test_weights_do_not_count_because_they_are_memory_mapped(self):
        self.assertIsNone(self._refusal(8192, 9_000_000))

    def test_oversized_context_is_refused_with_the_largest_that_fits(self):
        # 65,536 needs 65,536,000; 16,384 needs 16,384,000 (fits in 20,000,000)
        message = self._refusal(65536, 20_000_000)
        self.assertIsNotNone(message)
        self.assertIn('65536', message)
        self.assertIn('largest window that fits now is 16384', message)

    def test_nothing_fits_says_to_free_memory(self):
        self.assertIn('Free memory first', self._refusal(65536, 1_500_000))

    def test_unknown_checkpoint_never_blocks(self):
        with patch.object(lemonade, '_get_checkpoint', return_value=None):
            self.assertIsNone(lemonade.context_memory_refusal('m', 65536))

    def test_no_context_requested_never_blocks(self):
        self.assertIsNone(lemonade.context_memory_refusal('m', None))


class ArchitectureTests(unittest.TestCase):
    def test_architecture_is_read_from_the_header(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'm.gguf'
            _write_gguf(path, [('general.architecture', 8, 'inkling2_loop')])
            self.assertEqual(gguf_header.architecture(str(path)), 'inkling2_loop')

    def test_startup_hint_names_the_architecture(self):
        with patch.object(lemonade, '_get_checkpoint', return_value='org/repo:m.gguf'), \
             patch.object(lemonade, '_local_gguf_path', return_value='/x/m.gguf'), \
             patch.object(gguf_header, 'architecture', return_value='inkling2_loop'):
            hint = lemonade._startup_failure_hint('m', 4096)
        self.assertIn("'inkling2_loop'", hint)
        self.assertIn('LM Studio can run this model', hint)
        self.assertIn('unlikely to be the cause', hint)


if __name__ == '__main__':
    unittest.main()
