"""Read the attention shape of a GGUF model from its header, without loading weights.

Used to estimate the KV-cache memory a context window needs before a load starts, so a
load that cannot fit is refused with a clear message instead of crashing llama-server.
"""
import struct

_SCALARS = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?',
            10: '<Q', 11: '<q', 12: '<d'}
_WANTED = ('block_count', 'attention.head_count', 'attention.head_count_kv',
           'attention.key_length', 'attention.value_length', 'embedding_length')


def _read_string(handle):
    (length,) = struct.unpack('<Q', handle.read(8))
    return handle.read(length).decode('utf-8', 'replace')


def _read_value(handle, kind):
    if kind in _SCALARS:
        fmt = _SCALARS[kind]
        return struct.unpack(fmt, handle.read(struct.calcsize(fmt)))[0]
    if kind == 8:
        return _read_string(handle)
    if kind == 9:
        element, count = struct.unpack('<IQ', handle.read(12))
        return [_read_value(handle, element) for _ in range(count)]
    raise ValueError(f'unsupported GGUF value type {kind}')


def attention_shape(path: str) -> dict | None:
    """Layer count, head counts (per layer), and head sizes, or None if unreadable."""
    try:
        with open(path, 'rb') as handle:
            if handle.read(4) != b'GGUF':
                return None
            (_version,) = struct.unpack('<I', handle.read(4))
            _tensors, count = struct.unpack('<QQ', handle.read(16))
            found = {}
            for _ in range(count):
                key = _read_string(handle)
                (kind,) = struct.unpack('<I', handle.read(4))
                value = _read_value(handle, kind)
                for suffix in _WANTED:
                    if key.endswith('.' + suffix):
                        found[suffix] = value
                if len(found) == len(_WANTED):
                    break
    except (OSError, ValueError, struct.error):
        return None
    if len(found) < len(_WANTED):
        return None
    return found


def kv_bytes_per_token(path: str, bytes_per_element: int = 2) -> int | None:
    """KV-cache bytes one token of context costs in an f16 cache, or None if unknown.

    Layers that have no KV heads (recurrent or shared layers, marked 0) cost nothing.
    """
    shape = attention_shape(path)
    if shape is None:
        return None
    kv_heads = shape['attention.head_count_kv']
    if not isinstance(kv_heads, list):
        kv_heads = [kv_heads] * shape['block_count']
    head_count = shape['attention.head_count']
    if isinstance(head_count, list):
        head_count = max(head_count) if head_count else 1
    key_len = shape.get('attention.key_length') or (
        shape['embedding_length'] // max(1, int(head_count)))
    value_len = shape.get('attention.value_length') or key_len
    return sum(int(heads) for heads in kv_heads) * (int(key_len) + int(value_len)) * bytes_per_element


def architecture(path: str) -> str | None:
    """general.architecture from the GGUF header, or None if unreadable."""
    shape = None
    try:
        with open(path, 'rb') as handle:
            if handle.read(4) != b'GGUF':
                return None
            handle.read(4)
            _tensors, count = struct.unpack('<QQ', handle.read(16))
            for _ in range(count):
                key = _read_string(handle)
                (kind,) = struct.unpack('<I', handle.read(4))
                value = _read_value(handle, kind)
                if key == 'general.architecture':
                    shape = value
                    break
    except (OSError, ValueError, struct.error):
        return None
    return shape if isinstance(shape, str) else None


def trained_context_length(path: str) -> int | None:
    """The model's trained context window (`<arch>.context_length`), or None if unreadable."""
    try:
        with open(path, 'rb') as handle:
            if handle.read(4) != b'GGUF':
                return None
            (_version,) = struct.unpack('<I', handle.read(4))
            _tensors, count = struct.unpack('<QQ', handle.read(16))
            for _ in range(count):
                key = _read_string(handle)
                (kind,) = struct.unpack('<I', handle.read(4))
                value = _read_value(handle, kind)
                if key.endswith('.context_length') and isinstance(value, int) and not isinstance(value, bool):
                    return value
    except (OSError, ValueError, struct.error):
        return None
    return None
