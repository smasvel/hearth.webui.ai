"""Wire Caddy's existing authenticated LM Studio routes through its compatibility proxy.

Run as the user service's ExecStartPost so routing is restored at login/boot without
editing root-owned files or changing credentials. Other backends are untouched.
"""
import sys
import time
import requests


def upstream_paths(value, path="", port=1234):
    if isinstance(value, dict):
        for key, item in value.items():
            child = path + '/' + key
            if key == 'dial' and item in (f'localhost:{port}', f'127.0.0.1:{port}'):
                yield child
            else:
                yield from upstream_paths(item, child, port)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from upstream_paths(item, path + '/' + str(index), port)


def reverse_proxy_paths(value, path=""):
    """Yield JSON pointer paths for all Caddy reverse_proxy handlers lacking immediate flush."""
    if isinstance(value, dict):
        if value.get('handler') == 'reverse_proxy' and value.get('flush_interval') != -1:
            yield path
        for key, item in value.items():
            yield from reverse_proxy_paths(item, path + '/' + key)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from reverse_proxy_paths(item, path + '/' + str(index))


def enable_streaming_flush(*, quiet_if_empty=False):
    """Ensure every live Caddy reverse_proxy handler flushes SSE chunks immediately (-1)."""
    base = 'http://127.0.0.1:2019/config/apps/http/servers'
    response = requests.get(base, timeout=3)
    response.raise_for_status()
    paths = list(reverse_proxy_paths(response.json()))
    for path in paths:
        result = requests.put(base + path + '/flush_interval', json=-1, timeout=5)
        result.raise_for_status()
    if paths or not quiet_if_empty:
        print(f'Hearth Caddy streaming flush ready ({len(paths)} reverse proxies updated).', flush=True)
    return len(paths)


def wire(port=1234, proxy=13307, *, quiet_if_empty=False):
    base = 'http://127.0.0.1:2019/config/apps/http/servers'
    response = requests.get(base, timeout=3)
    response.raise_for_status()
    config = response.json()
    paths = list(upstream_paths(config, port=port))
    for path in paths:
        result = requests.patch(base + path, json=f'127.0.0.1:{proxy}', timeout=5)
        result.raise_for_status()
    flushed = 0
    for rp_path in reverse_proxy_paths(config):
        result = requests.put(base + rp_path + '/flush_interval', json=-1, timeout=5)
        result.raise_for_status()
        flushed += 1
    if paths or flushed or not quiet_if_empty:
        print(f'Hearth proxy routing ready ({len(paths)} upstreams updated, {flushed} flush_interval set).', flush=True)
    return len(paths)


if __name__ == '__main__':
    for attempt in range(30):
        try:
            if sys.argv[1:] == ["llamacpp"]:
                wire(5016, 13309)
            elif sys.argv[1:] in (["hearth_npu"], ["hearth-npu"]):
                wire(52630, 13310)
            elif sys.argv[1:] == ["flush"]:
                enable_streaming_flush()
            else:
                wire()
            break
        except requests.RequestException as exc:
            if attempt == 29:
                # Caddy's admin endpoint being down must not restart the whole
                # compatibility proxy — the shim still serves its loopback port for
                # Hearth's live tests and chat, so degrade to unwired routing.
                print(f'Hearth proxy routing skipped: Caddy admin unavailable ({exc}).',
                      file=sys.stderr, flush=True)
                break
            time.sleep(1)
