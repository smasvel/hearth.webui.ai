"""Keep Hearth's legacy Caddy routes private without changing unrelated sites."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import re
import sys
import urllib.error
import urllib.request

PORTS = {8443, 8444, 8445, 8446, 8447, 8448, 8450, 8451, 9443}
UPSTREAMS = {1234, 13305, 13306, 13307, 13308, 13309, 13310, 5001, 5016,
             8000, 8008, 52625, 52626, 52630}
ADMIN = "http://127.0.0.1:2019/config/apps/http/servers"


def loopback_sites(text):
    """Add an explicit socket bind, including for pre-existing generated blocks."""
    lines = text.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if not re.search(r':(?:' + '|'.join(map(str, PORTS)) + r')\s*\{\s*$', line):
            continue
        end = next((j for j in range(i+1, len(lines)) if lines[j].startswith("}")), None)
        if end is None:
            continue
        body = ''.join(lines[i+1:end])
        if 'import client_auth' not in body or 'reverse_proxy' not in body:
            continue
        binds = [j for j in range(i+1, end) if lines[j].strip().startswith('bind ')]
        if binds:
            for j in binds:
                lines[j] = '\tbind 127.0.0.1\n'
        else:
            lines[i] += '\tbind 127.0.0.1\n'
    return ''.join(lines)


def upstreams(obj):
    if isinstance(obj, dict):
        if 'dial' in obj:
            yield obj['dial']
        for value in obj.values():
            yield from upstreams(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from upstreams(value)


def restrict(servers):
    changed = []
    for cfg in servers.values():
        targets = set(upstreams(cfg.get('routes', [])))
        if not targets or not all(t in {f'{host}:{p}' for host in ('localhost','127.0.0.1','[::1]')
                                       for p in UPSTREAMS} for t in targets):
            continue
        for i, addr in enumerate(cfg.get('listen', [])):
            host, _, port = addr.rpartition(':')
            if port.isdigit() and int(port) in PORTS and host not in ('127.0.0.1','[::1]'):
                cfg['listen'][i] = '127.0.0.1:' + port
                changed.append(port)
    return changed


def apply():
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with http.open(ADMIN, timeout=4) as response:
        original = response.read()
        tag = response.headers.get('ETag')
    servers = json.loads(original)
    changed = restrict(servers)
    if not changed:
        return
    headers = {'Content-Type': 'application/json'}
    if tag:
        headers['If-Match'] = tag
    elif http.open(ADMIN, timeout=4).read() != original:
        raise RuntimeError('Caddy configuration changed during inspection')
    def update(data):
        req = urllib.request.Request(ADMIN, json.dumps(data).encode(), headers, method='PATCH')
        with http.open(req, timeout=20):
            pass

    try:
        update(servers)
    except urllib.error.HTTPError as exc:
        if b'address already in use' not in exc.read():
            raise
        # An existing wildcard listener must release the socket before binding
        # its loopback replacement. Keep all unrelated virtual servers running.
        before = json.loads(original)
        remaining = {k:v for k,v in before.items() if servers[k] == v}
        if any(len(before[k]['listen']) != 1 for k in before if k not in remaining):
            raise RuntimeError('Refusing to interrupt a shared listener')
        update(remaining)
        with http.open(ADMIN, timeout=4) as response:
            if json.load(response) != remaining:
                raise RuntimeError('Caddy configuration changed while rebinding')
            if tag:
                headers['If-Match'] = response.headers['ETag']
        update(servers)
    print('Restricted Caddy ports', ', '.join(changed))


def persist(path):
    path = path.resolve(strict=True)
    original = path.read_text()
    updated = loopback_sites(original)
    if updated == original:
        return
    stat = path.stat()
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', delete=False) as tmp:
        tmp.write(updated)
    staged = Path(tmp.name)
    try:
        # Adapt offline first. Never print the JSON because it contains credentials.
        subprocess.run(["caddy", "adapt", "--adapter", "caddyfile", "--config", str(staged)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if path.read_text() != original:
            raise RuntimeError("Caddyfile changed while validating")
        if os.geteuid() == 0:
            os.chown(staged, stat.st_uid, stat.st_gid)
        staged.chmod(stat.st_mode & 0o777)
        backup = path.with_name(path.name + ".before-loopback")
        if not backup.exists():
            os.link(path, backup)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--file', type=Path, help='Migrate the saved Caddyfile instead of live listeners')
    args = parser.parse_args()
    try:
        if args.file:
            persist(args.file)
        else:
            apply()
    except (OSError, subprocess.CalledProcessError) as error:
        sys.exit(f'Could not restrict Caddy listeners ({error})')
