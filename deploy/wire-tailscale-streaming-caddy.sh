#!/usr/bin/env bash
# Ensure all Hearth Caddy backend gateways flush SSE streams immediately (`flush_interval -1`)
# and expose q38rocm (:8008) on loopback HTTPS port :8451.
set -euo pipefail

CADDYFILE="${CADDYFILE:-/etc/caddy/Caddyfile}"
Q38_CADDY_PORT="${HEARTH_Q38ROCM_CADDY_PORT:-8451}"
Q38_UPSTREAM_PORT="${HEARTH_Q38ROCM_PORT:-8008}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "Run with sudo: sudo bash $0" >&2
  exit 1
fi

if [[ ! -f "${CADDYFILE}" ]]; then
  echo "Caddyfile not found at ${CADDYFILE}" >&2
  exit 1
fi

BACKUP="${CADDYFILE}.bak.$(date +%Y%m%d%H%M%S)"
cp "${CADDYFILE}" "${BACKUP}"
echo "Backed up ${CADDYFILE} -> ${BACKUP}"

python3 - "${CADDYFILE}" "${Q38_CADDY_PORT}" "${Q38_UPSTREAM_PORT}" <<'PY'
import re
import sys

caddyfile, q38_ext, q38_up = sys.argv[1], sys.argv[2], sys.argv[3]
with open(caddyfile, "r", encoding="utf-8") as fh:
    text = fh.read()

changed = False

# 1. Upgrade bare `reverse_proxy @label <target>` lines to include `flush_interval -1`.
def _add_flush(match: re.Match) -> str:
    global changed
    indent, label, target = match.group(1), match.group(2), match.group(3)
    changed = True
    return (
        f"{indent}reverse_proxy @{label} {target} {{\n"
        f"{indent}\tflush_interval -1\n"
        f"{indent}}}"
    )

text = re.sub(
    r'^([ \t]*)reverse_proxy\s+@(\w+)\s+([^\s{]+)[ \t]*$',
    _add_flush,
    text,
    flags=re.MULTILINE,
)

# 2. Add authenticated :8451 -> localhost:8008 block for q38rocm if missing.
if f":{q38_ext}" not in text:
    hdr = None
    for ref_port in ("8450", "8448", "8447", "8446", "8445", "8444", "9443"):
        match = re.search(rf"^([^\n{{]*):{ref_port}([^\n{{]*)\{{", text, re.MULTILINE)
        if match:
            hdr = match.group(0).replace(f":{ref_port}", f":{q38_ext}").rstrip("{ ").strip()
            break
    if not hdr:
        hdr = f"localhost:{q38_ext}, 127.0.0.1:{q38_ext}"
    block = (
        f"\n{hdr} {{\n"
        "\tbind 127.0.0.1\n"
        "\ttls internal\n"
        "\tlog {\n"
        "\t\toutput file /var/log/caddy/access.jsonl\n"
        "\t\tformat json\n"
        "\t}\n"
        "\troute {\n"
        "\t\timport client_auth\n"
        f"\t\treverse_proxy @opencode localhost:{q38_up} {{\n"
        "\t\t\tflush_interval -1\n"
        "\t\t}\n"
        f"\t\treverse_proxy @vscode localhost:{q38_up} {{\n"
        "\t\t\tflush_interval -1\n"
        "\t\t}\n"
        f"\t\treverse_proxy @lan localhost:{q38_up} {{\n"
        "\t\t\tflush_interval -1\n"
        "\t\t}\n"
        "\t\trespond 401\n"
        "\t}\n"
        "}\n"
    )
    marker = "# END Hearth authenticated backend proxies"
    if marker in text:
        text = text.replace(marker, block + marker, 1)
    else:
        text = text.rstrip() + "\n" + block
    changed = True
    print(f"Added authenticated :{q38_ext} -> localhost:{q38_up} (q38rocm) block to {caddyfile}")
else:
    print(f"Port :{q38_ext} already configured in {caddyfile}")

if changed:
    with open(caddyfile, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"Updated {caddyfile} with unbuffered streaming (`flush_interval -1`) across all backend gateways.")
else:
    print(f"{caddyfile} already up to date.")
PY

python3 "$(dirname "$0")/../tools/restrict_backend_listeners.py" --file "${CADDYFILE}"
caddy validate --config "${CADDYFILE}" --adapter caddyfile
systemctl reload caddy
echo "Caddy reloaded cleanly. Re-wire shims and sync OpenCode Desktop config as your regular user:"
echo "  systemctl --user restart lmstudio-shim.service kobold-shim.service llamacpp-shim.service hearth-npu-shim.service && python3 tools/sync_opencode_config.py"
