#!/usr/bin/env bash
# Wire Hearth-NPU (:52630) into /etc/caddy/Caddyfile on authenticated HTTPS port :8450,
# validate and reload Caddy, and restart hearth-npu.service.
set -euo pipefail

CADDYFILE="${CADDYFILE:-/etc/caddy/Caddyfile}"
NPU_CADDY_PORT="${HEARTH_NPU_CADDY_PORT:-8450}"
NPU_UPSTREAM_PORT="${HEARTH_NPU_PORT:-52630}"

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

python3 - "${CADDYFILE}" "${NPU_CADDY_PORT}" "${NPU_UPSTREAM_PORT}" <<'PY'
import re
import sys

caddyfile, ext_port, upstream_port = sys.argv[1], sys.argv[2], sys.argv[3]
with open(caddyfile, "r", encoding="utf-8") as fh:
    text = fh.read()

if f":{ext_port}" in text:
    print(f"Port :{ext_port} is already configured in {caddyfile}; leaving file unchanged.")
    sys.exit(0)

hdr = None
for ref_port in ("8448", "8447", "8446", "8445", "8444"):
    match = re.search(rf"^([^\n{{]*):{ref_port}([^\n{{]*)\{{", text, re.MULTILINE)
    if match:
        hdr = match.group(0).replace(f":{ref_port}", f":{ext_port}").rstrip("{ ").strip()
        break

if not hdr:
    hdr = f"localhost:{ext_port}, 127.0.0.1:{ext_port}"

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
    f"\t\treverse_proxy @opencode localhost:{upstream_port} {{\n\t\t\tflush_interval -1\n\t\t}}\n"
    f"\t\treverse_proxy @vscode localhost:{upstream_port} {{\n\t\t\tflush_interval -1\n\t\t}}\n"
    f"\t\treverse_proxy @lan localhost:{upstream_port} {{\n\t\t\tflush_interval -1\n\t\t}}\n"
    "\t\trespond 401\n"
    "\t}\n"
    "}\n"
)

marker = "# END Hearth authenticated backend proxies"
if marker in text:
    text = text.replace(marker, block + marker, 1)
else:
    text = text.rstrip() + "\n" + block

with open(caddyfile, "w", encoding="utf-8") as fh:
    fh.write(text)

print(f"Added authenticated :{ext_port} -> localhost:{upstream_port} block to {caddyfile}")
PY

python3 "$(dirname "$0")/../tools/restrict_backend_listeners.py" --file "${CADDYFILE}"
caddy validate --config "${CADDYFILE}" --adapter caddyfile
systemctl reload caddy

if [[ -f /etc/systemd/system/hearth-npu.service ]]; then
  systemctl restart hearth-npu.service
  echo "Restarted system hearth-npu.service"
elif [[ -n "${SUDO_USER:-}" ]]; then
  target_uid=$(id -u "${SUDO_USER}")
  target_home=$(getent passwd "${SUDO_USER}" | cut -d: -f6)
  if [[ -f "${target_home}/.config/systemd/user/hearth-npu.service" ]]; then
    sudo -u "${SUDO_USER}" \
      XDG_RUNTIME_DIR="/run/user/${target_uid}" \
      DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/${target_uid}/bus" \
      systemctl --user restart hearth-npu.service || true
    echo "Restarted user hearth-npu.service"
  fi
fi

echo "Done. Next, run as your regular user (or let the agent run it):"
echo "  systemctl --user restart hearth-npu-shim.service"
