#!/usr/bin/env bash
# Configure UFW to block all incoming LAN traffic and allow Hearth (Tailscale
# Serve port 8443) and SSH (port 22) only from explicitly allowlisted IPs.
#
# Usage:
#   sudo ./deploy/setup-ufw-allowlist.sh <ip1> [ip2 ...]
#   sudo ./deploy/setup-ufw-allowlist.sh --from-hearth
#
# Optional environment variables:
#   TAILSCALE_IFACE  Interface name (default: tailscale0)
#   HEARTH_PORT      Tailscale Serve port for Hearth (default: 8443)
#   SSH_PORT         SSH port (default: 22)
#   EXTRA_PORTS      Space-separated additional Tailscale ports to allow
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TAILSCALE_IFACE="${TAILSCALE_IFACE:-tailscale0}"
HEARTH_PORT="${HEARTH_PORT:-8443}"
SSH_PORT="${SSH_PORT:-22}"
EXTRA_PORTS="${EXTRA_PORTS:-}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "Error: run this script with sudo." >&2
  exit 1
fi

if ! command -v ufw >/dev/null 2>&1; then
  echo "Error: ufw is not installed. Install it with: sudo apt install ufw" >&2
  exit 1
fi

IPS=()
if [[ "${1:-}" == "--from-hearth" ]]; then
  PYTHON_BIN="${APP_ROOT}/.venv/bin/python"
  if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "Error: ${PYTHON_BIN} not found." >&2
    exit 1
  fi
  while IFS= read -r ip; do
    [[ -n "${ip}" && "${ip}" != "127.0.0.1" && "${ip}" != "::1" ]] && IPS+=("${ip}")
  done < <(
    cd "${APP_ROOT}" && "${PYTHON_BIN}" -c \
      "from hearth.backends import gateway_access; print('\n'.join(gateway_access.load()['ips']))"
  )
else
  for arg in "$@"; do
    # Strip any accidental trailing semicolons or commas
    cleaned="${arg//;/}"
    cleaned="${cleaned//,/}"
    [[ -n "${cleaned}" && "${cleaned}" != "127.0.0.1" && "${cleaned}" != "::1" ]] && IPS+=("${cleaned}")
  done
fi

if [[ "${#IPS[@]}" -eq 0 ]]; then
  echo "Usage: sudo $0 <tailscale-ip-1> [tailscale-ip-2 ...]" >&2
  echo "   or: sudo $0 --from-hearth" >&2
  echo "Refusing to enable default-deny firewall with no allowlisted IPs." >&2
  exit 1
fi

echo "Configuring UFW on interface ${TAILSCALE_IFACE} for IPs: ${IPS[*]}"

ufw default deny incoming
ufw default allow outgoing

for ip in "${IPS[@]}"; do
  ufw allow in on "${TAILSCALE_IFACE}" from "${ip}" to any port "${HEARTH_PORT}" proto tcp
  ufw allow in on "${TAILSCALE_IFACE}" from "${ip}" to any port "${SSH_PORT}" proto tcp
  for port in ${EXTRA_PORTS}; do
    ufw allow in on "${TAILSCALE_IFACE}" from "${ip}" to any port "${port}" proto tcp
  done
done

# Explicitly block direct LAN access to Hearth's port 5443
ufw deny 5443/tcp

ufw --force enable
ufw status numbered
