#!/usr/bin/env bash
set -euo pipefail
if [[ $EUID -ne 0 ]]; then
  echo 'Run this script with sudo in your terminal.' >&2
  exit 1
fi
if [[ ${1:-} == --base-only ]]; then
  target_user=${SUDO_USER:-}
  if [[ -z $target_user || $target_user == root ]]; then
    echo 'Run with sudo from the account that will run Hearth.' >&2
    exit 1
  fi
  apt-get update
  apt-get install -y python3 python3-venv docker.io docker-compose-v2 acl curl ffmpeg
  systemctl enable --now docker.service
  usermod -aG docker "$target_user"
  echo "Base dependencies installed. Log out and back in before running deploy/install-first-time.sh."
  exit 0
fi
if [[ $# -ne 0 ]]; then
  echo 'Usage: sudo bash deploy/install-host-deps.sh [--base-only]' >&2
  exit 1
fi
# Resolve the invoking account and checkout for full-backend setup.
target_user=${SUDO_USER:-}
if [[ -z $target_user || $target_user == root ]]; then
  echo 'Run with sudo from the account that will run Hearth.' >&2
  exit 1
fi
target_home=$(getent passwd "$target_user" | cut -d: -f6)
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
render_template() {
  python3 - "$1" "$2" "$target_user" "$target_home" "$project_dir" <<'PYTHON'
from pathlib import Path
import sys
source, destination, user, home, project = sys.argv[1:]
text = Path(source).read_text()
for key, value in [('HEARTH_PROJECT_DIR', project), ('HEARTH_HOME', home), ('HEARTH_USER', user)]:
    text = text.replace(key, value)
Path(destination).write_text(text)
PYTHON
}
apt-get update
apt-get install -y python3 python3-venv docker.io docker-compose-v2 acl curl git ffmpeg lynis caddy build-essential cmake pkg-config libatomic1 libvulkan1 mesa-vulkan-drivers vulkan-tools libsndfile1 espeak-ng software-properties-common libtcmalloc-minimal4t64
systemctl enable --now docker.service
# Generate the authenticated model gateway: random per-client bearer tokens (used as the
# apiKey in the OpenCode/Continue configs), the Caddyfile blocks, and Caddy's local CA.
# Existing tokens are preserved, and a legacy hand-installed block is left untouched.
# This runs before the optional backend packages so a missing FastFlowLM bundle cannot
# leave the gateway half-configured.
if command -v caddy >/dev/null; then
  python3 "${project_dir}/tools/caddy_gateway_setup.py" \
    --state-file "${target_home}/.local/share/hearth/Caddyfile" \
    --owner "$target_user" \
    --system-file /etc/caddy/Caddyfile
fi
if [[ -f "${target_home}/.local/share/hearth/downloads/fastflowlm.deb" ]]; then
  apt-get install -y "${target_home}/.local/share/hearth/downloads/fastflowlm.deb"
else
  echo "Skipping optional FastFlowLM package: ${target_home}/.local/share/hearth/downloads/fastflowlm.deb not found."
fi
usermod -aG render,video,docker "$target_user"
# Grant permanent user-level memlock so `systemd --user` services (such as hearth-npu.service)
# can open /dev/accel/accel0 (64 MiB MAP_LOCKED buffer) without sudo on every restart.
install -d -m 0755 /etc/security/limits.d /etc/systemd/system/user@.service.d
cat > /etc/security/limits.d/99-hearth-npu.conf <<'EOF'
# Allow AMD XDNA2 (amdxdna) render-group users to pin NPU DMA buffers without sudo.
@render soft memlock unlimited
@render hard memlock unlimited
EOF
chmod 0644 /etc/security/limits.d/99-hearth-npu.conf
cat > /etc/systemd/system/user@.service.d/99-hearth-npu-memlock.conf <<'EOF'
# Allow systemd --user services (such as hearth-npu.service) to request LimitMEMLOCK=infinity.
[Service]
LimitMEMLOCK=infinity
EOF
chmod 0644 /etc/systemd/system/user@.service.d/99-hearth-npu-memlock.conf
render_template "${project_dir}/deploy/systemd/flm.service" /etc/systemd/system/flm.service
chmod 0644 /etc/systemd/system/flm.service
render_template "${project_dir}/deploy/polkit/50-flm.rules" /etc/polkit-1/rules.d/50-flm.rules
chmod 0644 /etc/polkit-1/rules.d/50-flm.rules
systemctl daemon-reload
target_uid=$(id -u "$target_user")
user_mgr_pid=$(pgrep -u "$target_uid" -f 'systemd --user' | head -n 1 || true)
if [[ -n $user_mgr_pid ]] && command -v prlimit >/dev/null 2>&1; then
  prlimit --pid "$user_mgr_pid" --memlock=unlimited || true
fi
# Ubuntu 26.04 includes Lemonade in its own package repository.
if [[ -x "${project_dir}/.venv/bin/python" ]]; then
  "${project_dir}/.venv/bin/python" -m playwright install-deps chromium || true
else
  echo "Skipping Playwright system-dep check until .venv is created by deploy/install-first-time.sh."
fi
render_template "${project_dir}/deploy/hearth-lynis-sudoers" /etc/sudoers.d/hearth-lynis
chmod 0440 /etc/sudoers.d/hearth-lynis
visudo -cf /etc/sudoers.d/hearth-lynis
loginctl enable-linger "$target_user" || true
if command -v tailscale >/dev/null 2>&1 && tailscale status >/dev/null 2>&1; then
  tailscale serve --bg --https=8443 https+insecure://127.0.0.1:5443 || true
else
  echo "Skipping optional Tailscale Serve route (tailscale not installed or not connected)."
fi
