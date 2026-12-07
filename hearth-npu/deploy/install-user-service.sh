#!/usr/bin/env bash
# Install and enable Hearth-NPU as a `systemd --user` unit (~/.config/systemd/user/hearth-npu.service)
# so start/stop/restart never require sudo.
#
# - If your user already has RLIMIT_MEMLOCK >= 64 MiB (or unlimited), run without sudo:
#     bash deploy/install-user-service.sh
# - On hosts with the default 8 MiB user memlock limit, run ONCE with sudo to grant
#   LimitMEMLOCK=infinity to the `render` group and `user@.service`, migrate away from
#   any legacy system unit, and enable the user unit:
#     sudo bash deploy/install-user-service.sh
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
npu_dir=$(cd -- "$script_dir/.." && pwd)
template="$script_dir/hearth-npu-user.service"

if [[ ! -f "$template" ]]; then
  echo "Missing user service template: $template" >&2
  exit 1
fi

# If invoked from an embedded copy (e.g. ai-webui/hearth-npu) whose .venv lives in a
# sibling hearth-npu checkout, resolve to the built checkout automatically.
if [[ ! -x "$npu_dir/.venv/bin/python" && -x "$npu_dir/../../hearth-npu/.venv/bin/python" ]]; then
  npu_dir=$(cd -- "$npu_dir/../../hearth-npu" && pwd)
fi
if [[ ! -x "$npu_dir/.venv/bin/python" ]]; then
  echo "Hearth-NPU virtualenv not found at $npu_dir/.venv/bin/python." >&2
  echo "Create it and build libhearth_npu.so first (see hearth-npu/README.md), then rerun this script." >&2
  exit 1
fi

if [[ $EUID -eq 0 ]]; then
  target_user=${SUDO_USER:-}
  if [[ -z $target_user || $target_user == root ]]; then
    echo 'Run with sudo from the regular user account that will run hearth-npu.service.' >&2
    exit 1
  fi
  target_uid=$(id -u "$target_user")
  target_gid=$(id -g "$target_user")
  target_home=$(getent passwd "$target_user" | cut -d: -f6)

  # 1) Ensure user is in the `render` group for /dev/accel/accel0 access.
  if getent group render >/dev/null 2>&1 && ! id -nG "$target_user" | tr ' ' '\n' | grep -qx render; then
    usermod -aG render "$target_user"
    echo "Added $target_user to render group."
  fi

  # 2) One-time permanent host memlock grant so `systemd --user` can raise LimitMEMLOCK=infinity.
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

  # 3) Stop and disable legacy system-level hearth-npu.service if present so :52630 is free.
  if systemctl list-unit-files hearth-npu.service >/dev/null 2>&1 && [[ -f /etc/systemd/system/hearth-npu.service ]]; then
    systemctl stop hearth-npu.service || true
    systemctl disable hearth-npu.service || true
    rm -f /etc/systemd/system/hearth-npu.service
    echo 'Migrated away from legacy /etc/systemd/system/hearth-npu.service.'
  fi
  systemctl daemon-reload
  loginctl enable-linger "$target_user" >/dev/null 2>&1 || true

  # 4) Raise RLIMIT_MEMLOCK live on the active `systemd --user` manager so no reboot/relogin is needed.
  user_mgr_pid=$(pgrep -u "$target_uid" -f 'systemd --user' | head -n 1 || true)
  if [[ -n $user_mgr_pid ]] && command -v prlimit >/dev/null 2>&1; then
    prlimit --pid "$user_mgr_pid" --memlock=unlimited || true
  fi

  # 5) Render ~/.config/systemd/user/hearth-npu.service and start it as the user.
  user_unit_dir="$target_home/.config/systemd/user"
  user_unit="$user_unit_dir/hearth-npu.service"
  install -d -o "$target_uid" -g "$target_gid" -m 0755 "$user_unit_dir"

  escaped_dir=${npu_dir//%/%%}
  python3 - "$template" "$user_unit" "$escaped_dir" <<'PYTHON'
from pathlib import Path
import sys

src, dst, npu_dir = sys.argv[1:]
text = Path(src).read_text(encoding="utf-8").replace("HEARTH_NPU_DIR", npu_dir)
Path(dst).write_text(text, encoding="utf-8")
PYTHON
  chown "$target_uid:$target_gid" "$user_unit"
  chmod 0644 "$user_unit"

  run_user_ctl() {
    sudo -u "$target_user" \
      XDG_RUNTIME_DIR="/run/user/$target_uid" \
      DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$target_uid/bus" \
      systemctl --user "$@"
  }
  run_user_ctl daemon-reload
  run_user_ctl enable hearth-npu.service
  run_user_ctl restart hearth-npu.service
  echo "Installed and started user service $user_unit from $npu_dir."
  echo "Future restarts require NO sudo: systemctl --user restart hearth-npu.service"
  exit 0
fi

# Non-root path: verify hard memlock limit permits >= 64 MiB (65536 KiB).
hard_memlock=$(ulimit -Hl 2>/dev/null || echo 0)
if [[ "$hard_memlock" != "unlimited" ]] && (( hard_memlock < 65536 )); then
  echo "Current user hard RLIMIT_MEMLOCK is ${hard_memlock} KiB (< 64 MiB required by amdxdna)." >&2
  echo "Run ONCE with sudo to grant permanent user-level memlock and migrate the service:" >&2
  echo "  sudo bash \"$script_dir/install-user-service.sh\"" >&2
  exit 1
fi

user_unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
user_unit="$user_unit_dir/hearth-npu.service"
mkdir -p "$user_unit_dir"
escaped_dir=${npu_dir//%/%%}
python3 - "$template" "$user_unit" "$escaped_dir" <<'PYTHON'
from pathlib import Path
import sys

src, dst, npu_dir = sys.argv[1:]
text = Path(src).read_text(encoding="utf-8").replace("HEARTH_NPU_DIR", npu_dir)
Path(dst).write_text(text, encoding="utf-8")
PYTHON
chmod 0644 "$user_unit"
systemctl --user daemon-reload
systemctl --user enable hearth-npu.service
systemctl --user restart hearth-npu.service
echo "Installed and started user service $user_unit (no sudo)."
