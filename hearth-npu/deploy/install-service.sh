#!/usr/bin/env bash
# Install and enable /etc/systemd/system/hearth-npu.service using paths resolved
# relative to this checkout (never hardcoded).
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
  echo 'Run this script with sudo from the account that owns the Hearth-NPU checkout.' >&2
  exit 1
fi

target_user=${SUDO_USER:-}
if [[ -z $target_user || $target_user == root ]]; then
  echo 'Run with sudo from the regular user account that will run hearth-npu.service.' >&2
  exit 1
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
npu_dir=$(cd -- "$script_dir/.." && pwd)
target_home=$(getent passwd "$target_user" | cut -d: -f6)
template="$script_dir/hearth-npu.service"

if [[ ! -f "$template" ]]; then
  echo "Missing service template: $template" >&2
  exit 1
fi

escaped_dir=${npu_dir//%/%%}
escaped_home=${target_home//%/%%}
python3 - "$template" /etc/systemd/system/hearth-npu.service "$target_user" "$escaped_home" "$escaped_dir" <<'PYTHON'
from pathlib import Path
import sys

src, dst, user, home, npu_dir = sys.argv[1:]
text = Path(src).read_text(encoding="utf-8")
for key, value in (("HEARTH_NPU_DIR", npu_dir), ("HEARTH_HOME", home), ("HEARTH_USER", user)):
    text = text.replace(key, value)
Path(dst).write_text(text, encoding="utf-8")
PYTHON

chmod 0644 /etc/systemd/system/hearth-npu.service
systemctl daemon-reload
systemctl enable hearth-npu.service
systemctl restart hearth-npu.service
echo "Installed and restarted hearth-npu.service from $npu_dir for user $target_user."
