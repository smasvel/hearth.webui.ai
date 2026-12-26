#!/usr/bin/env bash
# Standard installation entry point. Host packages are installed only when missing.
set -euo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ${1:-} == --help ]]; then
  echo 'Usage: bash deploy/install-first-time.sh [--skip-browser] [--no-service] [--rebuild-agent-image] [--skip-backend-broker] [--skip-lmstudio-server] [--skip-hearth-npu] [--skip-hearth-mlx] [--skip-model-download]'
  echo 'Lemonade and required media model downloads are mandatory; --skip-model-download skips only the optional initial chat model.'
  echo 'Additional options are passed to tools/first_time_setup.py (--help lists them).'
  exit 0
fi
if [[ $EUID -eq 0 ]]; then
  echo 'Run as your regular user, without sudo.' >&2
  exit 1
fi
install_browser=1
install_service=1
install_backend_broker=1
install_lmstudio_server=1
install_hearth_npu=1
install_hearth_mlx=1
setup_args=()
for argument in "$@"; do
  if [[ $argument == --skip-browser ]]; then
    install_browser=0
  elif [[ $argument == --skip-backend-broker ]]; then
    install_backend_broker=0
  elif [[ $argument == --skip-lmstudio-server ]]; then
    install_lmstudio_server=0
  elif [[ $argument == --skip-hearth-npu ]]; then
    install_hearth_npu=0
  elif [[ $argument == --skip-hearth-mlx ]]; then
    install_hearth_mlx=0
  else
    if [[ $argument == --no-service ]]; then install_service=0; fi
    setup_args+=("$argument")
  fi
done
if [[ $install_service -eq 1 && ! -d /run/systemd/system ]]; then
  echo 'systemd is not running. Rerun with --no-service and start Hearth manually.' >&2
  exit 1
fi
needs_host_dependencies=0
command -v python3 >/dev/null || needs_host_dependencies=1
command -v docker >/dev/null || needs_host_dependencies=1
command -v ffmpeg >/dev/null || needs_host_dependencies=1
command -v setfacl >/dev/null || needs_host_dependencies=1
# A usable .venv is enough; the apt python3-venv package is only needed to create one.
if [[ ! -x "$project_dir/.venv/bin/python" ]] && ! dpkg-query -W -f='${Status}' python3-venv 2>/dev/null | grep -qx 'install ok installed'; then
  needs_host_dependencies=1
fi
if command -v docker >/dev/null && ! docker compose version >/dev/null 2>&1; then
  needs_host_dependencies=1
fi
if command -v docker >/dev/null && ! docker info >/dev/null 2>&1; then
  needs_host_dependencies=1
fi
if [[ $needs_host_dependencies -eq 1 ]]; then
  command -v sudo >/dev/null || { echo 'sudo is required to install missing Ubuntu host packages.' >&2; exit 1; }
  command -v apt-get >/dev/null || { echo 'Automatic host dependency setup currently requires Ubuntu or Debian.' >&2; exit 1; }
  sudo -v
  sudo apt-get update
  sudo apt-get install -y python3 python3-venv docker.io docker-compose-v2 acl curl ffmpeg
  if ! docker info >/dev/null 2>&1; then
    if [[ ! -d /run/systemd/system ]]; then
      echo 'Docker is unavailable and systemd is not running. Start Docker or provide an accessible Docker socket, then retry.' >&2
      exit 1
    fi
    sudo systemctl enable --now docker.service
    sudo usermod -aG docker "$(id -un)"
    sudo setfacl -m "u:$(id -un):rw" /var/run/docker.sock
  fi
fi
docker info >/dev/null
docker compose version >/dev/null
cd -- "$project_dir"
# Surface conflicts early: Hearth owns a fixed port map (see FIRST_TIME_INSTALL.md).
bash deploy/reserve-hearth-ports.sh || true
python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' || {
  echo 'Python 3.12 or newer is required. Install a supported Python version, then retry.' >&2
  exit 1
}
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c 'import pypdf' || { echo 'PDF attachment support is unavailable: pypdf did not install.' >&2; exit 1; }
if [[ $install_hearth_mlx -eq 1 && -f "$project_dir/hearth-mlx/build.sh" ]]; then
  if command -v c++ >/dev/null 2>&1 || command -v clang++ >/dev/null 2>&1 || command -v g++ >/dev/null 2>&1; then
    sh "$project_dir/hearth-mlx/build.sh" || echo 'Note: Hearth-MLX native kernel build skipped; run `sh hearth-mlx/build.sh` after installing build-essential.'
  else
    echo 'Note: C++ compiler not found; skipping optional Hearth-MLX native kernel build.'
  fi
fi
if [[ $install_browser -eq 1 ]]; then
  if [[ "$(uname -s)" == "Darwin" ]]; then
    .venv/bin/python -m playwright install chromium
  elif sudo -n true 2>/dev/null; then
    .venv/bin/python -m playwright install --with-deps chromium
  else
    .venv/bin/python -m playwright install chromium
    echo 'Note: installed Chromium without sudo system-package checks. If Playwright reports missing OS libraries, run: sudo .venv/bin/python -m playwright install-deps chromium'
  fi
  mcp_dir="$HOME/.local/share/hearth/mcp"
  mkdir -p "$mcp_dir"
  if command -v npm >/dev/null 2>&1; then
    npm install --prefix "$mcp_dir" --no-audit --no-fund @playwright/mcp || echo 'Note: @playwright/mcp install failed; retry with: npm install --prefix "$HOME/.local/share/hearth/mcp" @playwright/mcp'
  else
    echo 'Note: npm not found; skipping optional @playwright/mcp (Python Playwright online search and page rendering still work automatically).'
  fi
  .venv/bin/python -m pip install --quiet duckduckgo-mcp-server || echo 'Note: optional duckduckgo-mcp-server install skipped.'
fi
# The Python setup step applies the canonical SQL schema, migrates model metadata and
# legacy backend settings into PostgreSQL, and saves the encrypted application session
# key before enabling service.
.venv/bin/python tools/first_time_setup.py "${setup_args[@]}"
# Install the Docker backend-control broker so a containerized Hearth install can load
# and unload the shared host backends (vLLM / KoboldCPP / FastFlowLM). The unit is
# idempotent; pass --skip-backend-broker to opt out.
if [[ $install_service -eq 1 ]]; then
  if [[ $install_backend_broker -eq 0 ]]; then
    echo 'Skipping the Docker backend-control broker (--skip-backend-broker).'
  elif [[ -d /run/systemd/system ]]; then
    bash deploy/install-backend-broker.sh --skip-if-active
  fi
fi
# Keep LM Studio's API server reachable too: inventory / load / unload go through the
# shared `~/.lmstudio` CLI. When LM Studio is not installed the helper is a no-op, so
# installing the unit is harmless either way.
if [[ $install_service -eq 1 ]]; then
  if [[ $install_lmstudio_server -eq 0 ]]; then
    echo 'Skipping the LM Studio API bootstrap service (--skip-lmstudio-server).'
  elif [[ -d /run/systemd/system ]]; then
    bash deploy/install-lmstudio-server.sh --skip-if-active
  fi
fi
# Install the optional llama.cpp user service (single-slot `--parallel 1`) and the
# llama.cpp & Hearth-NPU live-logs/metrics proxy shims (`llamacpp-shim.service` on
# 127.0.0.1:13309 and `hearth-npu-shim.service` on 127.0.0.1:13310), keeping existing
# customized `llamacpp.service` units intact and preparing the Hearth-NPU models folder.
if [[ $install_service -eq 1 && -d /run/systemd/system ]]; then
  mkdir -p "$HOME/.config/systemd/user" "$HOME/.config/llamacpp" "$HOME/.local/share/hearth-npu/models" "$HOME/.lmstudio/models"
  if [[ ! -f "$HOME/.config/systemd/user/llamacpp.service" && -f "$project_dir/deploy/systemd/llamacpp.service" ]]; then
    cp "$project_dir/deploy/systemd/llamacpp.service" "$HOME/.config/systemd/user/llamacpp.service"
  fi
  escaped_project_dir="${project_dir//%/%%}"
  if [[ -f "$project_dir/deploy/systemd/lmstudio-shim.service" ]]; then
    sed "s|HEARTH_PROJECT_DIR|$escaped_project_dir|g; s|%h/ai-webui|$escaped_project_dir|g" \
      "$project_dir/deploy/systemd/lmstudio-shim.service" \
      > "$HOME/.config/systemd/user/lmstudio-shim.service"
  fi
  if [[ -f "$project_dir/deploy/systemd/llamacpp-shim.service" ]]; then
    sed "s|HEARTH_PROJECT_DIR|$escaped_project_dir|g; s|%h/ai-webui|$escaped_project_dir|g" \
      "$project_dir/deploy/systemd/llamacpp-shim.service" \
      > "$HOME/.config/systemd/user/llamacpp-shim.service"
  fi
  if [[ -f "$project_dir/deploy/systemd/hearth-npu-shim.service" ]]; then
    sed "s|HEARTH_PROJECT_DIR|$escaped_project_dir|g; s|%h/ai-webui|$escaped_project_dir|g" \
      "$project_dir/deploy/systemd/hearth-npu-shim.service" \
      > "$HOME/.config/systemd/user/hearth-npu-shim.service"
  fi
  systemctl --user daemon-reload
  if [[ -f "$HOME/.config/systemd/user/lmstudio-shim.service" ]]; then
    systemctl --user enable --now lmstudio-shim.service || true
  fi
  if [[ -f "$HOME/.config/systemd/user/llamacpp-shim.service" ]]; then
    systemctl --user enable --now llamacpp-shim.service || true
  fi
  if [[ -f "$HOME/.config/systemd/user/hearth-npu-shim.service" ]]; then
    systemctl --user enable --now hearth-npu-shim.service || true
  fi
  if [[ $install_hearth_npu -eq 0 ]]; then
    echo 'Skipping Hearth-NPU service check (--skip-hearth-npu).'
  elif [[ -c /dev/accel/accel0 ]]; then
    hearth_npu_installed=0
    if [[ -f "$HOME/.config/systemd/user/hearth-npu.service" ]] || [[ -f /etc/systemd/system/hearth-npu.service ]]; then
      hearth_npu_installed=1
    fi
    npu_installer=""
    for candidate in "$project_dir/hearth-npu" "$project_dir/../hearth-npu"; do
      if [[ -x "$candidate/.venv/bin/python" && -f "$candidate/deploy/install-user-service.sh" ]]; then
        npu_installer="$candidate/deploy/install-user-service.sh"
        break
      fi
    done
    if [[ $hearth_npu_installed -eq 0 && -n "$npu_installer" ]]; then
      hard_memlock=$(ulimit -Hl 2>/dev/null || echo 0)
      if [[ "$hard_memlock" == "unlimited" ]] || (( hard_memlock >= 65536 )); then
        bash "$npu_installer" || true
      else
        echo "AMD NPU (/dev/accel/accel0) detected with ${hard_memlock} KiB user memlock."
        echo "Run once with sudo to enable passwordless user-service Hearth-NPU:"
        echo "  sudo bash \"$npu_installer\""
      fi
    elif [[ $hearth_npu_installed -eq 0 ]]; then
      echo 'AMD NPU (/dev/accel/accel0) detected. To enable Hearth-NPU, build hearth-npu/ and run deploy/install-user-service.sh (see deploy/FIRST_TIME_INSTALL.md).'
    fi
  fi
  # Hearth no longer auto-updates the local OpenCode config. The generated config
  # is shown in Help for manual copy/save.
  echo 'OpenCode config auto-sync is disabled; use Help to copy the generated config.'
fi
# When Caddy is installed (the full backend setup), generate the gateway bearer tokens and
# local CA too. The basic install does not install Caddy, so this is a no-op unless the
# administrator already provided it. Existing tokens are preserved.
if command -v caddy >/dev/null; then
  python3 tools/caddy_gateway_setup.py --state-file "$HOME/.local/share/hearth/Caddyfile" --owner "$(id -un)" || true
  if [[ ! -r /etc/caddy/Caddyfile ]] || ! grep -q 'Hearth authenticated backend proxies' /etc/caddy/Caddyfile; then
    if sudo -n true 2>/dev/null; then
      sudo -n python3 tools/caddy_gateway_setup.py \
        --state-file "$HOME/.local/share/hearth/Caddyfile" --owner "$(id -un)" \
        --system-file /etc/caddy/Caddyfile || true
    else
      echo "Publish the generated gateway keys with:"
      echo "  sudo python3 $project_dir/tools/caddy_gateway_setup.py --system-file /etc/caddy/Caddyfile"
    fi
  fi
  if [[ -f "$project_dir/tools/restrict_backend_listeners.py" ]]; then
    python3 "$project_dir/tools/restrict_backend_listeners.py" || true
  fi
fi
if [[ -x "$project_dir/deploy/setup-ufw-allowlist.sh" ]]; then
  echo "To lock down LAN access with UFW after configuring Settings -> Network & Access -> Only allow listed IPs:"
  echo "  sudo $project_dir/deploy/setup-ufw-allowlist.sh --from-hearth"
fi
