#!/usr/bin/env bash
set -euo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_dir"

find_python() {
  if [ -n "${PYTHON:-}" ]; then
    if command -v "$PYTHON" >/dev/null 2>&1 && "$PYTHON" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' >/dev/null 2>&1; then
      printf '%s\n' "$PYTHON"
      return 0
    fi
    echo "Configured PYTHON ($PYTHON) is missing or older than Python 3.12." >&2
    return 1
  fi
  local candidate
  for candidate in python3.14 python3.13 python3.12 /opt/homebrew/bin/python3 /usr/local/bin/python3 python3; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' >/dev/null 2>&1; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  echo 'Python 3.12 or newer is required. Install Python 3.12+ (for example via Homebrew on macOS or your Linux package manager), then rerun this script.' >&2
  return 1
}

python_cmd=$(find_python)
"$python_cmd" tools/release_installer.py "$@"
