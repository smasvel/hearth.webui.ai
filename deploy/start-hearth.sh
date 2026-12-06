#!/usr/bin/env bash
set -euo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_dir"

if [ ! -x .venv/bin/python ]; then
  echo 'Hearth is not installed yet. Run `bash deploy/install-release.sh` first.' >&2
  exit 1
fi

if [ -f .env.postgres ] && [ -f compose.yaml ] && command -v docker >/dev/null 2>&1; then
  docker compose --env-file .env.postgres -f compose.yaml up -d --wait postgres
fi

exec .venv/bin/python app.py
