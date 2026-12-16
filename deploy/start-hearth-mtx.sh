#!/usr/bin/env bash
# Start the local Hearth-MTX GGUF server (port 5016) using relative paths.
# Builds the native Metal/CPU kernel library automatically on first run.
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mtx_dir="$project_dir/hearth-mtx"

if [[ ! -x "$mtx_dir/hearth-mtx" ]]; then
  echo "Hearth-MTX launcher not found at $mtx_dir/hearth-mtx" >&2
  exit 1
fi

if [[ ! -f "$mtx_dir/build/kernels.so" ]]; then
  echo "Building Hearth-MTX native kernels..."
  sh "$mtx_dir/build.sh"
fi

device="cpu"
if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
  device="metal"
fi

models_dir="${HEARTH_MTX_MODELS_DIR:-$HOME/.lmstudio/models}"
mkdir -p "$models_dir" "$mtx_dir/build"

exec "$mtx_dir/hearth-mtx" \
  --models-dir "$models_dir" \
  --models-dir "$mtx_dir/build" \
  --device "$device" \
  --mtp off \
  -c "${HEARTH_MTX_CONTEXT:-16384}" \
  --port "${HEARTH_MTX_PORT:-5016}" \
  "$@"
