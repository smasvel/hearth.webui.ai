#!/usr/bin/env bash
# Start the local Hearth-MLX GGUF server (port 5016) using relative paths.
# Builds the native Metal/CPU kernel library automatically on first run.
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mlx_dir="$project_dir/hearth-mlx"

if [[ ! -x "$mlx_dir/hearth-mlx" ]]; then
  echo "Hearth-MLX launcher not found at $mlx_dir/hearth-mlx" >&2
  exit 1
fi

if [[ ! -f "$mlx_dir/build/kernels.so" ]]; then
  echo "Building Hearth-MLX native kernels..."
  sh "$mlx_dir/build.sh"
fi

device="cpu"
if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
  device="metal"
fi

models_dir="${HEARTH_MLX_MODELS_DIR:-$HOME/.lmstudio/models}"
mkdir -p "$models_dir" "$mlx_dir/build"

exec "$mlx_dir/hearth-mlx" \
  --models-dir "$models_dir" \
  --models-dir "$mlx_dir/build" \
  --device "$device" \
  --mtp off \
  -c "${HEARTH_MLX_CONTEXT:-16384}" \
  --port "${HEARTH_MLX_PORT:-5016}" \
  "$@"
