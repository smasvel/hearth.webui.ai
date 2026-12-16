#!/usr/bin/env bash
# Warn when another process is listening on a port Hearth reserves for its own
# services. Called from install-first-time.sh before backend setup. Non-fatal:
# an operator may intentionally co-host a backend, but the conflict must be visible.
set -uo pipefail

# Port -> expected owner. Local backend ports are expected to be occupied only by
# the named Hearth backend; the Caddy gateway ports are owned by Hearth's Caddyfile.
entries=(
  "5443:Hearth web UI (HTTPS)"
  "8443:Caddy LM Studio gateway / Tailscale app proxy"
  "8444:Caddy Lemonade gateway"
  "8445:Caddy vLLM gateway"
  "8446:Caddy KoboldCPP gateway"
  "8447:Caddy FastFlowLM gateway"
  "8448:Caddy llama.cpp gateway"
  "8450:Caddy Hearth-NPU gateway"
  "8451:Caddy q38rocm gateway"
  "1234:LM Studio API"
  "13305:Lemonade API"
  "13306:Lemonade guard shim"
  "13307:LM Studio shim"
  "8000:vLLM API"
  "5001:KoboldCPP API"
  "13308:KoboldCPP shim"
  "5016:llama.cpp / Hearth-MTX API"
  "5017:Hearth local MLX runtime (Apple Silicon)"
  "13309:llama.cpp shim"
  "52625:FastFlowLM API"
  "52626:FastFlowLM shim"
  "52630:Hearth-NPU API"
  "13310:Hearth-NPU shim"
  "8008:q38rocm llama-server"
  "8765:Hearth backend control broker"
  "55432:PostgreSQL for Hearth"
)

conflicts=0
for entry in "${entries[@]}"; do
  port=${entry%%:*}
  owner=${entry#*:}
  if command -v ss >/dev/null 2>&1; then
    if ss -ltn 2>/dev/null | grep -qE "[:.]${port}[[:space:]]"; then
      echo "NOTE: port ${port} is already in use (expected: ${owner})." >&2
      conflicts=$((conflicts + 1))
    fi
  fi
done

if [[ $conflicts -gt 0 ]]; then
  echo "Hearth port reservation check found ${conflicts} occupied port(s)." >&2
  echo "Review them with 'ss -ltnp' before continuing; other apps must not own these ports." >&2
fi
exit 0
