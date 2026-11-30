#!/usr/bin/env bash
# Install the hard pre-push credential/identifier check into this clone.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
hook="$root/.git/hooks/pre-push"
cat > "$hook" <<'HOOK'
#!/usr/bin/env bash
set -euo pipefail
root=$(git rev-parse --show-toplevel)
exec python3 "$root/tools/check_push_secrets.py"
HOOK
chmod +x "$hook"
echo "Installed pre-push secret check at $hook"
