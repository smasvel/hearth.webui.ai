# OpenCode connect-timeout repair (LM Studio window mismatch, config sync, shim diagnostics)

OpenCode desktop sessions against Hearth's LM Studio backend failed with
"failed with timeout to connect" / `AI.Error.Transport: Timed out waiting for
response headers`. Live logs (LM Studio server log, `opencode.log`, the Live Logs
trace store, Caddy journal) showed three hearth-side causes and one unrelated
cloud-quota failure.

## Root causes found in live logs (2026-11-30 → 2026-12-01)

1. **Advertised window ≠ served window.** The generated OpenCode config
   advertised the saved 65,536-token context for
   `inkling2-mini-26.4b-a3.4b-unbound`, but LM Studio's own just-in-time load
   (after the 22:04 idle-TTL unload) served its stock **8192** window. Every
   larger request failed with `exceed_context_size_error`; the 21:04 compaction
   cascade (71,595 → 60,240 → 50,017 → 25,894 → 20,582 tokens) could not get
   below 8192, and the 20:18 run ended in KV-cache exhaustion
   (`failed to find free space in the KV cache`). For unloaded models with no
   saved context, `help_data` even advertised the model's native maximum
   (up to 1,048,576), which LM Studio never serves.
2. **The desktop config sync was a no-op.** `tools/sync_opencode_config.py` had
   been display-only since the November credential cleanup, and the service unit
   discards stdout — so the every-two-minutes timer never refreshed anything.
   The on-disk compaction block stayed at `keep=525000` / `buffer="25%"` against
   a 65,536 window (8× the window), a stale value no run could correct.
3. **Cold loads outlasted the client's header budget.** OpenCode waits 5 minutes
   for response headers by default (300,000 ms; confirmed in the 2.4.3 bundle and
   docs). A cold evict+load can exceed that, surfacing as a transport timeout
   while the backend still works. The shim's own failures were recorded in Live
   Logs with `error_detail=None`, and upstream request exceptions re-raised as
   bare Flask 500s, so neither surface explained the failure.

Unrelated: the current desktop session on OpenCode Go hit the monthly usage limit
(resets ~04:50 after the last failure) and earlier DNS timeouts to opencode.ai;
vLLM's Caddy upstream (loopback :8000) is down and logs 502 health noise.

## Fixes

- `hearth/backends/lmstudio_shim.py`: `_ensure_model_loaded()` preloads an
  unloaded chat model with hearth's saved ctx-size before forwarding — one
  reasoning model at a time, memory guard, three load attempts (mirrors app.py's
  Load action). LM Studio's stock-window JIT load can no longer contradict the
  advertised limit. Upstream timeouts/connection errors now return JSON 504/502
  with the cause, mid-stream failures keep their detail, and every failure path
  passes `error_detail` into `live_report.finish` plus a metrics row.
- `hearth/backends/lmstudio_client.py`: `load_context_for()` +
  `DEFAULT_LOAD_CONTEXT` (32,768) — one shared resolution for the context a
  hearth-controlled load uses (saved Models-page value or default).
- `hearth/core/help_data.py`: `_resolved_model_context()` no longer advertises
  the native maximum for unloaded LM Studio models (falls through to the same
  32,768 load default); loaded models keep their authoritative active window.
  Local-backend provider options carry `timeout.headers = 900000` (15 min) so a
  cold load is not cut off; the remote Console provider keeps the client default.
- `tools/sync_opencode_config.py`: restored the idempotent write path, now
  format-aware. The desktop's encoded `providers` block keeps its package,
  display names, permissions, agents, and custom providers while limits,
  endpoints, keys, headers/body, and `settings.headerTimeout` refresh; legacy
  files keep the previous merge. Real changes leave a timestamped `.bak` and an
  atomic replace; unchanged configs are left byte-for-byte alone. Only a short
  status line is printed — never the config, which carries API keys.
- `deploy/FIRST_TIME_INSTALL.md`: documents the restored automatic refresh, the
  timer install steps, the LM Studio preload, and the header budget.

## What was tested

- Full suite: `python -m unittest discover -s tests` — 737 tests, OK (1 skipped).
- New coverage: `tests/test_lmstudio_shim_preload.py` (preload/eviction/retry/
  memory-refusal, 504/502 JSON + error_detail, mid-stream detail,
  `load_context_for`), `tests/test_opencode_config_sync.py` (write + backup,
  idempotence, encoded-format preservation, no secrets on stdout, fail-soft
  generation), `tests/test_help_data.py` (unloaded LM Studio never advertises
  the native maximum; local header budget; Console untouched).

## Operational notes

- Restart `lmstudio-shim.service` to activate the preload/diagnostics; restart
  `ai-webui.service` when convenient so the Help page generates the new limits.
- Run `python3 tools/sync_opencode_config.py` once (or wait for the timer) to
  correct the stale desktop compaction block; the previous file is kept as
  `opencode.jsonc.bak-<timestamp>`.
- If a saved ctx-size is too large for available memory, the preload now refuses
  loudly (Live Logs shows the reason) instead of silently serving 8192; lower the
  model's saved ctx-size on the Models page.
