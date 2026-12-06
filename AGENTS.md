# Repository guidance

- Keep `README.md` focused on features, supported behavior, and setup. Never add
  bug-fix notes or defect history to the README.
- Update `deploy/FIRST_TIME_INSTALL.md` for changes to user-facing behavior,
  setup, or operational steps. Update README feature summaries when the set of
  supported features changes.
- Do not use financial market, stock, trading, ticker, or investment examples in
  agent UI copy or agent workflow examples.
- Before every push, inspect all files and history being pushed for credentials,
  private keys, session secrets, and private infrastructure identifiers such as
  personal hostnames, tailnet DNS names, and private IP addresses. Replace them
  with placeholders or remove them before pushing; never publish real secrets.
- Hard rule — use relative paths, never hardcoded paths: never hardcode
  machine-specific, user-specific, or fixed checkout paths (such as
  `/home/<user>/...`, `/Users/<user>/...`, `C:\Users\<user>\...`, `%h/ai-webui`,
  or `/path/to/...`) in code, scripts, systemd templates, tests, or setup docs.
  Always derive repository paths relative to the executing file or script
  (`Path(__file__).resolve()`, `$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)`,
  `CMAKE_CURRENT_SOURCE_DIR`), derive user-home paths dynamically (`Path.home()`,
  `$HOME`, `%h`), and use template placeholders (`HEARTH_PROJECT_DIR`,
  `HEARTH_NPU_DIR`, `HEARTH_HOME`, `HEARTH_USER`) rendered by installer scripts
  when writing systemd units or host configs.
