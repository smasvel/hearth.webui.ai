"""Interactive installer used by the Windows, macOS, and Linux release bundles.

It installs Hearth and its database, then saves the selected inference endpoint.
Optional local runtime installation is available; model weights are separate downloads.
"""
from __future__ import annotations

import argparse
import getpass
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BACKENDS = {
    "lmstudio": ("LM Studio", "http://localhost:1234", {"Windows", "Darwin", "Linux"}),
    "llamacpp": ("llama.cpp / Hearth-MTX", "http://127.0.0.1:5016", {"Windows", "Darwin", "Linux"}),
    "kobold": ("KoboldCPP", "http://127.0.0.1:5001", {"Windows", "Darwin", "Linux"}),
    "vllm": ("vLLM API server", "http://localhost:8000", {"Windows", "Darwin", "Linux"}),
    "lemonade": ("Lemonade Server", "http://localhost:13305", {"Linux"}),
    "fastflowlm": ("FastFlowLM (AMD Ryzen AI NPU)", "http://127.0.0.1:52625", {"Linux"}),
    "hearth_npu": ("Hearth-NPU (AMD XDNA2 direct GGUF/Q4NX)", "http://127.0.0.1:52630", {"Linux"}),
}


def choose_backend(system=None, input_fn=input):
    system = system or platform.system()
    options = [(key, *value[:2]) for key, value in BACKENDS.items() if system in value[2]]
    print("Choose the backend Hearth should connect to:")
    for index, (key, label, url) in enumerate(options, 1):
        print(f"  {index}. {label} ({url})")
    while True:
        answer = input_fn(f"Backend [1]: ").strip() or "1"
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            key, label, url = options[int(answer) - 1]
            break
        print("Enter one of the listed numbers.")
    endpoint = input_fn(f"{label} URL [{url}]: ").strip() or url
    return key, endpoint


def _run(command, *, cwd=ROOT):
    subprocess.run(command, cwd=cwd, check=True)


def install(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, help="Backend key to configure instead of asking")
    parser.add_argument("--backend-url", help="Backend URL; defaults to its local endpoint")
    parser.add_argument("--postgres-port", type=int, default=55432)
    parser.add_argument("--project-name", help="Separate Docker Compose project name")
    parser.add_argument("--no-api-key", action="store_true", help="Skip the API key prompt without changing an existing key")
    parser.add_argument("--skip-browser", action="store_true", help="Skip Playwright Chromium installation")
    parser.add_argument("--skip-agent-image", action="store_true", help="Skip the Docker image used by coding agents")
    parser.add_argument("--skip-mlx", action="store_true", help="Skip optional Apple Silicon mlx-lm installation")
    parser.add_argument("--skip-hearth-mtx", action="store_true", help="Skip building optional Hearth-MTX native kernels")
    sys.path.insert(0, str(ROOT))
    from tools import backend_installer
    backend_installer.add_arguments(parser)
    options = parser.parse_args(args)
    if not 1 <= options.postgres_port <= 65535:
        parser.error("--postgres-port must be between 1 and 65535")
    backends = backend_installer.select_backends(options)
    system = platform.system()
    if system not in {"Windows", "Darwin", "Linux"}:
        parser.error(f"Unsupported operating system: {system}")
    if sys.version_info < (3, 12):
        raise SystemExit("Hearth needs Python 3.12 or newer. Install Python, then run this installer again.")
    if not shutil.which("docker"):
        raise SystemExit("Docker is required. Install Docker Desktop (macOS/Windows) or Docker Engine (Linux), start it, and retry.")
    try:
        _run(["docker", "info"], cwd=ROOT)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            "Docker is installed but not running. Start Docker Desktop (macOS/Windows) or the Docker daemon (Linux), then retry."
        ) from exc
    try:
        _run(["docker", "compose", "version"], cwd=ROOT)
    except subprocess.CalledProcessError as exc:
        raise SystemExit("Docker Compose v2 (`docker compose`) is required. Update Docker Desktop or install the Compose plugin, then retry.") from exc

    backend = options.backend
    backend_url = options.backend_url
    if backend is None:
        backend, prompted_url = choose_backend(system)
        backend_url = backend_url or prompted_url
    else:
        supported = BACKENDS.get(backend)
        if not supported or system not in supported[2]:
            raise SystemExit(f"{backend} is not offered for {system} in this installer.")
        backend_url = backend_url or supported[1]

    venv_python = ROOT / (".venv/Scripts/python.exe" if system == "Windows" else ".venv/bin/python")
    if os.environ.get("HEARTH_RELEASE_INSTALL_IN_VENV") != "1":
        if not venv_python.exists():
            _run([sys.executable, "-m", "venv", ".venv"])
        _run([str(venv_python), "-m", "pip", "install", "--upgrade", "pip"])
        _run([str(venv_python), "-m", "pip", "install", "-r", "requirements.txt"])
        _run([str(venv_python), "-c", "import pypdf"])
        is_apple_silicon = system == "Darwin" and platform.machine().lower() in ("arm64", "aarch64")
        if is_apple_silicon and not options.skip_mlx:
            try:
                _run([str(venv_python), "-m", "pip", "install", "mlx-lm"])
            except subprocess.CalledProcessError:
                print("Note: optional mlx-lm install failed; install it later for native Apple Silicon MLX loading.")
        if system in ("Darwin", "Linux") and not options.skip_hearth_mtx:
            build_script = ROOT / "hearth-mtx" / "build.sh"
            if build_script.is_file():
                try:
                    _run(["sh", str(build_script)], cwd=ROOT)
                except subprocess.CalledProcessError:
                    print("Note: optional Hearth-MTX native kernel build skipped; run `sh hearth-mtx/build.sh` once a C++ compiler is available.")
        if not options.skip_browser:
            browser_command = [str(venv_python), "-m", "playwright", "install"]
            if system == "Linux":
                browser_command.append("--with-deps")
            _run(browser_command + ["chromium"])
        child_env = os.environ.copy()
        child_env["HEARTH_RELEASE_INSTALL_IN_VENV"] = "1"
        forwarded = list(sys.argv[1:] if args is None else args)
        # Forward the resolved choice so the child never asks twice.
        forwarded = [arg for arg in forwarded if arg != "--skip-backend-install"]
        if not options.install_backends:
            forwarded += (["--install-backends", *backends] if backends else ["--skip-backend-install"])
        if not any(arg == "--backend" or arg.startswith("--backend=") for arg in forwarded):
            forwarded += ["--backend", backend]
        if not any(arg == "--backend-url" or arg.startswith("--backend-url=") for arg in forwarded):
            forwarded += ["--backend-url", backend_url]
        subprocess.run([str(venv_python), str(Path(__file__).resolve()), *forwarded],
                       cwd=ROOT, env=child_env, check=True)
        return

    sys.path.insert(0, str(ROOT))
    from tools import first_time_setup as setup

    setup.validate_existing_installation()
    if backends:
        backend_installer.install_backends(backends)

    if not options.skip_agent_image and system == "Linux":
        setup.install_agent_runtime()
    elif system != "Linux":
        print("The isolated coding-agent image is supported by the Linux installer; agent execution is unavailable on this platform.")
    values = setup.prepare_environment(options.postgres_port)
    os.environ["DATABASE_URL"] = values["DATABASE_URL"]
    compose = ["docker", "compose", "--env-file", str(ROOT / ".env.postgres"), "-f", str(ROOT / "compose.yaml")]
    if options.project_name:
        compose += ["--project-name", options.project_name]
    _run(compose + ["up", "-d", "--wait", "postgres"])
    setup.initialize_application_storage()
    from hearth.core.local_tls import ensure_certificate
    ensure_certificate(ROOT / 'certs')

    from hearth.storage import settings_store
    (Path.home() / ".lmstudio" / "models").mkdir(parents=True, exist_ok=True)
    settings_store.set(f"{backend}_base_url", backend_url)
    mtx_built = (ROOT / "hearth-mtx" / "build" / "kernels.so").is_file()
    if backend == "llamacpp" and mtx_built and not (settings_store.get("llamacpp_binary") or "").strip():
        settings_store.set("llamacpp_binary", "hearth-mtx-api")
    if not options.no_api_key:
        try:
            secret = getpass.getpass(f"{BACKENDS[backend][0]} API key (leave blank to preserve an existing key): ")
        except EOFError:
            secret = ""
        if secret:
            settings_store.set(f"{backend}_api_key", secret)
    print(f"\nHearth is installed and configured for {BACKENDS[backend][0]} at {backend_url}.")
    print("Download a model in Hearth before chatting. Runtimes not selected for installation must be installed separately.")
    if backend == "llamacpp" and mtx_built and system != "Windows":
        print("Start Hearth-MTX with: bash deploy/start-hearth-mtx.sh")
    start_cmd = r".\deploy\start-hearth.ps1" if system == "Windows" else "bash deploy/start-hearth.sh"
    print(f"Start Hearth with: {start_cmd}")
    print("Then open https://localhost:5443 and create the administrator account on first use.")


if __name__ == "__main__":
    install()
