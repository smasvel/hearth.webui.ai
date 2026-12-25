"""Install a per-user Caddy reconciliation timer while a legacy system file awaits migration."""
from pathlib import Path
import subprocess
import sys

from restrict_backend_listeners import apply


def install():
    apply()
    units = Path.home() / '.config/systemd/user'
    units.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve().with_name('restrict_backend_listeners.py')
    unit = 'hearth-backend-guard'
    service = f"""[Unit]
Description=Restrict Hearth backend proxies to loopback

[Service]
Type=oneshot
ExecStart="{sys.executable}" "{script}"
NoNewPrivileges=yes
"""
    timer = """[Unit]
Description=Recheck Hearth backend listeners after Caddy restarts

[Timer]
OnStartupSec=1s
OnUnitInactiveSec=5s
AccuracySec=1s

[Install]
WantedBy=timers.target
"""
    for extension, content in [('service', service), ('timer', timer)]:
        (units / f'{unit}.{extension}').write_text(content)
    subprocess.run(['systemctl', '--user', 'daemon-reload'], check=True)
    subprocess.run(['systemctl', '--user', 'enable', '--now', unit+'.timer'], check=True)


if __name__ == '__main__':
    install()
