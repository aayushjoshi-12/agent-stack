"""``agent-stack service`` (P60): run ``agent-stack serve`` in the background at login or boot.

One file per platform, written where that platform's service manager looks:

- Linux: a systemd user unit (``~/.config/systemd/user/agent-stack.service``).
- macOS: a launchd agent (``~/Library/LaunchAgents/dev.agent-stack.serve.plist``).
- Android (Termux): a termux-services run script (``$PREFIX/var/service/agent-stack/run``).
- Windows: a start script in the home folder that a Task Scheduler logon task runs.

Installing only writes the file; it prints the commands that turn the service on, because those
need the user's say (lingering, logon tasks) and differ in how they fail.
"""

from __future__ import annotations

import os
import plistlib
import shlex
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

__all__ = ["ServiceFile", "service_file"]

LABEL = "dev.agent-stack.serve"


@dataclass(frozen=True)
class ServiceFile:
    """What to write, where, and how to turn it on and off."""

    platform: str
    path: Path
    content: str
    executable: bool
    enable: tuple[str, ...]
    disable: tuple[str, ...]
    logs: str


def _command() -> list[str]:
    """This interpreter running agent-stack: right for a venv, a uv tool and Termux alike."""
    return [sys.executable, "-m", "agent_stack", "serve"]


def _platform(environ: Mapping[str, str]) -> str:
    if os.name == "nt":
        return "windows"
    if "com.termux" in environ.get("PREFIX", ""):
        return "termux"
    if sys.platform == "darwin":
        return "macos"
    return "linux"


def service_file(
    workspace: Path, home: Path, environ: Mapping[str, str], *, platform: str | None = None
) -> ServiceFile:
    """The service definition for this machine (``platform`` forces one, for tests);
    ``environ`` is the caller's environment (PATH for launchd, PREFIX for Termux)."""
    env = dict(environ)
    kind = platform or _platform(env)
    command = _command()
    if kind == "linux":
        unit = (
            "[Unit]\n"
            "Description=agent-stack (web and Telegram)\n"
            "After=network-online.target\n"
            "Wants=network-online.target\n\n"
            "[Service]\n"
            f"WorkingDirectory={workspace}\n"
            f'Environment="AGENT_STACK_WORKSPACE={workspace}"\n'
            f"ExecStart={shlex.join(command)}\n"
            "Restart=on-failure\n"
            "RestartSec=5\n\n"
            "[Install]\n"
            "WantedBy=default.target\n"
        )
        return ServiceFile(
            "linux",
            Path(env.get("XDG_CONFIG_HOME") or Path.home() / ".config")
            / "systemd"
            / "user"
            / "agent-stack.service",
            unit,
            False,
            (
                "systemctl --user daemon-reload",
                "systemctl --user enable agent-stack",
                "systemctl --user restart agent-stack   # restart: a running one keeps old code",
                "loginctl enable-linger $USER   # keep it running when you are logged out",
            ),
            ("systemctl --user disable --now agent-stack",),
            "journalctl --user -u agent-stack -f",
        )
    if kind == "macos":
        log = home / "logs" / "serve.log"
        plist = {
            "Label": LABEL,
            "ProgramArguments": command,
            "WorkingDirectory": str(workspace),
            "RunAtLoad": True,
            "KeepAlive": {"SuccessfulExit": False},
            # launchd starts with a bare PATH; keep this shell's so tools and MCP servers resolve
            "EnvironmentVariables": {
                "PATH": env.get("PATH", "/usr/bin:/bin"),
                "AGENT_STACK_WORKSPACE": str(workspace),
            },
            "StandardOutPath": str(log),
            "StandardErrorPath": str(log),
        }
        path = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
        return ServiceFile(
            "macos",
            path,
            plistlib.dumps(plist).decode(),
            False,
            (
                f"launchctl bootout gui/$(id -u) {path} 2>/dev/null   # unload an older one",
                f"launchctl bootstrap gui/$(id -u) {path}",
                "caffeinate -s &   # optional: a sleeping Mac answers nobody",
            ),
            (f"launchctl bootout gui/$(id -u) {path}",),
            f"tail -f {log}",
        )
    if kind == "termux":
        prefix = env.get("PREFIX", "/data/data/com.termux/files/usr")
        script = (
            f"#!{prefix}/bin/sh\n"
            f"cd {shlex.quote(str(workspace))}\n"
            f"export AGENT_STACK_WORKSPACE={shlex.quote(str(workspace))}\n"
            f"exec {shlex.join(command)} 2>&1\n"
        )
        return ServiceFile(
            "termux",
            Path(prefix) / "var" / "service" / "agent-stack" / "run",
            script,
            True,
            (
                "pkg install termux-services   # once; then restart Termux",
                "sv-enable agent-stack",
                "sv restart agent-stack   # a running one keeps old code",
                "termux-wake-lock   # keep Android from sleeping the process",
            ),
            ("sv-disable agent-stack",),
            "sv status agent-stack   (output: logcat, or redirect in the run script)",
        )
    # windows: Task Scheduler cannot set a working folder, so a small script does
    script_path = home / "agent-stack-serve.cmd"
    quoted = " ".join(f'"{part}"' for part in command)
    return ServiceFile(
        "windows",
        script_path,
        f'@echo off\r\ncd /d "{workspace}"\r\nset "AGENT_STACK_WORKSPACE={workspace}"\r\n{quoted} >> "{home / "logs" / "serve.log"}" 2>&1\r\n',
        False,
        (
            f'schtasks /Create /TN agent-stack /TR "{script_path}" /SC ONLOGON /RL LIMITED /F',
            "schtasks /End /TN agent-stack & schtasks /Run /TN agent-stack",
        ),
        ("schtasks /Delete /TN agent-stack /F",),
        f"type {home / 'logs' / 'serve.log'}",
    )
