"""P60: `agent-stack service` writes the right file for each platform."""

from __future__ import annotations

import plistlib
import shlex
import sys
from pathlib import Path

from agent_stack.app.service import service_file

WORK, HOME = Path("/srv/work"), Path("/srv/home")
ENV = {"PATH": "/usr/bin:/bin", "PREFIX": "/data/data/com.termux/files/usr"}


def test_linux_is_a_systemd_user_unit_running_serve_in_the_workspace() -> None:
    spec = service_file(WORK, HOME, ENV, platform="linux")
    assert spec.path.name == "agent-stack.service" and "systemd/user" in spec.path.as_posix()
    assert f"WorkingDirectory={WORK}" in spec.content
    assert f'Environment="AGENT_STACK_WORKSPACE={WORK}"' in spec.content
    serve = shlex.join([sys.executable, "-m", "agent_stack", "serve"])  # quoted where it must be
    assert f"ExecStart={serve}" in spec.content
    assert any("enable-linger" in line for line in spec.enable)


def test_macos_is_a_launchd_agent_that_keeps_this_path() -> None:
    spec = service_file(WORK, HOME, ENV, platform="macos")
    plist = plistlib.loads(spec.content.encode())
    assert plist["ProgramArguments"] == [sys.executable, "-m", "agent_stack", "serve"]
    assert plist["WorkingDirectory"] == str(WORK) and plist["RunAtLoad"]
    assert plist["EnvironmentVariables"]["PATH"] == "/usr/bin:/bin"
    assert plist["EnvironmentVariables"]["AGENT_STACK_WORKSPACE"] == str(WORK)


def test_termux_is_an_executable_run_script_under_prefix() -> None:
    spec = service_file(WORK, HOME, ENV, platform="termux")
    assert spec.executable and spec.path == Path(ENV["PREFIX"]) / "var/service/agent-stack/run"
    assert spec.content.startswith(f"#!{ENV['PREFIX']}/bin/sh\n")
    assert any("termux-wake-lock" in line for line in spec.enable)


def test_windows_is_a_logon_task_running_a_start_script() -> None:
    spec = service_file(WORK, HOME, ENV, platform="windows")
    assert spec.path == HOME / "agent-stack-serve.cmd" and f'cd /d "{WORK}"' in spec.content
    assert "\r\n" in spec.content and spec.enable[0].startswith("schtasks /Create")
