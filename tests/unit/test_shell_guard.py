import os
from pathlib import Path

import pytest

from agent_stack.core.workspace import WorkspacePolicy
from agent_stack.tools.builtins.terminal import outside_paths, run_command_tool


def test_flags_paths_outside_the_workspace(tmp_path: Path) -> None:
    assert outside_paths("find / -name rag-pipeline", tmp_path)
    assert outside_paths("cat ~/.ssh/id_rsa", tmp_path)
    assert outside_paths("sed -i s/a/b/ /Users/someone/repos/x/app.py", tmp_path)


def test_allows_workspace_and_system_paths(tmp_path: Path) -> None:
    inside = f"cat {tmp_path}/a.txt && ls ./b && /usr/bin/env python3 x.py > /dev/null"
    assert outside_paths(inside, tmp_path) == []
    assert outside_paths("echo hi > /tmp/out.txt; https://x.org/a/b", tmp_path) == []


async def test_tool_refuses_and_can_be_unconfined(tmp_path: Path) -> None:
    policy = WorkspacePolicy(root=tmp_path)
    refused = await run_command_tool(policy).ainvoke({"command": "ls /Users", "shell": True})
    assert refused.startswith("Error: this command touches paths outside the workspace")
    allowed = await run_command_tool(policy, confine=False).ainvoke(
        {"command": "echo ok", "shell": True}
    )
    assert "ok" in allowed


async def test_a_plain_command_runs_without_shell_and_shell_syntax_says_what_to_do(
    tmp_path: Path,
) -> None:
    tool = run_command_tool(WorkspacePolicy(root=tmp_path))
    ran = await tool.ainvoke({"command": "echo 'a && b' two"})  # split into words, quotes kept
    assert "a && b two" in ran
    for chained in ("pwd && ls", "ls | head", "echo hi > f", "echo $(date)", "sleep 1 &"):
        refused = await tool.ainvoke({"command": chained})
        assert refused.startswith("Error: this command uses shell syntax"), chained
        assert "shell=true" in refused
    assert not (tmp_path / "f").exists()  # nothing ran
    assert "ok" in await tool.ainvoke({"command": "echo ok && pwd", "shell": True})


@pytest.mark.skipif(os.name == "nt", reason="Windows runs scripts with cmd.exe, not sh")
def test_the_shell_is_found_on_path_and_named_in_the_platform_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from agent_stack.tools.builtins import terminal

    sh = tmp_path / "sh"
    sh.write_text("#!/bin/sh\n", encoding="utf-8")
    sh.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))  # Termux keeps sh under $PREFIX/bin, not /bin
    assert terminal.shell_command() == [str(sh), "-c"]
    monkeypatch.setenv("PREFIX", "/data/data/com.termux/files/usr")
    assert terminal.platform_line().startswith("Android (Termux)")
    assert f"`{sh} -c <script>`" in terminal.platform_line()


def test_windows_drive_paths_count_as_outside(tmp_path: Path) -> None:
    assert outside_paths(r"type C:\Users\someone\.ssh\id_rsa", tmp_path)
    assert outside_paths("del D:/backups/all.zip", tmp_path)
    assert not outside_paths("echo a:b", tmp_path)  # not a path


def test_windows_splitting_keeps_backslashes_and_drops_grouping_quotes(monkeypatch) -> None:
    from agent_stack.tools.builtins import terminal

    monkeypatch.setattr(terminal, "_WINDOWS", True)
    monkeypatch.setattr(terminal.shutil, "which", lambda name: rf"C:\nodejs\{name}.cmd")
    argv = terminal._build_argv(r'npm run x -- C:\work\a.txt "two words"', shell=False)
    assert argv == [r"C:\nodejs\npm.cmd", "run", "x", "--", r"C:\work\a.txt", "two words"]
