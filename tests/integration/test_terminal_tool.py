"""Integration tests for the sandboxed terminal runner (Phase P14)."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

from agent_stack.core.context import TRUNCATION_MARKER
from agent_stack.core.workspace import WorkspacePolicy
from agent_stack.tools.builtins.terminal import (
    MAX_STREAM_BYTES,
    run_command,
    run_command_tool,
)

pytestmark = pytest.mark.integration


async def test_command_cwd_preserved(tmp_workspace: Path) -> None:
    policy = WorkspacePolicy(tmp_workspace)

    result = await run_command(
        [sys.executable, "-c", "import os; print(os.getcwd())"], cwd=policy.root
    )

    assert result.exit_code == 0
    assert result.stdout.strip() == str(policy.root)


async def test_command_env_is_filtered(
    tmp_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AGENT_STACK_SECRET", "leaked")

    script = "import os; print('\\n'.join(f'{k}={v}' for k, v in os.environ.items()))"
    result = await run_command([sys.executable, "-c", script], cwd=tmp_workspace)

    assert result.exit_code == 0
    assert "AGENT_STACK_SECRET" not in result.stdout
    assert "leaked" not in result.stdout
    assert "PATH=" in result.stdout


async def test_command_timeout(tmp_workspace: Path) -> None:
    start = time.perf_counter()

    result = await run_command(["sleep", "5"], cwd=tmp_workspace, timeout=0.3)

    elapsed = time.perf_counter() - start
    assert result.timed_out is True
    assert elapsed < 2.0


async def test_command_exit_code(tmp_workspace: Path) -> None:
    result = await run_command(["false"], cwd=tmp_workspace)

    assert result.exit_code != 0
    assert result.timed_out is False


async def test_command_output_capped(tmp_workspace: Path) -> None:
    (tmp_workspace / "big.txt").write_text("a" * (MAX_STREAM_BYTES * 4), encoding="utf-8")

    script = "import sys; sys.stdout.write(open('big.txt', encoding='utf-8').read())"
    result = await run_command([sys.executable, "-c", script], cwd=tmp_workspace)

    assert result.exit_code == 0
    assert result.stdout.endswith(TRUNCATION_MARKER)
    assert len(result.stdout) <= MAX_STREAM_BYTES + len(TRUNCATION_MARKER)


async def test_run_command_tool_defaults_cwd_to_workspace(tmp_workspace: Path) -> None:
    policy = WorkspacePolicy(tmp_workspace)
    tool = run_command_tool(policy)

    # cmd.exe's bare cd prints the current folder, as pwd does
    rendered = await tool.ainvoke(
        {"command": "cd", "shell": True} if os.name == "nt" else {"command": "pwd"}
    )

    assert str(policy.root) in rendered
