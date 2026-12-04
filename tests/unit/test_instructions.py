"""Unit tests for :mod:`agent_stack.context.instructions`."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from agent_stack.context import InstructionsLoader
from agent_stack.core.context import TRUNCATION_MARKER
from agent_stack.core.errors import InstructionsError


def _write(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


async def test_loads_root_agents_md(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    _write(root / "AGENTS.md", "# Project\n\nRoot instructions.")
    loader = InstructionsLoader()

    files = await loader.load(root)

    assert len(files) == 1
    assert files[0].path == (root / "AGENTS.md").resolve()
    assert files[0].content == "# Project\n\nRoot instructions."
    assert files[0].size_bytes == len(b"# Project\n\nRoot instructions.")


async def test_nested_agents_md_nearest_wins(tmp_path: Path) -> None:
    project = tmp_path / "project"
    nested = project / "src" / "sub"
    nested.mkdir(parents=True)
    _write(project / "AGENTS.md", "root content")
    _write(nested / "AGENTS.md", "nested content")
    loader = InstructionsLoader()

    files = await loader.load(nested, stop_at=project)

    # Both files are present, nearest first, and the root file keeps its own content
    # (it does not duplicate or shadow the nested file).
    assert [f.path for f in files] == [
        (nested / "AGENTS.md").resolve(),
        (project / "AGENTS.md").resolve(),
    ]
    assert [f.content for f in files] == ["nested content", "root content"]


async def test_supports_claude_md_fallback(tmp_path: Path) -> None:
    project = tmp_path / "project"
    only_claude = project / "claude-only"
    both = project / "both"
    only_claude.mkdir(parents=True)
    both.mkdir()
    _write(only_claude / "CLAUDE.md", "claude fallback content")
    _write(both / "AGENTS.md", "agents preferred content")
    _write(both / "CLAUDE.md", "claude ignored content")
    loader = InstructionsLoader()

    fallback = await loader.load(only_claude, stop_at=project)
    preferred = await loader.load(both, stop_at=project)

    # A directory with only CLAUDE.md falls back to it.
    assert len(fallback) == 1
    assert fallback[0].path == (only_claude / "CLAUDE.md").resolve()
    assert fallback[0].content == "claude fallback content"

    # AGENTS.md wins when both exist in the same directory; CLAUDE.md is not loaded.
    assert [f.path for f in preferred] == [(both / "AGENTS.md").resolve()]
    assert preferred[0].content == "agents preferred content"


async def test_dot_claude_claude_md_is_the_last_fallback(tmp_path: Path) -> None:
    project = tmp_path / "project"
    (project / ".claude").mkdir(parents=True)
    _write(project / ".claude" / "CLAUDE.md", "from .claude")
    loader = InstructionsLoader()

    [found] = await loader.load(project, stop_at=project)
    assert found.content == "from .claude"

    _write(project / "CLAUDE.md", "top-level wins")
    assert [f.content for f in await loader.load(project, stop_at=project)] == ["top-level wins"]


async def test_instruction_size_cap_enforced(tmp_path: Path) -> None:
    project = tmp_path / "project"
    nested = project / "src"
    nested.mkdir(parents=True)
    _write(nested / "AGENTS.md", "nested")  # 6 bytes
    _write(project / "AGENTS.md", "x" * 100)  # far over the 20-byte per-file cap
    loader = InstructionsLoader(max_file_bytes=20, max_total_bytes=32)

    files = await loader.load(nested, stop_at=project)

    assert files[0].content == "nested"
    # The oversized root file is truncated to the per-file cap with a marker.
    truncated = files[1]
    assert truncated.path == (project / "AGENTS.md").resolve()
    assert truncated.size_bytes == 100
    assert truncated.content == ("x" * 6) + TRUNCATION_MARKER
    assert len(truncated.content.encode("utf-8")) == 20

    # A tighter total cap drops the furthest file (partial fits allowed).
    tight = InstructionsLoader(max_file_bytes=20, max_total_bytes=6)
    files_tight = await tight.load(nested, stop_at=project)

    assert [f.path for f in files_tight] == [(nested / "AGENTS.md").resolve()]


async def test_cache_invalidates_on_mtime_change(tmp_path: Path) -> None:
    path = tmp_path / "AGENTS.md"
    _write(path, "first version")
    loader = InstructionsLoader()

    first = await loader.load(tmp_path)
    assert first[0].content == "first version"

    # Unchanged mtime → the same cached InstructionFile object is reused.
    second = await loader.load(tmp_path)
    assert second[0] is first[0]

    # Rewriting and bumping the mtime invalidates the cache entry.
    _write(path, "second version")
    future = time.time() + 5.0
    os.utime(path, (future, future))

    third = await loader.load(tmp_path)
    assert third[0].content == "second version"
    assert third[0] is not first[0]


async def test_unreadable_instructions_file_raises(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").mkdir()  # exists (it is a directory) but cannot be read
    loader = InstructionsLoader()

    with pytest.raises(InstructionsError):
        await loader.load(tmp_path)


async def test_missing_files_are_ignored(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()

    files = await InstructionsLoader().load(empty)

    assert files == []


async def test_local_overlay_goes_first_and_imports_are_inlined(tmp_path: Path) -> None:
    _write(tmp_path / "CLAUDE.md", "# CLAUDE\n@rules.md\n@../outside.md\n")
    _write(tmp_path / "rules.md", "imported rule")
    _write(tmp_path.parent / "outside.md", "must not leak")
    _write(tmp_path / "CLAUDE.local.md", "never push")

    files = await InstructionsLoader().load(tmp_path, stop_at=tmp_path)

    assert [f.path.name for f in files] == ["CLAUDE.local.md", "CLAUDE.md"]
    assert "imported rule" in files[1].content
    assert "must not leak" not in files[1].content
    assert "@../outside.md" in files[1].content  # left as written


async def test_global_dir_is_the_furthest_layer_and_truncation_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    project, home = tmp_path / "project", tmp_path / "home"
    project.mkdir()
    home.mkdir()
    _write(project / "AGENTS.md", "x" * 100)
    _write(home / "AGENTS.md", "global")

    files = await InstructionsLoader(max_file_bytes=50, global_dir=home).load(
        project, stop_at=project
    )

    assert [f.path.parent.name for f in files] == ["project", "home"]
    assert "truncated to 50" in caplog.text


async def test_reading_in_a_subfolder_shows_its_own_instructions_once(tmp_path: Path) -> None:
    from agent_stack.core.workspace import WorkspacePolicy
    from agent_stack.tools.builtins.filesystem import filesystem_tools

    (tmp_path / "AGENTS.md").write_text("root rules", encoding="utf-8")
    sub = tmp_path / "svc" / "api"
    sub.mkdir(parents=True)
    (tmp_path / "svc" / "AGENTS.md").write_text("svc rules", encoding="utf-8")
    (sub / "AGENTS.md").write_text("api rules", encoding="utf-8")
    (sub / "a.py").write_text("print(1)", encoding="utf-8")
    (tmp_path / "top.txt").write_text("top", encoding="utf-8")
    tools = {
        t.name: t
        for t in filesystem_tools(
            WorkspacePolicy(tmp_path), nested_instructions=InstructionsLoader()
        )
    }

    first = await tools["read_file"].ainvoke({"path": "svc/api/a.py"})
    assert "print(1)" in first and "api rules" in first and "svc rules" in first
    assert "root rules" not in first  # the root is already in the system prompt
    assert first.index("api rules") < first.index("svc rules")  # nearest first
    again = await tools["read_file"].ainvoke({"path": "svc/api/a.py"})
    assert again == "print(1)"
    assert await tools["read_file"].ainvoke({"path": "top.txt"}) == "top"
