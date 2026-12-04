"""P55: path-scoped rules (``.claude/rules/*.md``, ``.agent/rules/``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_stack.context.composer import SystemPromptComposer
from agent_stack.context.instructions import InstructionsLoader
from agent_stack.context.rules import RulesLoader, _glob_regex
from agent_stack.core.workspace import WorkspacePolicy
from agent_stack.memory import MemoryIndex
from agent_stack.skills import SkillLoader, SkillRegistry
from agent_stack.tools.builtins.filesystem import filesystem_tools


def _rule(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    ("glob", "path", "hit"),
    [
        ("src/**/*.py", "src/a.py", True),
        ("src/**/*.py", "src/x/y/a.py", True),
        ("src/**/*.py", "lib/a.py", False),
        ("src/*.py", "src/x/a.py", False),
        ("**/*.{ts,tsx}", "web/app/page.tsx", True),
        ("**/*.{ts,tsx}", "page.ts", True),
        ("**/*.{ts,tsx}", "page.js", False),
        ("./docs/**", "docs/a/b.md", True),
        ("README.md", "README.md", True),
        ("a?.md", "ab.md", True),
    ],
)
def test_glob_dialect(glob: str, path: str, hit: bool) -> None:
    import re

    assert bool(re.fullmatch(_glob_regex(glob), path)) is hit


def test_scoped_and_always_rules_from_both_folders(tmp_path: Path) -> None:
    _rule(tmp_path, ".claude/rules/style.md", "Always say hi.")
    _rule(tmp_path, ".claude/rules/api/py.md", "---\npaths:\n  - 'src/**/*.py'\n---\nUse httpx.")
    _rule(
        tmp_path, ".agent/rules/docs.md", "---\npaths: 'docs/**'\ndescription: x\n---\nNo emojis."
    )
    _rule(tmp_path, ".claude/rules/empty-front.md", "---\n---\nAlso always.")
    _rule(tmp_path, ".claude/rules/bad.md", "---\npaths: [unclosed\n---\nBroken.")
    _rule(tmp_path, ".claude/rules/notes.txt", "not a rule")
    loader = RulesLoader(tmp_path)

    always = loader.always()
    assert [r.name for r in always] == [".claude/rules/empty-front.md", ".claude/rules/style.md"]
    assert always[0].content == "Also always."
    assert [r.content for r in loader.matching("src/app/main.py")] == ["Use httpx."]
    assert [r.content for r in loader.matching("docs/guide.md")] == ["No emojis."]
    assert loader.matching("README.md") == []


def test_caps_truncate_and_drop(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    _rule(tmp_path, ".claude/rules/a.md", "a" * 100)
    _rule(tmp_path, ".claude/rules/b.md", "b" * 40)
    _rule(tmp_path, ".claude/rules/c.md", "c" * 40)
    loader = RulesLoader(tmp_path, max_file_bytes=60, max_total_bytes=110)

    always = loader.always()
    assert [r.name[-4:] for r in always] == ["a.md", "b.md"]
    assert len(always[0].content.encode()) <= 60
    assert "truncated" in caplog.text and "over budget" in caplog.text


def test_a_rule_edited_mid_session_is_reread(tmp_path: Path) -> None:
    import os

    _rule(tmp_path, ".claude/rules/a.md", "old")
    loader = RulesLoader(tmp_path)
    assert loader.always()[0].content == "old"
    path = tmp_path / ".claude/rules/a.md"
    path.write_text("new", encoding="utf-8")
    os.utime(path, (1, 1))
    assert loader.always()[0].content == "new"


async def test_always_rules_join_the_instructions_block(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("root instructions", encoding="utf-8")
    _rule(tmp_path, ".claude/rules/style.md", "Say BANANA.")
    _rule(tmp_path, ".claude/rules/py.md", "---\npaths: ['**/*.py']\n---\nScoped only.")
    composer = SystemPromptComposer(
        instructions=InstructionsLoader(),
        skills=SkillRegistry(SkillLoader([tmp_path / ".agent" / "skills"])),
        memory=MemoryIndex(tmp_path),
        workspace_root=tmp_path,
        rules=RulesLoader(tmp_path),
    )

    block = next(p for p in await composer.parts(base_prompt="base") if "AGENTS.md" in p)
    assert block.index("root instructions") < block.index("[Rule (.claude/rules/style.md)]")
    assert "Say BANANA." in block and "Scoped only." not in block


async def test_file_tools_show_a_matching_rule_once_per_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    from agent_stack.tools.builtins import filesystem

    session = types.SimpleNamespace(session_id="s1")
    monkeypatch.setattr(filesystem, "current_run_context", lambda: session)
    _rule(tmp_path, ".claude/rules/py.md", "---\npaths: ['src/**/*.py']\n---\nPY RULE")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("print(1)", encoding="utf-8")
    (tmp_path / "top.txt").write_text("top", encoding="utf-8")
    policy = WorkspacePolicy(tmp_path)
    tools = {t.name: t for t in filesystem_tools(policy, rules=RulesLoader(tmp_path))}

    written = await tools["write_file"].ainvoke({"path": "src/new.py", "content": "x = 1"})
    assert "[Rules for this path (.claude/rules/py.md)]\nPY RULE" in written
    assert await tools["read_file"].ainvoke({"path": "src/a.py"}) == "print(1)"
    edited = await tools["edit_file"].ainvoke({"path": "src/a.py", "old": "1", "new": "2"})
    assert "PY RULE" not in edited
    assert await tools["read_file"].ainvoke({"path": "top.txt"}) == "top"
    session.session_id = "s2"  # a new chat sees the rule again
    assert "PY RULE" in await tools["read_file"].ainvoke({"path": "src/a.py"})


async def test_a_rule_saved_with_windows_line_endings_keeps_its_paths(tmp_path: Path) -> None:
    path = tmp_path / ".claude/rules/py.md"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"---\r\npaths: ['**/*.py']\r\n---\r\nUse httpx.\r\n")
    (tmp_path / "AGENTS.md").write_bytes(b"# Project\r\n\r\nBe brief.\r\n")
    loader = RulesLoader(tmp_path)

    assert loader.always() == []
    assert [r.content for r in loader.matching("a.py")] == ["Use httpx."]
    [agents] = await InstructionsLoader().load(tmp_path, stop_at=tmp_path)
    assert agents.content == "# Project\n\nBe brief.\n"
