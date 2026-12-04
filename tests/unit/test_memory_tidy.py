"""``agent-stack memory tidy``: index drift and near-duplicate topics in file memory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent_stack.memory import MemoryIndex
from agent_stack.memory.tidy import apply, scan
from agent_stack.observability.cli import main
from tests.fakes import FakeChatModel, ai


def _topic(root: Path, slug: str, body: str, updated: str) -> None:
    (root / "topics").mkdir(parents=True, exist_ok=True)
    (root / "topics" / f"{slug}.md").write_text(
        f"---\nupdated: {updated}\n---\n\n{body}\n", encoding="utf-8"
    )


def _memory(ws: Path) -> Path:
    root = ws / ".agent" / "memory"
    _topic(root, "user-preference", "Likes tea.", "2026-01-01T00:00:00+00:00")
    _topic(root, "preferences-user", "Uses vim.", "2026-03-01T00:00:00+00:00")
    _topic(root, "orphan", "Nobody indexed me.", "2026-01-01T00:00:00+00:00")
    (root / "MEMORY.md").write_text(
        "# Memory\n\nUser Preference — Likes tea.\npreferences-user — Uses vim.\nGone — lost\n",
        encoding="utf-8",
    )
    return root


def test_dry_run_reports_and_changes_nothing(tmp_path: Path, monkeypatch: Any, capsys: Any) -> None:
    root = _memory(tmp_path)
    before = (root / "MEMORY.md").read_text(encoding="utf-8")
    monkeypatch.setenv("AGENT_STACK_WORKSPACE", str(tmp_path))
    assert main(["memory", "tidy"]) == 0
    out = capsys.readouterr().out
    assert "Gone" in out and "orphan" in out
    assert "user-preference + preferences-user (same name)" in out
    assert "Dry run" in out
    assert (root / "MEMORY.md").read_text(encoding="utf-8") == before
    assert (root / "topics" / "preferences-user.md").exists()


def test_word_overlap_counts_as_duplicate(tmp_path: Path) -> None:
    root = tmp_path / ".agent" / "memory"
    text = "deploys go through the staging cluster then production after review"
    _topic(root, "deploys", text, "2026-02-01T00:00:00+00:00")
    _topic(root, "release-flow", text + " always", "2026-01-01T00:00:00+00:00")
    _topic(root, "pets", "has a cat named miso who likes boxes", "2026-01-01T00:00:00+00:00")
    report = scan(MemoryIndex(tmp_path))
    assert [(a, b) for a, b, _ in report.duplicates] == [("release-flow", "deploys")]


async def test_apply_repairs_index_and_merges_into_the_older_topic(tmp_path: Path) -> None:
    root = _memory(tmp_path)
    memory = MemoryIndex(tmp_path)
    model = FakeChatModel([ai("Likes tea.\nUses vim.")])
    done = await apply(memory, scan(memory), model)  # type: ignore[arg-type]

    assert done == [
        "removed index line: Gone",
        "indexed: orphan",
        "merged preferences-user into user-preference",
    ]
    prompt = model.calls[0][1].content
    assert "Likes tea." in prompt and "Uses vim." in prompt
    assert memory.read_topic("user-preference") == "Likes tea.\nUses vim."
    assert not (root / "topics" / "preferences-user.md").exists()
    index = (root / "MEMORY.md").read_text(encoding="utf-8")
    assert index.startswith("# Memory\n")
    assert "User Preference — Likes tea." in index
    assert "orphan — Nobody indexed me." in index
    assert "Gone" not in index and "preferences-user" not in index
    assert scan(memory).text().endswith("is tidy.")


async def test_a_failed_merge_keeps_both_topics(tmp_path: Path) -> None:
    root = _memory(tmp_path)
    memory = MemoryIndex(tmp_path)
    done = await apply(memory, scan(memory), FakeChatModel([ai("  ")]))  # type: ignore[arg-type]
    assert done[-1].startswith("skipped merging")
    assert (root / "topics" / "preferences-user.md").exists()
    assert memory.read_topic("user-preference") == "Likes tea."
