"""Compare two branches of a conversation and merge one's work into the other (P57)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_stack.app.timeline import MERGE_HEADER, render_diff
from agent_stack.core.errors import PersistenceError
from agent_stack.core.events import EventType
from tests.fakes import FakeChatModel, ai, call
from tests.integration.test_changes import World, _world
from tests.integration.test_timeline import _say

pytestmark = pytest.mark.integration


async def _diverged(tmp_path: Path) -> tuple[World, str, FakeChatModel]:
    """``s1``: make a, then add b. Its branch (forked after turn 1): add c."""
    model = FakeChatModel(
        [
            ai(tool_calls=[call("write_file", {"path": "a.txt", "content": "v1\n"})]),
            ai("wrote a"),
            ai(tool_calls=[call("write_file", {"path": "b.txt", "content": "b\n"})]),
            ai("wrote b"),
            ai(tool_calls=[call("write_file", {"path": "c.txt", "content": "c\nc\n"})]),
            ai("wrote c"),
        ]
    )
    w = _world(tmp_path, model)
    await _say(w, "s1", "make a")
    branch = await w.app.timeline.fork("s1", "1")
    await _say(w, "s1", "add b")
    await _say(w, branch, "add c")
    return w, branch, model


async def test_the_diff_shows_the_shared_part_and_what_each_side_did(tmp_path: Path) -> None:
    w, branch, _ = await _diverged(tmp_path)

    diff = await w.app.timeline.diff("s1", branch)

    assert diff.shared_turns == 1 and diff.last_shared == "make a"
    assert diff.split_at is not None
    assert [(t.user_text, t.reply) for t in diff.ours.turns] == [("add b", "wrote b")]
    assert [(t.user_text, t.reply) for t in diff.theirs.turns] == [("add c", "wrote c")]
    assert [(f.path, f.status, f.added) for f in diff.ours.files] == [("b.txt", "created", 1)]
    assert [(f.path, f.status, f.added) for f in diff.theirs.files] == [("c.txt", "created", 2)]
    assert diff.both_changed == []  # a.txt was changed before the split: shared, not listed
    text = render_diff(diff)
    assert "Shared: 1 turn" in text and "you: add c" in text and "c.txt (created, +2 -0)" in text

    flipped = await w.app.timeline.diff(branch, "s1")
    assert flipped.ours.session_id == branch and flipped.theirs.turns == diff.ours.turns


async def test_siblings_and_forks_of_forks_compare_from_where_they_split(tmp_path: Path) -> None:
    w, branch, _ = await _diverged(tmp_path)
    before = await w.app.timeline.fork("s1", "1-")  # before turn 1: shares nothing
    diff = await w.app.timeline.diff(branch, before)
    assert diff.shared_turns == 0 and diff.split_at is None
    assert [t.user_text for t in diff.ours.turns] == ["make a", "add c"]
    assert [f.path for f in diff.ours.files] == ["a.txt", "c.txt"]
    assert diff.theirs.turns == ()


async def test_branches_are_found_by_id_or_its_end_and_only_in_the_family(tmp_path: Path) -> None:
    w, branch, _ = await _diverged(tmp_path)
    assert await w.app.timeline.find_branch("s1", branch) == branch
    assert await w.app.timeline.find_branch("s1", branch[-7:]) == branch
    assert await w.app.timeline.find_branch(branch, "s1") == "s1"
    w2 = FakeChatModel([ai("other")])
    w.app.run_manager.runtime._model = w2  # a separate conversation, not in this tree
    await _say(w, "s2", "unrelated")
    with pytest.raises(PersistenceError, match="not a branch"):
        await w.app.timeline.find_branch("s1", "s2")
    with pytest.raises(PersistenceError, match="not a branch"):
        await w.app.timeline.diff("s1", "s2")
    with pytest.raises(PersistenceError, match="itself"):
        await w.app.timeline.diff("s1", "s1")


async def test_merge_appends_a_summary_note_the_agent_then_reads(tmp_path: Path) -> None:
    w, branch, _ = await _diverged(tmp_path)
    reply = ai("- The user asked for c.txt; the assistant wrote it.")
    reply.usage_metadata = {"input_tokens": 40, "output_tokens": 12, "total_tokens": 52}
    summary_model = FakeChatModel([reply])
    w.app.summary_model = summary_model  # type: ignore[assignment]
    before = await w.app.session_store.get_messages("s1")

    note = await w.app.timeline.merge("s1", branch)

    assert note.startswith(MERGE_HEADER) and "wrote it" in note and "c.txt (created" in note
    assert "not a request" in note
    prompt = str(summary_model.calls[0][-1].content)
    assert "USER: add c" in prompt and "AGENT: wrote c" in prompt and "make a" not in prompt
    after = await w.app.session_store.get_messages("s1")
    assert after[: len(before)] == before and len(after) == len(before) + 1  # appended only
    assert [t.user_text for t in await w.app.timeline.turns("s1")] == ["make a", "add b"]
    history = await w.app.session_history("s1")
    assert history[-1].kind == "merge" and not history[-1].text.startswith(MERGE_HEADER)
    usage = [
        e
        for e in await w.app.replay(session_id="s1")
        if e.type is EventType.MODEL_USAGE and e.data.get("purpose") == "merge"
    ]
    assert len(usage) == 1  # the summary is this conversation's spend
    assert (await w.app.timeline.diff("s1", branch)).ours.merges == 1

    agent = FakeChatModel([ai("c.txt was written on the other branch")])
    w.app.run_manager.runtime._model = agent
    await _say(w, "s1", "what happened on the other branch?")
    seen = "\n".join(str(m.content) for m in agent.calls[0])
    assert MERGE_HEADER in seen and "wrote it" in seen


async def test_merge_without_a_summary_model_writes_a_plain_digest(tmp_path: Path) -> None:
    w, branch, _ = await _diverged(tmp_path)
    note = await w.app.timeline.merge(branch, "s1")
    assert "The user asked: add b" in note and "The assistant answered: wrote b" in note
    assert "b.txt (created, +1 -0)" in note


async def test_merging_a_branch_with_nothing_new_is_refused(tmp_path: Path) -> None:
    w, _, _ = await _diverged(tmp_path)
    fresh = await w.app.timeline.fork_end("s1")
    with pytest.raises(PersistenceError, match="nothing"):
        await w.app.timeline.merge("s1", fresh)


async def test_merging_a_branch_again_brings_only_what_it_did_since(tmp_path: Path) -> None:
    w, branch, model = await _diverged(tmp_path)
    await w.app.timeline.merge("s1", branch)
    with pytest.raises(PersistenceError, match="since the last merge"):
        await w.app.timeline.merge("s1", branch)

    model._responses.extend(
        [
            ai(tool_calls=[call("write_file", {"path": "d.txt", "content": "d\n"})]),
            ai("wrote d"),
        ]
    )
    await _say(w, branch, "add d")
    note = await w.app.timeline.merge("s1", branch)

    assert "add d" in note and "1 more turn(s) since it was last merged" in note
    assert "add c" not in note and "c.txt" not in note and "d.txt (created" in note


async def test_a_subagents_edits_on_a_branch_are_in_its_side_of_the_diff(tmp_path: Path) -> None:
    from agent_stack.core.events import AgentEvent

    w, branch, _ = await _diverged(tmp_path)
    log, store = w.app.event_log, w.app.change_store
    assert log is not None and store is not None
    parent = (await w.app.replay(session_id=branch))[-1].run_id
    child = AgentEvent.create(
        EventType.RUN_STARTED,
        run_id="coder-run",
        session_id=f"{branch}::coder::ab12",
        sequence=0,
        parent_run_id=parent,
    )
    await log.append([child])
    await store.record(
        session_id=child.session_id, run_id="coder-run", path="sub.py", before=None, after="x\n"
    )

    diff = await w.app.timeline.diff("s1", branch)

    assert [f.path for f in diff.theirs.files] == ["c.txt", "sub.py"]
    assert [f.path for f in diff.ours.files] == ["b.txt"]
