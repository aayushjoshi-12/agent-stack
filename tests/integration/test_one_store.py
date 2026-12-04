"""P59: one conversation store for every workspace and gateway, in AGENT_STACK_HOME."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_stack.app.application import Application
from agent_stack.app.bootstrap import build_application
from agent_stack.app.config import AppConfig
from agent_stack.core.errors import PersistenceError
from agent_stack.core.runtime import MOVED_HEADER
from agent_stack.gateways.base import MessageEnvelope
from tests.fakes import FakeChatModel, ai, call

pytestmark = pytest.mark.integration


def _app(tmp_path: Path, folder: str) -> Application:
    return build_application(
        AppConfig.from_env(
            {
                "OPENROUTER_API_KEY": "sk-or-test",
                "AGENT_STACK_SMALL_MODEL": "none",
                "AGENT_STACK_WORKSPACE": str(tmp_path / folder),
                "AGENT_STACK_HOME": str(tmp_path / "home"),
                "AGENT_STACK_APPROVAL_TOOLS": "",
            }
        )
    )


async def _say(app: Application, session: str, text: str) -> None:
    handle = await app.send_message(
        MessageEnvelope(principal="tui:local-user", session=session, text=text)
    )
    await handle.result()


async def test_a_chat_started_in_one_folder_continues_from_another(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent_stack.core import factory as factory_module

    model = FakeChatModel(
        [
            ai(tool_calls=[call("write_file", {"path": "notes.txt", "content": "hi\n"})]),
            ai("wrote it"),
            ai("carrying on"),
            ai("still here"),
        ]
    )
    monkeypatch.setattr(factory_module, "build_model", lambda name, **kw: model)

    repo = _app(tmp_path, "repo")  # the TUI, in a project
    chat = await repo.new_session("tui:local-user")
    await _say(repo, chat, "make notes")
    assert (tmp_path / "repo" / "notes.txt").read_text(encoding="utf-8") == "hi\n"
    assert not (tmp_path / "repo" / "agent.db").exists()  # the store is in home now

    served = _app(tmp_path, "served")  # web or Telegram, started elsewhere
    assert chat in [s.id for s in await served.list_sessions("tui:local-user")]
    await _say(served, chat, "keep going")

    seen = [str(m.content) for m in model.calls[-1]]  # what the model read in the second folder
    note = next(m for m in seen if m.startswith(MOVED_HEADER))
    assert f"started in {(tmp_path / 'repo').resolve()}" in note
    assert seen.index(note) == seen.index("keep going") - 1  # in the turn, before the message
    shown = [i.text for i in await served.session_history(chat)]
    assert "carrying on" in shown and not any(MOVED_HEADER in t for t in shown)  # not in the UI
    assert len(await served.timeline.turns(chat)) == 2  # and not a turn

    await _say(served, chat, "and again")  # the note is given once per move, not every turn
    assert sum(str(m.content).startswith(MOVED_HEADER) for m in model.calls[-1]) == 1

    turns = await served.timeline.lineage(chat)
    with pytest.raises(PersistenceError, match="files are in"):  # its paths belong to repo/
        await served.timeline.rewind_to(chat, turns[0], conversation=False, code=True)
    assert (await served.timeline.rewind_to(chat, turns[-1], code=False)).session_id != chat
