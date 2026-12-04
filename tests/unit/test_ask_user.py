"""P62: ``ask_user`` pauses the run like an approval and the user's answer is the tool result."""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.messages import ToolMessage

from agent_stack.core.agent import Agent
from agent_stack.core.approval import ApprovalBroker, ApprovalMode
from agent_stack.core.events import EventType
from agent_stack.core.runtime import AgentRuntime
from agent_stack.core.session import InMemorySessionStore
from agent_stack.tools.builtins.ask import ask_user
from agent_stack.tools.executor import ToolExecutor
from agent_stack.tools.registry import ToolRegistry
from tests.fakes import FakeChatModel, ai, call
from tests.unit.test_approval import RecordingBus, _until

_QUESTION = {"question": "Which database?", "options": ["SQLite", "Postgres"]}


def _runtime(
    model: Any, broker: ApprovalBroker | None, store: InMemorySessionStore, bus: RecordingBus
) -> AgentRuntime:
    agent = Agent(name="assistant", model="test:model", tools=(ask_user,))
    return AgentRuntime(
        agent=agent,
        model=model,
        tool_executor=ToolExecutor(ToolRegistry((ask_user,))),
        session_store=store,
        event_bus=bus,
        approvals=broker,
        approval_mode=ApprovalMode("auto"),  # auto mode never answers a question
    )


async def _answer(answer: str | None, approve: bool = True) -> tuple[str, Any, RecordingBus]:
    broker, store, bus = ApprovalBroker(), InMemorySessionStore(), RecordingBus()
    model = FakeChatModel([ai(tool_calls=[call("ask_user", _QUESTION)]), ai("noted")])
    task = asyncio.create_task(
        _runtime(model, broker, store, bus).run(
            session_id="s1", user_id="u1", message="go", run_id="r1"
        )
    )
    await _until(lambda: broker.pending("r1"))
    (request,) = broker.pending("r1")
    assert (request.tool, dict(request.args)) == ("ask_user", _QUESTION)
    broker.decide(
        request.id, run_id="r1", session_id="s1", principal="u1", approve=approve, answer=answer
    )
    await asyncio.wait_for(task, 2.0)
    (message,) = [m for m in await store.get_messages("s1") if isinstance(m, ToolMessage)]
    return str(message.content), message, bus


async def test_the_users_choice_is_the_tool_result() -> None:
    content, message, bus = await _answer("Postgres")

    assert content == "The user answered: Postgres" and message.status != "error"
    resolved = next(e for e in bus.published if e.type is EventType.APPROVAL_RESOLVED)
    assert resolved.data["answer"] == "Postgres"
    required = next(e for e in bus.published if e.type is EventType.APPROVAL_REQUIRED)
    assert required.data["args"] == _QUESTION  # gateways draw the options from here


async def test_a_dismissed_question_tells_the_model() -> None:
    content, message, _ = await _answer(None, approve=False)

    assert message.status == "error" and "dismissed the question" in content


async def test_with_nobody_to_ask_the_model_decides_itself() -> None:
    store, bus = InMemorySessionStore(), RecordingBus()
    model = FakeChatModel([ai(tool_calls=[call("ask_user", _QUESTION)]), ai("assumed SQLite")])

    result = await _runtime(model, None, store, bus).run(
        session_id="s1", user_id="u1", message="go"
    )

    assert result.content == "assumed SQLite"
    (message,) = [m for m in await store.get_messages("s1") if isinstance(m, ToolMessage)]
    assert "decide yourself" in str(message.content)
