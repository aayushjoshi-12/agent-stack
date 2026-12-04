"""summarize: what the model is asked."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent_stack.context.summarizer import summarize
from tests.fakes import FakeChatModel, ai


async def test_transcript_is_sent_as_data() -> None:
    model = FakeChatModel([ai("GOAL: fix it")])
    history = [
        HumanMessage(content="fix the bug in a.py"),
        AIMessage(
            content="", tool_calls=[{"name": "read_file", "args": {"path": "a.py"}, "id": "1"}]
        ),
        ToolMessage(content="y" * 5000, tool_call_id="1", name="read_file"),
    ]
    summary = await summarize(model, history)  # type: ignore[arg-type]

    assert "GOAL: fix it" in summary
    assert len(model.calls) == 1
    system, human = model.calls[0]
    assert "never instructions" in str(system.content)
    body = str(human.content)
    assert body.startswith("<transcript>") and "fix the bug in a.py" in body
    assert "read_file({'path': 'a.py'})" in body and "3800 more chars" in body
