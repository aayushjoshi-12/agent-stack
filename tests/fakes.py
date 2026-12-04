"""Deterministic test doubles.

The runtime must be testable without real LLM calls. `FakeChatModel` is a minimal
duck-typed chat model that returns scripted `AIMessage`s, so the model/tool loop can be
exercised end-to-end in milliseconds.

Tests are not type-checked (mypy runs on `src` only), so this file favours clarity over
strict typing.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


def ai(
    content: str = "",
    *,
    tool_calls: Sequence[dict[str, Any]] = (),
    id: str | None = None,
    reasoning: str | None = None,
) -> AIMessage:
    """Build an AIMessage that may carry tool calls and/or reasoning."""
    kwargs = {"reasoning_content": reasoning} if reasoning is not None else {}
    return AIMessage(content=content, tool_calls=list(tool_calls), id=id, additional_kwargs=kwargs)


def call(name: str, args: dict[str, Any] | None = None, *, id: str = "call-1") -> dict[str, Any]:
    """Build a single tool call dict, shaped like LangChain's `AIMessage.tool_calls`."""
    return {"name": name, "args": args or {}, "id": id, "type": "tool_call"}


class FakeChatModel:
    """A scripted chat model.

    Not a `BaseChatModel` subclass — it implements only the surface the runtime uses
    (`bind_tools`, `ainvoke`). Pass an instance wherever a chat model is expected.
    """

    def __init__(self, responses: Sequence[AIMessage]) -> None:
        self._responses = list(responses)
        self.bound_tools: list[Any] = []
        self.calls: list[list[BaseMessage]] = []

    def bind_tools(self, tools: Sequence[Any]) -> FakeChatModel:
        self.bound_tools = list(tools)
        return self

    async def ainvoke(self, messages: Any, **kwargs: Any) -> AIMessage:
        self.calls.append(list(messages))
        if not self._responses:
            raise AssertionError(
                "FakeChatModel exhausted: the runtime asked for more responses than were "
                "scripted (possible runaway loop)."
            )
        return self._responses.pop(0)


class FakeStreamingModel(FakeChatModel):
    """A scripted model that streams: each reply is a list of `AIMessageChunk`s.

    `delay` sleeps before every chunk (to test coalescing and cancellation mid-stream); an
    exception in a reply is raised there (a dropped stream). `ainvoke`
    returns the summed chunks, as a real model would.
    """

    def __init__(self, replies: Sequence[Sequence[AIMessageChunk]], delay: float = 0.0) -> None:
        super().__init__([])
        self._replies = [list(r) for r in replies]
        self.delay = delay
        self.streamed = 0

    async def astream(self, messages: Any, **kwargs: Any) -> AsyncIterator[AIMessageChunk]:
        import asyncio

        self.calls.append(list(messages))
        self.streamed += 1
        for chunk in self._replies.pop(0):
            if self.delay:
                await asyncio.sleep(self.delay)
            if isinstance(chunk, Exception):  # the connection drops mid-stream
                raise chunk
            yield chunk

    async def ainvoke(self, messages: Any, **kwargs: Any) -> AIMessage:
        from langchain_core.messages import message_chunk_to_message

        self.calls.append(list(messages))
        chunks = self._replies.pop(0)
        whole = chunks[0]
        for chunk in chunks[1:]:
            whole = whole + chunk
        return message_chunk_to_message(whole)


class FakeToolCallingModel(BaseChatModel):
    """A real `BaseChatModel` with scripted replies and a no-op `bind_tools`.

    Being a real chat model, LangChain's own `with_structured_output` runs on it (bind the schema
    as a tool, parse the reply's tool call into the schema), so tests exercise the production
    parsing path. Script a structured answer as `ai(tool_calls=[call("SchemaName", {...})])`; an
    `Exception` in the script is raised instead.
    """

    replies: list[Any]
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-tool-calling"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        self.seen.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return ChatResult(generations=[ChatGeneration(message=reply)])


class SleepTool:
    """A tool that sleeps for a fixed duration; used to prove parallel execution."""

    def __init__(self, name: str, seconds: float) -> None:
        self.name = name
        self.description = f"Sleep for {seconds}s."
        self._seconds = seconds

    async def ainvoke(self, args: dict[str, Any]) -> str:
        import asyncio

        await asyncio.sleep(self._seconds)
        return f"{self.name} slept {self._seconds}s"


class FailingTool:
    """A tool that always raises; used to prove tool errors become ToolMessages."""

    def __init__(self, name: str = "boom", message: str = "kaboom") -> None:
        self.name = name
        self.description = "Always fails."
        self._message = message

    async def ainvoke(self, args: dict[str, Any]) -> str:
        raise RuntimeError(self._message)


def pid_alive(pid: int) -> bool:
    """Whether a process still runs (``os.kill(pid, 0)`` would end it on Windows)."""
    if os.name == "nt":
        from agent_stack.persistence.sqlite import _windows_pid_alive

        return _windows_pid_alive(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


#: A Python one-liner that starts a grandchild sleeping 30 s, writes its pid to ``pid.txt``,
#: says ``started`` and sleeps too: killing the run must end the grandchild as well.
SPAWNS_A_SLEEPER = (
    "import subprocess, sys, time; "
    "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
    "open('pid.txt', 'w', encoding='utf-8').write(str(c.pid)); "
    "print('started', flush=True); time.sleep(30)"
)
