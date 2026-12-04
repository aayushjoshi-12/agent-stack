"""Per-run context that tools read through a :class:`ContextVar`.

Delegation and the parent-side control tools need to act on *the current run* without
importing the application or the run manager. ``RunManager`` sets a frozen
:class:`RunContext` around the runtime call; tools read it via
:func:`current_run_context`. ``services`` is the minimal protocol they use to
start/observe/cancel/inject runs — satisfied by ``RunManager`` itself. It deliberately
imports nothing from ``core.run`` so there is no import cycle (``core.run`` imports this
module).
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from langchain_core.messages import AIMessage

from agent_stack.core.agent import Agent

__all__ = [
    "RunContext",
    "RunServices",
    "RunView",
    "SkillScope",
    "SubagentRun",
    "current_run_context",
    "run_context",
]


@dataclass(frozen=True)
class SubagentRun:
    """A started child run: its id and an awaitable for its final message."""

    run_id: str
    result: Awaitable[AIMessage]


@dataclass(frozen=True)
class RunView:
    """A read-only snapshot of a run for the parent's control tools."""

    run_id: str
    status: str
    steps: int = 0
    tool_calls: int = 0
    last_event: str | None = None
    error: str | None = None
    parent_run_id: str | None = None


@runtime_checkable
class RunServices(Protocol):
    """The run operations tools use; satisfied by :class:`RunManager`."""

    async def start_subagent(
        self,
        agent: Agent,
        *,
        parent_run_id: str,
        user_id: str,
        message: str,
        depth: int,
    ) -> SubagentRun: ...

    async def get_run_view(self, run_id: str) -> RunView | None: ...

    async def cancel(self, run_id: str) -> None: ...

    async def send_input(self, run_id: str, message: str) -> bool: ...

    async def list_child_ids(self, parent_run_id: str) -> list[str]: ...


#: A command with any of these could run more than the one its pattern names.
_CHAINING = re.compile(r"[;&|`$<>\n]")


def _command_matches(command: str, pattern: str) -> bool:
    """Claude Code's ``Bash(...)`` pattern: ``git:*`` or ``git *`` is a prefix, else exact."""
    if pattern.endswith((":*", " *")):
        prefix = pattern[:-2].rstrip()
        return command == prefix or command.startswith(prefix + " ")
    return command == pattern


@dataclass
class SkillScope:
    """The tools a run may still call, narrowed by each skill it loads (P49).

    ``allowed`` is ``None`` until a skill with ``allowed-tools`` is loaded; each such skill
    intersects it, so loading a skill never widens what the run may do. ``commands`` holds,
    for each skill that allows ``run_command`` only for some commands, those patterns: a
    command must match one pattern of every such skill.
    """

    allowed: frozenset[str] | None = None
    skills: tuple[str, ...] = ()
    commands: tuple[frozenset[str], ...] = ()

    def narrow(self, skill: str, tools: Iterable[str], commands: Iterable[str] = ()) -> None:
        names = frozenset(tools)
        self.allowed = names if self.allowed is None else self.allowed & names
        self.skills = (*self.skills, skill)
        if patterns := frozenset(commands):
            self.commands = (*self.commands, patterns)

    def allows(self, tool: str, args: Mapping[str, Any] | None = None) -> bool:
        """Whether ``tool`` may run; without ``args`` a pattern-limited ``run_command`` may not."""
        if self.allowed is not None and tool not in self.allowed:
            return False
        if tool != "run_command" or not self.commands:
            return True
        command = (args or {}).get("command")
        if not isinstance(command, str) or _CHAINING.search(command):
            return False
        command = command.strip()
        return all(any(_command_matches(command, p) for p in s) for s in self.commands)

    def describe(self) -> str:
        """The tools still allowed, as the model reads them."""
        names = sorted(self.allowed or ())
        if self.commands and "run_command" in names:
            patterns = " and ".join(", ".join(sorted(s)) for s in self.commands)
            names[names.index("run_command")] = f"run_command (only: {patterns})"
        return ", ".join(names) or "(none)"


@dataclass(frozen=True)
class RunContext:
    """The current run's identity plus the services its tools may call."""

    run_id: str
    session_id: str
    user_id: str
    depth: int
    parent_run_id: str | None
    agent: Agent
    services: RunServices
    skill_scope: SkillScope = field(default_factory=SkillScope)
    #: What the user asked at the top of this run tree; auto mode judges a subagent's calls by it.
    request: str | None = None
    #: The gateway the top-level message came through (tui, web, telegram, cli), or "".
    surface: str = ""


_current: ContextVar[RunContext | None] = ContextVar("agent_stack_run_context", default=None)


def current_run_context() -> RunContext | None:
    """The context of the run executing in this task, or ``None`` outside a run."""
    return _current.get()


@contextmanager
def run_context(context: RunContext) -> Iterator[None]:
    """Make ``context`` current for the duration of the ``with`` block."""
    token = _current.set(context)
    try:
        yield
    finally:
        _current.reset(token)
