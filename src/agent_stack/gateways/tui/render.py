"""Pure event → Rich rendering helpers for the line REPL, plus the small text helpers both
gateways use (``diff_kind``, ``tool_detail``, ``tool_args_lines``, ``approval_detail``).

The REPL prints with Rich styles named after the terminal's own palette; the Textual TUI
styles through theme variables instead (``styles.tcss``, ``rows.py``). These functions hold
no Textual state, so they unit-test without a running app.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rich.text import Text

from agent_stack.core.events import AgentEvent

__all__ = [
    "approval_detail",
    "assistant_block",
    "diff_kind",
    "failure_block",
    "reasoning_block",
    "subagent_block",
    "tool_args_lines",
    "tool_detail",
    "tool_started_block",
]

_META = "dim"  # secondary text (commands, ids, status words)
_THINK = "dim italic"  # the model's working, deliberately de-emphasised
_FAIL = "bold red"  # the one alarming tone: failures must stand out
_TOOL = "green"  # tool / subagent names (terminal's own green)

#: A line that marks the start of unified-diff output (git, patch, diff -u).
_DIFF_MARKERS = ("diff --git", "Index: ", "+++ ", "--- ")


def assistant_block(event: AgentEvent) -> Text:
    """An assistant message; its tool calls are announced by their own rows."""
    return Text(str(event.data.get("content", "")))


def reasoning_block(event: AgentEvent) -> Text:
    """The model's thinking for a step, rendered dim/italic."""
    return Text(str(event.data.get("text", "")), style=_THINK)


def _command(args: Any) -> str | None:
    """The command string carried by a ``run_command`` call, if any."""
    if not isinstance(args, Mapping):
        return None
    raw = args.get("command")
    if raw is None:
        return None
    if isinstance(raw, str):
        return raw
    if isinstance(raw, (list, tuple)):
        return " ".join(str(part) for part in raw)
    return str(raw)


def tool_detail(args: Any) -> str:
    """The short header detail of a call: its command, else its first short argument."""
    command = _command(args)
    if command:
        return command
    if isinstance(args, Mapping):
        for value in args.values():
            if isinstance(value, str) and len(value) < 40:
                return value
    return ""


def tool_started_block(event: AgentEvent) -> Text:
    """A tool call as one REPL row: ``→ <tool> <command-or-arg>``."""
    line = Text("→ ")
    line.append(str(event.data.get("tool", "tool")), style=_TOOL)
    detail = tool_detail(event.data.get("args"))
    if detail:
        line.append("  ")
        line.append(detail)
    return line


def diff_kind(line: str) -> str:
    """Classify one output line: ``meta`` (file headers), ``hunk``, ``add``, ``del``, ``ctx``."""
    if line.startswith(_DIFF_MARKERS):
        return "meta"
    if line.startswith("@@"):
        return "hunk"
    if line.startswith("+"):
        return "add"
    if line.startswith("-"):
        return "del"
    return "ctx"


def tool_args_lines(args: Any) -> str:
    """A call's arguments as ``key: value`` lines, for the expandable body of a card.

    ``run_command`` is excluded (its command is already the card's header and its output
    is the body). Long values are cut so one huge argument cannot flood the card.
    """
    if not isinstance(args, Mapping) or _command(args) is not None:
        return ""
    lines = []
    for key, value in args.items():
        text = " ".join(str(value).split())
        lines.append(f"{key}: {text if len(text) <= 200 else text[:199] + '…'}")
    return "\n".join(lines)


def approval_detail(tool: str, args: Any) -> str:
    """What an approval question shows: the command for ``run_command``, else every argument."""
    return tool_detail(args) if tool == "run_command" else tool_args_lines(args)


def subagent_block(event: AgentEvent, *, done: bool) -> Text:
    """A subagent lifecycle row, shown inline in the parent chat."""
    line = Text("→ ")
    line.append(str(event.data.get("agent_name", "subagent")), style=_TOOL)
    line.append("  done" if done else "  started", style=_META)
    return line


def failure_block(event: AgentEvent) -> Text:
    """A failed/cancelled run, the only line that ever shouts."""
    return Text(f"error: {event.data.get('error', 'run failed')}", style=_FAIL)
