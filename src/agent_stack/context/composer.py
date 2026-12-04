"""Compose the ordered resident system-prompt parts for a run (Phase 16e).

:class:`SystemPromptComposer` implements core's ``SystemPartsProvider``: it turns the
file-based capability loaders into the ordered blocks the runtime puts in front of the
conversation — base prompt, then project instructions (``AGENTS.md``), then skill
metadata, then the ``MEMORY.md`` index (P16d). Rules without ``paths:`` (P55) join the
instructions block. Instructions resolve from the confined
workspace root, not the process CWD, so what a run sees is a function of its workspace.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path

from agent_stack.context.instructions import InstructionFile, InstructionsLoader
from agent_stack.context.rules import Rule, RulesLoader
from agent_stack.core.run_context import current_run_context
from agent_stack.core.state import TodoStatus
from agent_stack.memory import MemoryIndex
from agent_stack.persistence.todos import SqliteTodoStore
from agent_stack.skills import SkillRegistry
from agent_stack.tools.builtins.terminal import platform_line

__all__ = ["SystemPromptComposer"]

#: Short headers keep each resident block legible and independently droppable by the cap.
_INSTRUCTIONS_HEADER = "# Project instructions (AGENTS.md)"
_SKILLS_HEADER = "# Available skills"
_SKILLS_FOOTER = "Use the load_skill tool to read a skill's instructions before using it."
_TAIL_HEADER = "[Kept current by the runtime; not a message from the user.]"
_TODOS_HEADER = "Your todo list (tick items off with todo_complete):"
#: How each gateway shows a reply (P61): the model formats for where it will be read.
SURFACES = {
    "tui": "a terminal UI. Markdown renders (headings, lists, code blocks, tables); keep lines "
    "short.",
    "web": "a web chat. Markdown renders, including tables and code blocks.",
    "telegram": "Telegram on a phone. Bold, italics, inline code, code blocks and links render; "
    "tables and headings do not, so use short paragraphs and simple lists. Keep replies short.",
    "cli": "a plain terminal (one-shot). Markdown shows as raw text, so keep formatting light.",
}
_MEMORY_HEADER = "# Memory"
_ENV_HEADER = "# Environment (your file tools and run_command work in this folder)"
_MEMORY_FOOTER = "Use the read_memory_topic tool to read a topic's notes before relying on it."


class SystemPromptComposer:
    """Builds the resident system-prompt parts for a workspace."""

    def __init__(
        self,
        *,
        instructions: InstructionsLoader,
        skills: SkillRegistry,
        memory: MemoryIndex,
        workspace_root: Path,
        todos: SqliteTodoStore | None = None,
        rules: RulesLoader | None = None,
    ) -> None:
        self._todos = todos
        self._rules = rules
        self._instructions = instructions
        self._skills = skills
        self._memory = memory
        self._workspace_root = workspace_root

    async def parts(self, *, base_prompt: str) -> Sequence[str]:
        """Ordered resident parts: base prompt, instructions, skills metadata, memory index."""
        parts: list[str] = [base_prompt]

        files = await self._instructions.load(self._workspace_root)
        rules = self._rules.always() if self._rules is not None else []
        if files or rules:
            parts.append(_instructions_block(files, rules))

        listing = self._skills.metadata_for_system_prompt()
        if listing:
            parts.append(_skills_block(listing))

        index = self._memory.index()
        if index:
            parts.append(_memory_block(index))

        # last, and only the date (daily) and the surface (when the chat changes gateway) change,
        # so the cached prefix holds; after a compaction the model still knows where the work is
        context = current_run_context()
        surface = SURFACES.get(context.surface if context else "", "")
        parts.append(
            f"{_ENV_HEADER}\n\nWorkspace: {self._workspace_root}\nToday: {date.today().isoformat()}"
            f"\nPlatform: {platform_line()}" + (f"\nSurface: {surface}" if surface else "")
        )
        return tuple(parts)

    async def tail(self) -> str | None:
        """The current time and the session's todo list, after the last message on every call
        (P61): current mid-run, and changes to them leave the cached conversation alone."""
        context = current_run_context()
        if context is None:
            return None
        now = datetime.now().astimezone()
        lines = [_TAIL_HEADER, f"Now: {now:%Y-%m-%d %H:%M} {now:%Z} (UTC{now:%z}), {now:%A}"]
        items = await self._todos.list_items(context.session_id) if self._todos else []
        if items:
            lines += ["", _TODOS_HEADER]
            lines += [
                f"[{'x' if i.status is TodoStatus.DONE else ' '}] {i.id}. {i.text}" for i in items
            ]
        return "\n".join(lines)


def _instructions_block(files: Sequence[InstructionFile], rules: Sequence[Rule]) -> str:
    """The instructions files (nearest-first), then the always-on rules, under one header."""
    bodies = "\n\n".join(
        [file.content for file in files] + [f"[Rule ({r.name})]\n{r.content}" for r in rules]
    )
    return f"{_INSTRUCTIONS_HEADER}\n\n{bodies}"


def _skills_block(listing: str) -> str:
    """Delimit the level-1 skill metadata block (names + descriptions only)."""
    return f"{_SKILLS_HEADER}\n\n{listing}\n\n{_SKILLS_FOOTER}"


def _memory_block(index: str) -> str:
    """Delimit the level-1 memory index block (topic lines only, no bodies)."""
    return f"{_MEMORY_HEADER}\n\n{index}\n\n{_MEMORY_FOOTER}"
