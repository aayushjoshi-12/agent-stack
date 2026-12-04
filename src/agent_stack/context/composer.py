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
from datetime import date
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
_TODOS_HEADER = "# Your todo list (kept current; tick items off with todo_complete)"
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

        todo_block = await self._todo_block()
        if todo_block:
            parts.append(todo_block)  # right after the base prompt: small, and never cleared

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

        # last, and only the date changes (daily), so the cached prefix holds; after a
        # compaction the model still knows where the work is instead of guessing a path
        parts.append(
            f"{_ENV_HEADER}\n\nWorkspace: {self._workspace_root}\nToday: {date.today().isoformat()}"
            f"\nPlatform: {platform_line()}"
        )
        return tuple(parts)

    async def _todo_block(self) -> str | None:
        """The session's todo list, shown on every call so clearing old messages cannot lose it."""
        context = current_run_context()
        if self._todos is None or context is None:
            return None
        items = await self._todos.list_items(context.session_id)
        if not items:
            return None
        lines = [f"[{'x' if i.status is TodoStatus.DONE else ' '}] {i.id}. {i.text}" for i in items]
        return f"{_TODOS_HEADER}\n\n" + "\n".join(lines)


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
