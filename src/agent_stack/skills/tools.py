"""Skill tools: ``load_skill`` (level 2) and ``read_skill_resource`` (level 3).

These implement progressive disclosure: the model sees only skill metadata in its system
prompt, then calls ``load_skill`` to read the instructions of a skill it wants to use,
and ``read_skill_resource`` to pull a specific file (``scripts/``, ``references/``,
``assets/``) on demand.
"""

from __future__ import annotations

import re

from langchain_core.tools import BaseTool, tool

from agent_stack.core.errors import SkillsError
from agent_stack.core.run_context import current_run_context
from agent_stack.skills.registry import SkillRegistry

__all__ = ["skill_tools"]

#: Claude Code's tool names, as vendored skills declare them in `allowed-tools`.
_ALIASES = {
    "Read": "read_file",
    "Grep": "grep_files",
    "Glob": "search_files",
    "LS": "list_directory",
    "Edit": "edit_file",
    "Write": "write_file",
    "Bash": "run_command",
    "WebFetch": "web_fetch",
    "WebSearch": "web_search",
}
_PATTERNED = re.compile(r"(\w+)\((.*)\)")


def _translate(allowed: tuple[str, ...]) -> tuple[list[str], list[str]]:
    """``allowed-tools`` as our tool names plus the ``Bash(...)`` command patterns.

    A ``Bash(git:*)`` entry allows ``run_command`` for matching commands only; a plain
    ``Bash`` lifts that. Other argument patterns (``Read(./src/**)``) cannot be enforced, so
    they allow nothing rather than the whole tool.
    """
    names: list[str] = []
    commands: list[str] = []
    any_command = False
    for entry in allowed:
        match = _PATTERNED.fullmatch(entry)
        raw, pattern = (match[1], match[2].strip()) if match else (entry, "*")
        tool = _ALIASES.get(raw, raw)
        if pattern in ("*", ""):
            any_command = any_command or tool == "run_command"
        elif tool == "run_command":
            commands.append(pattern)
        else:
            continue  # an argument pattern we cannot enforce allows nothing
        names.append(tool)
    return names, [] if any_command else commands


def skill_tools(registry: SkillRegistry) -> tuple[BaseTool, ...]:
    """Build the progressive-disclosure tool set bound to ``registry``."""

    @tool
    async def load_skill(name: str) -> str:
        """Read the instructions of a named skill (its SKILL.md body).

        Skills are listed in the system prompt by name and description only; call this
        tool to load a skill's full body before using it.
        """
        try:
            skill = registry.load(name)
        except SkillsError as exc:
            return f"Error: {exc}"
        allowed = skill.metadata.allowed_tools
        ctx = current_run_context()
        if allowed is None or ctx is None:
            return skill.body
        # P49: `allowed-tools` only narrows the run (never skips an approval); loading more
        # skills can only narrow it further, so the two skill tools stay callable.
        names, commands = _translate(allowed)
        ctx.skill_scope.narrow(name, (*names, "load_skill", "read_skill_resource"), commands)
        tools = ctx.skill_scope.describe()
        return f"{skill.body}\n\n[While this skill is active, this run may call only: {tools}]"

    @tool
    async def read_skill_resource(name: str, path: str) -> str:
        """Read one resource file from inside a skill directory (scripts/, references/, assets/).

        ``path`` is relative to the skill directory and must stay inside it.
        """
        try:
            resource = registry.read_resource(name, path)
        except SkillsError as exc:
            return f"Error: {exc}"
        try:
            return resource.path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return f"Error: could not read {path}: {exc}"

    return (load_skill, read_skill_resource)
