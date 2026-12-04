"""Path-scoped rules: Claude Code's ``.claude/rules/*.md`` (also ``.agent/rules/``).

Every ``*.md`` under a rules folder (recursive) is a rule. Its optional YAML frontmatter
``paths:`` (one glob or a list, relative to the workspace root) scopes it: a scoped rule is
shown when a file tool touches a matching file; a rule without ``paths`` applies always and
joins the project instructions. Globs: ``**`` crosses folders, ``*`` and ``?`` stay inside one,
``{a,b}`` picks one of several.

Each rule is capped at ``max_file_bytes`` (truncated with a marker) and the always-on rules at
``max_total_bytes`` together (the rest dropped); both are logged. A rule whose frontmatter does
not parse is logged and skipped. Folders are re-scanned per call; reads are cached by mtime.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from agent_stack.core.context import truncate_bytes

_log = logging.getLogger(__name__)
_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\n(.*?\n)?---[ \t]*(?:\n|\Z)", re.DOTALL)
_FOLDERS = (Path(".claude") / "rules", Path(".agent") / "rules")


@dataclass(frozen=True)
class Rule:
    """One rule file: where it is (relative to the root), its globs (empty: always), its body."""

    name: str
    paths: tuple[str, ...]
    content: str
    patterns: tuple[re.Pattern[str], ...] = ()

    def matches(self, relative: str) -> bool:
        return any(p.fullmatch(relative) for p in self.patterns)


class RulesLoader:
    """Finds the rules of one workspace."""

    def __init__(
        self, root: Path, *, max_file_bytes: int = 32768, max_total_bytes: int = 65536
    ) -> None:
        self.root = root.resolve()
        self.max_file_bytes = max_file_bytes
        self.max_total_bytes = max_total_bytes
        self._cache: dict[Path, tuple[float, Rule | None]] = {}

    def always(self) -> list[Rule]:
        """The rules without ``paths``, in name order, within the total cap."""
        picked: list[Rule] = []
        total = 0
        for rule in self._rules():
            if rule.paths:
                continue
            size = len(rule.content.encode("utf-8"))
            if total + size > self.max_total_bytes:
                _log.warning("rules over budget; dropped %s and the rest", rule.name)
                break
            picked.append(rule)
            total += size
        return picked

    def matching(self, relative: str) -> list[Rule]:
        """The scoped rules whose globs match ``relative`` (a POSIX path under the root)."""
        return [rule for rule in self._rules() if rule.paths and rule.matches(relative)]

    def _rules(self) -> list[Rule]:
        found: list[Rule] = []
        for folder in _FOLDERS:
            directory = self.root / folder
            if not directory.is_dir():
                continue
            for path in sorted(directory.rglob("*.md")):
                if path.is_file() and (rule := self._load_cached(path)) is not None:
                    found.append(rule)
        return found

    def _load_cached(self, path: Path) -> Rule | None:
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return None
        cached = self._cache.get(path)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        rule = self._load(path)
        self._cache[path] = (mtime, rule)
        return rule

    def _load(self, path: Path) -> Rule | None:
        name = path.relative_to(self.root).as_posix()
        try:
            # a file saved on Windows ends its lines with \r\n (frontmatter would not match)
            text = path.read_bytes().decode("utf-8", errors="replace").replace("\r\n", "\n")
        except OSError as exc:
            _log.warning("cannot read rule %s: %s", name, exc)
            return None
        globs: list[str] = []
        match = _FRONTMATTER_RE.match(text)
        if match is not None:
            try:
                data = yaml.safe_load(match.group(1) or "") or {}
            except yaml.YAMLError as exc:
                _log.warning("rule %s skipped: malformed frontmatter: %s", name, exc)
                return None
            raw = data.get("paths") if isinstance(data, dict) else None
            if isinstance(raw, str):
                raw = [raw]
            if isinstance(raw, list):
                globs = [str(g).strip() for g in raw if str(g).strip()]
            text = text[match.end() :]
        body = text.strip().encode("utf-8")
        if len(body) > self.max_file_bytes:
            _log.warning(
                "rule %s is %d bytes; truncated to %d", name, len(body), self.max_file_bytes
            )
            content = truncate_bytes(body, self.max_file_bytes)
        else:
            content = body.decode("utf-8")
        return Rule(
            name=name,
            paths=tuple(globs),
            content=content,
            patterns=tuple(re.compile(_glob_regex(g)) for g in globs),
        )


def _glob_regex(glob: str) -> str:
    """Translate a path glob into a regex: ``**`` any folders, ``*`` one segment, ``{a,b}``."""
    out: list[str] = []
    i = 0
    depth = 0
    glob = glob.removeprefix("./")
    while i < len(glob):
        char = glob[i]
        if glob.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
            continue
        if glob.startswith("**", i):
            out.append(".*")
            i += 2
            continue
        if char == "*":
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        elif char == "{":
            out.append("(?:")
            depth += 1
        elif char == "}" and depth:
            out.append(")")
            depth -= 1
        elif char == "," and depth:
            out.append("|")
        else:
            out.append(re.escape(char))
        i += 1
    return "".join(out) + ")" * depth
