"""``agent-stack memory tidy``: find and fix drift between ``MEMORY.md`` and its topic files.

A dry run reports index lines without a topic file, topic files missing from the index and
near-duplicate topics (the same name once plurals and word order are ignored, or bodies that
share most of their words). ``apply`` drops the dead lines, indexes the orphans and merges each
duplicate pair with the small model into the older topic, deleting the newer one.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from agent_stack.memory.files import _INDEX_SEPARATOR, MemoryIndex, _body, _slugify, _summarize

__all__ = ["TidyReport", "apply", "scan"]

#: Share of distinct words two topic bodies must have in common to count as duplicates.
OVERLAP = 0.6
_TIMEOUT = 60.0

_LINK_RE = re.compile(r"^\[([^\]]+)\]\([^)]*\)")
_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_UPDATED_RE = re.compile(r"^updated:\s*(\S+)", re.MULTILINE)

_MERGE_PROMPT = """\
Merge two notes on the same topic into one note. Keep every fact from both, state each fact
once, and add nothing that is not in them. Reply with the merged note in Markdown only."""


@dataclass
class TidyReport:
    root: Path
    dead_lines: list[str] = field(default_factory=list)  # index labels with no topic file
    unindexed: list[str] = field(default_factory=list)  # topic slugs with no index line
    duplicates: list[tuple[str, str, str]] = field(default_factory=list)  # (older, newer, why)

    def text(self) -> str:
        if not (self.dead_lines or self.unindexed or self.duplicates):
            return f"Memory at {self.root} is tidy."
        out = [f"Memory at {self.root}:"]
        if self.dead_lines:
            out += ["Index lines without a topic file:", *(f"  {n}" for n in self.dead_lines)]
        if self.unindexed:
            out += ["Topic files missing from the index:", *(f"  {n}" for n in self.unindexed)]
        if self.duplicates:
            out.append("Near-duplicate topics (the first, older one is kept):")
            out += [f"  {a} + {b} ({why})" for a, b, why in self.duplicates]
        return "\n".join(out)


def _label(line: str) -> str:
    """The topic name an index line points at (``- [Name](...) — summary`` works too)."""
    label = line.partition(_INDEX_SEPARATOR)[0].strip().removeprefix("- ").removeprefix("* ")
    link = _LINK_RE.match(label)
    return (link.group(1) if link else label).strip()


def _is_entry(line: str) -> bool:
    return bool(line.strip()) and not line.lstrip().startswith("#")


def _entries(root: Path) -> list[str]:
    path = root / "MEMORY.md"
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    return [line for line in lines if _is_entry(line)]


def _topics(root: Path) -> dict[str, Path]:
    folder = root / "topics"
    return {p.stem: p for p in sorted(folder.glob("*.md"))} if folder.is_dir() else {}


def _norm_name(slug: str) -> str:
    return "-".join(sorted(w.removesuffix("s") if len(w) > 3 else w for w in slug.split("-")))


def _words(path: Path) -> set[str]:
    return set(_WORD_RE.findall(_body(path.read_text(encoding="utf-8")).lower()))


def _updated(path: Path) -> datetime:
    found = _UPDATED_RE.search(path.read_text(encoding="utf-8"))
    try:
        stamp = datetime.fromisoformat(found.group(1)) if found else None
    except ValueError:
        stamp = None
    if stamp is None:
        return datetime.fromtimestamp(path.stat().st_mtime, UTC)
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC)


def scan(memory: MemoryIndex) -> TidyReport:
    root = memory.root
    topics = _topics(root)
    labels = [_label(line) for line in _entries(root)]
    report = TidyReport(root)
    report.dead_lines = [name for name in labels if _slugify(name) not in topics]
    indexed = {_slugify(name) for name in labels}
    report.unindexed = [slug for slug in topics if slug not in indexed]

    words = {slug: _words(path) for slug, path in topics.items()}
    paired: set[str] = set()
    slugs = list(topics)
    for i, a in enumerate(slugs):
        for b in slugs[i + 1 :]:
            if a in paired or b in paired:
                continue
            why = ""
            if _norm_name(a) == _norm_name(b):
                why = "same name"
            elif min(len(words[a]), len(words[b])) >= 5:
                share = len(words[a] & words[b]) / len(words[a] | words[b])
                why = f"{share:.0%} word overlap" if share >= OVERLAP else ""
            if why:
                older, newer = sorted((a, b), key=lambda s: _updated(topics[s]))
                report.duplicates.append((older, newer, why))
                paired |= {a, b}
    return report


async def apply(memory: MemoryIndex, report: TidyReport, model: BaseChatModel | None) -> list[str]:
    """Fix what ``report`` found; returns one line per change (or per skipped merge)."""
    root, done = memory.root, []
    _drop_lines(root, {_slugify(name) for name in report.dead_lines})
    done += [f"removed index line: {name}" for name in report.dead_lines]
    if report.unindexed:
        index = root / "MEMORY.md"
        lines = index.read_text(encoding="utf-8").splitlines() if index.is_file() else []
        for slug in report.unindexed:
            summary = _summarize(memory.read_topic(slug))
            lines.append(f"{slug}{_INDEX_SEPARATOR}{summary}" if summary else slug)
            done.append(f"indexed: {slug}")
        index.write_text("\n".join(lines).strip("\n") + "\n", encoding="utf-8")

    labels = {_slugify(_label(line)): _label(line) for line in _entries(root)}
    for older, newer, _ in report.duplicates:
        if model is None:
            done.append(f"skipped merging {older} + {newer}: no model configured")
            continue
        notes = f"Note A:\n{memory.read_topic(older)}\n\nNote B:\n{memory.read_topic(newer)}"
        try:
            reply = await asyncio.wait_for(
                model.ainvoke([SystemMessage(content=_MERGE_PROMPT), HumanMessage(content=notes)]),
                _TIMEOUT,
            )
        except Exception as exc:  # a failed merge leaves both topics as they were
            done.append(f"skipped merging {older} + {newer}: {exc or type(exc).__name__}")
            continue
        merged = reply.text.strip()
        if not merged:
            done.append(f"skipped merging {older} + {newer}: the model returned nothing")
            continue
        memory.write_topic(labels.get(older, older), merged)
        (root / "topics" / f"{newer}.md").unlink()
        _drop_lines(root, {newer})
        done.append(f"merged {newer} into {older}")
    return done


def _drop_lines(root: Path, slugs: set[str]) -> None:
    """Remove the index lines for ``slugs``, leaving headings and blank lines alone."""
    index = root / "MEMORY.md"
    if not slugs or not index.is_file():
        return
    kept = [
        line
        for line in index.read_text(encoding="utf-8").splitlines()
        if not _is_entry(line) or _slugify(_label(line)) not in slugs
    ]
    index.write_text("\n".join(kept).strip("\n") + "\n", encoding="utf-8")
