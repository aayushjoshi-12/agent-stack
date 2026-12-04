"""A paginated MCP list is followed to its last page."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from agent_stack.tools.mcp import _all_pages


async def test_every_page_of_a_list_is_read() -> None:
    pages = {None: (["a", "b"], "p2"), "p2": (["c"], "p3"), "p3": (["d"], None)}
    asked: list[str | None] = []

    async def list_tools(*, cursor: str | None = None, cache_mode: str = "use") -> Any:
        asked.append(cursor)
        items, after = pages[cursor]
        return SimpleNamespace(tools=items, next_cursor=after)

    assert await _all_pages(list_tools, "tools") == ["a", "b", "c", "d"]
    assert asked == [None, "p2", "p3"]
