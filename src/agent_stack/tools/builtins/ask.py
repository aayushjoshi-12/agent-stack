"""``ask_user``: the agent stops and asks the user a question with options (P62).

The runtime answers this call itself: it pauses the run, a gateway shows the question as
buttons (and a field for a typed answer), and the choice becomes the tool result. The body
below runs only where the runtime does not, such as a direct ``ainvoke``.
"""

from __future__ import annotations

from langchain_core.tools import tool

__all__ = ["ask_user"]


@tool
async def ask_user(question: str, options: list[str]) -> str:
    """Ask the user a question and wait for the answer. Use it when you need a decision only
    the user can make (which of several approaches, a missing requirement, a preference)
    rather than guessing. Give 2 to 6 short, distinct options, without an "Other": the user
    can always type an answer of their own. Ask one question at a time, and do not ask what you can find out
    yourself by reading files or running commands."""
    return "Error: nobody can be asked here; decide yourself and say what you assumed."
