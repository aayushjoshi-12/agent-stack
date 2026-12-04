"""The API the web visual suite (P58) screenshots: the real app over a scripted model.

``build_application`` wires everything for real (stores, tools, approvals, memory suggestions,
the FastAPI gateway); there is no small model, so a chat's title stays its first message.
Only ``build_model`` is swapped for :class:`ScriptedModel`, which answers
from the conversation it is given. No model provider, no network, no credentials. The
workspace, database and home are a fresh temp folder per start.

    uv run python -m tests.visual.serve   # Playwright's webServer starts it (web/playwright.config.ts)
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

PORT = 8858
UI_ORIGIN = "http://127.0.0.1:3058"
TOKEN = "visual-suite-token-0123456789"  # local only: the API listens on 127.0.0.1

NOTES = "# Notes\n\nThe build runs on Python 3.11.\nTests use pytest.\n"

MARKDOWN = """\
## Parsing the config

The loader reads `config.toml` once and keeps a **frozen** copy:

1. read the file
2. validate each section
3. return a `Config`

| Key | Default |
| --- | --- |
| `timeout` | 30 |
| `retries` | 3 |

```python
def load(path: Path) -> Config:
    data = tomllib.loads(path.read_text())
    return Config(**data)
```

> Missing keys fall back to the defaults above.
"""


def _text(message: BaseMessage) -> str:
    if isinstance(message.content, str):
        return message.content
    return " ".join(str(b.get("text", "")) for b in message.content if isinstance(b, dict))


def _reply(content: str = "", tool_calls: list[dict[str, Any]] | None = None) -> AIMessage:
    """Every reply is priced the same, so the cost chip shows a fixed figure."""
    return AIMessage(
        content=content,
        tool_calls=tool_calls or [],
        usage_metadata={"input_tokens": 1200, "output_tokens": 80, "total_tokens": 1280},
        response_metadata={"model_name": "visual:scripted", "cost": 0.0042},
    )


def _call(name: str, args: dict[str, Any], n: int) -> dict[str, Any]:
    return {"name": name, "args": args, "id": f"call-{n}", "type": "tool_call"}


def answer(messages: list[BaseMessage]) -> AIMessage:
    """The scripted reply: the scenario is the keyword in the latest user message, the step
    is how many tool results followed it."""
    system = _text(messages[0]) if messages and isinstance(messages[0], SystemMessage) else ""
    if system.startswith("You suggest facts worth remembering"):
        turn = _text(messages[-1]).split("<turn>")[-1].lower()
        memories = (
            [
                {"key": "editor", "value": "Writes code in the Helix editor"},
                {"key": "shell", "value": "Uses fish as the login shell"},
            ]
            if "remember" in turn
            else []
        )
        return _reply(tool_calls=[_call("_Suggestions", {"memories": memories}, 0)])

    # the user's latest words: not the runtime's time and todo note that ends every call (P61)
    last = max(
        i
        for i, m in enumerate(messages)
        if isinstance(m, HumanMessage) and not _text(m).startswith(RUNTIME_NOTE)
    )
    ask = _text(messages[last]).lower()
    step = sum(isinstance(m, ToolMessage) for m in messages[last:])
    if "markdown" in ask:
        return _reply(MARKDOWN)
    if "edit" in ask:
        if step == 0:
            return _reply(
                "I'll read the notes first.", [_call("read_file", {"path": "notes.md"}, 1)]
            )
        if step == 1:
            args = {"path": "notes.md", "old": "Python 3.11", "new": "Python 3.12"}
            return _reply("Now the edit.", [_call("edit_file", args, 2)])
        return _reply("Updated `notes.md`: the build now runs on **Python 3.12**.")
    if "approve" in ask:
        if step == 0:
            return _reply("", [_call("run_command", {"command": "make test"}, 3)])
        return _reply("The tests ran.")
    if "remember" in ask:
        return _reply("Noted. Helix and fish it is.")
    return _reply("Done.")


#: How the runtime's time and todo note starts (P61); it ends every call and is not the user.
RUNTIME_NOTE = "[Kept current by the runtime"


class ScriptedModel(BaseChatModel):
    """A real chat model (so ``with_structured_output`` runs LangChain's own parsing)."""

    @property
    def _llm_type(self) -> str:
        return "visual-scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=answer(messages))])

    async def _agenerate(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> ChatResult:
        human = [
            m
            for m in messages
            if isinstance(m, HumanMessage) and not _text(m).startswith(RUNTIME_NOTE)
        ]
        side_call = _text(messages[0]).startswith("You suggest facts")
        if human and "hold" in _text(human[-1]).lower() and not side_call:
            await asyncio.sleep(3600)  # a run that keeps working until it is stopped
        return self._generate(messages)


def main() -> None:
    import agent_stack.app.bootstrap as bootstrap
    import agent_stack.core.factory as core_factory
    import agent_stack.models.factory as models_factory
    from agent_stack.app.config import AppConfig
    from agent_stack.gateways.web import WebSettings
    from agent_stack.gateways.web.app import run_web

    def build_model(name: str, **_: Any) -> BaseChatModel:
        return ScriptedModel()

    for module in (bootstrap, core_factory, models_factory):
        module.build_model = build_model  # type: ignore[attr-defined]

    root = Path(tempfile.mkdtemp(prefix="agent-stack-visual-"))
    workspace = root / "ws"
    workspace.mkdir()
    (workspace / "notes.md").write_text(NOTES, encoding="utf-8")
    env = {
        "AGENT_STACK_WORKSPACE": str(workspace),
        "AGENT_STACK_DB": str(root / "agent.db"),
        "AGENT_STACK_HOME": str(root / "home"),
        "AGENT_STACK_MODEL": "visual:scripted",
        "AGENT_STACK_SMALL_MODEL": "main",
        "AGENT_STACK_APPROVAL_MODE": "ask",
        "AGENT_STACK_APPROVAL_TOOLS": "run_command",
        "AGENT_STACK_MEMORY_SUGGESTIONS": "on",
        "AGENT_STACK_WEB_TOKEN": TOKEN,
        "AGENT_STACK_WEB_PORT": str(PORT),
        "AGENT_STACK_WEB_ORIGINS": UI_ORIGIN,
    }
    os.environ.update(env)
    os.chdir(workspace)
    application = bootstrap.build_application(AppConfig.from_env(env))
    run_web(application, WebSettings.from_env(env))


if __name__ == "__main__":
    main()
