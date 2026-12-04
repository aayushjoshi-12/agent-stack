"""MCP client: tools from Model Context Protocol servers become tools of the agent.

Servers are configured in the Claude Code shape, ``{"mcpServers": {name: {...}}}``, read from
``~/.agent-stack/mcp.json`` and ``<workspace>/.mcp.json`` (the workspace wins per server name).
A server is either ``{"command", "args", "env"}`` (stdio) or ``{"url", "headers"}`` (streamable
HTTP); ``"trusted": true`` lets its tools run without approval; ``"startTimeout"`` (seconds,
default 30) bounds its start. Values may use ``${VAR}``.

Each server is held open by its own task (the SDK's scopes must be entered and left in one task).
A server that cannot start or list its tools is logged and reported, never fatal. Its tools are
``mcp__<server>__<tool>``. A server whose connection is lost is restarted on the next call to one
of its tools (at most :data:`MAX_RESTARTS` times in a row: a successful call refills the budget,
so a server that crashes now and then is kept, one that crashes on every call is given up);
``notifications/tools/list_changed`` re-lists its tools and hands the new set to the
``on_change`` callback.

Resources (P56): when a server advertises them, the model gets ``list_mcp_resources`` and
``read_mcp_resource`` (reading from an untrusted server needs approval, like its tools).
Prompts become user commands ``/mcp__<server>__<prompt> args`` (:meth:`McpManager.get_prompt`);
``notifications/prompts/list_changed`` re-lists them. Resources are listed live on every call,
so their list_changed needs nothing.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool

from agent_stack.core.images import image_block, make_image

__all__ = [
    "McpManager",
    "McpPrompt",
    "McpServerConfig",
    "McpServerStatus",
    "is_mcp_tool",
    "load_mcp_config",
]

_LOG = logging.getLogger(__name__)
#: How long one server may take to start and list its tools before it is reported as failed.
START_TIMEOUT_SECONDS = 30.0
#: How often in a row one server is restarted without a successful call before it is given up.
MAX_RESTARTS = 3
_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")
#: The two resource tools (P56); with the ``mcp__`` tools they are what the MCP servers add.
LIST_RESOURCES, READ_RESOURCE = "list_mcp_resources", "read_mcp_resource"


def is_mcp_tool(name: str) -> bool:
    """A tool the MCP servers provide (swapped as a set when their lists change)."""
    return name.startswith("mcp__") or name in (LIST_RESOURCES, READ_RESOURCE)


def _safe(name: str) -> str:
    return _UNSAFE.sub("_", name)


@dataclass(frozen=True)
class McpServerConfig:
    name: str
    command: str | None = None
    args: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)
    url: str | None = None
    headers: Mapping[str, str] = field(default_factory=dict)
    trusted: bool = False
    start_timeout: float = START_TIMEOUT_SECONDS
    #: Why the entry cannot be used (bad shape); such a server is reported, never started.
    error: str | None = None

    @property
    def transport(self) -> str:
        return "http" if self.url else "stdio"


@dataclass
class McpServerStatus:
    name: str
    transport: str
    state: str = "not started"  # not started | starting | ready | failed | stopped
    tools: int = 0
    error: str | None = None
    prompts: int = 0
    resources: bool = False  # it advertises resources (the model can list and read them)

    def line(self) -> str:
        detail = ""
        if self.state == "ready":
            detail = f"{self.tools} tool{'s' if self.tools != 1 else ''}"
            if self.prompts:
                detail += f", {self.prompts} prompt{'s' if self.prompts != 1 else ''}"
            if self.resources:
                detail += ", resources"
        why = f": {self.error}" if self.error else ""
        return f"{self.name} ({self.transport}) {self.state}{' ' + detail if detail else ''}{why}"


def _expand(value: str, environ: Mapping[str, str]) -> str:
    return _VAR.sub(lambda m: environ.get(m.group(1), ""), value)


def _parse(name: str, raw: Any, environ: Mapping[str, str]) -> McpServerConfig:
    if not isinstance(raw, dict):
        return McpServerConfig(name, error="entry is not an object")
    command, url = raw.get("command"), raw.get("url")
    if not isinstance(command, str) and not isinstance(url, str):
        return McpServerConfig(name, error="needs a 'command' or a 'url'")
    args, env, headers = raw.get("args", []), raw.get("env", {}), raw.get("headers", {})
    if not isinstance(args, list) or not isinstance(env, dict) or not isinstance(headers, dict):
        return McpServerConfig(name, error="'args' must be a list, 'env'/'headers' objects")
    timeout = raw.get("startTimeout", START_TIMEOUT_SECONDS)
    if isinstance(timeout, bool) or not isinstance(timeout, int | float) or timeout <= 0:
        return McpServerConfig(name, error="'startTimeout' must be a positive number of seconds")
    return McpServerConfig(
        name=name,
        command=_expand(command, environ) if isinstance(command, str) else None,
        args=tuple(_expand(str(a), environ) for a in args),
        env={str(k): _expand(str(v), environ) for k, v in env.items()},
        url=_expand(url, environ)
        if isinstance(url, str) and not isinstance(command, str)
        else None,
        headers={str(k): _expand(str(v), environ) for k, v in headers.items()},
        trusted=raw.get("trusted") is True,
        start_timeout=float(timeout),
    )


def load_mcp_config(
    workspace: Path, home: Path, environ: Mapping[str, str]
) -> list[McpServerConfig]:
    """The configured servers: home ``mcp.json`` first, the workspace ``.mcp.json`` over it."""
    found: dict[str, McpServerConfig] = {}
    for path in (home / "mcp.json", workspace / ".mcp.json"):
        if not path.is_file():
            continue
        try:
            servers = json.loads(path.read_text("utf-8")).get("mcpServers", {})
            if not isinstance(servers, dict):
                raise ValueError("'mcpServers' is not an object")
        except (OSError, ValueError, AttributeError) as exc:
            _LOG.warning("ignoring MCP config %s: %s", path, exc)
            continue
        for name, raw in servers.items():
            found[str(name)] = _parse(str(name), raw, environ)
    return list(found.values())


def _text_of(result: Any) -> str:
    """A tool result as text: text blocks as they are, other blocks named by their type."""
    parts = []
    for block in result.content:
        text = getattr(block, "text", None)
        parts.append(text if isinstance(text, str) else f"[{getattr(block, 'type', 'content')}]")
    if not parts and result.structured_content is not None:
        parts.append(json.dumps(result.structured_content, ensure_ascii=False))
    return "\n".join(parts)


def _image_blocks(result: Any) -> list[dict[str, Any]]:
    """The result's images (P44) as model image blocks; an unusable one stays ``[image]`` text."""
    blocks = []
    for block in result.content:
        if getattr(block, "type", None) != "image":
            continue
        with contextlib.suppress(ValueError):
            image = make_image(base64.b64decode(str(block.data), validate=True))
            blocks.append(image_block(image.data, image.mime))
    return blocks


def _wrap(call_tool: Callable[..., Any], server: str, tool: Any) -> BaseTool:
    async def call(**kwargs: Any) -> str | list[Any]:
        result = await call_tool(server, tool.name, kwargs)
        text = _text_of(result)
        if result.is_error:
            raise RuntimeError(text or "the MCP tool reported an error")
        images = _image_blocks(result)
        return [*images, {"type": "text", "text": text}] if images else text

    schema = dict(tool.input_schema or {"type": "object", "properties": {}})
    schema.setdefault("properties", {})
    return StructuredTool(
        name=f"mcp__{_safe(server)}__{_safe(tool.name)}"[:64],
        description=(tool.description or f"{tool.name} (MCP server {server})")[:1024],
        args_schema=schema,
        coroutine=call,
    )


@dataclass(frozen=True)
class McpPrompt:
    """One server prompt, typed by the user as ``/<command> args``."""

    command: str  # mcp__<server>__<prompt>
    server: str
    name: str
    description: str
    arguments: tuple[tuple[str, bool], ...] = ()  # (name, required), in the server's order


def _prompt_text(result: Any) -> str:
    """A prompts/get result as one user turn: each message's text, non-user ones labelled."""
    parts = []
    for message in result.messages:
        content = message.content
        resource = getattr(content, "resource", None)  # an embedded resource
        text = getattr(content, "text", None) or getattr(resource, "text", None)
        if not isinstance(text, str):
            text = f"[{getattr(content, 'type', 'content')}]"
        parts.append(text if message.role == "user" else f"[{message.role}]\n{text}")
    return "\n\n".join(parts)


def _resource_blocks(result: Any) -> str | list[Any]:
    """A resources/read result: text contents as text, images as image blocks."""
    texts, images = [], []
    for item in result.contents:
        text = getattr(item, "text", None)
        if isinstance(text, str):
            texts.append(text)
            continue
        try:
            image = make_image(base64.b64decode(str(item.blob), validate=True))
            images.append(image_block(image.data, image.mime))
            texts.append(f"[image {item.uri}]")
        except ValueError:
            texts.append(f"[binary {item.mime_type or 'data'} {item.uri}]")
    text = "\n".join(texts)
    return [*images, {"type": "text", "text": text}] if images else text


@dataclass
class _Held:
    """One server's connection, opened and left by its holder task."""

    config: McpServerConfig
    client: Any = None  # the open Client while the server is up, else None
    tools: list[BaseTool] = field(default_factory=list)
    prompts: list[McpPrompt] = field(default_factory=list)
    resources: bool = False  # the server advertises resources
    task: asyncio.Task[None] | None = None
    wake: asyncio.Event = field(default_factory=asyncio.Event)  # stop, or re-list the tools
    stopping: bool = False
    restarts: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


async def _all_pages(list_page: Callable[..., Any], field: str) -> list[Any]:
    """Every item of a paginated MCP list (tools, prompts), following ``nextCursor``."""
    items: list[Any] = []
    cursor: str | None = None
    for _ in range(1000):  # a server that never stops paging is cut off, not followed forever
        page = await list_page(cursor=cursor, cache_mode="bypass")
        items += getattr(page, field)
        cursor = page.next_cursor
        if not cursor:
            break
    return items


class McpManager:
    """Starts the configured servers, hands out their tools, restarts and stops them."""

    def __init__(self, servers: list[McpServerConfig], log_dir: Path) -> None:
        self._log_dir = log_dir
        self._status = {s.name: McpServerStatus(s.name, s.transport) for s in servers}
        self._trusted = {s.name for s in servers if s.trusted}
        self._held = {s.name: _Held(s) for s in servers if s.error is None}
        self._on_change: Callable[[list[BaseTool]], None] | None = None
        for server in servers:
            if server.error:
                self._fail(server.name, server.error)

    def status(self) -> list[McpServerStatus]:
        return list(self._status.values())

    def tools(self) -> list[BaseTool]:
        """Every server's tools (a stopped server keeps its tools: calling one restarts it), and
        the resource tools when a server advertises resources."""
        tools = [tool for held in self._held.values() for tool in held.tools]
        if any(held.resources for held in self._held.values()):
            tools += self._resource_tools()
        return tools

    def prompts(self) -> list[McpPrompt]:
        """Every server's prompts (empty until the servers have started)."""
        return [prompt for held in self._held.values() for prompt in held.prompts]

    def gated(self, tool_name: str, args: Mapping[str, Any] | None = None) -> bool:
        """An MCP tool, or a resource read, of a server that is not trusted: it needs approval
        like any side effect. Listing resources is metadata and never gated."""
        if tool_name == READ_RESOURCE:
            return str((args or {}).get("server", "")) not in self._trusted
        return tool_name.startswith("mcp__") and not any(
            tool_name.startswith(f"mcp__{_safe(name)}__") for name in self._trusted
        )

    def _fail(self, name: str, error: str) -> None:
        self._status[name].state, self._status[name].error = "failed", error
        _LOG.warning("MCP server %r unavailable: %s", name, error)

    async def start(self, on_change: Callable[[list[BaseTool]], None]) -> None:
        """Start every usable server at once, then hand ``on_change`` the tools that came up.

        ``on_change`` gets every server's tools again whenever one server's list changes (a
        restart, or a ``notifications/tools/list_changed``).
        """
        await asyncio.gather(*(self._start_one(held) for held in self._held.values()))
        self._on_change = on_change
        on_change(self.tools())

    async def _start_one(self, held: _Held) -> None:
        server = held.config
        self._status[server.name].state, self._status[server.name].error = "starting", None
        held.stopping = False
        held.wake.clear()
        ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        held.task = asyncio.create_task(self._hold(held, ready))
        try:
            await asyncio.wait_for(asyncio.shield(ready), server.start_timeout)
        except TimeoutError:
            held.task.cancel()
            self._fail(server.name, f"did not start within {server.start_timeout:g}s")
            return
        except Exception as exc:
            self._fail(server.name, _reason(exc))
            return
        self._status[server.name].state = "ready"

    async def _list(self, held: _Held, client: Any) -> None:
        name, capabilities = held.config.name, client.server_capabilities
        held.tools = [
            _wrap(self._call, name, t) for t in await _all_pages(client.list_tools, "tools")
        ]
        held.resources = capabilities.resources is not None
        prompts = []
        if capabilities.prompts is not None:
            for prompt in await _all_pages(client.list_prompts, "prompts"):
                prompts.append(
                    McpPrompt(
                        command=f"mcp__{_safe(name)}__{_safe(prompt.name)}",
                        server=name,
                        name=prompt.name,
                        description=" ".join((prompt.description or prompt.name).split())[:110],
                        arguments=tuple((a.name, bool(a.required)) for a in prompt.arguments or ()),
                    )
                )
        held.prompts = prompts
        status = self._status[name]
        status.tools, status.prompts, status.resources = (
            len(held.tools),
            len(prompts),
            held.resources,
        )

    def _changed(self) -> None:
        if self._on_change is not None:  # None during the first start: start() reports once
            self._on_change(self.tools())

    async def _hold(self, held: _Held, ready: asyncio.Future[None]) -> None:
        """Open the server, publish its tools, re-list them on change, keep it open until stopped."""
        from mcp import Client, StdioServerParameters
        from mcp.client.stdio import stdio_client
        from mcp.client.streamable_http import streamable_http_client
        from mcp.shared._httpx_utils import create_mcp_http_client
        from mcp.types import PromptListChangedNotification, ToolListChangedNotification

        server = held.config

        async def on_message(message: Any) -> None:
            if isinstance(message, ToolListChangedNotification | PromptListChangedNotification):
                held.wake.set()  # the holder re-lists: a request from here would block the reader

        try:
            with contextlib.ExitStack() as files:
                if server.url:
                    transport: Any = streamable_http_client(
                        server.url, http_client=create_mcp_http_client(dict(server.headers))
                    )
                else:
                    self._log_dir.mkdir(parents=True, exist_ok=True)
                    errlog = files.enter_context(
                        (self._log_dir / f"mcp-{_safe(server.name)}.log").open(
                            "a", encoding="utf-8"
                        )
                    )
                    params = StdioServerParameters(
                        command=server.command or "", args=list(server.args), env=dict(server.env)
                    )
                    transport = stdio_client(params, errlog=errlog)
                async with Client(transport, mode="legacy", message_handler=on_message) as client:
                    await self._list(held, client)
                    held.client = client
                    ready.set_result(None)
                    self._changed()  # a restart: its tools may differ
                    while True:
                        await held.wake.wait()
                        held.wake.clear()
                        if held.stopping:
                            break
                        await self._list(held, client)
                        self._changed()
        except Exception as exc:
            if not ready.done():
                ready.set_exception(exc)
            else:
                _LOG.warning("MCP server %r stopped: %s", server.name, _reason(exc))
        finally:
            held.client = None
            if self._status[server.name].state == "ready":
                self._status[server.name].state = "stopped"

    async def _call(self, name: str, tool: str, arguments: dict[str, Any]) -> Any:
        """Call one tool of a server, restarting the server first when it is down."""
        return await self._request(name, lambda client: client.call_tool(tool, arguments))

    async def _request(self, name: str, op: Callable[[Any], Any]) -> Any:
        """One request to a server (``op(client)``), restarting the server first when it is down."""
        from mcp.shared.exceptions import MCPError
        from mcp.types import CONNECTION_CLOSED

        held = self._held[name]
        async with held.lock:
            if held.client is None:
                if held.restarts >= MAX_RESTARTS:
                    raise RuntimeError(
                        f"MCP server {name!r} stopped and was restarted {MAX_RESTARTS} times "
                        "in a row; it is not restarted again"
                    )
                held.restarts += 1
                await self._stop_one(held)  # a holder left from a lost connection
                await self._start_one(held)
                if held.client is None:
                    raise RuntimeError(
                        f"MCP server {name!r} could not be restarted: {self._status[name].error}"
                    )
            client = held.client
        try:
            result = await op(client)
        except MCPError as exc:
            if exc.code != CONNECTION_CLOSED:
                raise
            await self._stop_one(held)
            raise RuntimeError(
                f"MCP server {name!r} stopped ({exc}); it is restarted on the next call"
            ) from exc
        held.restarts = 0  # it answered: a later crash gets the full budget again
        return result

    def _server(self, name: str) -> str:
        """A server that advertises resources, by name (``ValueError`` names the ones there are)."""
        held = self._held.get(name)
        if held is None or not held.resources:
            offered = [n for n, h in self._held.items() if h.resources]
            raise ValueError(
                f"no MCP server {name!r} with resources; servers: {', '.join(offered) or 'none'}"
            )
        return name

    async def list_resources(self, server: str | None = None) -> str:
        """The resources of one server, or of every server that has them, one per line."""
        names = (
            [self._server(server)]
            if server
            else [name for name, held in self._held.items() if held.resources]
        )
        lines = []
        for name in names:
            cursor: str | None = None
            while True:

                async def page(client: Any, at: str | None = cursor) -> Any:
                    return await client.list_resources(cursor=at)

                listed = await self._request(name, page)
                for r in listed.resources:
                    about = " - ".join(x for x in (r.mime_type, r.description) if x)
                    lines.append(f"{name}  {r.uri}  {r.name}{f'  ({about})' if about else ''}")
                cursor = listed.next_cursor
                if not cursor:
                    break
        return "\n".join(lines) or "No resources."

    async def read_resource(self, server: str, uri: str) -> str | list[Any]:
        """One resource's contents: text as text, images as image blocks."""
        name = self._server(server)
        result = await self._request(
            name, lambda client: client.read_resource(uri, cache_mode="bypass")
        )
        return _resource_blocks(result)

    def _resource_tools(self) -> list[BaseTool]:
        async def list_resources(server: str = "") -> str:
            return await self.list_resources(server or None)

        async def read_resource(server: str, uri: str) -> str | list[Any]:
            return await self.read_resource(server, uri)

        return [
            StructuredTool.from_function(
                coroutine=list_resources,
                name=LIST_RESOURCES,
                description=(
                    "List the resources (files, records, documents) MCP servers offer, one line "
                    "each: `server  uri  name`. Give `server` for one server only."
                ),
            ),
            StructuredTool.from_function(
                coroutine=read_resource,
                name=READ_RESOURCE,
                description="Read one MCP resource by its server and URI (see list_mcp_resources).",
            ),
        ]

    async def get_prompt(self, command: str, argument_text: str = "") -> str:
        """``/<command> args`` as the text of the user's turn.

        The words after the command fill the prompt's arguments in order, the last argument
        taking the rest. ``ValueError`` for an unknown prompt or a missing required argument
        (the message shows what it takes).
        """

        def key(name: str) -> str:  # hyphens match underscores (Telegram commands have none)
            return name.lower().replace("-", "_")

        prompt = next((p for p in self.prompts() if key(p.command) == key(command)), None)
        if prompt is None:
            raise ValueError(f"no MCP prompt /{command}")
        names = [name for name, _ in prompt.arguments]
        words = argument_text.split(None, len(names) - 1) if names else argument_text.split()
        if len(words) > len(names):
            raise ValueError(f"/{prompt.command} takes no arguments")
        arguments = dict(zip(names, words, strict=False))
        missing = [n for n, required in prompt.arguments if required and n not in arguments]
        if missing:
            usage = " ".join(f"<{n}>" if r else f"[{n}]" for n, r in prompt.arguments)
            raise ValueError(
                f"/{prompt.command} needs {', '.join(missing)}: /{prompt.command} {usage}"
            )
        try:
            result = await self._request(
                prompt.server, lambda client: client.get_prompt(prompt.name, arguments or None)
            )
        except Exception as exc:  # the server refused or is down: the user is told, not a crash
            raise ValueError(f"/{prompt.command} failed: {_reason(exc)}") from exc
        return _prompt_text(result)

    async def _stop_one(self, held: _Held) -> None:
        held.stopping, held.client = True, None
        held.wake.set()
        if held.task is not None:
            _done, pending = await asyncio.wait([held.task], timeout=10)
            for task in pending:
                task.cancel()

    async def close(self) -> None:
        """Stop every server (each holder leaves its client, which ends the process)."""
        await asyncio.gather(*(self._stop_one(held) for held in self._held.values()))


def _reason(exc: BaseException) -> str:
    """The innermost useful message of an exception (the SDK wraps errors in groups)."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
