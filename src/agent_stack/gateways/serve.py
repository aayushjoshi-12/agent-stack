"""``agent-stack serve`` (P60): the web app and the Telegram bot in one process.

They share one ``Application``: the same conversations, approvals, MCP servers and model. The web
part also serves the built UI (``WebSettings.ui_dir``), so a deployment is one process on one
port. Either part is left out when its settings are missing; when one stops, the other is
stopped too.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Coroutine
from typing import Any

from agent_stack.app.application import Application
from agent_stack.gateways.telegram import TelegramApi, TelegramGateway, TelegramSettings
from agent_stack.gateways.web import WebSettings, create_app

__all__ = ["serve"]


async def serve(
    application: Application, web: WebSettings | None, telegram: TelegramSettings | None
) -> None:
    """Run what is configured until one part stops (Ctrl+C stops both)."""
    import uvicorn

    parts: list[Coroutine[Any, Any, Any]] = []
    bot_api: TelegramApi | None = None
    if web is not None:
        config = uvicorn.Config(
            create_app(application, web), host=web.host, port=web.port, log_level="warning"
        )
        parts.append(uvicorn.Server(config).serve())
    if telegram is not None:
        bot_api = TelegramApi(telegram.token)
        parts.append(TelegramGateway(application, bot_api, telegram).run())
    tasks = [asyncio.create_task(part) for part in parts]
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        for task in pending:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        for task in done:
            task.result()  # a part that failed says why
    finally:
        await application.drain_background()  # MCP servers
        if bot_api is not None:
            await bot_api.aclose()
