"""The ``agent-stack`` command line (P8b/P23).

With no arguments it launches the TUI (the single-command entry point). Subcommands:
``tui``, ``chat`` (the line REPL), and ``audit tail``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agent_stack.app.config import AppConfig
from agent_stack.memory.ideas import IdeaInbox
from agent_stack.observability import history_cli
from agent_stack.observability.audit import audit_log_path

__all__ = ["main", "tail"]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-stack")
    sub = parser.add_subparsers(dest="command")
    audit = sub.add_parser("audit", help="inspect the event audit log")
    audit_sub = audit.add_subparsers(dest="audit_command")
    tail_parser = audit_sub.add_parser("tail", help="follow the audit log")
    tail_parser.add_argument("--run-id", default=None, help="show only this run's lines")
    tail_parser.add_argument(
        "--from-sequence", type=int, default=0, help="skip sequences below this"
    )
    run_parser = sub.add_parser("run", help="run one prompt non-interactively, then exit")
    run_parser.add_argument("prompt", help="the task, or '-' to read it from stdin")
    run_parser.add_argument(
        "--yes", action="store_true", help="approve every gated tool call (only inside a sandbox)"
    )
    ideas = sub.add_parser("ideas", help="the cross-project ideas inbox (~/.agent-stack/ideas)")
    ideas_sub = ideas.add_subparsers(dest="ideas_command", required=True)
    ideas_list = ideas_sub.add_parser("list", help="list ideas, optionally for one project")
    ideas_list.add_argument("--project", default=None)
    ideas_add = ideas_sub.add_parser("add", help="save an idea")
    ideas_add.add_argument("project")
    ideas_add.add_argument("title")
    ideas_add.add_argument("body", nargs="?", default="-", help="the idea, or '-' for stdin")
    ideas_show = ideas_sub.add_parser("show", help="print one idea")
    ideas_show.add_argument("project")
    ideas_show.add_argument("title")
    history_cli.add_parsers(sub)
    gc = sub.add_parser("gc", help="report (or --apply: delete) what deleted chats left behind")
    gc.add_argument("--apply", action="store_true", help="delete; without it nothing is deleted")
    memory = sub.add_parser("memory", help="the workspace's file memory (.agent/memory/)")
    memory_sub = memory.add_subparsers(dest="memory_command", required=True)
    tidy = memory_sub.add_parser(
        "tidy", help="report (or --apply: fix) index drift and near-duplicate topics"
    )
    tidy.add_argument(
        "--apply",
        action="store_true",
        help="fix the index and merge duplicates with the small model",
    )
    tui = sub.add_parser("tui", help="run the Textual terminal UI gateway")
    tui.add_argument("--session", default=None, help="continue this conversation")
    resume = sub.add_parser("resume", help="continue a conversation in the terminal UI")
    resume.add_argument("session", nargs="?", default=None, help="its id (default: the latest)")
    sub.add_parser("chat", help="run the line REPL gateway")
    sub.add_parser("telegram", help="run the Telegram bot gateway (needs TELEGRAM_BOT_TOKEN)")
    sub.add_parser("web", help="run the web API gateway (needs AGENT_STACK_WEB_TOKEN)")
    sub.add_parser(
        "serve",
        help="run the web app (API and built UI) and the Telegram bot together, for a server",
    )
    service = sub.add_parser("service", help="run `serve` in the background at login or boot")
    service.add_argument("action", choices=("install", "uninstall", "show"))
    return parser


def _matches(record: Mapping[str, Any], run_id: str | None, from_sequence: int) -> bool:
    if run_id is not None and record.get("run_id") != run_id:
        return False
    return int(record.get("sequence", 0)) >= from_sequence


def tail(path: Path, *, run_id: str | None = None, from_sequence: int = 0) -> None:
    """Follow the audit log, printing matching lines until interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=True)
    with path.open(encoding="utf-8") as handle, contextlib.suppress(KeyboardInterrupt):
        while True:
            line = handle.readline()
            if not line:
                time.sleep(0.2)
                continue
            if _matches(json.loads(line), run_id, from_sequence):
                print(line, end="")


def _run_tui(session_id: str | None = None, *, latest: bool = False) -> int:
    import asyncio

    from agent_stack.app.bootstrap import build_application
    from agent_stack.gateways.tui import run_tui

    application = build_application()
    if latest:
        recent = asyncio.run(application.list_sessions("tui:local-user", 1))
        if not recent:
            print("No conversations to continue yet.", file=sys.stderr)
            return 1
        session_id = recent[0].id
    run_tui(application, session_id=session_id)
    return 0


def _run_chat() -> int:
    import asyncio

    from agent_stack.app.bootstrap import build_application
    from agent_stack.gateways.cli import run_cli

    asyncio.run(run_cli(build_application()))
    return 0


def _run_once(prompt: str, yes: bool) -> int:
    import asyncio

    from agent_stack.app.bootstrap import build_application
    from agent_stack.gateways.cli import run_once

    text = sys.stdin.read() if prompt == "-" else prompt
    return asyncio.run(run_once(build_application(), text, approve_all=yes))


def _server_workspace() -> Path:
    """Where web, Telegram and ``serve`` work: ``AGENT_STACK_WORKSPACE``, or a folder of their
    own in the home (``~/.agent-stack/workspace``), never the folder they were started from.
    Not the home itself: it holds the database, the transcripts and the secrets in ``.env``."""
    import os

    from agent_stack.app.config import AppConfig

    raw = os.environ.get("AGENT_STACK_WORKSPACE")
    workspace = Path(raw).expanduser() if raw else AppConfig.from_env().home / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    os.environ["AGENT_STACK_WORKSPACE"] = str(workspace)
    return workspace


def _run_telegram() -> int:
    import os
    from dataclasses import replace

    from agent_stack.app.bootstrap import build_application
    from agent_stack.gateways.telegram import TelegramConfigError, TelegramSettings, run_telegram

    try:
        settings = TelegramSettings.from_env(os.environ)
    except TelegramConfigError as exc:
        print(f"telegram: {exc}", file=sys.stderr)
        return 2
    _server_workspace()
    application = build_application()
    if settings.state_path is None:  # remember each chat's open conversation across restarts
        settings = replace(settings, state_path=application.config.home / "telegram_state.json")
    run_telegram(application, settings)
    return 0


def _run_web() -> int:
    import os

    from agent_stack.app.bootstrap import build_application
    from agent_stack.gateways.web import WebConfigError, WebSettings, run_web

    try:
        settings = WebSettings.from_env(os.environ)
    except WebConfigError as exc:
        print(f"web: {exc}", file=sys.stderr)
        return 2
    _server_workspace()
    run_web(build_application(), settings)
    return 0


def _run_serve() -> int:
    import os
    from dataclasses import replace

    from agent_stack.app.bootstrap import build_application
    from agent_stack.gateways.serve import serve
    from agent_stack.gateways.telegram import TelegramConfigError, TelegramSettings
    from agent_stack.gateways.web import WebConfigError, WebSettings

    web = telegram = None
    try:
        web = WebSettings.from_env(os.environ)
    except WebConfigError as exc:
        print(f"web: off ({exc})", file=sys.stderr)
    if os.environ.get("TELEGRAM_BOT_TOKEN"):
        try:
            telegram = TelegramSettings.from_env(os.environ)
        except TelegramConfigError as exc:
            print(f"telegram: {exc}", file=sys.stderr)
            return 2
    if web is None and telegram is None:
        print(
            "serve: nothing to run; set AGENT_STACK_WEB_TOKEN and/or TELEGRAM_BOT_TOKEN",
            file=sys.stderr,
        )
        return 2
    workspace = _server_workspace()
    application = build_application()
    if telegram is not None and telegram.state_path is None:
        telegram = replace(telegram, state_path=application.config.home / "telegram_state.json")
    if web is not None:
        where = f"http://{web.host}:{web.port}"
        ui = "the UI and API" if web.ui_dir else "the API (no built UI: npm run build:static)"
        print(f"web: {ui} at {where}", file=sys.stderr)
    if telegram is not None:
        print("telegram: on", file=sys.stderr)
    print(f"workspace: {workspace}", file=sys.stderr)
    import asyncio

    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(serve(application, web, telegram))
    return 0


def _service(action: str) -> int:
    import os

    from agent_stack.app.config import AppConfig
    from agent_stack.app.service import service_file

    workspace = _server_workspace().resolve()
    config = AppConfig.from_env()
    spec = service_file(workspace, config.home, os.environ)
    if action == "show":
        print(f"# {spec.path} ({spec.platform})\n{spec.content}")
        return 0
    if action == "uninstall":
        print("Turn it off first:\n  " + "\n  ".join(spec.disable))
        spec.path.unlink(missing_ok=True)
        print(f"Removed {spec.path}")
        return 0
    spec.path.parent.mkdir(parents=True, exist_ok=True)
    (config.home / "logs").mkdir(parents=True, exist_ok=True)
    spec.path.write_text(spec.content, encoding="utf-8")
    if spec.executable:
        spec.path.chmod(0o755)
    print(
        f"Wrote {spec.path} ({spec.platform}); it runs `agent-stack serve` in {config.workspace}."
    )
    print("Secrets go in the checkout's .env or ~/.agent-stack/.env (chmod 600).")
    print("Turn it on:\n  " + "\n  ".join(spec.enable))
    print(f"Logs: {spec.logs}")
    return 0


def _history(parsed: argparse.Namespace) -> int:
    import asyncio

    from agent_stack.app.bootstrap import build_application

    return asyncio.run(history_cli.run(build_application(), parsed))


def _gc(apply: bool) -> int:
    import asyncio

    from agent_stack.app.bootstrap import build_application

    collector = build_application().storage_gc
    assert collector is not None
    print(asyncio.run(collector.collect(apply=apply)).text())
    return 0


def _memory_tidy(apply: bool) -> int:
    import asyncio

    from dotenv import load_dotenv

    from agent_stack.core.errors import ConfigurationError
    from agent_stack.memory import MemoryIndex
    from agent_stack.memory import tidy as memory_tidy
    from agent_stack.models.factory import build_model

    load_dotenv()  # the model's API key, as the app's own bootstrap does
    config = AppConfig.from_env()
    memory = MemoryIndex(config.workspace)
    report = memory_tidy.scan(memory)
    print(report.text())
    if not apply:
        if report.dead_lines or report.unindexed or report.duplicates:
            print("Dry run: nothing changed. Run with --apply to fix.")
        return 0
    model = None
    if report.duplicates:
        try:
            model = build_model(config.small_model or config.model)
        except ConfigurationError as exc:
            print(f"memory tidy: no model for merging ({exc})", file=sys.stderr)
    for line in asyncio.run(memory_tidy.apply(memory, report, model)):
        print(line)
    return 0


def _ideas(parsed: argparse.Namespace) -> int:
    inbox = IdeaInbox(AppConfig.from_env().home)
    try:
        if parsed.ideas_command == "list":
            print("\n".join(inbox.list(parsed.project)) or "No ideas yet.")
        elif parsed.ideas_command == "add":
            body = sys.stdin.read() if parsed.body == "-" else parsed.body
            print(f"saved {inbox.add(parsed.project, parsed.title, body)}")
        else:
            print(inbox.read(parsed.project, parsed.title))
    except (ValueError, FileNotFoundError) as exc:
        print(f"ideas: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch the CLI; with no arguments, launch the TUI."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        return _run_tui()

    parsed = _parser().parse_args(args)
    if parsed.command == "audit" and parsed.audit_command == "tail":
        path = audit_log_path(AppConfig.from_env().workspace)
        tail(path, run_id=parsed.run_id, from_sequence=parsed.from_sequence)
        return 0
    if parsed.command == "run":
        return _run_once(parsed.prompt, parsed.yes)
    if parsed.command in history_cli.COMMANDS:
        return _history(parsed)
    if parsed.command == "ideas":
        return _ideas(parsed)
    if parsed.command == "gc":
        return _gc(parsed.apply)
    if parsed.command == "memory":
        return _memory_tidy(parsed.apply)
    if parsed.command == "tui":
        return _run_tui(parsed.session)
    if parsed.command == "resume":
        return _run_tui(parsed.session, latest=parsed.session is None)
    if parsed.command == "chat":
        return _run_chat()
    if parsed.command == "telegram":
        return _run_telegram()
    if parsed.command == "web":
        return _run_web()
    if parsed.command == "serve":
        return _run_serve()
    if parsed.command == "service":
        return _service(parsed.action)

    _parser().print_help()
    return 1
