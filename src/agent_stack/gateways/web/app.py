"""The web gateway: HTTP commands plus a resumable Server-Sent Events stream.

Like every gateway it is an adapter over ``Application``; it never touches tools, models or
stores. Security: the API can run tools on this machine, so

* it binds to loopback by default,
* every route except ``/health`` needs ``Authorization: Bearer <AGENT_STACK_WEB_TOKEN>`` and the
  server refuses to start without a token (fail closed),
* a session or run that belongs to another principal is reported as not found,
* CORS allows only the configured origins (the Next.js dev server by default),
* calls are rate limited per principal (P40): model-spending ones strictly, the rest loosely,
  answering ``429`` with ``Retry-After``; the event stream is not limited.

The event stream reads the durable event log (P29), so a client that drops and reconnects with
``Last-Event-ID`` (or ``?last_event_sequence=``) receives exactly the events it missed.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import math
import secrets
import time
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from agent_stack.app.application import Application, parse_ref, render_diff
from agent_stack.core.errors import (
    ApprovalError,
    BudgetExceededError,
    ConfigurationError,
    PersistenceError,
)
from agent_stack.core.events import TERMINAL_EVENTS, AgentEvent, EventType
from agent_stack.core.images import Image
from agent_stack.core.run import Run
from agent_stack.core.session import Session
from agent_stack.gateways.base import (
    HistoryItem,
    MessageEnvelope,
    make_image,
    model_breakdown,
    sniff_mime,
    usage_summary,
)
from agent_stack.gateways.ratelimit import RateLimiter
from agent_stack.observability.redact import StreamRedactor, env_secrets

__all__ = ["WebConfigError", "WebSettings", "create_app", "run_web"]

_MIN_TOKEN = 16
_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
_POLL_SECONDS = 0.1
_KEEPALIVE_SECONDS = 15.0
_DEFAULT_ORIGINS = ("http://localhost:3000", "http://127.0.0.1:3000")


class WebConfigError(ValueError):
    """The web gateway is not configured safely (no usable token)."""


@dataclass(frozen=True)
class WebSettings:
    """Where the API listens, who may call it and which identity its sessions act as.

    ``principal`` defaults to the TUI's identity so the web UI shows the same conversations.
    """

    token: str = field(repr=False)
    principal: str = "tui:local-user"
    host: str = "127.0.0.1"
    port: int = 8765
    origins: tuple[str, ...] = _DEFAULT_ORIGINS
    #: The built web UI (``npm run build:static`` writes ``web/out``), served at ``/`` on the
    #: API's own port so one process and one address do everything (P60). None: API only.
    ui_dir: Path | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> WebSettings:
        token = env.get("AGENT_STACK_WEB_TOKEN", "").strip()
        if len(token) < _MIN_TOKEN:
            raise WebConfigError(
                f"AGENT_STACK_WEB_TOKEN must be set to a secret of at least {_MIN_TOKEN} "
                "characters: the API runs tools on this machine"
            )
        try:
            port = int(env.get("AGENT_STACK_WEB_PORT", "8765"))
        except ValueError:
            raise WebConfigError("AGENT_STACK_WEB_PORT must be a number") from None
        origins = tuple(
            o.strip() for o in env.get("AGENT_STACK_WEB_ORIGINS", "").split(",") if o.strip()
        )
        return cls(
            token=token,
            principal=env.get("AGENT_STACK_WEB_PRINCIPAL") or "tui:local-user",
            host=env.get("AGENT_STACK_WEB_HOST") or "127.0.0.1",
            port=port,
            origins=origins or _DEFAULT_ORIGINS,
            ui_dir=_ui_dir(env.get("AGENT_STACK_WEB_UI")),
        )


class MessageBody(BaseModel):
    text: str = Field(min_length=1, max_length=100_000)


class ImageBody(BaseModel):
    name: str = Field(default="image", max_length=200)
    data: str = Field(max_length=28_000_000)  # base64 of at most 20 MB (downscaled after)


class SendBody(BaseModel):
    """A new message: text, images (P44), or both."""

    text: str = Field(default="", max_length=100_000)
    images: list[ImageBody] = Field(default_factory=list, max_length=8)


class TitleBody(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class BranchBody(BaseModel):
    event_id: str = Field(min_length=1, max_length=100)


class ApprovalBody(BaseModel):
    approve: bool
    answer: str | None = Field(default=None, max_length=4000)  # an ask_user question's answer


class RewindBody(BaseModel):
    """Where to go back to: the turn's owner conversation and its start event (from /turns)."""

    owner_session_id: str = Field(min_length=1, max_length=200)
    started_event_id: str = Field(min_length=1, max_length=100)
    conversation: bool = True
    code: bool = True
    force: bool = False


class ReferenceBody(BaseModel):
    reference: str = Field(min_length=1, max_length=1000)


class ModeBody(BaseModel):
    mode: str = Field(min_length=1, max_length=20)


class ModelBody(BaseModel):
    model: str = Field(min_length=1, max_length=200)


class MemoryBody(BaseModel):
    """An edit made before keeping a suggested memory; unset fields keep the suggestion's."""

    key: str | None = Field(default=None, min_length=1, max_length=100)
    value: str | None = Field(default=None, min_length=1, max_length=1000)


class CompactBody(BaseModel):
    focus: str = Field(default="", max_length=500)


class PointBody(BaseModel):
    point: str | None = Field(default=None, max_length=100)  # a turn number or event id


class MergeBody(BaseModel):
    other: str = Field(min_length=1, max_length=200)  # the branch whose work comes in


def _moves_json(files: Any) -> dict[str, Any]:
    return {
        "moved": [{"path": m.path, "action": m.action} for m in files.moved],
        "conflicts": list(files.conflicts),
    }


def _event_json(event: AgentEvent) -> dict[str, Any]:
    return {
        "id": event.id,
        "type": str(event.type),
        "run_id": event.run_id,
        "session_id": event.session_id,
        "sequence": event.sequence,
        "timestamp": event.timestamp.isoformat(),
        "parent_run_id": event.parent_run_id,
        "data": dict(event.data),
    }


def _images(body: SendBody) -> tuple[Image, ...]:
    """The message's images, decoded and checked (400); a message with nothing in it is 422."""
    try:
        images = tuple(
            make_image(base64.b64decode(i.data, validate=True), i.name) for i in body.images
        )
    except ValueError as exc:  # binascii.Error is one too
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
    if not body.text.strip() and not images:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "the message is empty")
    return images


def _history_json(item: HistoryItem, started_event_id: str | None = None) -> dict[str, Any]:
    return {
        "kind": item.kind,
        "text": item.text,
        "args": None if item.args is None else dict(item.args),
        "result": item.result,
        "images": list(item.images),
        "image_names": list(item.image_names),
        "run_id": item.run_id,
        "started_event_id": started_event_id,  # the turn this user row rewinds to, if any
    }


def _sse(event: AgentEvent, *, durable: bool = True) -> str:
    """A live delta (not durable) has no ``id:``: Last-Event-ID stays the last logged sequence."""
    head = f"id: {event.sequence}\n" if durable else ""
    return f"{head}event: {event.type}\ndata: {json.dumps(_event_json(event))}\n\n"


def create_app(
    application: Application,
    settings: WebSettings,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    """Build the FastAPI app over a wired ``Application``; ``clock`` drives the rate limits."""

    @contextlib.asynccontextmanager
    async def lifespan(_api: FastAPI) -> AsyncIterator[None]:
        yield
        await application.drain_background()  # MCP servers end with the server

    api = FastAPI(
        title="agent-stack", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan
    )
    api.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.origins),
        allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "Last-Event-ID"],
        expose_headers=["Content-Disposition"],  # the export's file name
    )
    principal = settings.principal

    async def authorized(authorization: Annotated[str | None, Header()] = None) -> None:
        scheme, _, supplied = (authorization or "").partition(" ")
        ok = scheme.lower() == "bearer" and secrets.compare_digest(
            supplied.encode(), settings.token.encode()
        )
        if not ok:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or wrong bearer token")

    def limited(limiter: RateLimiter) -> Callable[..., Any]:
        # A default, not an Annotated hint: the hint would be a string naming a local function.
        async def check(_: None = Depends(authorized)) -> None:
            wait = limiter.take(principal)  # after auth: a stranger cannot drain the owner's bucket
            if wait:
                seconds = math.ceil(wait)
                raise HTTPException(
                    status.HTTP_429_TOO_MANY_REQUESTS,
                    f"Too many requests: try again in {seconds}s.",
                    headers={"Retry-After": str(seconds)},
                )

        return check

    config = application.config
    auth = [Depends(limited(RateLimiter(config.rate_requests, clock=clock)))]
    spend = [Depends(limited(RateLimiter(config.rate_messages, clock=clock)))]

    async def owned_session(session_id: str) -> Session:
        session = await application.get_session(session_id)
        if session is None or session.owner_id != principal:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no such session")
        return session

    async def owned_run(run_id: str) -> Run:
        run = await application.get_run(run_id)
        if run is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no such run")
        await owned_session(run.session_id)
        return run

    @api.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    # ── sessions ─────────────────────────────────────────────────────────────
    @api.get("/sessions", dependencies=auth)
    async def list_sessions(
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> list[dict[str, str | None]]:
        sessions = await application.list_sessions(principal, limit)
        return [
            {"id": s.id, "title": s.title, "updated_at": s.updated_at, "branch_of": s.branch_of}
            for s in sessions
        ]

    @api.post("/sessions", dependencies=auth, status_code=status.HTTP_201_CREATED)
    async def new_session() -> dict[str, str]:
        return {"id": await application.new_session(principal)}

    @api.get("/sessions/{session_id}", dependencies=auth)
    async def get_session(session_id: str) -> dict[str, Any]:
        session = await owned_session(session_id)
        history = await application.session_history(session_id)
        # A turn's prompt is the first user row its run wrote; later ones were queued into it.
        starts: dict[str, str] = {}
        with contextlib.suppress(PersistenceError, RuntimeError):
            for line in await application.timeline.lineage(session_id):
                starts.setdefault(line.turn.run_id, line.turn.started_event_id)
        rows = []
        for item in history:
            first = item.kind == "user" and item.run_id
            rows.append(_history_json(item, starts.pop(item.run_id, None) if first else None))
        return {
            "id": session_id,
            "title": session.title,
            "branch_of": session.branch_of,
            "history": rows,
        }

    @api.patch("/sessions/{session_id}", dependencies=auth)
    async def rename(session_id: str, body: TitleBody) -> dict[str, str]:
        await owned_session(session_id)
        await application.rename_session(session_id, body.title)
        return {"id": session_id, "title": body.title}

    @api.delete("/sessions/{session_id}", dependencies=auth, status_code=status.HTTP_204_NO_CONTENT)
    async def delete(session_id: str) -> None:
        await owned_session(session_id)
        await application.delete_session(session_id)

    @api.get("/sessions/{session_id}/events", dependencies=auth)
    async def session_events(session_id: str) -> list[dict[str, Any]]:
        """Every logged event of the session (all runs), for rebuilding the UI on reload."""
        await owned_session(session_id)
        return [_event_json(e) for e in await application.replay(session_id=session_id)]

    @api.get("/sessions/{session_id}/export", dependencies=auth)
    async def export(
        session_id: str, fmt: Annotated[str, Query(pattern="^(md|json)$")] = "md"
    ) -> Response:
        """The conversation as a downloadable Markdown or JSON file (redacted like the logs)."""
        await owned_session(session_id)
        name = await application.export_filename(session_id, fmt)
        return Response(
            await application.export_session(session_id, fmt),
            media_type="application/json" if fmt == "json" else "text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{name}"'},
        )

    @api.get("/sessions/{session_id}/usage", dependencies=auth)
    async def usage(session_id: str) -> dict[str, Any]:
        """Tokens and dollars this conversation has consumed, subagents included."""
        await owned_session(session_id)
        u = await application.session_usage(session_id)
        return {
            "calls": u.calls,
            "priced_calls": u.priced_calls,
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
            "reasoning_tokens": u.reasoning_tokens,
            "cache_read_tokens": u.cache_read_tokens,
            "cache_write_tokens": u.cache_write_tokens,
            "cost_usd": u.cost_usd,
            "budget_usd": application.config.budget_usd,
            "by_model": dict(u.by_model),
            "models_summary": model_breakdown(u),
            "summary": usage_summary(u),
        }

    @api.get("/sessions/{session_id}/changes", dependencies=auth)
    async def changes(
        session_id: str, run_id: Annotated[str | None, Query(max_length=100)] = None
    ) -> dict[str, Any]:
        """Files the agent created or edited (net of every edit), for a conversation or one run.

        Only ``write_file``/``edit_file`` are tracked: a file a shell command changed is not
        listed, which the response says so the UI can too.
        """
        await owned_session(session_id)
        if run_id is not None:
            await owned_run(run_id)
        files = await application.changed_files(session_id, run_id)
        return {
            "files": [
                {
                    "path": f.path,
                    "kind": f.kind,
                    "edits": f.edits,
                    "added": f.added,
                    "removed": f.removed,
                }
                for f in files
            ],
            "note": "Only files written or edited by the agent's file tools are listed, "
            "not files changed by shell commands.",
        }

    @api.get("/sessions/{session_id}/changes/file", dependencies=auth)
    async def changed_file(
        session_id: str,
        path: Annotated[str, Query(min_length=1, max_length=1000)],
        run_id: Annotated[str | None, Query(max_length=100)] = None,
    ) -> dict[str, Any]:
        """One changed file: its unified diff and the text before and after."""
        await owned_session(session_id)
        if run_id is not None:
            await owned_run(run_id)
        diff = await application.changed_file(session_id, path, run_id)
        if diff is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "the agent did not change that file")
        return {
            "path": diff.path,
            "kind": diff.kind,
            "edits": diff.edits,
            "added": diff.added,
            "removed": diff.removed,
            "diff": diff.diff,
            "diff_truncated": diff.diff_truncated,
            "before": diff.before,
            "after": diff.after,
        }

    @api.post("/sessions/{session_id}/branch", dependencies=spend, status_code=201)
    async def branch(session_id: str, body: BranchBody) -> dict[str, str]:
        await owned_session(session_id)
        try:
            return {"id": await application.branch_session(session_id, body.event_id)}
        except PersistenceError:
            raise HTTPException(
                status.HTTP_404_NOT_FOUND, "no such event in this session"
            ) from None

    # ── slash commands and approval mode ─────────────────────────────────────
    @api.get("/commands", dependencies=auth)
    async def commands() -> list[dict[str, str]]:
        """The skills and MCP prompts a user can invoke by typing ``/name`` (the page adds its
        own built-ins); prompts need the MCP servers, so they start first."""
        await application.start_mcp()
        return [
            {"name": c.name, "description": c.description, "kind": c.kind}
            for c in application.slash_commands()
        ]

    @api.get("/approval-mode", dependencies=auth)
    async def get_mode() -> dict[str, Any]:
        return {"mode": application.get_approval_mode(), "modes": list(application.approval_modes)}

    @api.put("/approval-mode", dependencies=auth)
    async def set_mode(body: ModeBody) -> dict[str, str]:
        try:
            return {"mode": application.set_approval_mode(body.mode)}
        except (ApprovalError, RuntimeError) as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None

    @api.get("/model", dependencies=auth)
    async def get_model() -> dict[str, str | None]:
        return {"model": application.get_model(), "auto_model": application.get_auto_model()}

    @api.get("/decision-models", dependencies=auth)
    async def decision_models() -> list[str]:
        """What auto mode can decide with (``decision:...`` names) for the picker."""
        try:
            return await application.decision_models()
        except Exception as exc:  # OpenRouter unreachable: the picker shows only the current one
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, type(exc).__name__) from None

    @api.get("/mcp", dependencies=auth)
    async def mcp_servers() -> list[dict[str, Any]]:
        """The MCP servers: name, transport, state, tool count, error (starts them if needed)."""
        return [vars(s) for s in await application.mcp_servers()]

    @api.put("/model", dependencies=auth)
    async def set_model(body: ModelBody) -> dict[str, str]:
        try:
            return {"model": application.set_model(body.model)}
        except ConfigurationError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)[:300]) from None

    @api.post("/sessions/{session_id}/compact", dependencies=spend)
    async def compact(session_id: str, body: CompactBody) -> dict[str, int]:
        """Summarise the conversation so far in place (waits for a running turn to finish)."""
        await owned_session(session_id)
        return {"messages": await application.compact_session(session_id, body.focus)}

    # ── memory suggestions (P53) ─────────────────────────────────────────────
    @api.get("/memories/suggestions", dependencies=auth)
    async def memory_suggestions(
        run_id: Annotated[str | None, Query(max_length=100)] = None,
    ) -> list[dict[str, str]]:
        """Pending suggestions; with ``run_id``, that run's (waiting for them to be made)."""
        if run_id is not None:
            await owned_run(run_id)
        rows = await application.memory_suggestions(principal, run_id)
        return [{"id": r.id, "key": r.key, "value": r.value, "run_id": r.run_id} for r in rows]

    @api.post("/memories/suggestions/{suggestion_id}/accept", dependencies=auth)
    async def accept_memory(suggestion_id: str, body: MemoryBody) -> dict[str, str]:
        try:
            row = await application.accept_memory_suggestion(
                principal, suggestion_id, body.key, body.value
            )
        except KeyError:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no such pending suggestion") from None
        except ValueError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
        return {"id": row.id, "key": row.key, "value": row.value}

    @api.post(
        "/memories/suggestions/{suggestion_id}/reject",
        dependencies=auth,
        status_code=status.HTTP_204_NO_CONTENT,
    )
    async def reject_memory(suggestion_id: str) -> None:
        try:
            await application.reject_memory_suggestion(principal, suggestion_id)
        except KeyError:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no such pending suggestion") from None

    # ── kept memories: list, edit, forget ───────────────────────────────────
    @api.get("/memories", dependencies=auth)
    async def memories() -> list[dict[str, str]]:
        """The facts kept for you, newest first."""
        rows = await application.memories(principal)
        return [{"key": m.key, "value": m.value, "updated_at": m.updated_at} for m in rows]

    @api.put("/memories/{key:path}", dependencies=auth)
    async def edit_memory(key: str, body: MemoryBody) -> dict[str, str]:
        """Change a kept fact's value, or (with ``key`` in the body) rename it."""
        if body.value is None:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "value is required")
        try:
            item = await application.edit_memory(principal, key, body.value, body.key)
        except KeyError:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no such memory") from None
        except ValueError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
        return {"key": item.key, "value": item.value, "updated_at": item.updated_at}

    @api.delete("/memories/{key:path}", dependencies=auth, status_code=status.HTTP_204_NO_CONTENT)
    async def forget_memory(key: str) -> None:
        if not await application.forget_memory(principal, key):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no such memory")

    # ── history: rewind, branches, references ────────────────────────────────
    @api.get("/sessions/{session_id}/turns", dependencies=auth)
    async def turns(session_id: str) -> list[dict[str, Any]]:
        """Every turn that led to this conversation, across its forks, oldest first."""
        await owned_session(session_id)
        try:
            lineage = await application.timeline.lineage(session_id)
        except (PersistenceError, RuntimeError) as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None
        return [
            {
                "owner_session_id": item.session_id,
                "started_event_id": item.turn.started_event_id,
                "completed_event_id": item.turn.completed_event_id,
                "timestamp": item.turn.timestamp.isoformat(),
                "user_text": item.turn.user_text,
                "files_changed": item.turn.files_changed,
            }
            for item in lineage
        ]

    @api.post("/sessions/{session_id}/rewind", dependencies=spend)
    async def rewind(session_id: str, body: RewindBody) -> dict[str, Any]:
        await owned_session(session_id)
        lineage = await application.timeline.lineage(session_id)
        target = next(
            (
                t
                for t in lineage
                if t.session_id == body.owner_session_id
                and t.turn.started_event_id == body.started_event_id
            ),
            None,
        )
        if target is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no such turn in this conversation")
        try:
            outcome = await application.timeline.rewind_to(
                session_id,
                target,
                conversation=body.conversation,
                code=body.code,
                force=body.force,
            )
        except (PersistenceError, RuntimeError) as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None
        return {
            "session_id": outcome.session_id,
            "prompt": outcome.prompt,
            "files": _moves_json(outcome.files),
        }

    @api.get("/sessions/{session_id}/tree", dependencies=auth)
    async def tree(session_id: str) -> dict[str, Any]:
        await owned_session(session_id)
        timeline = application.timeline
        try:
            return {
                "text": await timeline.tree_text(session_id),
                "mermaid": await timeline.tree_mermaid(session_id),
                "branches": [
                    {"id": s.id, "title": s.title or "Untitled"}
                    for s in await timeline.family(session_id)
                    if s.id != session_id
                ],
            }
        except (PersistenceError, RuntimeError) as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None

    @api.get("/sessions/{session_id}/diff", dependencies=auth)
    async def branch_diff(session_id: str, other: str) -> dict[str, Any]:
        """What this conversation and another branch of it did since they split (P57)."""
        await owned_session(session_id)
        await owned_session(other)
        try:
            diff = await application.timeline.diff(session_id, other)
        except PersistenceError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None
        out = asdict(diff)
        out["split_at"] = diff.split_at.isoformat() if diff.split_at else None
        out["both_changed"] = diff.both_changed
        out["text"] = render_diff(diff)
        return out

    @api.post("/sessions/{session_id}/merge", dependencies=spend)
    async def merge_branch(session_id: str, body: MergeBody) -> dict[str, str]:
        """Bring another branch's work in as a note (a summary; files are not moved)."""
        await owned_session(session_id)
        await owned_session(body.other)
        try:
            return {"note": await application.timeline.merge(session_id, body.other)}
        except PersistenceError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None

    @api.get("/sessions/{session_id}/files/status", dependencies=auth)
    async def files_status(session_id: str) -> dict[str, bool]:
        await owned_session(session_id)
        return {"differs": await application.timeline.files_differ(session_id)}

    @api.post("/sessions/{session_id}/files/restore", dependencies=auth)
    async def files_restore(session_id: str) -> dict[str, Any]:
        await owned_session(session_id)
        try:
            return _moves_json(await application.timeline.restore_files(session_id))
        except (PersistenceError, RuntimeError) as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None

    @api.post("/sessions/{session_id}/reference", dependencies=auth)
    async def make_reference(session_id: str, body: PointBody) -> dict[str, str]:
        await owned_session(session_id)
        timeline = application.timeline
        try:
            point = body.point
            if point is None:
                done = [t for t in await timeline.turns(session_id) if t.completed_event_id]
                if not done:
                    raise PersistenceError("nothing has finished in this conversation yet")
                point = str(done[-1].index)
            return {"reference": await timeline.reference(session_id, point)}
        except PersistenceError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from None

    async def referenced_session(reference: str) -> str:
        try:
            session_id, _ = parse_ref(reference)
        except PersistenceError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
        await owned_session(session_id)  # a reference only opens conversations you own
        return session_id

    @api.post("/references/describe", dependencies=auth)
    async def describe_reference(body: ReferenceBody) -> dict[str, str]:
        await referenced_session(body.reference)
        try:
            return {"text": await application.timeline.describe(body.reference)}
        except PersistenceError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from None

    @api.post("/references/open", dependencies=auth, status_code=201)
    async def open_reference(body: ReferenceBody) -> dict[str, str]:
        await referenced_session(body.reference)
        try:
            return {"id": await application.timeline.open_reference(body.reference)}
        except PersistenceError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from None

    @api.post("/sessions/{session_id}/messages", dependencies=spend, status_code=202)
    async def send(session_id: str, body: SendBody) -> dict[str, str]:
        await owned_session(session_id)
        images = _images(body)
        await application.set_session_title(
            session_id, body.text.strip()[:80] or images[0].name
        )  # first message only
        try:
            handle = await application.send_message(
                MessageEnvelope(
                    principal=principal,
                    session=session_id,
                    text=body.text,
                    images=images,
                    surface="web",
                )
            )
        except BudgetExceededError as exc:
            raise HTTPException(status.HTTP_402_PAYMENT_REQUIRED, str(exc)) from None
        except ValueError as exc:  # an MCP prompt without the arguments it needs
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
        return {"run_id": handle.run_id}

    @api.get("/sessions/{session_id}/images/{name}", dependencies=auth)
    async def image(session_id: str, name: str) -> Response:
        """A stored image of the conversation (P44), for thumbnails in the chat."""
        await owned_session(session_id)
        data = await application.session_image(session_id, name)
        if data is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no such image")
        return Response(
            data,
            media_type=sniff_mime(data) or "application/octet-stream",
            headers={"Cache-Control": "private, max-age=31536000, immutable"},
        )

    # ── runs ─────────────────────────────────────────────────────────────────
    @api.get("/runs/{run_id}", dependencies=auth)
    async def get_run(run_id: str) -> dict[str, Any]:
        run = await owned_run(run_id)
        return {
            "id": run.id,
            "session_id": run.session_id,
            "status": str(run.status),
            "steps": run.step_count,
            "tool_calls": run.tool_call_count,
            "error": run.error,
            "parent_run_id": run.parent_run_id,
        }

    @api.post("/runs/{run_id}/input", dependencies=spend)
    async def send_input(run_id: str, body: SendBody) -> dict[str, bool]:
        """Queue a message (text, images or both) into a working run; ``accepted`` is false
        once it has finished."""
        await owned_run(run_id)
        images = _images(body)
        return {"accepted": await application.send_input(run_id, body.text, images)}

    @api.post("/runs/{run_id}/input/withdraw", dependencies=auth)
    async def withdraw_input(run_id: str, body: MessageBody) -> dict[str, bool]:
        """Take back a queued message; ``withdrawn`` is false once the model has read it."""
        await owned_run(run_id)
        return {"withdrawn": await application.withdraw_input(run_id, body.text)}

    @api.post("/runs/{run_id}/cancel", dependencies=auth)
    async def cancel(run_id: str) -> dict[str, Any]:
        """Stop a run and every subagent it started, so nothing keeps calling the model.

        Returns each affected run's final status; callers can confirm nothing is still going.
        """
        await owned_run(run_id)
        stopped: dict[str, str] = {}
        pending = [run_id]
        while pending:  # children first would race their parent's tool; any order is safe
            current = pending.pop()
            for child in await application.child_runs(current):
                pending.append(child.id)
            await application.cancel_run(current)
            final = await application.get_run(current)
            stopped[current] = str(final.status) if final else "unknown"
        return {"runs": stopped}

    @api.post("/runs/{run_id}/approvals/{approval_id}", dependencies=auth)
    async def decide(run_id: str, approval_id: str, body: ApprovalBody) -> dict[str, bool]:
        run = await owned_run(run_id)
        try:
            application.decide_approval(
                approval_id,
                run_id=run_id,
                session_id=run.session_id,
                principal=principal,
                approve=body.approve,
                answer=body.answer,
            )
        except Exception as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)[:200]) from None
        return {"approved": body.approve}

    @api.get("/runs/{run_id}/events", dependencies=[Depends(authorized)])  # never limited
    async def run_events(
        run_id: str,
        last_event_id: Annotated[str | None, Header()] = None,
        last_event_sequence: Annotated[int | None, Query(ge=0)] = None,
    ) -> StreamingResponse:
        await owned_run(run_id)
        after = last_event_sequence
        if after is None and last_event_id is not None and last_event_id.isdigit():
            after = int(last_event_id)
        return StreamingResponse(
            _stream(application, run_id, after),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    if settings.ui_dir is not None:  # after every API route, so they win
        from fastapi.staticfiles import StaticFiles

        api.mount("/", StaticFiles(directory=settings.ui_dir, html=True), name="ui")
    return api


async def _stream(application: Application, run_id: str, after: int | None) -> AsyncIterator[str]:
    """Yield the run's logged events, until it ends; ``after`` resumes past a sequence.

    Sequences start at 0, so ``None`` (a fresh stream) means "from the very first event".
    Live ``assistant.delta`` events (P45) come straight off the bus between polls; they are not
    logged, so a reconnect misses the partial text but replays the step's final message.
    """
    deltas: asyncio.Queue[AgentEvent] = asyncio.Queue()
    feeder = asyncio.create_task(_feed_deltas(application, run_id, deltas))
    try:
        async for chunk in _logged_and_live(application, run_id, after, deltas):
            yield chunk
    finally:
        feeder.cancel()


async def _feed_deltas(
    application: Application, run_id: str, deltas: asyncio.Queue[AgentEvent]
) -> None:
    """Queue the run's live deltas, redacted like the logged events the stream replays.

    Each step's text (and its reasoning) is redacted as a whole as it grows, so a secret split
    across two deltas is caught; the held-back tail shows when the final message replaces it.
    """
    known = env_secrets()
    redactors: dict[tuple[Any, Any], StreamRedactor] = {}
    async for event in application.subscribe(run_id):
        if event.type is EventType.MODEL_RETRY and event.data.get("discard_partial"):
            # In order with the deltas: the browser drops the step's partial text, then the
            # retry's stream starts afresh (the logged model.retry only shows the notice).
            step = event.data.get("step")
            redactors = {k: r for k, r in redactors.items() if k[0] != step}
            discard = {"step": step, "kind": "text", "text": "", "discard": True}
            deltas.put_nowait(replace(event, type=EventType.ASSISTANT_DELTA, data=discard))
            continue
        if event.type is not EventType.ASSISTANT_DELTA:
            continue
        key = (event.data.get("step"), event.data.get("kind"))
        redactor = redactors.setdefault(key, StreamRedactor(known))
        text = redactor.push(str(event.data.get("text", "")))
        if text:
            deltas.put_nowait(replace(event, data={**event.data, "text": text}))


async def _logged_and_live(
    application: Application, run_id: str, after: int | None, deltas: asyncio.Queue[AgentEvent]
) -> AsyncIterator[str]:
    seen, quiet = after, 0.0
    while True:
        while not deltas.empty():
            yield _sse(deltas.get_nowait(), durable=False)
        events = await application.replay(run_id=run_id, after_sequence=seen)
        for event in events:
            seen = event.sequence
            yield _sse(event)
        if any(e.type in TERMINAL_EVENTS for e in events):
            return
        run = await application.get_run(run_id)
        if run is not None and str(run.status) in _TERMINAL_STATUSES and not events:
            # A hard cancel publishes no terminal event; the run store is the authority.
            tail = await application.replay(run_id=run_id, after_sequence=seen)
            for event in tail:
                seen = event.sequence
                yield _sse(event)
            return
        if events:
            quiet = 0.0
        else:
            quiet += _POLL_SECONDS
            if quiet >= _KEEPALIVE_SECONDS:
                quiet = 0.0
                yield ": keepalive\n\n"
        end = time.monotonic() + _POLL_SECONDS
        while (left := end - time.monotonic()) > 0:  # the poll's pause, spent forwarding deltas
            try:
                delta = await asyncio.wait_for(deltas.get(), left)
            except TimeoutError:
                break
            yield _sse(delta, durable=False)


#: Where ``npm run build:static`` puts the UI in a checkout (an editable install runs from it).
_BUILT_UI = Path(__file__).resolve().parents[4] / "web" / "out"


def _ui_dir(raw: str | None) -> Path | None:
    """``AGENT_STACK_WEB_UI``: a folder with the built UI, ``off`` for none; default the
    checkout's ``web/out`` when it has been built."""
    if raw is not None and raw.strip().lower() in ("off", "none", ""):
        return None
    path = Path(raw).expanduser() if raw else _BUILT_UI
    return path if (path / "index.html").is_file() else None


def run_web(application: Application, settings: WebSettings) -> None:
    """Serve the API (blocking; Ctrl+C to stop)."""
    import uvicorn

    uvicorn.run(
        create_app(application, settings),
        host=settings.host,
        port=settings.port,
        log_level="warning",
    )
