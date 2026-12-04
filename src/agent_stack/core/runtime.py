from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import random
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    message_chunk_to_message,
)

from agent_stack.core.agent import Agent
from agent_stack.core.approval import (
    Advice,
    ApprovalAdvisor,
    ApprovalBroker,
    ApprovalMode,
    ApprovalRequest,
    ApprovalStatus,
    Verdict,
)
from agent_stack.core.cancellation import CancellationToken
from agent_stack.core.context import (
    COMPACT_PROMPT,
    FILES_HEADER,
    ContextBuilder,
    SystemPartsProvider,
    after_compaction,
    compaction_message,
    tool_schema_tokens,
)
from agent_stack.core.errors import (
    AgentStackError,
    RuntimeDeadlineExceeded,
    error_text,
)
from agent_stack.core.event_bus import EventBus
from agent_stack.core.events import AgentEvent, EventType
from agent_stack.core.images import (
    Image,
    QueuedInput,
    content_text,
    image_block,
    image_count,
    without_images,
)
from agent_stack.core.locks import SessionLockManager
from agent_stack.core.run_context import current_run_context
from agent_stack.core.session import Session, SessionStore
from agent_stack.core.state import Checkpoint, CheckpointStatus
from agent_stack.core.workspace import WorkspacePolicy
from agent_stack.models.retry import retry_after, transient
from agent_stack.tools.executor import ToolExecutionResult, ToolExecutor

if TYPE_CHECKING:
    from agent_stack.persistence.base import CheckpointStore


_LOG = logging.getLogger(__name__)

#: Fewer messages than this since the last summary are not worth a compaction call.
_MIN_TO_COMPACT = 4
#: After a compaction, the files in use are re-attached: this many, each cut at _FILE_CHARS.
_FILE_TOOLS = frozenset({"read_file", "write_file", "edit_file"})
_FILES_KEPT = 5
_FILE_CHARS = 12_000
_FILES_CHARS = 40_000

#: Reasoning that says "wait" / "actually" this many times in one step is going in circles.
SPIRAL_THRESHOLD = 12
SPIRAL_NUDGE = (
    "[Your last reasoning went back and forth on the same point. Pick the best option now, "
    "act on it, and check the result by running something; do not re-derive it.]"
)
_SECOND_GUESS_RE = re.compile(r"\b(wait|actually|hmm|but wait|on second thought)\b", re.IGNORECASE)


def count_second_guessing(reasoning: str) -> int:
    """How many times a step's reasoning stops to doubt itself (a sign of a reasoning spiral)."""
    return len(_SECOND_GUESS_RE.findall(reasoning))


def reasoning_text(message: AIMessage) -> str:
    """The model's thinking/reasoning for a step, or ``""`` when the provider gave none.

    Prefers LangChain's normalised ``reasoning`` content blocks and falls back to the
    ``reasoning_content`` key that OpenAI-compatible providers (GLM, DeepSeek, …) put in
    ``additional_kwargs``. Never raises: an unreadable content shape yields no reasoning.
    """
    try:
        blocks: Sequence[Any] = message.content_blocks
    except Exception:
        blocks = ()
    parts = [
        str(block["reasoning"])
        for block in blocks
        if isinstance(block, Mapping)
        and block.get("type") == "reasoning"
        and block.get("reasoning")
    ]
    if parts:
        return "\n\n".join(parts)
    raw = message.additional_kwargs.get("reasoning_content")
    return raw if isinstance(raw, str) else ""


def _block_reasoning(content: object) -> list[str]:
    """Reasoning a streamed chunk carries as content blocks: Anthropic's ``thinking`` deltas
    or LangChain's ``reasoning`` blocks (a signature-only delta has no text and is skipped)."""
    if not isinstance(content, list):
        return []
    return [
        str(text)
        for block in content
        if isinstance(block, Mapping)
        and block.get("type") in ("thinking", "reasoning")
        and (text := block.get("thinking") or block.get("reasoning"))
    ]


def usage_data(message: AIMessage) -> dict[str, Any] | None:
    """What one model response consumed, or ``None`` when the provider reported nothing.

    Tokens come from LangChain's normalised ``usage_metadata``; ``cost_usd`` is the provider's
    own figure when it gives one (OpenRouter puts it in ``response_metadata["cost"]``), else
    ``None`` -- an unpriced call (e.g. a local model) is counted but never guessed at.
    """
    meta: Mapping[str, Any] = message.usage_metadata or {}
    raw_cost = message.response_metadata.get("cost")
    cost = float(raw_cost) if isinstance(raw_cost, (int, float)) and raw_cost >= 0 else None
    if not meta and cost is None:
        return None
    output_details = meta.get("output_token_details") or {}
    input_details = meta.get("input_token_details") or {}
    return {
        "model": message.response_metadata.get("model_name"),
        "input_tokens": int(meta.get("input_tokens", 0)),
        "output_tokens": int(meta.get("output_tokens", 0)),
        "reasoning_tokens": int(output_details.get("reasoning", 0) or 0),
        "cache_read_tokens": int(input_details.get("cache_read", 0) or 0),
        "cache_write_tokens": int(input_details.get("cache_creation", 0) or 0),
        "cost_usd": cost,
    }


_T = TypeVar("_T")

#: Transient model errors are asked again this many times, after a full-jitter backoff of up to
#: 2**n seconds (capped), or the provider's Retry-After (capped), per model (P51).
_RETRIES = 4
_BACKOFF_CAP = 20.0
_RETRY_AFTER_CAP = 60.0
#: After a failover, calls go straight to the fallback model for this long, across runs: a dead
#: primary is not asked again (with its whole retry budget) on every step. Then it is tried again.
_PRIMARY_DOWN_SECONDS = 300.0
#: The clock for that window (a module attribute so tests can move it).
_now = time.monotonic

#: Streamed text is published at most this often, or once this much has gathered (P45).
_DELTA_SECONDS = 0.05
_DELTA_CHARS = 64


class _Coalescer:
    """Gathers streamed text into deltas: a flush per kind switch, ~50 ms or 64 chars."""

    def __init__(self, emit: Callable[[str, str], Awaitable[None]]) -> None:
        self._emit = emit
        self._kind = ""
        self._text = ""
        self._last = 0.0  # the first piece goes out at once

    async def add(self, kind: str, text: str) -> None:
        if kind != self._kind:
            await self.flush()
            self._kind = kind
        self._text += text
        if len(self._text) >= _DELTA_CHARS or time.monotonic() - self._last >= _DELTA_SECONDS:
            await self.flush()

    async def flush(self) -> None:
        if self._text:
            await self._emit(self._kind, self._text)
            self._text = ""
            self._last = time.monotonic()


#: Told to a subagent at ``WRAP_UP_AT`` of its time limit, so the parent gets its findings (P48).
WRAP_UP = (
    "Most of your time is used up. Stop exploring and reply now, without calling tools, with what "
    "you found so far: the answer or partial answer, the evidence (file paths), and what is "
    "still unchecked."
)
WRAP_UP_AT = 0.75


class AgentRuntime:
    """The explicit model/tool loop.

    The loop is deliberately boring: build a context, ask the model, execute any tool
    calls, repeat until the model returns a final answer. Persistence, limits, events and
    subagents surround this loop; the loop itself does not grow branches for them.

    The ``model`` is expected to be already bound to the agent's tools by ``AgentFactory``.
    Every collaborator past the model, tools and session store is optional:

    * ``event_bus``: the run is published as :class:`AgentEvent` values.
    * ``session_lock``: runs (and ``compact``/``append_note``) on one session serialize.
    * ``context_builder`` and ``system_parts``: bound what the model sees (resident system
      parts, a budgeted message window, compaction); without them the base prompt goes over
      the raw messages.

    ``run`` takes an optional ``cancel`` token (polled between steps and around tools), a
    ``counters`` callback that gets the final ``(step_count, tool_call_count)`` (failed runs
    included), and a ``checkpoint_store`` that writes checkpoints at loop boundaries and
    records executed tool calls by ``(run_id, tool_call_id)``, so a resumed run skips them.
    """

    def __init__(
        self,
        *,
        agent: Agent,
        model: BaseChatModel,
        tool_executor: ToolExecutor,
        fallback_model: BaseChatModel | None = None,
        session_store: SessionStore,
        event_bus: EventBus | None = None,
        session_lock: SessionLockManager | None = None,
        context_builder: ContextBuilder | None = None,
        system_parts: SystemPartsProvider | None = None,
        approvals: ApprovalBroker | None = None,
        advisor: ApprovalAdvisor | None = None,
        approval_mode: ApprovalMode | None = None,
        workspace_root: Path | None = None,
    ) -> None:
        self._agent = agent
        #: Where a compaction re-reads the files in use (None: it attaches none).
        self._workspace = WorkspacePolicy(workspace_root) if workspace_root else None
        self._model = model
        #: Asked with the same input when ``model`` gives up (P51).
        self._fallback = fallback_model
        #: ``_now()`` before which the primary is skipped: it just failed over to the fallback.
        self._primary_down_until = 0.0
        #: False once the model turned out not to stream: later calls go straight to ``ainvoke``.
        self._streams = True
        self._tool_executor = tool_executor
        self._session_store = session_store
        self._event_bus = event_bus
        self._session_lock = session_lock
        self._context_builder = context_builder
        #: Tokens the bound tool definitions add to every call (the message estimate omits them).
        self._tool_overhead = tool_schema_tokens(agent.tools)
        self._system_parts = system_parts
        self._approvals = approvals
        self._advisor = advisor
        self._approval_mode = approval_mode

    @property
    def agent(self) -> Agent:
        """The agent definition this runtime executes (used for delegation linkage)."""
        return self._agent

    async def run(
        self,
        *,
        session_id: str,
        user_id: str,
        message: str,
        run_id: str | None = None,
        cancel: CancellationToken | None = None,
        counters: Callable[[int, int], None] | None = None,
        checkpoint_store: CheckpointStore | None = None,
        parent_run_id: str | None = None,
        inbox: Callable[[bool], list[QueuedInput]] | None = None,
        notes: str | None = None,
        images: Sequence[Image] = (),
    ) -> AIMessage:
        async with self._locked(session_id):
            return await self._run_body(
                session_id=session_id,
                user_id=user_id,
                message=message,
                run_id=run_id or str(uuid4()),
                cancel=cancel,
                counters=counters,
                checkpoint_store=checkpoint_store,
                parent_run_id=parent_run_id,
                inbox=inbox,
                notes=notes,
                images=images,
            )

    def _locked(self, session_id: str) -> contextlib.AbstractAsyncContextManager[Any]:
        """The session's lock, or a no-op when no lock manager is wired."""
        if self._session_lock is None:
            return contextlib.nullcontext()
        return self._session_lock.lock(session_id)

    async def compact(self, session_id: str, focus: str | None = None) -> int:
        """Summarise a conversation now (``/compact``) and save the summary in its place.

        Returns how many messages were summarised (0: nothing since the last summary). Waits for
        a run on the session to finish first, so the marker never lands inside a run.
        """
        async with self._locked(session_id):
            history = answer_dangling_calls(await self._session_store.get_messages(session_id))
            recent = after_compaction(history)[1]
            if not recent:
                return 0
            model_input = await self._model_input(
                resident=await self._resident_parts() if self._context_builder else (),
                history=history,
                new_messages=[],
            )
            text = await self._summarize(
                model_input, focus, run_id=f"compact-{uuid4().hex}", session_id=session_id
            )
            marker = compaction_message(text, self._files_in_use(recent))
            await self._session_store.append_messages(session_id, [marker])
        return len(recent)

    async def append_note(self, session_id: str, note: BaseMessage) -> None:
        """Add one message between runs (a merged branch's notes); waits for a running turn."""
        async with self._locked(session_id):
            await self._session_store.append_messages(session_id, [note])

    async def _run_body(
        self,
        *,
        session_id: str,
        user_id: str,
        message: str,
        run_id: str,
        cancel: CancellationToken | None,
        counters: Callable[[int, int], None] | None,
        checkpoint_store: CheckpointStore | None,
        parent_run_id: str | None,
        inbox: Callable[[bool], list[QueuedInput]] | None,
        notes: str | None,
        images: Sequence[Image],
    ) -> AIMessage:
        session = await self._session_store.get(session_id)
        if session is None:
            session = Session(
                id=session_id,
                owner_id=user_id,
                agent_name=self._agent.name,
                # a new conversation remembers the folder it was started in (P59)
                metadata={"workspace": str(self._workspace.root)} if self._workspace else {},
            )
            await self._session_store.save(session)
        stored_version = session.version

        history = answer_dangling_calls(await self._session_store.get_messages(session_id))
        new_messages: list[BaseMessage] = [_user_message(message, images)]
        flushed = 0  # new_messages[:flushed] are already in the transcript

        async def flush() -> None:
            """Write the run's unsaved messages now, so a crash cannot hide a side effect (P54)."""
            nonlocal flushed
            start, flushed = flushed, len(new_messages)
            try:
                await self._session_store.append_messages(session_id, new_messages[start:], run_id)
            except Exception:
                flushed = start  # not written: the failure path tries again
                raise
            # A cancel mid-write leaves ``flushed`` advanced: the write thread still finishes.

        if notes:  # background-monitor notes that waited for this turn
            new_messages.append(HumanMessage(content=notes))
        moved = self._other_folder(session)
        if moved:  # once per move, in the turn itself: a system-prompt line was not enough (P59)
            new_messages.insert(0, HumanMessage(content=moved))
            session.metadata["ran_in"] = str(self._workspace.root if self._workspace else "")

        # Bound what the model sees. Resident system parts are computed once per run;
        # the message window is rebuilt each iteration as tool results accumulate.
        resident: Sequence[str] = ()
        if self._context_builder is not None:
            resident = await self._resident_parts()

        limits = self._agent.limits
        deadline = time.monotonic() + limits.max_runtime_seconds
        # A subagent is told to report at 3/4 of its time, so it hands back what it found
        # instead of being cut off with nothing (P48).
        wrap_up_at = (
            time.monotonic() + WRAP_UP_AT * limits.max_runtime_seconds
            if parent_run_id is not None
            else None
        )
        step_count = 0
        tool_call_count = 0
        spiral_nudge = False
        summary_memo: dict[str, Any] = {}

        async def take_input(*, close: bool) -> bool:
            """Append the inbox's waiting messages to the run; True when there were any."""
            items = inbox(close) if inbox is not None else []
            for item in items:
                text, images = item if isinstance(item, tuple) else (item, ())
                new_messages.append(_user_message(text, images))
                names = {"images": [i.name for i in images]} if images else {}
                await self._emit(
                    EventType.INPUT_RECEIVED,
                    run_id=run_id,
                    session_id=session_id,
                    parent_run_id=parent_run_id,
                    data={"text": text, **names},
                )
            return bool(items)

        await self._emit(
            EventType.RUN_STARTED,
            run_id=run_id,
            session_id=session_id,
            parent_run_id=parent_run_id,
            data={"agent": self._agent.name, "user_id": user_id},
        )

        try:
            try:
                while True:
                    self._check_cancelled(cancel)
                    # Cooperative input injection (P20): drain anything the parent (or the user,
                    # mid-run) pushed at this boundary — right before the model call, which also
                    # covers the gap between tool batches. The callable is the seam; no asyncio here.
                    await take_input(close=False)
                    if spiral_nudge:
                        spiral_nudge = False
                        new_messages.append(HumanMessage(content=SPIRAL_NUDGE))
                    if wrap_up_at is not None and time.monotonic() >= wrap_up_at:
                        wrap_up_at = None
                        new_messages.append(HumanMessage(content=WRAP_UP))
                    await self._maybe_compact(
                        resident=resident,
                        history=history,
                        new_messages=new_messages,
                        memo=summary_memo,
                        run_id=run_id,
                        session_id=session_id,
                        parent_run_id=parent_run_id,
                        deadline=deadline,
                    )
                    model_input = await self._model_input(
                        resident=resident,
                        history=history,
                        new_messages=new_messages,
                        memo=summary_memo,
                    )
                    response = await self._within(
                        deadline,
                        self._invoker(
                            model_input,
                            step=step_count,
                            cancel=cancel,
                            run_id=run_id,
                            session_id=session_id,
                            parent_run_id=parent_run_id,
                        ),
                    )
                    if not isinstance(response, AIMessage):
                        raise AgentStackError(
                            f"Model returned {type(response).__name__}, expected AIMessage"
                        )
                    new_messages.append(response)
                    step_count += 1

                    if (usage := usage_data(response)) is not None:
                        if self._context_builder is not None:
                            self._context_builder.calibrate(
                                summary_memo["raw_estimate"],
                                int(usage["input_tokens"]),
                                self._tool_overhead,
                            )
                        await self._emit(
                            EventType.MODEL_USAGE,
                            run_id=run_id,
                            session_id=session_id,
                            parent_run_id=parent_run_id,
                            data=usage,
                        )

                    reasoning = reasoning_text(response)
                    if count_second_guessing(reasoning) >= SPIRAL_THRESHOLD:
                        spiral_nudge = True
                    if reasoning:
                        await self._emit(
                            EventType.MODEL_REASONING,
                            run_id=run_id,
                            session_id=session_id,
                            parent_run_id=parent_run_id,
                            data={"text": reasoning},
                        )

                    await self._emit(
                        EventType.ASSISTANT_MESSAGE,
                        run_id=run_id,
                        session_id=session_id,
                        parent_run_id=parent_run_id,
                        data={
                            "content": response.content,
                            "tool_calls": [tool_call["name"] for tool_call in response.tool_calls],
                        },
                    )

                    await self._checkpoint(
                        checkpoint_store,
                        run_id=run_id,
                        session_id=session_id,
                        step=step_count,
                        tool_call_count=tool_call_count,
                        status=CheckpointStatus.AI_MESSAGE,
                    )

                    if not response.tool_calls:
                        # A message that arrived during this last step is answered in this run;
                        # with none waiting the inbox closes, so a late one is refused, never lost.
                        if await take_input(close=True):
                            continue
                        break

                    tool_call_count += len(response.tool_calls)

                    # Idempotency: calls already recorded for this run (by a previous attempt
                    # that crashed mid-loop) are skipped, so a mutating tool never runs twice.
                    completed_ids = (
                        await checkpoint_store.completed_tool_call_ids(run_id)
                        if checkpoint_store is not None
                        else set()
                    )
                    pending = [
                        tool_call
                        for tool_call in response.tool_calls
                        if tool_call["id"] not in completed_ids
                    ]

                    for tool_call in pending:
                        await self._emit(
                            EventType.TOOL_STARTED,
                            run_id=run_id,
                            session_id=session_id,
                            parent_run_id=parent_run_id,
                            data={
                                "tool": tool_call["name"],
                                "tool_call_id": tool_call["id"],
                                "args": dict(tool_call["args"]),
                            },
                        )

                    # Check again right before tool execution: a cancellation requested while
                    # the model was thinking still stops the tools from running.
                    self._check_cancelled(cancel)

                    # Human-in-the-loop (P26): gated calls wait for a decision, one at a time.
                    # Rejected calls never execute; they become error ToolMessages. The time a
                    # human takes to answer is not the run's time, so it is added back to the
                    # deadline; a question nobody answers still ends the run at its limit.
                    rejected: dict[str, ToolExecutionResult] = {}
                    # P49: a loaded skill's `allowed-tools` blocks every other tool, unasked.
                    run_ctx = current_run_context()
                    if run_ctx is not None:
                        scope = run_ctx.skill_scope
                        # A call beside a load_skill was chosen before the skill was read, and
                        # the skill may forbid it: it waits for the next message.
                        loading = any(c["name"] == "load_skill" for c in pending)
                        for blocked in pending:
                            if loading and blocked["name"] != "load_skill":
                                rejected[str(blocked["id"])] = _rejected_result(
                                    blocked,
                                    "not run: it was called in the same message as load_skill; "
                                    "read the skill, then call it again if the skill allows it",
                                )
                            elif not scope.allows(str(blocked["name"]), blocked["args"]):
                                rejected[str(blocked["id"])] = _rejected_result(
                                    blocked,
                                    f"skill {', '.join(scope.skills)} is active and allows only "
                                    f"{scope.describe()}",
                                )
                    asked = time.monotonic()
                    for gated in pending:
                        if str(gated["id"]) in rejected:
                            continue
                        if gated["name"] == "ask_user":  # P62: only the human answers, never auto
                            rejected[str(gated["id"])] = await self._within(
                                deadline + time.monotonic() - asked,
                                functools.partial(
                                    self._ask_user,
                                    gated,
                                    run_id=run_id,
                                    session_id=session_id,
                                    user_id=user_id,
                                    parent_run_id=parent_run_id,
                                ),
                            )
                            continue
                        if not self._agent.tool_policy.needs_approval(
                            str(gated["name"]), gated["args"]
                        ):
                            continue
                        note: str | None = None
                        if self._advisor is not None and (
                            self._approval_mode is not None and self._approval_mode.value == "auto"
                        ):
                            advice = await self._advise(
                                gated,
                                request=(
                                    run_ctx.request[:2000]
                                    if parent_run_id and run_ctx and run_ctx.request
                                    else _request_text(new_messages)
                                ),
                                run_id=run_id,
                                session_id=session_id,
                                parent_run_id=parent_run_id,
                            )
                            if advice.verdict is Verdict.ALLOW:
                                continue
                            if advice.verdict is Verdict.DENY:
                                rejected[str(gated["id"])] = _rejected_result(
                                    gated,
                                    f"auto mode blocked this call: {advice.reason}. "
                                    "Do not retry it unchanged; do something safer or ask the user.",
                                )
                                continue
                            note = advice.reason  # ASK: the human decides, told why
                        if self._approvals is None:
                            # Fail closed: a gated tool with nobody to ask must not run.
                            rejected[str(gated["id"])] = _rejected_result(
                                gated,
                                "this tool needs approval and no approval channel is configured",
                            )
                            continue
                        decided = await self._within(
                            deadline + time.monotonic() - asked,  # earlier answers refunded
                            functools.partial(
                                self._await_approval,
                                gated,
                                run_id=run_id,
                                session_id=session_id,
                                user_id=user_id,
                                parent_run_id=parent_run_id,
                                note=note,
                            ),
                        )
                        if decided.status is not ApprovalStatus.APPROVED:
                            rejected[str(gated["id"])] = _rejected_result(gated)
                    deadline += time.monotonic() - asked
                    self._check_cancelled(cancel)
                    runnable = [c for c in pending if str(c["id"]) not in rejected]
                    run_tools = functools.partial(
                        self._tool_executor.execute_many,
                        runnable,
                        on_output=self._tool_output_emitter(
                            run_id=run_id,
                            session_id=session_id,
                            parent_run_id=parent_run_id,
                            tool_calls=runnable,
                        ),
                    )

                    # Write-ahead: the calls reach the transcript before they run, their results
                    # right after, so a later failure or crash never hides that they ran (P54).
                    await flush()
                    executed = await self._within(deadline, run_tools)
                    by_id = {r.tool_call_id: r for r in [*executed, *rejected.values()]}
                    tool_results = [by_id[str(c["id"])] for c in pending]

                    # Project executed results back into the conversation in the model's call
                    # order; skipped calls get a placeholder (SQLite holds no tool content to
                    # replay, so the previous result is not reconstructed here).
                    result_by_id = {result.tool_call_id: result.message for result in tool_results}
                    for tool_call in response.tool_calls:
                        tool_call_id = tool_call["id"]
                        if tool_call_id is None:
                            raise AgentStackError("Model returned a tool call without an id")
                        tool_message = result_by_id.get(tool_call_id)
                        if tool_message is None:
                            tool_message = ToolMessage(
                                content="(skipped: already completed in a previous attempt of this run)",
                                tool_call_id=tool_call_id,
                            )
                        new_messages.append(tool_message)
                    await flush()

                    if checkpoint_store is not None and tool_results:
                        # The whole batch lands in one transaction, atomically visible to recovery.
                        await checkpoint_store.record_tool_executions(run_id, tool_results)

                    for result in tool_results:
                        data: dict[str, Any] = {
                            "tool": result.tool_name,
                            "tool_call_id": result.tool_call_id,
                            "ok": result.success,
                            "error": result.error,
                        }
                        if result.duration_ms is not None:  # the batch's event comes at its end
                            data["duration_ms"] = round(result.duration_ms, 1)
                        if (
                            result.tool_name == "load_skill"
                            and run_ctx
                            and run_ctx.skill_scope.skills
                        ):
                            # the gateways show which skill now limits this run, and to what
                            data["skills"] = list(run_ctx.skill_scope.skills)
                            data["allowed"] = run_ctx.skill_scope.describe()
                        await self._emit(
                            EventType.TOOL_COMPLETED,
                            run_id=run_id,
                            session_id=session_id,
                            parent_run_id=parent_run_id,
                            data=data,
                        )

                    if tool_results:
                        await self._checkpoint(
                            checkpoint_store,
                            run_id=run_id,
                            session_id=session_id,
                            step=step_count,
                            tool_call_count=tool_call_count,
                            status=CheckpointStatus.TOOL_BATCH_COMPLETED,
                        )
            except RuntimeDeadlineExceeded:
                if parent_run_id is None:
                    raise
                # A subagent cut off mid-call (the warning came too late) still reports.
                wrap_up = await self._wrap_up(resident, history, new_messages, memo=summary_memo)
                if wrap_up is None:
                    raise
                response = wrap_up
                new_messages.append(response)
                step_count += 1
                if (usage := usage_data(response)) is not None:  # the wrap-up is spend too
                    await self._emit(
                        EventType.MODEL_USAGE,
                        run_id=run_id,
                        session_id=session_id,
                        parent_run_id=parent_run_id,
                        data=usage,
                    )
                await self._emit(
                    EventType.ASSISTANT_MESSAGE,
                    run_id=run_id,
                    session_id=session_id,
                    parent_run_id=parent_run_id,
                    data={"content": response.content, "tool_calls": []},
                )

            # Persist only what this run has not written yet; the loaded history is already
            # in the store. Re-appending the full list here was the old duplication bug.
            await flush()
            session.version += 1
            await self._save_session(session, stored_version)

            await self._checkpoint(
                checkpoint_store,
                run_id=run_id,
                session_id=session_id,
                step=step_count,
                tool_call_count=tool_call_count,
                status=CheckpointStatus.RUN_COMPLETED,
            )

            await self._emit(
                EventType.RUN_COMPLETED,
                run_id=run_id,
                session_id=session_id,
                parent_run_id=parent_run_id,
                data={"steps": step_count, "tool_calls": tool_call_count},
            )
        except asyncio.CancelledError:
            # Hard cancel: finish saving what happened even though this task is being torn down.
            await asyncio.shield(
                self._persist_partial(
                    session, stored_version, session_id, new_messages, flushed, run_id
                )
            )
            raise
        except Exception as exc:
            await self._persist_partial(
                session, stored_version, session_id, new_messages, flushed, run_id
            )
            await self._emit(
                EventType.RUN_FAILED,
                run_id=run_id,
                session_id=session_id,
                parent_run_id=parent_run_id,
                data={"error": error_text(exc)},
            )
            raise
        finally:
            if counters is not None:  # a failed run still reports how far it got
                counters(step_count, tool_call_count)
        return response

    async def _wrap_up(
        self,
        resident: Sequence[str],
        history: Sequence[BaseMessage],
        new_messages: list[BaseMessage],
        *,
        memo: dict[str, Any],
    ) -> AIMessage | None:
        """One more call after the deadline, asking for what was found (None if it fails).

        It may take a quarter of the run's time (at least a minute): a big context is slow.
        """
        last = new_messages[-1] if new_messages else None
        if isinstance(last, AIMessage):  # calls the deadline cut off still need an answer
            for call in last.tool_calls:
                new_messages.append(
                    ToolMessage(
                        content="(cut off: out of time; it may have partly run)",
                        tool_call_id=str(call["id"]),
                    )
                )
        if not (new_messages and new_messages[-1].content == WRAP_UP):  # not told twice
            new_messages.append(HumanMessage(content=WRAP_UP))
        grace = max(60.0, self._agent.limits.max_runtime_seconds / 4)
        try:
            model_input = await self._model_input(
                resident=resident, history=history, new_messages=new_messages, memo=memo
            )
            async with asyncio.timeout(grace):
                reply = await self._call_model(model_input)
        except Exception as exc:
            _LOG.info("a subagent's report after its deadline failed: %s", error_text(exc))
            return None
        if not isinstance(reply, AIMessage) or not reply.text.strip():
            return None
        note = "(stopped at the time limit; what it found so far)"
        report: AIMessage = reply.model_copy(
            update={"content": f"{note}\n\n{reply.text}", "tool_calls": []}
        )
        return report

    def _other_folder(self, session: Session) -> str | None:
        """A note for a conversation that continues in another folder than it last ran in."""
        began = session.metadata.get("workspace")
        last = session.metadata.get("ran_in") or began
        if not began or self._workspace is None or Path(str(last)) == self._workspace.root:
            return None
        here = self._workspace.root
        return (
            f"{MOVED_HEADER}\n"
            f"It was started in {began} and now continues in {here}. Everything it created, "
            f"read or edited in {began} is still there: a relative path from then, like "
            f"notes.txt, means {began}/notes.txt, not {here}/notes.txt. Reach those files by "
            "full path (outside this folder each access needs approval)."
        )

    async def _resident_parts(self) -> Sequence[str]:
        """The ordered resident system parts, or just the base prompt when unwired."""
        if self._system_parts is None:
            return (self._agent.system_prompt,)
        return await self._system_parts.parts(base_prompt=self._agent.system_prompt)

    def _invoker(
        self,
        model_input: list[BaseMessage],
        *,
        step: int,
        cancel: CancellationToken | None,
        run_id: str,
        session_id: str,
        parent_run_id: str | None,
    ) -> Callable[[], Awaitable[Any]]:
        """A zero-argument call of the model on ``model_input`` (binds it, not the loop variable)."""

        async def emit(kind: str, text: str) -> None:
            await self._emit(
                EventType.ASSISTANT_DELTA,
                run_id=run_id,
                session_id=session_id,
                parent_run_id=parent_run_id,
                data={"text": text, "kind": kind, "step": step},
            )

        async def notify(data: dict[str, Any]) -> None:
            await self._emit(
                EventType.MODEL_RETRY,
                run_id=run_id,
                session_id=session_id,
                parent_run_id=parent_run_id,
                data={**data, "step": step},
            )

        return lambda: self._call_model(model_input, emit, cancel, notify)

    async def _stream_model(
        self,
        model: BaseChatModel,
        model_input: list[BaseMessage],
        emit: Callable[[str, str], Awaitable[None]],
        cancel: CancellationToken | None,
    ) -> Any:
        """Stream one model call, publishing its text as deltas; returns the whole message.

        The chunks are summed (``chunk + chunk``) into the same ``AIMessage`` ``ainvoke`` returns:
        content, tool calls, usage and reasoning. A model with no ``astream`` (or one that refuses
        to stream before its first chunk) is asked with ``ainvoke`` from then on.
        """
        if not self._streams or self._event_bus is None:
            return await model.ainvoke(model_input)
        whole: Any = None
        out = _Coalescer(emit)
        try:
            async for chunk in model.astream(model_input):
                self._check_cancelled(cancel)
                whole = chunk if whole is None else whole + chunk
                if isinstance(chunk, AIMessageChunk):
                    reasoning = chunk.additional_kwargs.get("reasoning_content")
                    if isinstance(reasoning, str) and reasoning:
                        await out.add("reasoning", reasoning)
                    for thought in _block_reasoning(chunk.content):
                        await out.add("reasoning", thought)
                    if text := chunk.text:
                        await out.add("text", text)
        except (AttributeError, NotImplementedError):
            if whole is not None:
                raise
            self._streams = False
            return await model.ainvoke(model_input)
        await out.flush()
        if isinstance(whole, AIMessageChunk):
            return message_chunk_to_message(whole)
        return whole

    async def _call_model(
        self,
        model_input: list[BaseMessage],
        emit: Callable[[str, str], Awaitable[None]] | None = None,
        cancel: CancellationToken | None = None,
        notify: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> Any:
        """Call the model, retrying transient errors and then failing over (P51).

        A transient error (rate limit, 5xx, timeout, dropped connection) is asked again after a
        jittered backoff or the provider's Retry-After, up to :data:`_RETRIES` times; the run's
        deadline (``_within``) and ``cancel`` cut a backoff short. When the model gives up, or
        fails for good (bad model id, auth), the fallback model gets the same input. A stream that
        dropped after publishing deltas is retried too: its ``model.retry`` carries
        ``discard_partial`` so gateways clear that step's partial text before the new stream.
        ``notify`` gets each retry as ``model.retry`` data. Once the fallback answered for a
        primary that gave up, the primary is skipped for :data:`_PRIMARY_DOWN_SECONDS`.
        """
        shown = False

        async def emit_seen(kind: str, text: str) -> None:
            nonlocal shown
            shown = True
            if emit is not None:
                await emit(kind, text)

        names = [self._agent.model, self._agent.fallback_model or "the fallback model"]
        models = [self._model, *([self._fallback] if self._fallback is not None else [])]
        first = 1 if len(models) > 1 and _now() < self._primary_down_until else 0
        if first:
            _LOG.info("%s failed over recently; asking %s", names[0], names[1])
        for index, model in enumerate(models[first:], start=first):
            attempt = 0
            while True:
                try:
                    reply = await self._ask(model, model_input, emit_seen if emit else None, cancel)
                    if index > 0 and not first:
                        self._primary_down_until = _now() + _PRIMARY_DOWN_SECONDS
                    return reply
                except AgentStackError:
                    raise  # cancelled, out of time: not the provider's failure
                except Exception as exc:
                    discard, shown = shown, False
                    error = error_text(exc)
                    if transient(exc) and attempt < _RETRIES:
                        attempt += 1
                        wait = retry_after(exc)
                        delay = (
                            min(wait, _RETRY_AFTER_CAP)
                            if wait is not None
                            else random.uniform(0, min(_BACKOFF_CAP, 2.0 ** (attempt - 1)))
                        )
                        text = f"model error ({error}); retrying in {delay:.1f}s"
                        text += f" ({attempt} of {_RETRIES})"
                        fallback = False
                    elif index + 1 < len(models):
                        delay = 0.0
                        text = f"model error ({error}); asking {names[index + 1]} instead"
                        fallback = True
                    else:
                        raise
                    _LOG.info("model call failed: %s", text)
                    if notify is not None:
                        await notify(
                            {
                                "error": error,
                                "attempt": attempt,
                                "delay": round(delay, 2),
                                "model": names[index + 1] if fallback else names[index],
                                "fallback": fallback,
                                "text": text,
                                "discard_partial": discard,
                            }
                        )
                    if fallback:
                        break
                    await self._backoff(delay, cancel)
        raise AssertionError("unreachable: the last model returns or raises")

    async def _backoff(self, delay: float, cancel: CancellationToken | None) -> None:
        """Sleep ``delay`` seconds, checking ``cancel`` every quarter second."""
        end = time.monotonic() + delay
        while (left := end - time.monotonic()) > 0:
            self._check_cancelled(cancel)
            await asyncio.sleep(min(0.25, left))
        self._check_cancelled(cancel)

    async def _ask(
        self,
        model: BaseChatModel,
        model_input: list[BaseMessage],
        emit: Callable[[str, str], Awaitable[None]] | None,
        cancel: CancellationToken | None,
    ) -> Any:
        """One call; a model that refuses images gets one retry with them as text (P44).

        The placeholders tell the model (and through it the user) why it cannot see them, so a
        conversation with an image stays usable on a text-only model. Bounded: one retry.
        ``emit`` streams the reply (see ``_stream_model``); without it the call is one ``ainvoke``.
        """

        async def ask(messages: list[BaseMessage]) -> Any:
            if emit is None:
                return await model.ainvoke(messages)
            return await self._stream_model(model, messages, emit, cancel)

        try:
            return await ask(model_input)
        except Exception as exc:
            if "image" not in str(exc).lower() or not any(
                image_count(m.content) for m in model_input
            ):
                raise
            _LOG.info("the model refused images; retrying with placeholders: %s", error_text(exc))
            return await ask(
                [
                    m.model_copy(update={"content": without_images(m.content, _NO_VISION)})
                    for m in model_input
                ]
            )

    async def _maybe_compact(
        self,
        *,
        resident: Sequence[str],
        history: Sequence[BaseMessage],
        new_messages: list[BaseMessage],
        memo: dict[str, Any],
        run_id: str,
        session_id: str,
        parent_run_id: str | None,
        deadline: float,
    ) -> None:
        """Past the threshold, replace the conversation so far with one saved summary (P31).

        The summary is appended to ``new_messages`` as a marker, so it is saved with the run; the
        model sees only the latest marker and what follows. One failure turns it off for the run:
        dropping old messages (``ContextBuilder.build``) still keeps the context in budget.
        """
        builder = self._context_builder
        if builder is None or memo.get("compact_failed"):
            return
        summary, recent = after_compaction([*history, *new_messages])
        if len(recent) < _MIN_TO_COMPACT or not builder.over_threshold(
            _with_summary(resident, summary), recent, self._tool_overhead
        ):
            return
        model_input = await self._model_input(
            resident=resident, history=history, new_messages=new_messages
        )
        try:
            text = await self._within(
                deadline,
                lambda: self._summarize(
                    model_input,
                    None,
                    run_id=run_id,
                    session_id=session_id,
                    parent_run_id=parent_run_id,
                ),
            )
        except RuntimeDeadlineExceeded:
            raise
        except Exception:  # a failed summary must never stop the run
            memo["compact_failed"] = True
            _LOG.warning("compacting the conversation failed", exc_info=True)
            return
        new_messages.append(compaction_message(text, self._files_in_use(recent)))
        await self._emit(
            EventType.CONTEXT_COMPACTED,
            run_id=run_id,
            session_id=session_id,
            parent_run_id=parent_run_id,
            data={"messages": len(recent), "auto": True},
        )

    async def _summarize(
        self,
        model_input: list[BaseMessage],
        focus: str | None,
        *,
        run_id: str,
        session_id: str,
        parent_run_id: str | None = None,
    ) -> str:
        """Ask this conversation's own model for the summary, the way Claude Code does.

        The model gets exactly what it was about to see (so a prompt cache can reuse it) with
        :data:`COMPACT_PROMPT` added at the end. Its usage is recorded like any other call.
        """
        ask = COMPACT_PROMPT + (
            f"\n\nThe user asked the summary to focus on: {focus}" if focus else ""
        )
        reply = await self._call_model([*model_input, HumanMessage(content=ask)])
        if not isinstance(reply, AIMessage):
            raise AgentStackError(f"Model returned {type(reply).__name__}, expected AIMessage")
        usage = usage_data(reply)
        if usage is not None:
            await self._emit(
                EventType.MODEL_USAGE,
                run_id=run_id,
                session_id=session_id,
                parent_run_id=parent_run_id,
                data=usage,
            )
        text = str(reply.text).strip()
        if not text:
            raise AgentStackError("the model returned no summary")
        return text

    def _files_in_use(self, messages: Sequence[BaseMessage]) -> str:
        """The files the summarised messages read or edited, newest first, as they are now.

        Claude Code re-attaches recently read files after a compaction, so the next step does not
        start by re-reading them. Paths outside the workspace and unreadable files are skipped.
        """
        if self._workspace is None:
            return ""
        paths: list[str] = []
        for message in reversed(messages):
            for call in reversed(getattr(message, "tool_calls", None) or ()):
                path = (call.get("args") or {}).get("path")
                if call.get("name") in _FILE_TOOLS and isinstance(path, str) and path not in paths:
                    paths.append(path)
        blocks: list[str] = []
        used = 0
        for path in paths[:_FILES_KEPT]:
            try:
                text = self._workspace.resolve(path).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError, AgentStackError):
                continue
            if len(text) > _FILE_CHARS:
                text = (
                    text[:_FILE_CHARS] + f"\n…[{len(text) - _FILE_CHARS} more chars; read_file it]"
                )
            if used + len(text) > _FILES_CHARS:
                break
            used += len(text)
            blocks.append(f"## {path}\n```\n{text}\n```")
        return "\n\n".join(blocks)

    async def _model_input(
        self,
        *,
        resident: Sequence[str],
        history: Sequence[BaseMessage],
        new_messages: Sequence[BaseMessage],
        memo: dict[str, Any] | None = None,
    ) -> list[BaseMessage]:
        """Build one model input: system parts plus the (windowed) messages.

        Only the latest compaction summary and the messages after it are shown; the summary
        joins the system parts. Unwired (no builder), the base prompt goes over those messages
        as they are; with a builder the parts are budgeted and the messages windowed.
        """
        summary, messages = after_compaction([*history, *new_messages])
        if summary is not None and FILES_HEADER in summary:
            # the files ride as the first message: the system part stays small, and under
            # pressure they are the first thing dropped
            summary, _, files = summary.partition(FILES_HEADER)
            messages = [HumanMessage(content=FILES_HEADER + files), *messages]
            summary = summary.rstrip()
        if self._context_builder is None:
            system = "\n\n".join(_with_summary([self._agent.system_prompt], summary))
            return [SystemMessage(content=system), *messages]
        pinned = new_messages[0] if new_messages else None
        ctx = self._context_builder.build(
            system_parts=_with_summary(resident, summary),
            history=messages,
            pinned=pinned,
            overhead=self._tool_overhead,
        )
        if memo is not None:
            memo["raw_estimate"] = ctx.raw_estimate  # per run: concurrent runs share this runtime
        tail = await self._system_parts.tail() if self._system_parts is not None else None
        end = [HumanMessage(content=tail)] if tail and ctx.messages else []
        return [SystemMessage(content="\n\n".join(ctx.system)), *ctx.messages, *end]

    async def _save_session(self, session: Session, stored_version: int) -> None:
        """Save the session at the end of a run without undoing a rename made during it.

        The run holds the session in memory from its start and writes every column back, so a
        title changed meanwhile (a user rename, the small model's title) would be overwritten by
        the stale copy. The stored title is therefore re-read and kept.
        """
        latest = await self._session_store.get(session.id)
        if latest is not None and latest.title != session.title:
            session.title = latest.title
        await self._session_store.save(session, expected_version=stored_version)

    async def _persist_partial(
        self,
        session: Session,
        stored_version: int,
        session_id: str,
        messages: Sequence[BaseMessage],
        flushed: int,
        run_id: str,
    ) -> None:
        """Save what a failed or cancelled run produced, so history keeps the user's message.

        ``messages[:flushed]`` are already in the transcript. An unsaved trailing assistant
        message whose tool calls never ran is dropped: stored as is, the next model call would
        be rejected for tool calls without responses. This is best effort and never replaces
        the original error with a storage error.
        """
        keep = list(messages[flushed:])
        if keep and isinstance(keep[-1], AIMessage) and keep[-1].tool_calls:
            keep.pop()
        if not keep and not flushed:
            return
        with contextlib.suppress(Exception):
            if keep:
                await self._session_store.append_messages(session_id, keep, run_id)
            session.version += 1
            await self._save_session(session, stored_version)

    async def _advise(
        self,
        tool_call: Mapping[str, Any],
        *,
        request: str | None,
        run_id: str,
        session_id: str,
        parent_run_id: str | None,
    ) -> Advice:
        """Ask the advisor about a gated call and announce its verdict. Never raises: an advisor
        that fails or hangs leaves the decision to the human."""
        assert self._advisor is not None
        try:
            advice = await asyncio.wait_for(
                self._advisor.advise(
                    str(tool_call["name"]), dict(tool_call["args"]), request=request
                ),
                timeout=_ADVISOR_SECONDS,
            )
        except Exception as exc:
            advice = Advice(Verdict.ASK, f"auto mode could not decide ({type(exc).__name__})")
        if advice.usage is not None:  # the advisor's model call is this conversation's spend too
            await self._emit(
                EventType.MODEL_USAGE,
                run_id=run_id,
                session_id=session_id,
                parent_run_id=parent_run_id,
                data=dict(advice.usage),
            )
        await self._emit(
            EventType.APPROVAL_AUTO,
            run_id=run_id,
            session_id=session_id,
            parent_run_id=parent_run_id,
            data={
                "tool": str(tool_call["name"]),
                "tool_call_id": str(tool_call["id"]),
                "verdict": advice.verdict.value,
                "reason": advice.reason,
            },
        )
        return advice

    async def _await_approval(
        self,
        tool_call: Mapping[str, Any],
        *,
        run_id: str,
        session_id: str,
        user_id: str,
        parent_run_id: str | None,
        note: str | None = None,
    ) -> ApprovalRequest:
        """Announce a gated call, wait for its decision, and announce the outcome."""
        assert self._approvals is not None
        request = self._approvals.create(
            run_id=run_id,
            session_id=session_id,
            principal=user_id,
            tool=str(tool_call["name"]),
            tool_call_id=str(tool_call["id"]),
            args=dict(tool_call["args"]),
        )
        await self._emit(
            EventType.APPROVAL_REQUIRED,
            run_id=run_id,
            session_id=session_id,
            parent_run_id=parent_run_id,
            data={
                "approval_id": request.id,
                "tool": request.tool,
                "tool_call_id": request.tool_call_id,
                "args": dict(request.args),
                **({"note": note} if note else {}),
            },
        )
        decided = await self._approvals.wait(request.id)
        await self._emit(
            EventType.APPROVAL_RESOLVED,
            run_id=run_id,
            session_id=session_id,
            parent_run_id=parent_run_id,
            data={
                "approval_id": request.id,
                "tool_call_id": request.tool_call_id,
                "status": decided.status.value,
                **({"answer": decided.answer} if decided.answer is not None else {}),
            },
        )
        return decided

    async def _ask_user(
        self,
        tool_call: Mapping[str, Any],
        *,
        run_id: str,
        session_id: str,
        user_id: str,
        parent_run_id: str | None,
    ) -> ToolExecutionResult:
        """Put an ``ask_user`` question to the human, as an approval whose answer is text."""
        if self._approvals is None:
            return _rejected_result(
                tool_call, "nobody can be asked here; decide yourself and say what you assumed"
            )
        decided = await self._await_approval(
            tool_call,
            run_id=run_id,
            session_id=session_id,
            user_id=user_id,
            parent_run_id=parent_run_id,
        )
        if decided.status is not ApprovalStatus.APPROVED or not decided.answer:
            return _rejected_result(tool_call, "the user dismissed the question without answering")
        call_id = str(tool_call["id"])
        return ToolExecutionResult(
            tool_call_id=call_id,
            tool_name="ask_user",
            message=ToolMessage(
                content=f"The user answered: {decided.answer}", tool_call_id=call_id
            ),
            success=True,
        )

    async def _within(self, deadline: float, factory: Callable[[], Awaitable[_T]]) -> _T:
        """Await ``factory()`` but never past the run's wall-clock ``deadline``.

        The awaitable is built lazily so an already-expired deadline never leaves a
        never-awaited coroutine behind. Only the timeout *this* scope set is converted;
        a ``TimeoutError`` raised by the provider itself propagates unchanged.
        """
        remaining = deadline - time.monotonic()
        limit = self._agent.limits.max_runtime_seconds
        if remaining <= 0:
            raise RuntimeDeadlineExceeded(f"Run exceeded its {limit}s runtime limit")
        scope = asyncio.timeout(remaining)
        try:
            async with scope:
                return await factory()
        except TimeoutError as exc:
            if scope.expired():
                raise RuntimeDeadlineExceeded(f"Run exceeded its {limit}s runtime limit") from exc
            raise

    def _check_cancelled(self, cancel: CancellationToken | None) -> None:
        if cancel is not None:
            cancel.raise_if_cancelled()

    def _tool_output_emitter(
        self,
        *,
        run_id: str,
        session_id: str,
        parent_run_id: str | None,
        tool_calls: Sequence[Mapping[str, Any]],
    ) -> Callable[[str, str, str], Awaitable[None]] | None:
        """Build the batch's live-output hook, or ``None`` when no bus is wired.

        With no bus there is no sink, so streaming tools fall back to their unchanged
        (no live output) behaviour.
        """
        if self._event_bus is None:
            return None

        names = {str(tool_call["id"]): str(tool_call["name"]) for tool_call in tool_calls}

        async def emit(tool_call_id: str, stream: str, chunk: str) -> None:
            await self._emit(
                EventType.TOOL_OUTPUT,
                run_id=run_id,
                session_id=session_id,
                parent_run_id=parent_run_id,
                data={
                    "tool": names.get(tool_call_id),
                    "tool_call_id": tool_call_id,
                    "stream": stream,
                    "chunk": chunk,
                },
            )

        return emit

    async def _emit(
        self,
        event_type: EventType,
        *,
        run_id: str,
        session_id: str,
        data: Mapping[str, Any],
        parent_run_id: str | None = None,
    ) -> None:
        """Publish an event if a bus is wired.

        A failing bus must never break a run: publishing is best-effort and any error it
        raises is swallowed.
        """
        if self._event_bus is None:
            return

        event = AgentEvent.create(
            event_type,
            run_id=run_id,
            session_id=session_id,
            sequence=0,
            data=data,
            parent_run_id=parent_run_id,
        )
        with contextlib.suppress(Exception):
            await self._event_bus.publish(event)

    async def _checkpoint(
        self,
        checkpoint_store: CheckpointStore | None,
        *,
        run_id: str,
        session_id: str,
        step: int,
        tool_call_count: int,
        status: CheckpointStatus,
    ) -> None:
        """Persist a checkpoint at a loop boundary when a store is wired."""
        if checkpoint_store is None:
            return
        await checkpoint_store.save(
            Checkpoint(
                run_id=run_id,
                session_id=session_id,
                step=step,
                tool_call_count=tool_call_count,
                status=status,
                created_at=datetime.now(UTC).isoformat(),
            )
        )


#: An advisor slower than this counts as "could not decide" and the human is asked.
_ADVISOR_SECONDS = 45.0


def _request_text(messages: Sequence[BaseMessage]) -> str | None:
    """What the user asked for in this run (its first message), shortened for an advisor."""
    for message in messages:
        if isinstance(message, HumanMessage):
            return content_text(message.content)[:2000]
    return None


_NO_VISION = " (not shown: this model does not accept images; switch to one that does with /model)"


def _user_message(message: str, images: Sequence[Image]) -> HumanMessage:
    """A user turn: plain text, or the images first and then the text (as stored and replayed).

    The images' original names ride in ``additional_kwargs`` (no provider sends that for a user
    message) so the transcript can show them instead of the content hash.
    """
    if not images:
        return HumanMessage(content=message)
    blocks: list[str | dict[str, Any]] = [image_block(i.data, i.mime) for i in images]
    if message:
        blocks.append({"type": "text", "text": message})
    return HumanMessage(content=blocks, additional_kwargs={"image_names": [i.name for i in images]})


def _rejected_result(
    tool_call: Mapping[str, Any], reason: str = "the user rejected this tool call"
) -> ToolExecutionResult:
    """The outcome of a call that did not get approved: an error the model can read."""
    call_id = str(tool_call["id"])
    return ToolExecutionResult(
        tool_call_id=call_id,
        tool_name=str(tool_call["name"]),
        message=ToolMessage(content=f"Error: {reason}", tool_call_id=call_id, status="error"),
        success=False,
        error=reason,
    )


def _with_summary(parts: Sequence[str], summary: str | None) -> list[str]:
    """The system parts with a compaction summary right after the base prompt (never cut first)."""
    if summary is None:
        return list(parts)
    return [*parts[:1], summary, *parts[1:]]


#: Starts the note a conversation gets when it continues in another folder (P59). The runtime
#: adds it as a human-role message; UIs and the turn list skip it.
MOVED_HEADER = "[This conversation moved folders]"


#: What the model reads for a call whose run died while it ran (P54).
OUTCOME_UNKNOWN = (
    "Error: outcome unknown. The run stopped while this call was running, so its result was "
    "never recorded. It was not run again: check its effect before repeating it."
)


def answer_dangling_calls(history: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Give every tool call without a result (its run died mid-call) an outcome-unknown one.

    The stand-in goes right after the call's other results, so the pairs stay valid for the
    provider and the model learns the side effect may have happened.
    """
    out: list[BaseMessage] = []
    waiting: list[str] = []  # call ids of the last assistant message still without a result

    def close() -> None:
        out.extend(
            ToolMessage(content=OUTCOME_UNKNOWN, tool_call_id=i, status="error") for i in waiting
        )
        waiting.clear()

    for message in history:
        if isinstance(message, ToolMessage) and message.tool_call_id in waiting:
            waiting.remove(message.tool_call_id)
        elif not isinstance(message, ToolMessage):
            close()
            if isinstance(message, AIMessage):
                waiting.extend(str(c["id"]) for c in message.tool_calls)
        out.append(message)
    close()
    return out
