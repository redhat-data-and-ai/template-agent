"""Run an agent to completion without a human, auto-approving by policy.

One implementation shared by both headless entry points:

* ``POST /invoke`` (external callers)
* the Temporal worker (scheduled runs, in-process)

Loop: start (or resume) a run on the agent's own API over loopback, wait for
it to finish or pause, and when it pauses decide — default-deny — whether
every pending interrupt can be auto-approved (see ``interrupts.decide``).
Approvals are sent keyed by interrupt ID. Before each resume the pending
interrupts are re-read from the checkpoint, and a 409 from the resume guard
("no longer pending" / "active run exists") is treated as "already resumed",
so retries never double-approve.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from deep_agent.headless.client import LoopbackClient, LoopbackError
from deep_agent.headless.interrupts import (
    Decision,
    StopReason,
    decide,
    extract_interrupts,
)
from deep_agent.headless.policy import ApprovePolicy
from deep_agent.src.audit.emitter import emit_audit_event
from deep_agent.utils.pylogger import get_python_logger

logger = get_python_logger()

ASSISTANT_ID = "agent"
_ACTIVE_STATUSES = frozenset({"pending", "running"})

RunStatus = Literal["success", "error", "timeout", "stopped"]


@dataclass
class HeadlessRequest:
    """What to run and how much may be auto-approved."""

    run_body: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    policy: ApprovePolicy = field(default_factory=ApprovePolicy)
    auto_approve: bool = True
    max_approvals: int = 100
    timeout_s: int = 300
    thread_id: str | None = None
    # Same key -> same thread. Lets a retry that never heartbeated find the
    # run an earlier attempt already started instead of starting a second one.
    idempotency_key: str | None = None


@dataclass
class ResumePoint:
    """Where a retried attempt picks up: the run and the approvals already spent."""

    thread_id: str
    run_id: str
    approvals: int = 0


@dataclass
class RunResult:
    """Final outcome of a headless run."""

    thread_id: str
    run_id: str
    status: RunStatus
    output: str = ""
    approvals: int = 0
    stop_reason: StopReason | None = None
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary."""
        return {
            "thread_id": self.thread_id,
            "run_id": self.run_id,
            "status": self.status,
            "output": self.output,
            "approvals": self.approvals,
            "stop_reason": self.stop_reason.value if self.stop_reason else None,
            "detail": self.detail,
        }


_THREAD_NAMESPACE = uuid.UUID("6f1d3c52-8a4e-4b7e-9a51-2f0c6d9e4b13")

# Tag on every resume run naming the paused run it continues. Lets a retry
# or a 409 tell our own resume apart from an unrelated run on the thread.
# Stored in ``config.tags`` (tracing tags), not ``configurable``, which Aegra
# copies into the graph context.
_RESUME_TAG = "headless_resume_of:"
# Upper bound on resume hops followed when recovering (= max max_approvals).
_MAX_RESUME_HOPS = 1000


def resumed_from(run: dict[str, Any] | None) -> str:
    """Return the paused run a run resumed, from its resume tag, or ``""``."""
    tags = ((run or {}).get("config") or {}).get("tags") or []
    for tag in tags:
        if isinstance(tag, str) and tag.startswith(_RESUME_TAG):
            return tag[len(_RESUME_TAG) :]
    return ""


@dataclass
class RunEvent:
    """Progress event yielded by :meth:`HeadlessRunner.drive`."""

    kind: Literal["run_started", "approved", "finished"]
    run_id: str
    decision: Decision | None = None
    result: RunResult | None = None


def build_run_body(
    *,
    message: str | None = None,
    input_: dict[str, Any] | None = None,
    command: dict[str, Any] | None = None,
    configurable: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    run_metadata: dict[str, Any] | None = None,
    assistant_id: str | None = None,
    stream_mode: str | list[str] | None = None,
) -> dict[str, Any]:
    """Build a LangGraph run body for a headless run.

    ``command`` resumes a paused run instead of sending new input. ``config``
    holds other run config (e.g. tags); ``configurable`` is merged over its
    ``configurable`` section.

    ``configurable.interactive`` is always removed: it is how the chat UI
    tells tools such as ``clarify`` that a human can answer, and a headless
    run must never pause on a question nobody will answer.
    """
    body: dict[str, Any] = {"assistant_id": assistant_id or ASSISTANT_ID}
    if command is not None:
        body["command"] = command
    else:
        if input_ is None:
            input_ = {"messages": [{"role": "human", "content": message or ""}]}
        body["input"] = input_
    run_config = dict(config or {})
    merged = {**(run_config.get("configurable") or {}), **(configurable or {})}
    merged.pop("interactive", None)
    if merged:
        run_config["configurable"] = merged
    else:
        run_config.pop("configurable", None)
    if run_config:
        body["config"] = run_config
    if run_metadata:
        body["metadata"] = run_metadata
    if stream_mode is not None:
        body["stream_mode"] = stream_mode
    return body


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = (
            str(block.get("text", "")).strip()
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
        return "\n".join(part for part in parts if part)
    return ""


def extract_output(state: dict[str, Any]) -> str:
    """Return the text of the last AI message in a thread state."""
    messages = (state.get("values") or {}).get("messages") or []
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("type") not in (
            "ai",
            "assistant",
        ):
            continue
        content = message.get("content", "")
        if text := _message_text(content):
            return text
    return ""


# Audit event for an unattended approval decision. A headless run approves
# tool calls with nobody at the keyboard, so "who approved what tool" has no
# other record -- the decision is not a tool call and so never reaches
# AuditMiddleware.
_HITL_DECISION = "temporal_headless_approval_decision"

# Tool names on the deny path come straight from the interrupt payload, so
# they are model-generated, not drawn from a fixed set. The emitter redacts
# by key name and never truncates a value, so the cap has to happen here.
_MAX_TOOL_NAME_LEN = 64
_MAX_TOOLS_LOGGED = 20


def _safe_tool_names(tools: tuple[str, ...]) -> list[str]:
    """Bounded, sorted tool names fit to leave the process."""
    capped = [str(t)[:_MAX_TOOL_NAME_LEN] for t in sorted(tools)[:_MAX_TOOLS_LOGGED]]
    if len(tools) > _MAX_TOOLS_LOGGED:
        capped.append(f"...{len(tools) - _MAX_TOOLS_LOGGED} more")
    return capped


def _audit_decision(
    decision: Decision, thread_id: str, run_id: str, approvals: int
) -> None:
    """Record one auto-approve outcome: approved, or stopped and why.

    Tool names only, capped. The interrupt payload carries the tool's
    arguments, which are model-generated free text, so they never go near
    the emitter.

    ``run_id`` is here so a retried Temporal activity re-deciding the same
    interrupt can be told apart from a genuinely new decision.
    """
    details: dict[str, object] = {
        "thread_id": thread_id,
        "run_id": run_id,
        "approved": decision.approve,
        "tools": _safe_tool_names(decision.tools),
        "stop_reason": (decision.stop_reason.value if decision.stop_reason else None),
        "approvals_so_far": approvals,
        "outcome": "success" if decision.approve else "denied",
    }
    # _stop() never sets action_count, so on a denial it is structurally 0
    # rather than measured; reporting it there would be noise.
    if decision.approve:
        details["action_count"] = decision.action_count
    emit_audit_event(_HITL_DECISION, **details)


class HeadlessRunner:
    """Drives one headless run over a :class:`LoopbackClient`."""

    def __init__(
        self,
        client: LoopbackClient,
        *,
        poll_interval: float = 5.0,
        heartbeat: Callable[[str, str, int], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Any] = asyncio.sleep,
    ) -> None:
        """Create a runner; ``heartbeat(thread_id, run_id, approvals)`` runs every poll."""
        self._client = client
        # The thread being worked on, set as soon as it exists, so a caller
        # can report it even if starting the run fails.
        self.thread_id = ""
        # A resume POST still in flight when drive() was cancelled (see
        # in_flight_resume).
        self._resume_task: asyncio.Future[dict[str, Any]] | None = None
        # Approvals already spent by the run start() reused (see start()).
        self._reused_approvals = 0
        # Last resume point heartbeated; repeated by _keepalive().
        self._last_beat: tuple[str, str, int] | None = None
        self._poll = poll_interval
        self._heartbeat = heartbeat
        self._clock = clock
        self._sleep = sleep

    async def start(self, req: HeadlessRequest) -> tuple[str, str]:
        """Create (or reuse) the thread and start the first run."""
        if req.thread_id:
            await self._client.get_thread(req.thread_id)
            thread_id = req.thread_id
            self.thread_id = thread_id
        else:
            stable_id = (
                str(uuid.uuid5(_THREAD_NAMESPACE, req.idempotency_key))
                if req.idempotency_key
                else None
            )
            thread = await self._client.create_thread(req.metadata, thread_id=stable_id)
            thread_id = str(thread.get("thread_id") or "")
            if not thread_id:
                raise LoopbackError(502, "agent returned no thread_id")
            self.thread_id = thread_id
            if stable_id:
                # An earlier attempt may have started the run and stopped
                # before its first heartbeat: pick that run up.
                latest = await self._client.latest_run(thread_id)
                if latest and latest.get("run_id"):
                    run_id = str(latest["run_id"])
                    # It may be a resume: each hop back to the first run is
                    # an approval that attempt already made.
                    self._reused_approvals = await self._resume_depth(thread_id, latest)
                    logger.info(
                        "headless_run_reused",
                        thread_id=thread_id,
                        run_id=run_id,
                        approvals=self._reused_approvals,
                    )
                    return thread_id, run_id
        run = await self._client.start_run(thread_id, req.run_body)
        run_id = str(run.get("run_id") or "")
        if not run_id:
            raise LoopbackError(502, "agent returned no run_id")
        logger.info("headless_run_started", thread_id=thread_id, run_id=run_id)
        return thread_id, run_id

    async def run(
        self,
        req: HeadlessRequest,
        *,
        resume_from: ResumePoint | None = None,
    ) -> RunResult:
        """Run to completion and return the final result.

        ``resume_from`` continues a run started earlier (e.g. after a Temporal
        activity retry) instead of starting a new one, keeping the approvals
        already spent so ``max_approvals`` covers the whole execution.
        """
        # Fixed before any recovery I/O, so slow lookups don't extend it.
        deadline = self._clock() + req.timeout_s
        approvals_used = 0
        if resume_from:
            thread_id, run_id = resume_from.thread_id, resume_from.run_id
            approvals_used = resume_from.approvals
            # Keep-alives during the walk repeat this point, so a crash
            # mid-walk recovers from the same place.
            self._last_beat = (thread_id, run_id, approvals_used)
            # Approvals made after the last heartbeat (which still names an
            # older run) aren't counted yet: follow our own resumes forward.
            run_id, unrecorded = await self._follow_resumes(thread_id, run_id)
            approvals_used += unrecorded
        else:
            thread_id, run_id = await self.start(req)
            approvals_used = self._reused_approvals
        result: RunResult | None = None
        async for event in self.drive(
            req, thread_id, run_id, approvals_used=approvals_used, deadline=deadline
        ):
            if event.kind == "finished":
                result = event.result
        assert result is not None  # drive always ends with a finished event
        return result

    async def _follow_resumes(self, thread_id: str, run_id: str) -> tuple[str, int]:
        """Return the newest run resumed (directly or in a chain) from ``run_id``.

        Walks back from the thread's newest run through our resume tags. If
        the chain reaches ``run_id``, returns that newest run and the number
        of resumes (each one an approval). Otherwise the newest run isn't
        ours, and ``run_id`` is returned with 0.
        """
        latest = await self._client.latest_run(thread_id)
        newest = str((latest or {}).get("run_id") or "")
        current = latest
        hops = 0
        while current and str(current.get("run_id") or "") != run_id:
            parent = resumed_from(current)
            if not parent or hops >= _MAX_RESUME_HOPS:
                return run_id, 0
            hops += 1
            if parent == run_id:
                return newest, hops
            self._keepalive()
            current = await self._client.get_run(thread_id, parent)
        return run_id, 0

    async def _resume_depth(self, thread_id: str, run: dict[str, Any]) -> int:
        """Count resume hops from ``run`` back to the run that started it all.

        Each hop is one approval. Stops at the first run without our resume
        tag (the original run), at a missing run, or at ``_MAX_RESUME_HOPS``.
        """
        hops = 0
        current: dict[str, Any] | None = run
        while current and hops < _MAX_RESUME_HOPS:
            parent = resumed_from(current)
            if not parent:
                break
            hops += 1
            self._keepalive()
            try:
                current = await self._client.get_run(thread_id, parent)
            except LoopbackError:
                break  # parent gone: count what we could see
        return hops

    def _beat(self, thread_id: str, run_id: str, approvals: int) -> None:
        """Heartbeat a resume point and remember it for keep-alives."""
        self._last_beat = (thread_id, run_id, approvals)
        if self._heartbeat:
            self._heartbeat(thread_id, run_id, approvals)

    def _keepalive(self) -> None:
        """Heartbeat during long lookups without moving the resume point.

        Repeats the last point, or an empty one before there is any (which a
        retry treats as "no heartbeat" and recovers through ``start()``).
        """
        if self._heartbeat:
            self._heartbeat(*(self._last_beat or ("", "", 0)))

    async def drive(
        self,
        req: HeadlessRequest,
        thread_id: str,
        run_id: str,
        *,
        approvals_used: int = 0,
        deadline: float | None = None,
    ) -> AsyncIterator[RunEvent]:
        """Yield progress events until the run finishes, pauses for good, or times out.

        A consumer may do work between events — e.g. stream the run that was
        just started — before asking for the next one.
        """
        if deadline is None:
            deadline = self._clock() + req.timeout_s
        approvals = approvals_used
        current = run_id
        yield RunEvent("run_started", current)
        while True:
            status = await self._wait_settled(thread_id, current, deadline, approvals)
            if status is None:
                await self._client.cancel_run(thread_id, current)
                result = RunResult(
                    thread_id,
                    current,
                    "timeout",
                    approvals=approvals,
                    detail=f"run exceeded {req.timeout_s}s",
                )
                break
            if status == "success":
                state = await self._client.get_state(thread_id)
                result = RunResult(
                    thread_id,
                    current,
                    "success",
                    output=extract_output(state),
                    approvals=approvals,
                )
                break
            if status != "interrupted":
                result = RunResult(
                    thread_id,
                    current,
                    "error",
                    approvals=approvals,
                    detail=f"run ended with status '{status}'",
                )
                break

            decision = await self._decide(req, thread_id, current, approvals)
            if not decision.approve:
                result = RunResult(
                    thread_id,
                    current,
                    "stopped",
                    approvals=approvals,
                    stop_reason=decision.stop_reason,
                    detail=decision.detail,
                )
                break
            if self._clock() >= deadline:
                # The pause was seen (or decided on) after the timeout: never
                # approve past it. The run is paused, so nothing to cancel.
                result = RunResult(
                    thread_id,
                    current,
                    "timeout",
                    approvals=approvals,
                    detail=f"run exceeded {req.timeout_s}s",
                )
                break
            next_run = await self._resume(thread_id, current, decision, req.run_body)
            approvals += 1
            logger.info(
                "headless_run_approved",
                thread_id=thread_id,
                run_id=next_run,
                approval=approvals,
                actions=decision.action_count,
                tools=list(decision.tools),
            )
            yield RunEvent("approved", next_run, decision=decision)
            current = next_run
            yield RunEvent("run_started", current)

        await self._record(result)
        logger.info(
            "headless_run_finished",
            thread_id=result.thread_id,
            run_id=result.run_id,
            status=result.status,
            stop_reason=result.stop_reason.value if result.stop_reason else None,
            approvals=result.approvals,
        )
        yield RunEvent("finished", result.run_id, result=result)

    async def _decide(
        self, req: HeadlessRequest, thread_id: str, run_id: str, approvals: int
    ) -> Decision:
        decision = await self._decide_inner(req, thread_id, approvals)
        _audit_decision(decision, thread_id, run_id, approvals)
        return decision

    async def _decide_inner(
        self, req: HeadlessRequest, thread_id: str, approvals: int
    ) -> Decision:
        if not req.auto_approve:
            return Decision(
                approve=False,
                stop_reason=StopReason.AUTO_APPROVE_DISABLED,
                detail="run paused for approval and auto_approve is off",
            )
        state = await self._client.get_state(thread_id)
        decision = decide(extract_interrupts(state), req.policy)
        if decision.approve and approvals >= req.max_approvals:
            return Decision(
                approve=False,
                stop_reason=StopReason.MAX_APPROVALS_EXCEEDED,
                detail=f"reached max_approvals={req.max_approvals}",
            )
        return decision

    async def _resume(
        self,
        thread_id: str,
        current: str,
        decision: Decision,
        run_body: dict[str, Any] | None = None,
    ) -> str:
        """Send the approval; return the run that now carries the thread.

        The resumed run keeps the first run's ``assistant_id`` and
        ``stream_mode``, so a streaming caller sees one consistent format.
        """
        run_body = run_body or {}
        body: dict[str, Any] = {
            "assistant_id": run_body.get("assistant_id") or ASSISTANT_ID,
            "command": {"resume": decision.resume},
            "config": {"tags": [f"{_RESUME_TAG}{current}"]},
        }
        if run_body.get("stream_mode") is not None:
            body["stream_mode"] = run_body["stream_mode"]
        # Shielded: if drive() is cancelled mid-request the agent may still
        # create the resumed run, so let the POST finish and keep it for
        # in_flight_resume() to report which run that is.
        task = asyncio.ensure_future(self._client.start_run(thread_id, body))
        self._resume_task = task
        try:
            run = await asyncio.shield(task)
            self._resume_task = None
        except LoopbackError as exc:
            self._resume_task = None
            if exc.status_code != 409:
                raise
            # Already resumed (e.g. by a retried attempt): follow the newer
            # run only if it is a resume of this run, never an unrelated one.
            latest = await self._client.latest_run(thread_id)
            latest_id = str((latest or {}).get("run_id") or "")
            if latest_id and latest_id != current and resumed_from(latest) == current:
                return latest_id
            logger.warning(
                "headless_resume_conflict", thread_id=thread_id, detail=exc.detail
            )
            raise
        run_id = str(run.get("run_id") or "")
        if not run_id:
            raise LoopbackError(502, "agent returned no run_id for resume")
        return run_id

    async def in_flight_resume(self) -> str:
        """Return the run a resume interrupted by cancellation created, or ``""``.

        Cancelling ``drive()`` doesn't stop the agent from handling a resume
        it already received. Waits for the response so the caller can cancel
        the resumed run instead of missing it. ``""`` when
        no resume was in flight or it failed.
        """
        task, self._resume_task = self._resume_task, None
        if task is None:
            return ""
        try:
            run = await task
        except (LoopbackError, httpx.HTTPError, TimeoutError):
            logger.warning("headless_in_flight_resume_failed", exc_info=True)
            return ""
        return str(run.get("run_id") or "")

    async def _wait_settled(
        self, thread_id: str, run_id: str, deadline: float, approvals: int = 0
    ) -> str | None:
        """Poll until the run leaves pending/running; None on timeout."""
        while True:
            self._beat(thread_id, run_id, approvals)
            try:
                run = await self._client.get_run(thread_id, run_id)
                status = str(run.get("status") or "")
                if status and status not in _ACTIVE_STATUSES:
                    return status
            except LoopbackError as exc:
                if exc.status_code < 500:
                    raise
                logger.warning(
                    "headless_poll_retry", run_id=run_id, status=exc.status_code
                )
            except httpx.TransportError:
                logger.warning("headless_poll_retry", run_id=run_id, status="transport")
            remaining = deadline - self._clock()
            if remaining <= 0:
                return None
            # Never sleep past the deadline; the next poll is the last one.
            await self._sleep(min(self._poll, remaining))

    async def _record(self, result: RunResult) -> None:
        """Store the outcome on the thread so pollers can see why it stopped."""
        status: str = result.status
        if result.stop_reason:
            status = f"stopped:{result.stop_reason.value}"
        try:
            latest = await self._client.latest_run(result.thread_id)
        except (LoopbackError, httpx.HTTPError):
            latest = None  # can't tell: record anyway
        latest_id = str((latest or {}).get("run_id") or "")
        if latest_id and latest_id != result.run_id:
            # Same rule as abandon cleanup: a newer run owns the thread now,
            # and its status must not be overwritten by ours.
            logger.info(
                "headless_record_skipped_newer_run",
                thread_id=result.thread_id,
                run_id=result.run_id,
                newer_run_id=latest_id,
            )
            return
        try:
            await self._client.patch_thread_metadata(
                result.thread_id,
                {
                    "headless_status": status,
                    "headless_run_id": result.run_id,
                    "headless_approvals": result.approvals,
                },
            )
        except (LoopbackError, httpx.HTTPError):
            logger.warning("headless_record_failed", thread_id=result.thread_id)
