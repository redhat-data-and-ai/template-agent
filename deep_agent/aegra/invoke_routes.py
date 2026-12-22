"""``POST /invoke`` — headless agent invocation with policy-based auto-approve.

For external callers (scripts, CI, webhooks), directly or through a proxy in
front of the agent. All execution and auto-approve logic lives in
``deep_agent.headless`` and is shared with the Temporal worker.

Disabled unless ``HEADLESS_INVOKE_ENABLED=true``: the route is not registered
at all (see ``http_app``), and the handler also refuses with 404.

* **async** (``"async": true``): returns ``thread_id`` / ``run_id``
  immediately and keeps driving the run in the background. ``poll_url`` is
  the run (its ``status`` ends in ``success``, ``error`` or ``interrupted``);
  ``status_url`` is the thread, whose ``metadata.headless_status`` holds the
  headless outcome; ``result_url`` is the thread state with the answer.
* **sync** (default): streams the run's SSE events, approving pauses inline.
  Intermediate ``end`` frames between approved runs are dropped and the
  stream closes with the last run's ``end``, like a plain run's stream.
  With ``"headless_events": true`` it also sends ``event: headless`` frames
  (each approval, then the result) before that ``end``.

Request body: ``message`` or ``input`` starts a run, ``thread_id`` +
``command`` resumes a paused one, and ``stream_mode`` (default ``updates``),
``assistant_id`` and ``config`` are honoured.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator, Callable, Coroutine
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from starlette.datastructures import MutableHeaders

from deep_agent.aegra.auth_helpers import authenticated_user_id, check_ldap_role
from deep_agent.headless.client import (
    CallerToken,
    LoopbackClient,
    LoopbackError,
    NoAuthToken,
    TokenSource,
    check_path_segment,
)
from deep_agent.headless.interrupts import extract_interrupts
from deep_agent.headless.policy import (
    ApprovePolicy,
    agent_policy,
    clamp_max_approvals,
)
from deep_agent.headless.runner import (
    HeadlessRequest,
    HeadlessRunner,
    build_run_body,
    resumed_from,
)
from deep_agent.src.settings import settings
from deep_agent.utils.pylogger import get_python_logger

logger = get_python_logger()

router = APIRouter(tags=["headless"])

_background_tasks: set[asyncio.Task[None]] = set()
# How long abandon waits for an interrupted resume POST to answer.
_RESUME_SETTLE_TIMEOUT_S = 30.0
# Default stream mode for new runs; a request can set its own ``stream_mode``.
_DEFAULT_STREAM_MODE = "updates"
# Run status sent in a synthesized ``end`` frame when the last run's own
# ``end`` was not seen (e.g. the stream was cut at the deadline).
_END_STATUS = {
    "success": "success",
    "error": "error",
    "timeout": "timeout",
    "stopped": "interrupted",
}


def _spawn(coro: Coroutine[Any, Any, None]) -> None:
    """Run ``coro`` in the background, keeping a reference until it ends."""
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


class InvokeBody(BaseModel):
    """Request body for ``POST /invoke``. Unknown fields are ignored."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    message: str | None = None
    input: dict[str, Any] | None = None
    # Resume a paused run on ``thread_id`` (e.g. a human approval).
    command: dict[str, Any] | None = None
    thread_id: str | None = None
    metadata: dict[str, Any] | None = None
    assistant_id: str | None = None
    stream_mode: str | list[str] | None = None
    config: dict[str, Any] | None = None
    async_mode: bool = Field(default=False, alias="async")
    auto_approve: bool = False
    approve_policy: ApprovePolicy | None = None
    max_approvals: int | None = Field(default=None, ge=1, le=1000)
    timeout: int | None = Field(default=None, ge=10, le=3600)
    consent_accepted: bool = False
    # Opt in to ``event: headless`` frames in the sync stream. Off by default
    # so the stream carries only the run's own frames.
    headless_events: bool = False

    @field_validator("thread_id")
    @classmethod
    def _thread_id_is_one_segment(cls, value: str | None) -> str | None:
        """Reject IDs that would escape their URL path segment (422)."""
        # Empty means "no thread" to the route, so only check real IDs.
        return check_path_segment(value) if value else value


def _stream_mode(body: InvokeBody) -> str | list[str] | None:
    """The caller's stream mode, else the default for this kind of request.

    New runs (``message``/``input``) default to ``updates``; a ``command``
    resume is left on Aegra's own default.
    """
    if body.stream_mode is not None:
        return body.stream_mode
    return None if body.command is not None else _DEFAULT_STREAM_MODE


def _token_source(request: Request) -> TokenSource:
    from deep_agent.aegra.auth import ENABLE_AUTH

    if not ENABLE_AUTH:
        return NoAuthToken()
    authorization = request.headers.get("authorization", "")
    refresh = request.headers.get("x-user-refresh-token", "")
    return CallerToken(authorization[7:], refresh)


async def _invoke_identity(request: Request, tokens: TokenSource) -> tuple[str, str]:
    try:
        username = await check_ldap_role(request)
    except HTTPException as exc:
        if (
            exc.status_code != 401
            or exc.detail != "Token expired"
            or not isinstance(tokens, CallerToken)
        ):
            raise
        try:
            recovered = await tokens.recover_pending()
        except LoopbackError as refresh_error:
            raise HTTPException(
                refresh_error.status_code, refresh_error.detail
            ) from refresh_error
        if recovered is None:
            raise
        headers = MutableHeaders(raw=list(request.headers.raw))
        headers.update(recovered)
        request = Request(
            {**request.scope, "headers": headers.raw}, receive=request.receive
        )
        username = await check_ldap_role(request)
    return username, await authenticated_user_id(request, reject_anonymous=True)


async def _ensure_consent(user_id: str, consent_accepted: bool) -> None:
    """Enforce per-agent consent; record it when the caller accepts."""
    from deep_agent.aegra.personalization_routes import _get_repo

    repo = _get_repo()
    try:
        record = await repo.get_consent_status(user_id)
        if record and record.action == "approved":
            return
        if consent_accepted:
            from deep_agent.src.audit.context import audit_actor, bind_audit_context

            # Audit envelope only; `user_id` below is the storage key and
            # must stay exactly as given.
            bind_audit_context(user=audit_actor(user_id))
            await repo.store_consent(user_id, "approved")
            logger.info("headless_consent_recorded")
            return
    except Exception as exc:
        logger.error("headless_consent_check_failed", exc_info=True)
        raise HTTPException(503, "Unable to verify agent consent") from exc
    # Aegra's error handler needs a string message; it reads the
    # machine-readable code from ``details``.
    denied = HTTPException(
        403,
        "This agent requires usage consent. "
        "Send consent_accepted: true to acknowledge.",
    )
    denied.details = {"error": "consent_required"}
    raise denied


def _http_error(exc: LoopbackError) -> HTTPException:
    if exc.status_code == 404:
        return HTTPException(404, "Thread not found")
    if exc.status_code in (400, 409):
        return HTTPException(exc.status_code, exc.detail)
    return HTTPException(502, f"Agent run failed: {exc.detail}")


def _sse(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


def _validate_run_body(run_body: dict[str, Any]) -> None:
    """Reject a run body Aegra would refuse, before any thread is created.

    Uses Aegra's own ``RunCreate`` model (e.g. metadata must be flat
    primitives), so a bad request gets a 422 instead of a 502 after the
    thread already exists.
    """
    from aegra_api.models.runs import RunCreate

    try:
        RunCreate.model_validate(run_body)
    except ValidationError as exc:
        reason = exc.errors()[0].get("msg", "invalid run request")
        raise HTTPException(422, f"Invalid request: {reason}") from None


def _check_invoke_body(body: InvokeBody) -> None:
    """Reject request shapes ``/invoke`` cannot run, before any work starts."""
    if body.command is not None:
        if body.message is not None or body.input is not None:
            raise HTTPException(
                400,
                "Send either a command to resume a paused run, or a message "
                "or input to start a new run, not both.",
            )
        if not body.thread_id:
            raise HTTPException(
                400, "A thread_id is required to resume a paused run with a command."
            )
    elif not body.message and not body.input:
        raise HTTPException(
            400,
            "Send a message or input to start a run, or a thread_id and "
            "command to resume a paused one.",
        )
    configurable = (body.config or {}).get("configurable")
    if configurable is not None and not isinstance(configurable, dict):
        raise HTTPException(
            422,
            "config.configurable must be a JSON object of key-value settings.",
        )


async def _key_resume(
    client: LoopbackClient, thread_id: str, command: dict[str, Any]
) -> dict[str, Any]:
    """Key an unkeyed resume by the thread's single pending interrupt.

    The checkpoint resume guard needs every approval keyed by interrupt ID.
    A request may send the bare decision instead; when exactly one
    interrupt is pending there is no doubt which one it answers. Anything
    else is passed through unchanged for the guard to judge.
    """
    resume = command.get("resume")
    if resume is None:
        return command
    state = await client.get_state(thread_id)
    pending = [str(item["id"]) for item in extract_interrupts(state) if item.get("id")]
    if (
        isinstance(resume, dict)
        and resume
        and all(key in pending or _INTERRUPT_ID.fullmatch(key) for key in resume)
    ):
        # Already keyed. A stale interrupt ID stays as sent so the resume
        # guard rejects it, instead of being retargeted at another interrupt.
        return command
    if len(pending) != 1:
        return command
    return {**command, "resume": {pending[0]: resume}}


# LangGraph interrupt IDs are xxh3_128 hex digests.
_INTERRUPT_ID = re.compile(r"[0-9a-f]{32}")
_SSE_FRAME_END = re.compile(rb"\r\n\r\n|\n\n|\r\r")


async def _without_end_frames(
    chunks: AsyncIterator[bytes],
    on_end: Callable[[bytes], None] | None = None,
) -> AsyncIterator[bytes]:
    r"""Pass SSE frames through, holding back ``event: end`` frames.

    Each ``end`` frame goes to ``on_end`` instead of the output, so the
    caller can send only the last one once the whole chain is done.

    Frames may end with ``\r\n\r\n`` (Aegra's heartbeat), ``\n\n`` or
    ``\r\r``, so split on whichever blank line comes first. An unterminated
    fragment left when the stream ends is dropped, as the SSE spec does:
    forwarding it would merge it with the next event we send.
    """
    buffer = b""
    async for chunk in chunks:
        buffer += chunk
        while match := _SSE_FRAME_END.search(buffer):
            frame, buffer = buffer[: match.start()], buffer[match.end() :]
            if frame.lstrip().startswith(b"event: end"):
                if on_end is not None:
                    on_end(frame + match.group())
                continue
            yield frame + match.group()
    if buffer.strip():
        logger.warning("headless_stream_partial_frame_dropped", size=len(buffer))


async def _until_deadline(
    chunks: AsyncIterator[bytes], deadline: float
) -> AsyncIterator[bytes]:
    """Yield chunks until ``deadline`` (a ``time.monotonic()`` value).

    The timeout covers only the wait for the next chunk, never the ``yield``.
    While suspended at a yield the task is in the caller's code (e.g.
    Starlette sending to a slow client); a timeout firing there would cancel
    the whole response instead of ending this stream.
    """
    iterator = aiter(chunks)
    try:
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                async with asyncio.timeout(remaining):
                    chunk = await anext(iterator)
            except (StopAsyncIteration, TimeoutError):
                return
            yield chunk
    finally:
        aclose = getattr(iterator, "aclose", None)
        if aclose is not None:
            await aclose()


@router.post(
    "/invoke",
    response_model=None,
    responses={
        400: {"description": "Missing message, input or command"},
        404: {"description": "Headless invocation is disabled"},
        422: {"description": "Invalid run input"},
        503: {"description": "Unable to store consent"},
    },
)
async def invoke(
    body: InvokeBody, request: Request
) -> JSONResponse | StreamingResponse:
    """Run the agent headless; auto-approve HITL pauses by policy."""
    if not settings.HEADLESS_INVOKE_ENABLED:
        raise HTTPException(404, "Not Found")
    _check_invoke_body(body)

    tokens = _token_source(request)
    username, owner = await _invoke_identity(request, tokens)
    await _ensure_consent(username, body.consent_accepted)

    req = HeadlessRequest(
        run_body=build_run_body(
            message=body.message,
            # An empty input means "use message" (the guard above treats it so).
            input_=body.input or None,
            command=body.command,
            configurable={"user_id": username},
            config=body.config,
            run_metadata={
                **(body.metadata or {}),
                "user_id": username,
                "source": "webhook",
            },
            assistant_id=body.assistant_id,
            stream_mode=_stream_mode(body),
        ),
        metadata={"source": "webhook", "owner": owner, "user_identity": username},
        policy=agent_policy().narrow(body.approve_policy),
        auto_approve=body.auto_approve,
        max_approvals=clamp_max_approvals(body.max_approvals),
        timeout_s=body.timeout or settings.HEADLESS_TIMEOUT_SECONDS,
        thread_id=body.thread_id,
    )
    _validate_run_body(req.run_body)
    client = LoopbackClient(tokens)
    runner = HeadlessRunner(
        client, poll_interval=settings.HEADLESS_POLL_INTERVAL_SECONDS
    )
    try:
        if body.command is not None and body.thread_id:
            req.run_body["command"] = await _key_resume(
                client, body.thread_id, body.command
            )
        thread_id, run_id = await runner.start(req)
    except LoopbackError as exc:
        await client.aclose()
        raise _http_error(exc) from exc
    except BaseException:
        # Includes cancellation (caller gone during startup): nothing owns
        # the client yet, so close it here.
        await client.aclose()
        raise

    if body.async_mode:
        return _start_background(runner, client, req, thread_id, run_id)
    state = _DriveState(run_id, headless_events=body.headless_events)
    return _HeadlessStream(
        _stream(runner, client, req, thread_id, run_id, state=state),
        on_unread=lambda: _abandon(
            None, runner, client, thread_id, state, "client_disconnected"
        ),
        state=state,
        media_type="text/event-stream",
        headers={"X-Thread-ID": thread_id},
    )


class _HeadlessStream(StreamingResponse):
    """SSE response that still cleans up when its body is never read.

    ``_stream`` owns cleanup once it runs, but it only runs when the server
    first reads the body. If the caller disconnects before that (e.g. while
    the response headers are being sent), the generator never starts and the
    run would be left going with an open client. ``on_unread`` covers that.
    """

    def __init__(
        self,
        content: AsyncIterator[bytes],
        *,
        on_unread: Callable[[], Coroutine[Any, Any, None]],
        state: _DriveState,
        **kwargs: Any,
    ) -> None:
        """Wrap ``content``; ``state.started`` tells whether it was read."""
        super().__init__(content, **kwargs)
        self._on_unread = on_unread
        self._state = state

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        """Send the response; clean up if the body was never started."""
        try:
            await super().__call__(scope, receive, send)
        finally:
            if not self._state.started:
                _spawn(self._on_unread())


def _start_background(
    runner: HeadlessRunner,
    client: LoopbackClient,
    req: HeadlessRequest,
    thread_id: str,
    run_id: str,
) -> JSONResponse:
    async def _drive() -> None:
        current = run_id
        try:
            async for event in runner.drive(req, thread_id, run_id):
                current = event.run_id or current
        except Exception as exc:
            logger.error(
                "headless_background_failed", thread_id=thread_id, exc_info=True
            )
            # The runner never reached its own bookkeeping; record the
            # failure so callers polling the thread can see it stopped.
            try:
                await _record_cleanup(
                    client,
                    thread_id,
                    current,
                    "failed:background_error",
                    headless_error=str(exc)[:200],
                )
            except Exception:
                logger.warning("headless_background_record_failed", thread_id=thread_id)
        finally:
            await client.aclose()

    _spawn(_drive())
    return JSONResponse(
        {
            "thread_id": thread_id,
            "run_id": run_id,
            "status": "pending",
            "poll_url": f"/threads/{thread_id}/runs/{run_id}",
            "status_url": f"/threads/{thread_id}",
            "result_url": f"/threads/{thread_id}/state",
        },
        headers={"X-Thread-ID": thread_id},
    )


class _DriveState:
    """What the stream driver has got to, shared with the response side."""

    def __init__(self, run_id: str, *, headless_events: bool = False) -> None:
        self.current = run_id
        self.headless_events = headless_events
        self.started = False  # _stream has begun (it then owns cleanup)
        self.finished = False
        self.reason = "client_disconnected"
        # ``end`` frame of the run being streamed, sent after the result.
        self.last_end: bytes | None = None
        self.end_status = "error"

    def keep_end(self, frame: bytes) -> None:
        """Remember the latest ``end`` frame (see ``_without_end_frames``)."""
        self.last_end = frame

    def send_headless(
        self, out: asyncio.Queue[bytes | None], data: dict[str, Any]
    ) -> None:
        """Queue an ``event: headless`` frame if the caller opted in."""
        if self.headless_events:
            out.put_nowait(_sse("headless", data))

    def end_frame(self) -> bytes:
        """The ``end`` frame closing the stream: the last run's, or a stand-in."""
        return self.last_end or _sse("end", {"status": self.end_status})


async def _drive_stream(
    runner: HeadlessRunner,
    client: LoopbackClient,
    req: HeadlessRequest,
    thread_id: str,
    run_id: str,
    out: asyncio.Queue[bytes | None],
    state: _DriveState,
) -> None:
    """Drive the runner and queue SSE frames for the response.

    Runs as its own task so the runner keeps to its deadline even when the
    caller reads slowly: frames go into an unbounded queue, never straight
    to the socket. The queue holds at most one run's output, which the
    deadline already bounds.
    """
    deadline = time.monotonic() + req.timeout_s
    events = runner.drive(req, thread_id, run_id)
    try:
        async for event in events:
            if event.kind == "run_started":
                state.current = event.run_id
                state.last_end = None  # an earlier run's end is not the last
                async for chunk in _until_deadline(
                    _without_end_frames(
                        client.stream_run(thread_id, event.run_id), state.keep_end
                    ),
                    deadline,
                ):
                    out.put_nowait(chunk)
                # At the deadline the runner sees it next and cancels the run.
            elif event.kind == "approved" and event.decision:
                # event.run_id is the resumed run; track it before queueing so
                # a disconnect here cancels the run that is actually active.
                state.current = event.run_id
                state.send_headless(
                    out,
                    {
                        "type": "approved",
                        "run_id": event.run_id,
                        "actions": event.decision.action_count,
                        "tools": list(event.decision.tools),
                    },
                )
            elif event.kind == "finished" and event.result:
                state.finished = True
                state.end_status = _END_STATUS.get(event.result.status, "error")
                state.send_headless(out, {"type": "finished", **event.result.as_dict()})
    except LoopbackError as exc:
        state.reason = "stream_error"
        out.put_nowait(_sse("error", {"detail": f"Agent run failed: {exc.detail}"}))
    except httpx.HTTPError as exc:
        # The loopback connection broke (e.g. ReadError) while the caller is
        # still connected; a caller disconnect cancels this task instead.
        state.reason = "stream_error"
        out.put_nowait(
            _sse("error", {"detail": f"Agent stream failed: {type(exc).__name__}"})
        )
    except Exception as exc:
        logger.error("headless_stream_failed", thread_id=thread_id, exc_info=True)
        state.reason = "stream_error"
        out.put_nowait(
            _sse("error", {"detail": f"Agent stream failed: {type(exc).__name__}"})
        )
    finally:
        # Cancelled mid-stream, the runner is parked at a yield: close it so
        # its own cleanup runs before anyone cancels the run.
        aclose = getattr(events, "aclose", None)
        if aclose is not None:
            await aclose()
        # The stream always closes with ``end``, as a plain run's stream does.
        out.put_nowait(state.end_frame())
        out.put_nowait(None)


async def _stream(
    runner: HeadlessRunner,
    client: LoopbackClient,
    req: HeadlessRequest,
    thread_id: str,
    run_id: str,
    *,
    state: _DriveState | None = None,
) -> AsyncIterator[bytes]:
    state = state or _DriveState(run_id)
    state.started = True
    out: asyncio.Queue[bytes | None] = asyncio.Queue()
    driver = asyncio.create_task(
        _drive_stream(runner, client, req, thread_id, run_id, out, state)
    )
    try:
        while (chunk := await out.get()) is not None:
            yield chunk
    finally:
        if state.finished:
            # The run ended on its own; the caller leaving before the last
            # frame changes nothing.
            await asyncio.gather(driver, return_exceptions=True)
            await client.aclose()
        else:
            # The caller is gone (or the stream broke) before the runner
            # finished: stop the run and say why, instead of leaving it
            # running or paused with no status. Runs as a task because a
            # disconnect cancels this generator.
            _spawn(_abandon(driver, runner, client, thread_id, state, state.reason))


async def _record_cleanup(
    client: LoopbackClient,
    thread_id: str,
    run_id: str,
    status: str,
    **extra: str,
) -> None:
    """Record why ``run_id`` stopped, unless a newer run owns the thread.

    Cleanup can land late (e.g. after a slow cancel). If another run has
    started on the thread since, its status wins and this write is skipped.
    """
    latest = await client.latest_run(thread_id)
    latest_id = str((latest or {}).get("run_id") or "")
    if latest_id and latest_id != run_id:
        logger.info(
            "headless_cleanup_skipped_newer_run",
            thread_id=thread_id,
            run_id=run_id,
            newer_run_id=latest_id,
        )
        return
    await client.patch_thread_metadata(
        thread_id, {"headless_status": status, "headless_run_id": run_id, **extra}
    )


async def _active_run(client: LoopbackClient, thread_id: str, run_id: str) -> str:
    """Return the run to stop: ``run_id``, or our resume of it.

    A disconnect can land while an approval's resume request is in flight:
    the agent has started the resumed run but the stream still tracks the
    paused one. Follow resume tags from ``run_id`` so the run that is
    actually going gets cancelled.
    """
    latest = await client.latest_run(thread_id)
    latest_id = str((latest or {}).get("run_id") or "")
    if latest and latest_id != run_id and resumed_from(latest) == run_id:
        logger.info(
            "headless_abandon_follows_resume",
            thread_id=thread_id,
            run_id=run_id,
            resumed_run_id=latest_id,
        )
        return latest_id
    return run_id


async def _abandon(
    driver: asyncio.Task[None] | None,
    runner: HeadlessRunner,
    client: LoopbackClient,
    thread_id: str,
    state: _DriveState,
    reason: str,
) -> None:
    """Cancel an unfinished sync run and record why it stopped.

    ``driver`` is None when the stream never started (nothing to stop yet).
    """
    try:
        if driver is not None:
            driver.cancel()
            await asyncio.gather(driver, return_exceptions=True)
        if state.finished:
            # The driver finished the run while we were stopping it.
            return
        # A resume the driver was sending when cancelled may still create a
        # run; wait for it so that run is the one cancelled. Otherwise look
        # it up by resume tag (e.g. the resume got a 409).
        try:
            async with asyncio.timeout(_RESUME_SETTLE_TIMEOUT_S):
                run_id = await runner.in_flight_resume()
        except TimeoutError:
            logger.warning("headless_in_flight_resume_timed_out", thread_id=thread_id)
            run_id = ""
        if not run_id:
            run_id = await _active_run(client, thread_id, state.current)
        # Only say "cancelled" if the agent accepted the cancel; otherwise
        # the run may still be going, so say the cancel failed.
        cancelled = await client.cancel_run(thread_id, run_id)
        outcome = "cancelled" if cancelled else "cancel_failed"
        await _record_cleanup(client, thread_id, run_id, f"{outcome}:{reason}")
        logger.info("headless_run_abandoned", thread_id=thread_id, reason=reason)
    except Exception:
        logger.warning("headless_abandon_failed", thread_id=thread_id, exc_info=True)
    finally:
        await client.aclose()
