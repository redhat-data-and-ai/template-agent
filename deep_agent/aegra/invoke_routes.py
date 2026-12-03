"""``POST /invoke`` — headless agent invocation with policy-based auto-approve.

External callers (scripts, CI, webhooks) reach this through Gateway → Agent
Engine, which only forwards. All execution and auto-approve logic lives in
``deep_agent.headless`` and is shared with the Temporal worker.

Disabled unless ``HEADLESS_INVOKE_ENABLED=true``.

* **async** (``"async": true``): returns ``thread_id`` / ``run_id``
  immediately and keeps driving the run in the background. Poll
  ``GET /threads/{thread_id}`` (``status`` and ``metadata.headless_status``)
  and read the answer from ``GET /threads/{thread_id}/state``.
* **sync** (default): streams the run's SSE events, approving pauses inline.
  Intermediate ``end`` frames between approved runs are dropped; the final
  ``event: headless`` frame carries the result.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator, Coroutine
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from deep_agent.aegra.auth_helpers import authenticated_user_id, check_ldap_role
from deep_agent.headless.client import (
    CallerToken,
    LoopbackClient,
    LoopbackError,
    NoAuthToken,
    TokenSource,
)
from deep_agent.headless.policy import (
    ApprovePolicy,
    agent_policy,
    clamp_max_approvals,
)
from deep_agent.headless.runner import (
    HeadlessRequest,
    HeadlessRunner,
    build_run_body,
)
from deep_agent.src.settings import settings
from deep_agent.utils.pylogger import get_python_logger

logger = get_python_logger()

router = APIRouter(tags=["headless"])

_background_tasks: set[asyncio.Task[None]] = set()


def _spawn(coro: Coroutine[Any, Any, None]) -> None:
    """Run ``coro`` in the background, keeping a reference until it ends."""
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


class InvokeBody(BaseModel):
    """Request body; field names match Agent Engine's ``InvokeRequest``."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    message: str | None = None
    input: dict[str, Any] | None = None
    thread_id: str | None = None
    metadata: dict[str, Any] | None = None
    async_mode: bool = Field(default=False, alias="async")
    auto_approve: bool = False
    approve_policy: ApprovePolicy | None = None
    max_approvals: int | None = Field(default=None, ge=1, le=1000)
    timeout: int | None = Field(default=None, ge=10, le=3600)
    consent_accepted: bool = False


def _token_source(request: Request) -> TokenSource:
    from deep_agent.aegra.auth import ENABLE_AUTH

    if not ENABLE_AUTH:
        return NoAuthToken()
    authorization = request.headers.get("authorization", "")
    refresh = request.headers.get("x-user-refresh-token", "")
    return CallerToken(authorization[7:], refresh)


async def _ensure_consent(user_id: str, consent_accepted: bool) -> None:
    """Enforce per-agent consent; record it when the caller accepts."""
    from deep_agent.aegra.personalization_routes import _get_repo

    repo = _get_repo()
    try:
        record = await repo.get_consent_status(user_id)
        if record and record.action == "approved":
            return
        if consent_accepted:
            await repo.store_consent(user_id, "approved")
            logger.info("headless_consent_recorded", user_id=user_id[:8])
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


_SSE_FRAME_END = re.compile(rb"\r\n\r\n|\n\n|\r\r")


async def _without_end_frames(chunks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    """Pass SSE frames through, dropping ``event: end`` frames.

    Frames may end with ``\\r\\n\\r\\n`` (Aegra's heartbeat), ``\\n\\n`` or
    ``\\r\\r``, so split on whichever blank line comes first.
    """
    buffer = b""
    async for chunk in chunks:
        buffer += chunk
        while match := _SSE_FRAME_END.search(buffer):
            frame, buffer = buffer[: match.start()], buffer[match.end() :]
            if frame.lstrip().startswith(b"event: end"):
                continue
            yield frame + match.group()
    if buffer.strip() and not buffer.lstrip().startswith(b"event: end"):
        yield buffer


@router.post("/invoke", response_model=None)
async def invoke(
    body: InvokeBody, request: Request
) -> JSONResponse | StreamingResponse:
    """Run the agent headless; auto-approve HITL pauses by policy."""
    if not settings.HEADLESS_INVOKE_ENABLED:
        raise HTTPException(404, "Not Found")
    if not body.message and not body.input:
        raise HTTPException(400, "message or input is required")

    # check_ldap_role validates the token first (401 on expired/invalid),
    # so authenticated_user_id only ever sees a valid token.
    username = await check_ldap_role(request)
    owner = await authenticated_user_id(request, reject_anonymous=True)
    await _ensure_consent(username, body.consent_accepted)

    req = HeadlessRequest(
        run_body=build_run_body(
            message=body.message,
            input_=body.input,
            configurable={"user_id": username},
            run_metadata={
                **(body.metadata or {}),
                "user_id": username,
                "source": "webhook",
            },
        ),
        metadata={"source": "webhook", "owner": owner, "user_identity": username},
        policy=agent_policy().narrow(body.approve_policy),
        auto_approve=body.auto_approve,
        max_approvals=clamp_max_approvals(body.max_approvals),
        timeout_s=body.timeout or settings.HEADLESS_TIMEOUT_SECONDS,
        thread_id=body.thread_id,
    )
    _validate_run_body(req.run_body)
    client = LoopbackClient(_token_source(request))
    runner = HeadlessRunner(
        client, poll_interval=settings.HEADLESS_POLL_INTERVAL_SECONDS
    )
    try:
        thread_id, run_id = await runner.start(req)
    except LoopbackError as exc:
        await client.aclose()
        raise _http_error(exc) from exc
    except Exception:
        await client.aclose()
        raise

    if body.async_mode:
        return _start_background(runner, client, req, thread_id, run_id)
    return StreamingResponse(
        _stream(runner, client, req, thread_id, run_id),
        media_type="text/event-stream",
        headers={"X-Thread-ID": thread_id},
    )


def _start_background(
    runner: HeadlessRunner,
    client: LoopbackClient,
    req: HeadlessRequest,
    thread_id: str,
    run_id: str,
) -> JSONResponse:
    async def _drive() -> None:
        try:
            async for _event in runner.drive(req, thread_id, run_id):
                pass
        except Exception as exc:
            logger.error(
                "headless_background_failed", thread_id=thread_id, exc_info=True
            )
            # The runner never reached its own bookkeeping; record the
            # failure so callers polling the thread can see it stopped.
            try:
                await client.patch_thread_metadata(
                    thread_id,
                    {
                        "headless_status": "failed:background_error",
                        "headless_error": str(exc)[:200],
                    },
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
            "poll_url": f"/threads/{thread_id}",
            "result_url": f"/threads/{thread_id}/state",
        },
        headers={"X-Thread-ID": thread_id},
    )


async def _stream(
    runner: HeadlessRunner,
    client: LoopbackClient,
    req: HeadlessRequest,
    thread_id: str,
    run_id: str,
) -> AsyncIterator[bytes]:
    deadline = time.monotonic() + req.timeout_s
    events = runner.drive(req, thread_id, run_id)
    current = run_id
    finished = False
    reason = "client_disconnected"
    try:
        async for event in events:
            if event.kind == "run_started":
                current = event.run_id
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    continue
                try:
                    async with asyncio.timeout(remaining):
                        async for chunk in _without_end_frames(
                            client.stream_run(thread_id, event.run_id)
                        ):
                            yield chunk
                except TimeoutError:
                    pass  # runner sees the deadline next and cancels the run
            elif event.kind == "approved" and event.decision:
                # event.run_id is the resumed run; track it before yielding so
                # a disconnect here cancels the run that is actually active.
                current = event.run_id
                yield _sse(
                    "headless",
                    {
                        "type": "approved",
                        "run_id": event.run_id,
                        "actions": event.decision.action_count,
                        "tools": list(event.decision.tools),
                    },
                )
            elif event.kind == "finished" and event.result:
                finished = True
                yield _sse("headless", {"type": "finished", **event.result.as_dict()})
    except LoopbackError as exc:
        reason = "stream_error"
        yield _sse("error", {"detail": f"Agent run failed: {exc.detail}"})
    finally:
        if finished:
            await client.aclose()
        else:
            # The caller is gone (or the stream broke) before the runner
            # finished: stop the run and say why, instead of leaving it
            # running or paused with no status. Runs as a task because a
            # disconnect cancels this generator.
            _spawn(_abandon(events, client, thread_id, current, reason))


async def _abandon(
    events: AsyncIterator[Any],
    client: LoopbackClient,
    thread_id: str,
    run_id: str,
    reason: str,
) -> None:
    """Cancel an unfinished sync run and record why it stopped."""
    try:
        aclose = getattr(events, "aclose", None)
        if aclose is not None:
            await aclose()
        await client.cancel_run(thread_id, run_id)
        await client.patch_thread_metadata(
            thread_id, {"headless_status": f"cancelled:{reason}"}
        )
        logger.info("headless_run_abandoned", thread_id=thread_id, reason=reason)
    except Exception:
        logger.warning("headless_abandon_failed", thread_id=thread_id, exc_info=True)
    finally:
        await client.aclose()
