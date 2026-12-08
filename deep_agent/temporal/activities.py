"""Temporal activities: run the agent in this pod as the owner, with the SA token.

  - run_agent_headless: run the agent to completion, auto-approving HITL
    pauses by policy (shared ``deep_agent.headless`` runner). Heartbeats
    ``(thread_id, run_id, approvals, started_at)`` so a retried attempt
    resumes the same run and keeps the approval and time budgets.
  - update_thread_status: PATCH thread metadata with workflow_status

Calls go to this pod's Aegra authenticated as the schedule's owner, with the
service account's token (delegation tickets, see ``identity.run_identity``).
Identity failures that the owner must fix pause the schedule and fail the run
without retry.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any

import httpx
import jwt
import structlog
from temporalio import activity
from temporalio.exceptions import ApplicationError

from deep_agent.temporal.identity import identity
from deep_agent.temporal.identity.constants import (
    DELEGATION_TICKET_TTL_SECONDS,
    LOOPBACK_HTTP_TIMEOUT_SECONDS,
)
from deep_agent.temporal.identity.entities import RunReference
from deep_agent.temporal.identity.errors import IdentityError
from deep_agent.temporal.identity.run_identity import ScheduledRunIdentity
from deep_agent.temporal.models import (
    AgentCall,
    NotificationInput,
    RunAuth,
    StatusUpdateInput,
    StepResponse,
)

logger = structlog.get_logger()


def _loopback_url() -> str:
    return f"http://127.0.0.1:{identity.settings.agent_port}"


async def _pause_schedule(schedule_id: str, reason: str) -> None:
    """Pause the schedule so it stops failing on every tick.

    Keeps the schedule's note (``name | cron | created_by``); the reason is
    logged instead.
    """
    if not schedule_id:
        return
    from deep_agent.temporal.tools.workflow_tools import pause_workflow

    result = await pause_workflow(schedule_id)
    if result.get("status") == "success":
        logger.warning(
            "schedule_paused_auth_failure", schedule_id=schedule_id, reason=reason
        )
    else:
        logger.error("schedule_pause_failed", schedule_id=schedule_id, reason=reason)


def _is_temporary(exc: IdentityError) -> bool:
    """Not the owner's fault and may recover by itself.

    5xx identity errors: scheduling disabled (config), SSO, Vault or Redis
    unavailable. These fail the run and are retried; the schedule stays
    active. Everything else (owner lost access, SA removed or rejected) is
    permanent and pauses the schedule.
    """
    return int(exc.status_code) >= 500


async def _identity_failure(
    exc: IdentityError, auth: RunAuth, details: dict[str, str] | None = None
) -> ApplicationError:
    """Turn an identity error into the activity's failure.

    Permanent errors pause the schedule and are not retried.
    """
    reason = f"{type(exc).__name__}: {exc}"
    temporary = _is_temporary(exc)
    if not temporary:
        await _pause_schedule(auth.schedule_id, reason)
    args: tuple[Any, ...] = (reason, details) if details else (reason,)
    return ApplicationError(*args, type=type(exc).__name__, non_retryable=not temporary)


@asynccontextmanager
async def _agent(
    auth: RunAuth, timeout: int = LOOPBACK_HTTP_TIMEOUT_SECONDS
) -> AsyncIterator[httpx.AsyncClient]:
    """Client for this pod's Aegra, authenticated as owner + SA."""
    try:
        async with identity.run_identity.headers(
            auth.owner, auth.service_account
        ) as headers:
            async with httpx.AsyncClient(
                base_url=_loopback_url(), headers=headers, timeout=timeout
            ) as client:
                yield client
    except IdentityError as exc:
        raise await _identity_failure(exc, auth) from None


@activity.defn
async def update_thread_status(update: StatusUpdateInput) -> None:
    """Set ``workflow_status`` in thread metadata.

    Transient failures (transport errors, 429, 5xx) raise a retryable
    ApplicationError so the workflow's retry policy gets another go; the
    workflow ignores the final failure. Other 4xx responses won't succeed
    on retry, so they are logged and dropped.
    """
    try:
        async with _agent(update.auth) as client:
            resp = await client.patch(
                f"/threads/{update.thread_id}",
                json={"metadata": {"workflow_status": update.workflow_status}},
            )
    except httpx.HTTPError as exc:
        activity.logger.warning(
            "Thread status update error",
            extra={"thread_id": update.thread_id, "error": str(exc)},
        )
        raise ApplicationError(
            f"Thread status update error: {type(exc).__name__}: {exc}"
        ) from exc

    if 200 <= resp.status_code < 300:
        activity.logger.info(
            "Thread status updated",
            extra={
                "thread_id": update.thread_id,
                "workflow_status": update.workflow_status,
            },
        )
        return
    activity.logger.warning(
        "Thread status update failed",
        extra={"thread_id": update.thread_id, "status": resp.status_code},
    )
    if resp.status_code == 429 or resp.status_code >= 500:
        raise ApplicationError(
            f"Thread status update failed with HTTP {resp.status_code}"
        )


# ---------------------------------------------------------------------------
# Identity for one long-running activity
# ---------------------------------------------------------------------------

# Renew this long before the ticket's TTL ends.
_TICKET_RENEW_MARGIN_S = 60
# Renew when the SA token in the ticket has less than this left. The broker
# hands out tokens with at least its refresh skew (60s) left, so a fresh
# ticket never looks stale straight away.
_TOKEN_RENEW_MARGIN_S = 30


def _bearer_expiry(authorization: str) -> float:
    """``exp`` of a bearer JWT (wall clock), or 0 when it has none."""
    token = authorization.removeprefix("Bearer ").strip()
    try:
        claims = jwt.decode(token, options={"verify_signature": False})
    except jwt.PyJWTError:
        return 0.0
    exp = claims.get("exp")
    return float(exp) if isinstance(exp, (int, float)) else 0.0


class _RunTokens:
    """Loopback headers for a whole headless run, as owner + service account.

    ``identity.run_identity.headers`` issues one delegation ticket (TTL
    ``DELEGATION_TICKET_TTL_SECONDS``) carrying the SA token of that moment;
    it suits short calls. A headless run can last up to an hour, so issue a
    new ticket before the current one, or its token, gets close to expiry,
    and revoke the old one. Implements ``headless.client.TokenSource``.
    """

    def __init__(
        self, auth: RunAuth, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        """Bind to the run's owner and SA; nothing is issued until first use."""
        self._auth = auth
        self._clock = clock
        self._session: AbstractAsyncContextManager[dict[str, str]] | None = None
        self._headers: dict[str, str] | None = None
        self._issued_at = 0.0
        self._lock = asyncio.Lock()

    async def headers(self) -> dict[str, str]:
        """Current headers, renewing the ticket first when it is stale.

        Raises:
            IdentityError: the owner or SA can't be used (see ``_agent``).
        """
        async with self._lock:
            if self._stale():
                await self._renew()
            assert self._headers is not None
            return dict(self._headers)

    def _stale(self) -> bool:
        if self._headers is None:
            return True
        age = self._clock() - self._issued_at
        if age >= DELEGATION_TICKET_TTL_SECONDS - _TICKET_RENEW_MARGIN_S:
            return True
        expiry = _bearer_expiry(self._headers.get("Authorization", ""))
        return bool(expiry) and expiry - time.time() < _TOKEN_RENEW_MARGIN_S

    async def _renew(self) -> None:
        session = identity.run_identity.headers(
            self._auth.owner, self._auth.service_account
        )
        headers = await session.__aenter__()
        old, self._session = self._session, session
        self._headers, self._issued_at = headers, self._clock()
        if old is not None:
            await old.__aexit__(None, None, None)  # revokes the old ticket

    async def aclose(self) -> None:
        """Revoke the current ticket (it would otherwise expire by TTL)."""
        session, self._session = self._session, None
        self._headers = None
        if session is not None:
            await session.__aexit__(None, None, None)


# ---------------------------------------------------------------------------
# Headless runner — one long-running activity with heartbeats
# ---------------------------------------------------------------------------

# Agent API errors a retry won't fix.
_NON_RETRYABLE_HTTP = (400, 401, 403, 404)


def _resume_point(details: object) -> tuple[str, str, int, float | None] | None:
    """Read a previous attempt's heartbeat.

    Returns ``(thread_id, run_id, approvals, started_at)``. ``approvals`` and
    ``started_at`` (wall-clock start of the first attempt) are absent in
    heartbeats from older workers and default to ``0`` / ``None``.
    """
    if isinstance(details, (list, tuple)) and len(details) >= 2:
        thread_id, run_id = details[0], details[1]
        if (
            isinstance(thread_id, str)
            and isinstance(run_id, str)
            and thread_id
            and run_id
        ):
            approvals = details[2] if len(details) > 2 else 0
            started_at = details[3] if len(details) > 3 else None
            if not isinstance(approvals, int) or approvals < 0:
                approvals = 0
            if not isinstance(started_at, (int, float)):
                started_at = None
            return thread_id, run_id, approvals, started_at
    return None


@activity.defn
async def run_agent_headless(call: AgentCall) -> StepResponse:
    """Run the agent to completion, auto-approving HITL pauses by policy.

    Stops (without retry) on MCP login prompts, disallowed tools, unknown
    interrupts and ``max_approvals``; the reason is returned as the step error.
    """
    from deep_agent.headless.client import LoopbackClient, LoopbackError
    from deep_agent.headless.policy import (
        ApprovePolicy,
        agent_policy,
        clamp_max_approvals,
    )
    from deep_agent.headless.runner import (
        HeadlessRequest,
        HeadlessRunner,
        ResumePoint,
        build_run_body,
    )
    from deep_agent.src.settings import settings

    info = activity.info()
    run_ref = RunReference(
        schedule_id=call.auth.schedule_id,
        workflow_id=info.workflow_id,
        workflow_run_id=info.workflow_run_id,
        step_id=call.step_id,
    )
    # Same labels as any scheduled run; the thread belongs to the owner (the
    # identity in the delegation ticket), not to the service account.
    metadata = ScheduledRunIdentity.thread_metadata(
        call.auth.owner, call.auth.service_account, run_ref, call.workflow_name
    )
    requested = ApprovePolicy(**call.approve_policy) if call.approve_policy else None
    req = HeadlessRequest(
        run_body=build_run_body(message=call.message, run_metadata=metadata),
        metadata=metadata,
        policy=agent_policy().narrow(requested),
        auto_approve=call.auto_approve,
        max_approvals=clamp_max_approvals(call.max_approvals),
        timeout_s=call.timeout,
        # Stable across retries of this activity, unique per step and per run.
        idempotency_key=(
            f"temporal:{info.workflow_id}:{info.workflow_run_id}:{info.activity_id}"
        ),
    )
    previous = _resume_point(list(info.heartbeat_details or []))
    resume_from: ResumePoint | None = None
    first_started: float | None = None
    if previous:
        thread_id, run_id, approvals_used, first_started = previous
        resume_from = ResumePoint(thread_id, run_id, approvals_used)
    if first_started is None and info.attempt > 1:
        # A retry whose heartbeat never reached Temporal (e.g. the worker
        # died right after starting the run): count from when the activity
        # was first scheduled, which every attempt shares.
        first_started = info.scheduled_time.timestamp()
    started_at = time.time()
    if first_started is not None:
        # A retry gets only the time left, not a fresh timeout. Past the
        # deadline that is 0: the runner checks the run once and never
        # approves again.
        started_at = first_started
        elapsed = time.time() - first_started
        req.timeout_s = max(0, int(call.timeout - elapsed))
    # Last thread seen, so a failure can tell the workflow which thread to
    # mark failed (it only learns the thread_id from a returned response).
    seen = {"thread_id": resume_from.thread_id if resume_from else ""}

    def _heartbeat(thread_id: str, run_id: str, approvals: int) -> None:
        seen["thread_id"] = thread_id
        activity.heartbeat(thread_id, run_id, approvals, started_at)

    tokens = _RunTokens(call.auth)
    try:
        async with LoopbackClient(tokens) as client:
            runner = HeadlessRunner(
                client,
                poll_interval=settings.HEADLESS_POLL_INTERVAL_SECONDS,
                heartbeat=_heartbeat,
            )
            try:
                result = await runner.run(req, resume_from=resume_from)
            except IdentityError as exc:
                raise await _identity_failure(
                    exc, call.auth, {"thread_id": seen["thread_id"] or runner.thread_id}
                ) from None
            except LoopbackError as exc:
                raise ApplicationError(
                    f"Agent call failed: {exc}",
                    {"thread_id": seen["thread_id"] or runner.thread_id},
                    non_retryable=exc.status_code in _NON_RETRYABLE_HTTP,
                ) from exc
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                # Transport failure (e.g. connection reset), or a malformed 2xx
                # body (e.g. a token response without access_token): retryable,
                # and still tells the workflow which thread to mark failed if
                # retries run out.
                raise ApplicationError(
                    f"Agent call failed: {type(exc).__name__}: {exc}",
                    {"thread_id": seen["thread_id"] or runner.thread_id},
                ) from exc
    finally:
        await tokens.aclose()

    raw = result.as_dict()
    if result.status == "success":
        return StepResponse(
            step_id=call.agent, output=result.output or "Agent completed", raw=raw
        )
    if result.stop_reason:
        error = f"Stopped ({result.stop_reason.value}): {result.detail}"
    else:
        error = f"Agent run {result.status}: {result.detail}"
    activity.logger.warning(
        "Headless run did not succeed",
        extra={"thread_id": result.thread_id, "status": result.status, "error": error},
    )
    return StepResponse(step_id=call.agent, output="", error=error, raw=raw)


@activity.defn
async def send_notification(inp: NotificationInput) -> None:
    """Send email notification for workflow status change.

    Non-critical: failures are logged but never retried or raised.
    """
    from deep_agent.temporal.notifications import send_workflow_notification

    config = inp.notification_config
    should_notify = (
        (inp.status in ("success", "completed") and config.get("on_success"))
        or (inp.status in ("failed", "rejected") and config.get("on_failure", True))
        or (inp.status == "timed_out" and config.get("on_timeout", True))
    )
    if not should_notify:
        activity.logger.info(
            "notification_skipped_by_config",
            extra={
                "workflow_name": inp.workflow_name,
                "status": inp.status,
                "on_success": config.get("on_success", False),
                "on_failure": config.get("on_failure", True),
                "on_timeout": config.get("on_timeout", True),
            },
        )
        return

    activity.logger.info(
        "notification_sending",
        extra={
            "workflow_name": inp.workflow_name,
            "status": inp.status,
            "thread_id": inp.thread_id,
            "recipients": config.get("email_recipients", ""),
            "reason": inp.error_message[:100] if inp.error_message else "",
        },
    )

    await asyncio.to_thread(
        send_workflow_notification,
        workflow_name=inp.workflow_name,
        status=inp.status,
        thread_id=inp.thread_id,
        run_id=inp.run_id,
        error_message=inp.error_message,
        output_preview=inp.output_preview,
        smtp_to=config.get("email_recipients", ""),
        schedule_id=inp.schedule_id,
        agent_org=inp.agent_org,
        agent_name=inp.agent_name,
    )
