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
import os
import time
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import TYPE_CHECKING, Any

import httpx
import structlog
from temporalio import activity
from temporalio.exceptions import ApplicationError

from deep_agent.src.audit.context import audit_actor, bind_audit_context
from deep_agent.src.audit.emitter import emit_audit_event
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

if TYPE_CHECKING:
    from deep_agent.headless.runner import ResumePoint

logger = structlog.get_logger()


# The schedule owner rides on NotificationInput so these events carry an
# actor of their own. Joining to the run for one does not work: the SA
# token events that would supply it are skipped whenever the broker serves
# a cached token, and a workflow can notify without running an agent step
# at all.
#
# Recipient count, never the addresses, and never the message body.
_NOTIFICATION_SENT = "temporal_notification_sent"
_NOTIFICATION_FAILED = "temporal_notification_failed"

# The run itself. Without these the trail shows a schedule being created,
# paused and deleted but never shows it running, so a nightly workflow that
# fires successfully for a month leaves no audit record at all.
#
# Started and finished are a pair per run, joined by workflow_run_id, so
# duration is the gap between their timestamps and neither carries a count
# or a stopwatch. A multi-step blueprint emits one pair per step and the
# finish has no step_id, so per-step pairing needs StatusUpdateInput to
# carry one -- not done here.
#
# Never `detail` or `error`: those embed model-generated free text. The
# enum'd stop reason says why without quoting anything.
_EXEC_STARTED = "temporal_workflow_execution_started"
_EXEC_FINISHED = "temporal_workflow_execution_finished"
_EXEC_FAILED = "temporal_workflow_execution_failed"


def _correlation() -> dict[str, Any]:
    """Temporal IDs for the running activity; empty outside an activity.

    A scheduled run has no inbound HTTP request, so there is no upstream
    trace to inherit. Temporal's own ``workflow_run_id`` is the correlation
    root for the whole run, and is what gets forwarded to the agent.

    The isinstance guard matters: unit tests replace the ``activity`` module
    with a MagicMock, whose attributes are MagicMocks. Without it those would
    end up in HTTP header values, which httpx rejects.
    """
    try:
        info = activity.info()
        workflow_id = info.workflow_id
        workflow_run_id = info.workflow_run_id
        attempt = info.attempt
    except Exception:
        return {}
    if not isinstance(workflow_id, str) or not isinstance(workflow_run_id, str):
        return {}
    return {
        "workflow_id": workflow_id,
        "workflow_run_id": workflow_run_id,
        "attempt": attempt if isinstance(attempt, int) else 0,
    }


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
async def _agent(auth: RunAuth) -> AsyncIterator[httpx.AsyncClient]:
    """Client for this pod's Aegra, authenticated as owner + SA."""
    # Bind before entering the identity context, not inside it:
    # run_identity.headers() calls broker.get_token() in its __aenter__, and
    # that is where the service-account token audit events fire. Binding
    # after the yield would leave those events with no correlation id.
    run_id = _correlation().get("workflow_run_id")
    if run_id:
        # The owner too, not just the trace: a scheduled run has no request
        # and nothing else binds an actor, so without this every token event
        # the broker emits below would have no one attached to it.
        bind_audit_context(
            trace_id=run_id,
            user=audit_actor(auth.owner.preferred_username, auth.owner.sub),
        )
    try:
        async with identity.run_identity.headers(
            auth.owner, auth.service_account
        ) as headers:
            # Forward the same id so the agent's own request logs join this
            # workflow's. Copied, not mutated: the headers belong to the
            # identity context.
            if run_id:
                headers = {**headers, "X-Trace-ID": run_id}
            async with httpx.AsyncClient(
                base_url=_loopback_url(),
                headers=headers,
                timeout=LOOPBACK_HTTP_TIMEOUT_SECONDS,
                trust_env=False,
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
        logger.warning(
            "workflow_status_update_error",
            thread_id=update.thread_id,
            error=str(exc),
            **_correlation(),
        )
        raise ApplicationError(
            f"Thread status update error: {type(exc).__name__}: {exc}"
        ) from exc

    if 200 <= resp.status_code < 300:
        # Every terminal path routes through this activity, so this is the
        # run's finish line. Paired with workflow_execution_started that is
        # two events per run -- duration is the gap between their
        # timestamps, so nothing is counted or carried across the run.
        logger.info(
            "workflow_execution_finished",
            thread_id=update.thread_id,
            workflow_status=update.workflow_status,
            **_correlation(),
        )
        # outcome tracks the run, not the PATCH. workflow.py sends
        # "failed" here on every failure path, so a hardcoded success
        # recorded a failed run as a successful one.
        #
        # Deliberately NOT gated on attempt, unlike the start event. This
        # emit sits inside the 2xx branch, so the first attempt reaches it
        # only if the PATCH succeeded; a 503 then a successful retry would
        # have been silenced by an attempt gate and the run would finish
        # with no terminal event at all. A duplicate finish carries its own
        # `attempt` and is easy to collapse; a missing one is the hole this
        # event exists to close.
        emit_audit_event(
            _EXEC_FINISHED,
            thread_id=update.thread_id,
            workflow_status=update.workflow_status,
            outcome="success" if update.workflow_status == "success" else "failure",
            **_correlation(),
        )
        return
    logger.warning(
        "workflow_status_update_failed",
        thread_id=update.thread_id,
        status_code=resp.status_code,
        **_correlation(),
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


class _RunTokens:
    """Loopback headers for a whole headless run, as owner + service account.

    ``identity.run_identity`` issues one delegation ticket (TTL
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
        self._session: (
            AbstractAsyncContextManager[tuple[dict[str, str], float]] | None
        ) = None
        self._headers: dict[str, str] | None = None
        self._issued_at = 0.0
        self._expires_at = 0.0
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
        return self._expires_at - time.time() < _TOKEN_RENEW_MARGIN_S

    async def _renew(self) -> None:
        session = identity.run_identity.headers_with_expiry(
            self._auth.owner, self._auth.service_account
        )
        headers, expires_at = await session.__aenter__()
        old, self._session = self._session, session
        self._headers, self._issued_at = headers, self._clock()
        self._expires_at = expires_at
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
    if not isinstance(details, (list, tuple)) or len(details) < 2:
        return None
    thread_id, run_id = details[:2]
    if not isinstance(thread_id, str) or not thread_id:
        return None
    if not isinstance(run_id, str) or not run_id:
        return None
    approvals = details[2] if len(details) > 2 else 0
    started_at = details[3] if len(details) > 3 else None
    if not isinstance(approvals, int) or approvals < 0:
        approvals = 0
    if not isinstance(started_at, (int, float)):
        started_at = None
    return thread_id, run_id, approvals, started_at


def _resume_attempt(
    info: activity.Info, timeout: int
) -> tuple[ResumePoint | None, float, int]:
    from deep_agent.headless.runner import ResumePoint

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
        timeout = max(0, int(timeout - elapsed))
    return resume_from, started_at, timeout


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
        build_run_body,
    )
    from deep_agent.src.settings import settings

    info = activity.info()
    # Bind first, before anything emits. This activity acquires its token
    # through _RunTokens, not _agent(), so the bind in _agent() does not
    # cover it -- without this every token event from a scheduled run has
    # no actor at all.
    bind_audit_context(
        trace_id=info.workflow_run_id or None,
        user=audit_actor(call.auth.owner.preferred_username, call.auth.owner.sub),
    )
    run_ref = RunReference(
        schedule_id=call.auth.schedule_id,
        workflow_id=info.workflow_id,
        workflow_run_id=info.workflow_run_id,
        step_id=call.step_id,
    )
    # First attempt only. Temporal retries this activity on a transport
    # failure and the retry resumes the same agent run, so logging here
    # unconditionally gave one run several starts against a single finish
    # and broke the pairing the finish line below relies on.
    #
    # prompt_len, never the prompt: call.message is user-supplied free text
    # and stdout is collected verbatim into the log index.
    if info.attempt <= 1:
        logger.info(
            "workflow_execution_started",
            schedule_id=call.auth.schedule_id,
            step_id=call.step_id,
            workflow_name=call.workflow_name,
            prompt_len=len(call.message),
            **_correlation(),
        )
        emit_audit_event(
            _EXEC_STARTED,
            schedule_id=call.auth.schedule_id,
            step_id=call.step_id,
            workflow_name=call.workflow_name,
            prompt_len=len(call.message),
            outcome="success",
            **_correlation(),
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
    resume_from, started_at, req.timeout_s = _resume_attempt(info, call.timeout)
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
    logger.warning(
        "workflow_execution_failed",
        thread_id=result.thread_id,
        status=result.status,
        error=error,
        **_correlation(),
    )
    # `error` above embeds result.detail, which is model-generated free
    # text. The event carries the enum'd stop reason instead.
    emit_audit_event(
        _EXEC_FAILED,
        thread_id=result.thread_id,
        status=result.status,
        stop_reason=result.stop_reason.value if result.stop_reason else None,
        outcome="failure",
        **_correlation(),
    )
    return StepResponse(step_id=call.agent, output="", error=error, raw=raw)


@activity.defn
async def send_notification(inp: NotificationInput) -> None:
    """Send email notification for workflow status change.

    Raises ``ApplicationError`` non-retryably if the mail does not go out.
    The caller in ``workflow.py`` swallows it, so the run continues; do not
    remove that guard or add retries on the strength of this being
    "non-critical" -- an unconfigured SMTP would then fail every run.
    """
    from deep_agent.temporal.notifications import send_workflow_notification

    # The schedule owner, carried from the workflow. Relying on a join to
    # the run's other events does not work: the token events that would
    # supply a user are skipped whenever the broker serves a cached token,
    # and a workflow can notify without running an agent step at all.
    owner = inp.auth.owner if inp.auth else None
    bind_audit_context(
        trace_id=_correlation().get("workflow_run_id") or None,
        user=audit_actor(owner.preferred_username, owner.sub) if owner else None,
    )

    config = inp.notification_config

    channels = config.get("channels") or []
    email_enabled = "email" in channels
    if not email_enabled:
        activity.logger.info(
            "notification_skipped_email_disabled",
            extra={"workflow_name": inp.workflow_name, "status": inp.status},
        )
        return

    should_notify = (
        (inp.status == "completed" and config.get("on_success"))
        or (inp.status in ("failed", "rejected") and config.get("on_failure", True))
        or (inp.status == "timed_out" and config.get("on_timeout", True))
    )
    if not should_notify:
        activity.logger.info(
            "notification_skipped_by_config",
            extra={
                "workflow_name": inp.workflow_name,
                "status": inp.status,
            },
        )
        return

    activity.logger.info(
        "notification_sending",
        extra={
            "workflow_name": inp.workflow_name,
            "status": inp.status,
            "thread_id": inp.thread_id,
        },
    )

    # Mirror the notifier: it falls back to SMTP_TO when the blueprint
    # carries no recipients, so counting the config alone reported 0 for a
    # mail that went to three people.
    raw_to = str(config.get("email_recipients", "")) or os.environ.get("SMTP_TO", "")
    recipients = [r for r in raw_to.split(",") if r.strip()]

    sent = await asyncio.to_thread(
        send_workflow_notification,
        workflow_name=inp.workflow_name,
        status=inp.status,
        thread_id=inp.thread_id,
        error_message=inp.error_message,
        smtp_to=config.get("email_recipients", ""),
        agent_org=inp.agent_org,
        agent_name=inp.agent_name,
    )
    # Everything past the gates above asked for an email. Anything that
    # then fails to send is a failure worth seeing -- no recipients and no
    # SMTP host included. A workflow configured to notify and silently not
    # notifying is the case an operator most needs told about.
    #
    # Emitted before the raise below, not after: ApplicationError leaves the
    # activity immediately, so auditing afterwards would drop exactly the
    # failure this event exists to record.
    emit_audit_event(
        _NOTIFICATION_SENT if sent else _NOTIFICATION_FAILED,
        workflow_name=inp.workflow_name,
        status=inp.status,
        channel="email",
        recipient_count=len(recipients),
        thread_id=inp.thread_id,
        outcome="success" if sent else "failure",
    )
    if not sent:
        raise ApplicationError("Email notification failed", non_retryable=True)
