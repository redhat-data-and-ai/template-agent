"""Temporal activities — invoke agent directly (same pod).

  - run_agent_headless: run the agent to completion, auto-approving HITL
    pauses by policy (shared ``deep_agent.headless`` runner). Heartbeats
    ``(thread_id, run_id, approvals, started_at)`` so a retried attempt
    resumes the same run and keeps the approval and time budgets.
  - update_thread_status: PATCH thread metadata with workflow_status

The Worker calls the agent at localhost (same pod) with auth tokens
so the agent can forward them to downstream services (MCP, SSO).
"""

from __future__ import annotations

import time

import httpx
from temporalio import activity
from temporalio.exceptions import ApplicationError

from deep_agent.temporal.client import get_auth_provider
from deep_agent.temporal.config import temporal_config
from deep_agent.temporal.models import (
    AgentCall,
    StatusUpdateInput,
    StepResponse,
)


@activity.defn
async def update_thread_status(update: StatusUpdateInput) -> None:
    """PATCH thread metadata with workflow_status (success/failed).

    Transient failures (transport errors, 429, 5xx) raise a retryable
    ApplicationError so the workflow's retry policy gets another go; the
    workflow ignores the final failure. Other 4xx responses won't succeed
    on retry, so they are logged and dropped.
    """
    try:
        auth = get_auth_provider()
        headers = await auth.agent_headers()
        headers["Content-Type"] = "application/json"

        async with httpx.AsyncClient(
            timeout=10, verify=temporal_config.ssl_verify
        ) as client:
            resp = await client.patch(
                f"{temporal_config.agent_base_url}/threads/{update.thread_id}",
                headers=headers,
                json={"metadata": {"workflow_status": update.workflow_status}},
            )
    except Exception as exc:
        activity.logger.warning(
            "Thread status update error",
            extra={"thread_id": update.thread_id, "error": str(exc)},
        )
        raise ApplicationError(f"Thread status update error: {exc}") from exc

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
# Headless runner — one long-running activity with heartbeats
# ---------------------------------------------------------------------------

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
    from deep_agent.headless.client import (
        CallableToken,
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
        ResumePoint,
        build_run_body,
    )
    from deep_agent.src.settings import settings

    auth = get_auth_provider()
    tokens: TokenSource = (
        CallableToken(auth.agent_headers) if auth.enabled else NoAuthToken()
    )
    sa_username = call.service_account or temporal_config.sa_username
    info = activity.info()
    requested = ApprovePolicy(**call.approve_policy) if call.approve_policy else None
    req = HeadlessRequest(
        run_body=build_run_body(
            message=call.message, configurable={"user_id": sa_username}
        ),
        metadata={
            "user_identity": sa_username,
            "source": "temporal_workflow",
            "workflow_name": call.workflow_name,
            "workflow_run_id": info.workflow_run_id,
        },
        policy=agent_policy().narrow(requested),
        auto_approve=True,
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

    async with LoopbackClient(tokens) as client:
        runner = HeadlessRunner(
            client,
            poll_interval=settings.HEADLESS_POLL_INTERVAL_SECONDS,
            heartbeat=_heartbeat,
        )
        try:
            result = await runner.run(req, resume_from=resume_from)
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
