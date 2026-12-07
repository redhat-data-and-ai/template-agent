"""Temporal activities: run the agent in this pod as the owner, with the SA token.

Each activity opens its own short-lived session. Identity failures pause the
schedule and fail the run without retry.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
import structlog
from temporalio import activity
from temporalio.exceptions import ApplicationError

from deep_agent.temporal.identity import identity
from deep_agent.temporal.identity.constants import LOOPBACK_HTTP_TIMEOUT_SECONDS
from deep_agent.temporal.identity.entities import RunReference
from deep_agent.temporal.identity.errors import IdentityError
from deep_agent.temporal.identity.run_identity import ScheduledRunIdentity
from deep_agent.temporal.models import (
    AgentCall,
    PollInput,
    PollResult,
    ResultInput,
    RunAuth,
    StatusUpdateInput,
    StepResponse,
    SubmitResult,
)

logger = structlog.get_logger()

ASSISTANT_ID = "agent"
_NON_RETRYABLE_HTTP = (401, 403, 404)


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
        reason = f"{type(exc).__name__}: {exc}"
        temporary = _is_temporary(exc)
        if not temporary:
            await _pause_schedule(auth.schedule_id, reason)
        raise ApplicationError(
            reason, type=type(exc).__name__, non_retryable=not temporary
        ) from None


def _raise_for_status(resp: httpx.Response, what: str) -> None:
    if resp.is_success:
        return
    raise ApplicationError(
        f"{what} failed with HTTP {resp.status_code}",
        non_retryable=resp.status_code in _NON_RETRYABLE_HTTP,
    )


@activity.defn
async def submit_agent_invoke(call: AgentCall) -> SubmitResult:
    """Create the owner's thread and start a run. Safe to retry."""
    info = activity.info()
    run_ref = RunReference(
        schedule_id=call.auth.schedule_id,
        workflow_id=info.workflow_id,
        workflow_run_id=info.workflow_run_id,
        step_id=call.step_id,
    )
    thread_id = ScheduledRunIdentity.thread_id(run_ref)
    metadata = ScheduledRunIdentity.thread_metadata(
        call.auth.owner, call.auth.service_account, run_ref, call.workflow_name
    )

    async with _agent(call.auth) as client:
        resp = await client.post(
            "/threads",
            json={
                "thread_id": thread_id,
                "if_exists": "do_nothing",
                "metadata": metadata,
            },
        )
        _raise_for_status(resp, "Thread create")

        # On retry, reuse the run already started on this thread. If the list
        # fails, stop here (Temporal retries) rather than assume there is no
        # run: a lost creation response would otherwise submit the prompt twice.
        existing = await client.get(f"/threads/{thread_id}/runs")
        _raise_for_status(existing, "Run list")
        runs = existing.json()
        if runs:
            run_id = runs[0]["run_id"]
        else:
            resp = await client.post(
                f"/threads/{thread_id}/runs",
                json={
                    "assistant_id": ASSISTANT_ID,
                    "input": {"messages": [{"role": "human", "content": call.message}]},
                    "metadata": metadata,
                },
            )
            _raise_for_status(resp, "Run create")
            run_id = resp.json().get("run_id", "")
            if not run_id:
                raise ApplicationError("Run create returned no run_id")

    activity.logger.info(
        "Scheduled run submitted", extra={"thread_id": thread_id, "run_id": run_id}
    )
    return SubmitResult(thread_id=thread_id, run_id=run_id)


@activity.defn
async def poll_agent_status(poll_input: PollInput) -> PollResult:
    """Current run status."""
    async with _agent(poll_input.auth) as client:
        resp = await client.get(
            f"/threads/{poll_input.thread_id}/runs/{poll_input.run_id}"
        )
        _raise_for_status(resp, "Poll")
        run_data = resp.json()
    return PollResult(status=run_data.get("status", "unknown"), run_data=run_data)


@activity.defn
async def get_agent_result(result_input: ResultInput) -> StepResponse:
    """Last AI message in the thread."""
    async with _agent(result_input.auth) as client:
        resp = await client.get(f"/threads/{result_input.thread_id}/state")

    if not resp.is_success:
        return StepResponse(
            step_id=result_input.agent,
            error=f"State fetch failed (HTTP {resp.status_code})",
        )

    state = resp.json()
    messages = state.get("values", {}).get("messages", [])
    ai_msgs = [m for m in messages if isinstance(m, dict) and m.get("type") == "ai"]
    output = ""
    if ai_msgs:
        content = ai_msgs[-1].get("content", "")
        output = content if isinstance(content, str) else str(content)
    return StepResponse(
        step_id=result_input.agent, output=output or "Agent completed", raw=state
    )


@activity.defn
async def update_thread_status(update: StatusUpdateInput) -> None:
    """Set ``workflow_status`` in thread metadata."""
    async with _agent(update.auth) as client:
        resp = await client.patch(
            f"/threads/{update.thread_id}",
            json={"metadata": {"workflow_status": update.workflow_status}},
        )
    if resp.is_success:
        activity.logger.info(
            "Thread status updated",
            extra={
                "thread_id": update.thread_id,
                "workflow_status": update.workflow_status,
            },
        )
    else:
        activity.logger.warning(
            "Thread status update failed",
            extra={"thread_id": update.thread_id, "status": resp.status_code},
        )
