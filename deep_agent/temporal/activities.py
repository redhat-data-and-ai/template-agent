"""Temporal activities — invoke agent directly (same pod).

  - run_agent_headless: run the agent to completion, auto-approving HITL
    pauses by policy (shared ``deep_agent.headless`` runner). Heartbeats
    ``(thread_id, run_id)`` so a retried attempt resumes instead of
    starting a duplicate run.
  - update_thread_status: PATCH thread metadata with workflow_status

Legacy split activities (kept registered so in-flight workflows started
before the ``headless-runner-v1`` patch can still replay):
  - submit_agent_invoke: POST /threads + /runs → returns thread_id + run_id
  - poll_agent_status: GET /threads/{id}/runs/{run_id} → returns status
  - get_agent_result: GET /threads/{id}/state → returns AI response

The Worker calls the agent at localhost (same pod) with auth tokens
so the agent can forward them to downstream services (MCP, SSO).
"""

from __future__ import annotations

import httpx
from temporalio import activity
from temporalio.exceptions import ApplicationError

from deep_agent.temporal.client import get_auth_provider
from deep_agent.temporal.config import temporal_config
from deep_agent.temporal.models import (
    AgentCall,
    PollInput,
    PollResult,
    ResultInput,
    StatusUpdateInput,
    StepResponse,
    SubmitResult,
)

# Extra seconds added to activity timeout beyond the agent call timeout
_TIMEOUT_BUFFER_S = 30


async def _build_agent_client_and_headers(
    timeout: int,
) -> tuple[httpx.AsyncClient, dict[str, str]]:
    """Build httpx client and auth headers for direct agent calls.

    Acquires SA tokens from Keycloak — the agent needs them for
    downstream SSO passthrough (MCP auth, external APIs).
    """
    auth = get_auth_provider()
    headers = await auth.agent_headers()
    headers["Content-Type"] = "application/json"

    client = httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=True,
        verify=temporal_config.ssl_verify,
    )

    return client, headers


@activity.defn
async def submit_agent_invoke(call: AgentCall) -> SubmitResult:
    """Create thread + start run on the local agent."""
    client, headers = await _build_agent_client_and_headers(
        call.timeout + _TIMEOUT_BUFFER_S
    )
    agent_url = temporal_config.agent_base_url
    sa_username = call.service_account or temporal_config.sa_username

    activity.logger.info(
        "Submitting invoke (direct)",
        extra={"agent": call.agent, "url": agent_url},
    )

    async with client:
        thread_resp = await client.post(
            f"{agent_url}/threads",
            headers=headers,
            json={
                "metadata": {
                    "user_identity": sa_username,
                    "source": "temporal_workflow",
                    "workflow_name": call.workflow_name,
                },
            },
        )
        thread_resp.raise_for_status()
        thread_data = thread_resp.json()
        thread_id = thread_data.get("thread_id", "")
        if not thread_id:
            raise ApplicationError(
                f"Missing thread_id in thread response: {thread_data}"
            )

        run_resp = await client.post(
            f"{agent_url}/threads/{thread_id}/runs",
            headers=headers,
            json={
                "assistant_id": "agent",
                "input": {
                    "messages": [
                        {"role": "human", "content": call.message},
                    ],
                },
                "config": {
                    "configurable": {
                        "user_id": sa_username,
                    },
                },
            },
        )
        run_resp.raise_for_status()
        run_data = run_resp.json()

    run_id = run_data.get("run_id", "")
    if not run_id:
        raise ApplicationError(f"Missing run_id in run response: {run_data}")

    activity.logger.info(
        "Invoke submitted (direct)",
        extra={"thread_id": thread_id, "run_id": run_id},
    )

    return SubmitResult(thread_id=thread_id, run_id=run_id, invoke_data=run_data)


@activity.defn
async def poll_agent_status(poll_input: PollInput) -> PollResult:
    """GET /threads/{id}/runs/{run_id} — returns current status."""
    client, headers = await _build_agent_client_and_headers(_TIMEOUT_BUFFER_S)
    agent_url = temporal_config.agent_base_url
    poll_url = f"{agent_url}/threads/{poll_input.thread_id}/runs/{poll_input.run_id}"

    async with client:
        resp = await client.get(poll_url, headers=headers)
        if resp.status_code != 200:
            raise ApplicationError(
                f"Poll failed with HTTP {resp.status_code}",
                non_retryable=resp.status_code in (401, 403, 404),
            )

        run_data = resp.json()

    return PollResult(
        status=run_data.get("status", "unknown"),
        run_data=run_data,
    )


@activity.defn
async def get_agent_result(result_input: ResultInput) -> StepResponse:
    """GET /threads/{id}/state — returns AI response."""
    client, headers = await _build_agent_client_and_headers(_TIMEOUT_BUFFER_S)
    agent_url = temporal_config.agent_base_url
    state_url = f"{agent_url}/threads/{result_input.thread_id}/state"

    async with client:
        state_resp = await client.get(state_url, headers=headers)

    if state_resp.status_code != 200:
        return StepResponse(
            step_id=result_input.agent,
            output="",
            error=f"State fetch failed (HTTP {state_resp.status_code})",
        )

    output = ""
    messages = state_resp.json().get("values", {}).get("messages", [])
    ai_msgs = [m for m in messages if isinstance(m, dict) and m.get("type") == "ai"]
    if ai_msgs:
        content = ai_msgs[-1].get("content", "")
        output = content if isinstance(content, str) else str(content)

    return StepResponse(
        step_id=result_input.agent,
        output=output or "Agent completed",
        raw=state_resp.json(),
    )


@activity.defn
async def update_thread_status(update: StatusUpdateInput) -> None:
    """PATCH thread metadata with workflow_status (success/failed)."""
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

        if resp.status_code == 200:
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
                extra={
                    "thread_id": update.thread_id,
                    "status": resp.status_code,
                },
            )
    except Exception as exc:
        activity.logger.warning(
            "Thread status update error",
            extra={"thread_id": update.thread_id, "error": str(exc)},
        )


# ---------------------------------------------------------------------------
# Headless runner — one long-running activity with heartbeats
# ---------------------------------------------------------------------------

_NON_RETRYABLE_HTTP = (400, 401, 403, 404)


def _resume_point(details: object) -> tuple[str, str] | None:
    """Return ``(thread_id, run_id)`` from a previous attempt's heartbeat."""
    if isinstance(details, (list, tuple)) and len(details) >= 2:
        thread_id, run_id = details[0], details[1]
        if (
            isinstance(thread_id, str)
            and isinstance(run_id, str)
            and thread_id
            and run_id
        ):
            return thread_id, run_id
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
    )
    resume_from = _resume_point(list(info.heartbeat_details or []))
    # Last thread seen, so a failure can tell the workflow which thread to
    # mark failed (it only learns the thread_id from a returned response).
    seen = {"thread_id": resume_from[0] if resume_from else ""}

    def _heartbeat(thread_id: str, run_id: str) -> None:
        seen["thread_id"] = thread_id
        activity.heartbeat(thread_id, run_id)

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
                {"thread_id": seen["thread_id"]},
                non_retryable=exc.status_code in _NON_RETRYABLE_HTTP,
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
