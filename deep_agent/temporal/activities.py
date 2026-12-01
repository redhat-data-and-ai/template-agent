"""Temporal activities — invoke agent directly (same pod).

Split activity pattern for granular retry and future HITL:
  - submit_agent_invoke: POST /threads + /runs → returns thread_id + run_id
  - poll_agent_status: GET /threads/{id}/runs/{run_id} → returns status
  - get_agent_result: GET /threads/{id}/state → returns AI response
  - update_thread_status: PATCH thread metadata with workflow_status

The Worker calls the agent at localhost (same pod) with auth tokens
so the agent can forward them to downstream services (MCP, SSO).
"""

from __future__ import annotations

import httpx
from temporalio import activity
from temporalio.exceptions import ApplicationError

from deep_agent.temporal.client import get_auth_provider
from deep_agent.temporal.config import temporal_config
from deep_agent.temporal.interrupts import (
    build_resume_body,
    count_actions,
    find_mcp_auth,
    parse_interrupts_from_state,
)
from deep_agent.temporal.models import (
    AgentCall,
    AutoApproveInput,
    AutoApproveResult,
    PollInput,
    PollResult,
    ResultInput,
    StatusUpdateInput,
    StepResponse,
    SubmitResult,
)


async def _build_agent_client_and_headers(
    timeout: int,
) -> tuple[httpx.AsyncClient, dict[str, str]]:
    """Build httpx client and auth headers for direct agent calls.

    Acquires SA tokens from Keycloak — the agent needs them for
    downstream SSO passthrough (MCP auth, external APIs).
    """
    auth = get_auth_provider()
    headers = await auth.gw_headers()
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
    client, headers = await _build_agent_client_and_headers(call.timeout + 30)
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
    client, headers = await _build_agent_client_and_headers(30)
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
    client, headers = await _build_agent_client_and_headers(30)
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


_MAX_AUTO_APPROVALS = int(os.environ.get("MAX_AUTO_APPROVALS", "100"))


@activity.defn
async def auto_approve_interrupt(inp: AutoApproveInput) -> AutoApproveResult:
    """Auto-approve a HITL interrupt by reading state and sending resume.

    Addresses AE's gaps:
    - Uses action_requests for precise decision counting (not tool_calls)
    - Detects MCP auth interrupts (skips — can't auto-approve browser login)
    - Tracks new run_id after resume (each resume creates a new run)
    """
    client, gw_headers, gw = await _build_gw_client_and_headers(30)
    base = _agent_base_url(gw, "preprod", "aurora", "local-agent")

    async with client:
        state_resp = await client.get(
            f"{base}/threads/{inp.thread_id}/state",
            headers=gw_headers,
        )
        if state_resp.status_code != 200:
            raise ApplicationError(
                f"Failed to get thread state (HTTP {state_resp.status_code})",
                non_retryable=state_resp.status_code in (401, 403, 404),
            )

        state = state_resp.json()
        interrupts = parse_interrupts_from_state(state)

        mcp_auth = find_mcp_auth(interrupts)
        if mcp_auth:
            mcp_name = mcp_auth.get("mcp_name", "unknown")
            activity.logger.warning(
                "MCP auth interrupt detected — cannot auto-approve",
                extra={"thread_id": inp.thread_id, "mcp_name": mcp_name},
            )
            return AutoApproveResult(
                new_run_id=inp.run_id,
                actions_approved=0,
                is_mcp_auth=True,
            )

        num_actions = count_actions(interrupts)
        if num_actions == 0:
            raise ApplicationError("Interrupted but no actions found in state")

        resume_body = build_resume_body(num_actions)
        resume_resp = await client.post(
            f"{base}/threads/{inp.thread_id}/runs",
            headers=gw_headers,
            json=resume_body,
        )
        resume_resp.raise_for_status()
        resume_data = resume_resp.json()

    new_run_id = resume_data.get("run_id", inp.run_id)

    activity.logger.info(
        "Auto-approved interrupt",
        extra={
            "thread_id": inp.thread_id,
            "actions": num_actions,
            "new_run_id": new_run_id,
        },
    )

    return AutoApproveResult(
        new_run_id=new_run_id,
        actions_approved=num_actions,
    )


@activity.defn
async def update_thread_status(update: StatusUpdateInput) -> None:
    """PATCH thread metadata with workflow_status (success/failed)."""
    try:
        auth = get_auth_provider()
        headers = await auth.gw_headers()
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
