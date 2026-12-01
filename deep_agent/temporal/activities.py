"""Temporal activities — invoke agent via GW with SA auth.

Split activity pattern for granular retry and future HITL:
  - submit_agent_invoke: POST /invoke → returns thread_id + run_id
  - poll_agent_status: GET /runs/{run_id} → returns status
  - get_agent_result: GET /threads/{id}/state → returns AI response
  - update_thread_status: PATCH thread metadata with workflow_status
"""

from __future__ import annotations

import os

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

_POLL_INTERVAL_S = 5


async def _build_gw_client_and_headers(
    timeout: int,
) -> tuple[httpx.AsyncClient, dict[str, str], str]:
    """Build httpx client, auth headers, and GW base URL.

    Each call refreshes auth headers independently so split activities
    never use stale tokens across long poll loops.
    """
    gw = temporal_config.gateway_url
    auth = get_auth_provider()
    gw_headers = await auth.gw_headers()
    gw_headers["Origin"] = gw

    client = httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=True,
        verify=temporal_config.ssl_verify,
    )

    if not auth.enabled:
        sa_username = temporal_config.sa_username
        login_resp = await client.post(
            f"{gw}/auth/dev/login",
            headers={"Content-Type": "application/json", "Origin": gw},
            json={
                "email": f"{sa_username}@redhat.com",
                "name": sa_username,
                "sub": sa_username,
            },
        )
        login_resp.raise_for_status()
        gw_headers = {"Content-Type": "application/json", "Origin": gw}

    return client, gw_headers, gw


def _agent_base_url(gw: str, environment: str, org: str, agent: str) -> str:
    """Build the GW agent API base URL."""
    return f"{gw}/api/engine/v1/agents/{environment}/{org}/{agent}"


# ---------------------------------------------------------------------------
# Split activities — submit / poll / get_result / update_status
# ---------------------------------------------------------------------------


@activity.defn
async def submit_agent_invoke(call: AgentCall) -> SubmitResult:
    """POST /invoke (async) — returns thread_id + run_id."""
    client, gw_headers, gw = await _build_gw_client_and_headers(call.timeout + 30)

    activity.logger.info(
        "Submitting invoke",
        extra={"agent": f"{call.org}/{call.agent}", "gw": gw},
    )

    base = _agent_base_url(gw, call.environment, call.org, call.agent)
    sa_username = call.service_account or temporal_config.sa_username

    async with client:
        resp = await client.post(
            f"{base}/invoke",
            headers=gw_headers,
            json={
                "message": call.message,
                "async": True,
                "auto_approve": True,
                "consent_accepted": True,
                "max_approvals": 250,
                "timeout": call.timeout,
                "metadata": {
                    "user_identity": sa_username,
                    "source": "temporal_workflow",
                },
            },
        )
        resp.raise_for_status()
        invoke_data = resp.json()

    thread_id = invoke_data.get("thread_id", "")
    run_id = invoke_data.get("run_id", "")
    if not thread_id or not run_id:
        raise ApplicationError(
            f"Missing thread_id or run_id in invoke response: {invoke_data}"
        )

    activity.logger.info(
        "Invoke submitted",
        extra={"thread_id": thread_id, "run_id": run_id},
    )

    return SubmitResult(thread_id=thread_id, run_id=run_id, invoke_data=invoke_data)


@activity.defn
async def poll_agent_status(poll_input: PollInput) -> PollResult:
    """GET /runs/{run_id} — returns current status."""
    client, gw_headers, gw = await _build_gw_client_and_headers(30)

    base = _agent_base_url(gw, poll_input.environment, poll_input.org, poll_input.agent)
    poll_url = f"{base}/threads/{poll_input.thread_id}/runs/{poll_input.run_id}"

    async with client:
        resp = await client.get(poll_url, headers=gw_headers)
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
    client, gw_headers, gw = await _build_gw_client_and_headers(30)

    base = _agent_base_url(
        gw, result_input.environment, result_input.org, result_input.agent
    )
    state_url = f"{base}/threads/{result_input.thread_id}/state"

    async with client:
        state_resp = await client.get(state_url, headers=gw_headers)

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
    auth = get_auth_provider()
    headers = await auth.gw_headers()
    headers["Content-Type"] = "application/json"

    async with httpx.AsyncClient(
        timeout=10, verify=temporal_config.ssl_verify
    ) as client:
        resp = await client.patch(
            f"http://localhost:{os.environ.get('AGENT_PORT', '5002')}/threads/{update.thread_id}",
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
            extra={"thread_id": update.thread_id, "status": resp.status_code},
        )
