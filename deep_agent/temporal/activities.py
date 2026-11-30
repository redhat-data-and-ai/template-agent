"""Temporal activities — invoke agent via GW with SA auth."""

from __future__ import annotations

import asyncio

import httpx
from temporalio import activity

from deep_agent.temporal.client import get_auth_provider
from deep_agent.temporal.config import temporal_config
from deep_agent.temporal.models import AgentCall, StepResponse

_POLL_INTERVAL_S = 5


@activity.defn
async def invoke_aif_agent(call: AgentCall) -> StepResponse:
    """Call agent via Gateway with SA Bearer + refresh token.

    Persists thread_id/run_id via heartbeat so Temporal retries resume
    polling instead of re-submitting the invoke.
    """
    gw = temporal_config.gateway_url
    auth = get_auth_provider()
    ssl_verify = temporal_config.ssl_verify

    activity.logger.info(
        "Invoking agent via GW",
        extra={"agent": f"{call.org}/{call.agent}", "gw": gw},
    )

    # Check heartbeat for prior invoke identity (retry resume).
    heartbeat_details = activity.info().heartbeat_details
    thread_id: str = ""
    run_id: str = ""
    if heartbeat_details:
        try:
            thread_id, run_id = heartbeat_details[0], heartbeat_details[1]
            activity.logger.info(
                "Resuming from heartbeat",
                extra={"thread_id": thread_id, "run_id": run_id},
            )
        except (IndexError, TypeError):
            pass

    gw_headers = await auth.gw_headers()
    gw_headers["Origin"] = gw

    max_polls = call.timeout // _POLL_INTERVAL_S

    async with httpx.AsyncClient(
        timeout=call.timeout + 30, follow_redirects=True, verify=ssl_verify
    ) as client:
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

        # Only invoke if we don't already have a run from a prior attempt.
        if not thread_id or not run_id:
            invoke_url = (
                f"{gw}/api/engine/v1/agents/"
                f"{call.environment}/{call.org}/{call.agent}/invoke"
            )
            sa_username = temporal_config.sa_username
            resp = await client.post(
                invoke_url,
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
                return StepResponse(
                    step_id=call.agent,
                    output=str(invoke_data),
                    raw=invoke_data,
                )

        activity.logger.info(
            "Run started",
            extra={"thread_id": thread_id, "run_id": run_id},
        )

        base = f"{gw}/api/engine/v1/agents/{call.environment}/{call.org}/{call.agent}"
        poll_url = f"{base}/threads/{thread_id}/runs/{run_id}"

        for attempt in range(max_polls):
            activity.heartbeat(thread_id, run_id)
            await asyncio.sleep(_POLL_INTERVAL_S)

            gw_headers = await auth.gw_headers()
            gw_headers["Origin"] = gw
            poll_resp = await client.get(poll_url, headers=gw_headers)
            if poll_resp.status_code != 200:
                continue

            run_data = poll_resp.json()
            status = run_data.get("status", "unknown")

            if status in ("success", "completed"):
                state_url = f"{base}/threads/{thread_id}/state"
                state_resp = await client.get(state_url, headers=gw_headers)
                if state_resp.status_code != 200:
                    return StepResponse(
                        step_id=call.agent,
                        output="",
                        error=f"Agent completed but state fetch failed (HTTP {state_resp.status_code})",
                        raw=run_data,
                    )
                output = ""
                messages = state_resp.json().get("values", {}).get("messages", [])
                ai_msgs = [
                    m for m in messages if isinstance(m, dict) and m.get("type") == "ai"
                ]
                if ai_msgs:
                    content = ai_msgs[-1].get("content", "")
                    output = content if isinstance(content, str) else str(content)
                return StepResponse(
                    step_id=call.agent,
                    output=output or f"Agent completed ({status})",
                    raw=run_data,
                )

            if status in ("error", "failed"):
                return StepResponse(
                    step_id=call.agent,
                    output="",
                    error=run_data.get("error_message", f"Failed: {status}"),
                    raw=run_data,
                )

    return StepResponse(
        step_id=call.agent,
        output="",
        error=f"Polling timed out after {max_polls} attempts ({call.timeout}s)",
    )
