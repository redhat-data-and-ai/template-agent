"""Temporal activities — invoke agent via GW with SA auth."""

from __future__ import annotations

import asyncio

import httpx
from temporalio import activity

from deep_agent.temporal.client import get_auth_provider
from deep_agent.temporal.config import temporal_config
from deep_agent.temporal.models import AgentCall, StepResponse


@activity.defn
async def invoke_aif_agent(call: AgentCall) -> StepResponse:
    """Call agent via Gateway with SA Bearer + refresh token."""
    gw = temporal_config.gateway_url
    auth = get_auth_provider()

    activity.logger.info(
        "Invoking agent via GW", extra={"agent": f"{call.org}/{call.agent}", "gw": gw}
    )

    gw_headers = await auth.gw_headers()
    gw_headers["Origin"] = gw

    ssl_verify = temporal_config.ssl_verify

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

        invoke_url = f"{gw}/api/engine/v1/agents/{call.environment}/{call.org}/{call.agent}/invoke"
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
                step_id=call.agent, output=str(invoke_data), raw=invoke_data
            )

        activity.logger.info(
            "Run started", extra={"thread_id": thread_id, "run_id": run_id}
        )

        poll_url = f"{gw}/api/engine/v1/agents/{call.environment}/{call.org}/{call.agent}/threads/{thread_id}/runs/{run_id}"
        for attempt in range(120):
            activity.heartbeat(f"poll {attempt + 1}")
            await asyncio.sleep(5)

            gw_headers = await auth.gw_headers()
            gw_headers["Origin"] = gw
            poll_resp = await client.get(poll_url, headers=gw_headers)
            if poll_resp.status_code != 200:
                continue

            run_data = poll_resp.json()
            status = run_data.get("status", "unknown")

            if status in ("success", "completed"):
                state_url = f"{gw}/api/engine/v1/agents/{call.environment}/{call.org}/{call.agent}/threads/{thread_id}/state"
                state_resp = await client.get(state_url, headers=gw_headers)
                output = ""
                if state_resp.status_code == 200:
                    messages = state_resp.json().get("values", {}).get("messages", [])
                    ai_msgs = [
                        m
                        for m in messages
                        if isinstance(m, dict) and m.get("type") == "ai"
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
        step_id=call.agent, output="", error="Polling timed out after 120 attempts"
    )
