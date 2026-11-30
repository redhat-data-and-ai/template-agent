"""Workflow management MCP tools — CRUD on Temporal schedules.

Used by the LangGraph agent via MCP protocol for chat-based workflow management.
Also reused by workflow_routes.py REST API for form-based management.
All tools share the same Temporal Client singleton.
"""

from __future__ import annotations

import os
from typing import Any

import structlog

from deep_agent.temporal.client import get_temporal_client
from deep_agent.temporal.config import temporal_config

logger = structlog.get_logger()

_GATEWAY_URL = os.environ.get("AIF_GATEWAY_URL", "http://localhost:8081")
_AGENT_NAME = os.environ.get(
    "AIF_AGENT_NAME", os.environ.get("DEPLOYED_AGENT_NAME", "local-agent")
)
_AGENT_ORG = os.environ.get(
    "AIF_AGENT_ORG", os.environ.get("DEPLOYED_AGENT_ORG", "aurora")
)
_AGENT_ENV = os.environ.get("AIF_AGENT_ENV", "preprod")


async def create_workflow(
    name: str,
    prompt: str,
    cron: str,
    service_account: str = "",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a scheduled workflow that runs the agent on a cron schedule.

    Args:
        name: Unique workflow name (e.g., 'weekly-sales-report')
        prompt: The message to send to the agent on each run
        cron: Cron expression (e.g., '0 9 * * MON' = every Monday 9 AM)
        service_account: Optional service account name for headless auth
        metadata: Optional key-value pairs passed to the Worker at runtime
    """
    try:
        client = await get_temporal_client()
        from temporalio.client import (
            Schedule,
            ScheduleActionStartWorkflow,
            ScheduleOverlapPolicy,
            SchedulePolicy,
            ScheduleSpec,
            ScheduleState,
        )

        schedule_id = f"sched-{name}"
        await client.create_schedule(
            id=schedule_id,
            schedule=Schedule(
                action=ScheduleActionStartWorkflow(
                    workflow="BlueprintWorkflow",
                    arg={
                        "name": name,
                        "prompt": prompt,
                        "service_account": service_account,
                        "gateway_url": _GATEWAY_URL,
                        "agent": _AGENT_NAME,
                        "org": _AGENT_ORG,
                        "environment": _AGENT_ENV,
                        "metadata": metadata or {},
                    },
                    id=f"wf-{name}" + "-{{.ScheduledTime.Format `20060102-150405`}}",
                    task_queue=temporal_config.task_queue,
                ),
                spec=ScheduleSpec(cron_expressions=[cron]),
                policy=SchedulePolicy(overlap=ScheduleOverlapPolicy.SKIP),
                state=ScheduleState(note=f"{name} | {cron}"),
            ),
        )
        logger.info("workflow_created", name=name, cron=cron)
        return {
            "status": "success",
            "id": schedule_id,
            "name": name,
            "cron": cron,
            "message": f"Workflow '{name}' created and scheduled with cron '{cron}'.",
        }
    except Exception as e:
        if "already" in str(e).lower():
            return {
                "status": "error",
                "message": f"Workflow '{name}' already exists. Use a different name or delete it first.",
            }
        logger.error("workflow_create_failed", error=str(e))
        return {"status": "error", "message": str(e)}


async def list_workflows() -> dict[str, Any]:
    """List all scheduled workflows."""
    try:
        client = await get_temporal_client()
        workflows = []
        async for sched in await client.list_schedules():
            if not sched.id.startswith("sched-"):
                continue
            next_runs = sched.info.next_action_times or []
            recent = sched.info.recent_actions or []
            paused = sched.schedule.state.paused if sched.schedule.state else False
            note = sched.schedule.state.note if sched.schedule.state else ""
            cron = note.split(" | ", 1)[1] if " | " in note else None
            cron_exprs = (
                sched.schedule.spec.cron_expressions if sched.schedule.spec else []
            )
            if cron_exprs:
                cron = cron_exprs[0]
            workflows.append(
                {
                    "name": sched.id.removeprefix("sched-"),
                    "id": sched.id,
                    "status": "paused" if paused else "active",
                    "cron": cron,
                    "next_run": str(next_runs[0]) if next_runs else "not scheduled",
                    "last_run": str(recent[-1].started_at) if recent else "never",
                }
            )
        return {
            "status": "success",
            "count": len(workflows),
            "workflows": workflows,
            "message": f"Found {len(workflows)} workflow(s)."
            if workflows
            else "No workflows found.",
        }
    except Exception as e:
        logger.error("workflow_list_failed", error=str(e))
        return {"status": "error", "message": str(e)}


async def delete_workflow(name: str) -> dict[str, Any]:
    """Delete a scheduled workflow."""
    try:
        client = await get_temporal_client()
        schedule_id = name if name.startswith("sched-") else f"sched-{name}"
        await client.get_schedule_handle(schedule_id).delete()
        logger.info("workflow_deleted", name=name)
        return {
            "status": "success",
            "message": f"Workflow '{name}' deleted successfully.",
        }
    except Exception:
        return {
            "status": "error",
            "message": f"Workflow '{name}' not found or could not be deleted.",
        }


async def pause_workflow(name: str) -> dict[str, Any]:
    """Pause a scheduled workflow."""
    try:
        client = await get_temporal_client()
        schedule_id = name if name.startswith("sched-") else f"sched-{name}"
        await client.get_schedule_handle(schedule_id).pause(note="Paused via chat")
        return {"status": "success", "message": f"Workflow '{name}' paused."}
    except Exception as e:
        return {"status": "error", "message": f"Could not pause '{name}': {e}"}


async def resume_workflow(name: str) -> dict[str, Any]:
    """Resume a paused workflow."""
    try:
        client = await get_temporal_client()
        schedule_id = name if name.startswith("sched-") else f"sched-{name}"
        await client.get_schedule_handle(schedule_id).unpause(note="Resumed via chat")
        return {"status": "success", "message": f"Workflow '{name}' resumed."}
    except Exception as e:
        return {"status": "error", "message": f"Could not resume '{name}': {e}"}


async def update_workflow(
    name: str,
    prompt: str | None = None,
    cron: str | None = None,
    service_account: str | None = None,
    timeout_minutes: int | None = None,
    retries: int | None = None,
) -> dict[str, Any]:
    """Update an existing scheduled workflow's cron, prompt, or settings."""
    try:
        client = await get_temporal_client()
        schedule_id = name if name.startswith("sched-") else f"sched-{name}"
        handle = client.get_schedule_handle(schedule_id)

        from temporalio.client import ScheduleUpdate

        async def updater(input: Any) -> ScheduleUpdate:
            schedule = input.description.schedule
            action = schedule.action
            if hasattr(action, "args") and action.args:
                blueprint = action.args[0]
                if isinstance(blueprint, dict):
                    if prompt is not None:
                        blueprint["prompt"] = prompt
                    if service_account is not None:
                        blueprint["service_account"] = service_account
                    if timeout_minutes is not None:
                        blueprint["timeout_minutes"] = timeout_minutes
                    if retries is not None:
                        blueprint["retries"] = retries
            if cron is not None:
                from temporalio.client import ScheduleSpec

                schedule.spec = ScheduleSpec(cron_expressions=[cron])
                wf_name = name.removeprefix("sched-")
                if schedule.state:
                    schedule.state.note = f"{wf_name} | {cron}"
            return ScheduleUpdate(schedule=schedule)

        await handle.update(updater)
        logger.info("workflow_updated", name=name, cron=cron, prompt=bool(prompt))
        return {"status": "success", "message": f"Workflow '{name}' updated."}
    except Exception as e:
        logger.error("workflow_update_failed", error=str(e))
        return {"status": "error", "message": f"Could not update '{name}': {e}"}


async def trigger_workflow(name: str) -> dict[str, Any]:
    """Trigger a workflow to run immediately."""
    try:
        client = await get_temporal_client()
        schedule_id = name if name.startswith("sched-") else f"sched-{name}"
        await client.get_schedule_handle(schedule_id).trigger()
        return {
            "status": "success",
            "message": f"Workflow '{name}' triggered. It will run shortly.",
        }
    except Exception as e:
        return {"status": "error", "message": f"Could not trigger '{name}': {e}"}
