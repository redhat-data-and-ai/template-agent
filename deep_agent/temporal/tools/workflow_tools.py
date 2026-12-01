"""Workflow management tools — CRUD on Temporal schedules.

Used by workflow_routes.py REST API for form-based management.
All tools share the same Temporal Client singleton.
"""

from __future__ import annotations

import json
import os
from typing import Any

import structlog

from deep_agent.temporal.client import get_temporal_client
from deep_agent.temporal.config import temporal_config

logger = structlog.get_logger()

_GATEWAY_URL = os.environ.get("AIF_GATEWAY_URL", "http://localhost:8081")
_AGENT_NAME = os.environ.get(
    "AIF_AGENT_NAME",
    os.environ.get("DEPLOYED_AGENT_NAME", "local-agent"),
)
_AGENT_ORG = os.environ.get(
    "AIF_AGENT_ORG", os.environ.get("DEPLOYED_AGENT_ORG", "aurora")
)
_AGENT_ENV = os.environ.get("AIF_AGENT_ENV", "preprod")

_SCHED_PREFIX = "sched-"


def _to_schedule_id(name: str) -> str:
    """Convert a workflow name to a schedule ID.

    Prepends the prefix if not already present.
    """
    if name.startswith(_SCHED_PREFIX):
        return name
    return f"{_SCHED_PREFIX}{name}"


def _safe_literal(value: str) -> str:
    """Escape a string for use in a Temporal visibility query literal."""
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _decode_blueprint(action: Any) -> dict[str, Any]:
    """Decode the blueprint dict from a schedule action's args.

    Temporal 1.36.0 may store args as protobuf Payload objects
    rather than plain dicts.
    """
    if not hasattr(action, "args") or not action.args:
        return {}
    raw = action.args[0]
    if isinstance(raw, dict):
        return raw
    if hasattr(raw, "data"):
        try:
            result: dict[str, Any] = json.loads(raw.data)
            return result
        except (json.JSONDecodeError, TypeError, AttributeError):
            pass
    return {}


async def create_workflow(
    name: str,
    prompt: str,
    cron: str,
    service_account: str = "",
    metadata: dict[str, Any] | None = None,
    timeout_minutes: int = 30,
    retries: int = 3,
) -> dict[str, Any]:
    """Create a scheduled workflow that runs the agent on a cron schedule.

    Args:
        name: Unique workflow name (e.g., 'weekly-sales-report')
        prompt: The message to send to the agent on each run
        cron: Cron expression (e.g., '0 9 * * MON' = every Monday 9 AM)
        service_account: Optional service account name for headless auth
        metadata: Optional key-value pairs passed to the Worker at runtime
        timeout_minutes: Max execution time in minutes (default 30)
        retries: Max retry attempts (default 3)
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

        schedule_id = _to_schedule_id(name)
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
                        "timeout_minutes": timeout_minutes,
                        "retries": retries,
                    },
                    id=(f"wf-{name}-{{{{.ScheduledTime.Format `20060102-150405`}}}}"),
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
            "message": (f"Workflow '{name}' created and scheduled with cron '{cron}'."),
        }
    except Exception as e:
        if "already" in str(e).lower():
            return {
                "status": "error",
                "message": (
                    f"Workflow '{name}' already exists."
                    " Use a different name or delete it first."
                ),
            }
        logger.error("workflow_create_failed", error=str(e))
        return {"status": "error", "message": str(e)}


async def list_workflows() -> dict[str, Any]:
    """List all scheduled workflows."""
    try:
        client = await get_temporal_client()
        workflows = []
        async for sched in await client.list_schedules():
            if not sched.id.startswith(_SCHED_PREFIX):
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
                    "name": sched.id.removeprefix(_SCHED_PREFIX),
                    "id": sched.id,
                    "status": "paused" if paused else "active",
                    "cron": cron,
                    "next_run": (str(next_runs[0]) if next_runs else "not scheduled"),
                    "last_run": (str(recent[-1].started_at) if recent else "never"),
                }
            )
        return {
            "status": "success",
            "count": len(workflows),
            "workflows": workflows,
            "message": (
                f"Found {len(workflows)} workflow(s)."
                if workflows
                else "No workflows found."
            ),
        }
    except Exception as e:
        logger.error("workflow_list_failed", error=str(e))
        return {"status": "error", "message": str(e)}


async def delete_workflow(name: str) -> dict[str, Any]:
    """Delete a scheduled workflow."""
    try:
        client = await get_temporal_client()
        schedule_id = _to_schedule_id(name)
        await client.get_schedule_handle(schedule_id).delete()
        logger.info("workflow_deleted", name=name)
        return {
            "status": "success",
            "message": f"Workflow '{name}' deleted successfully.",
        }
    except Exception:
        return {
            "status": "error",
            "message": (f"Workflow '{name}' not found or could not be deleted."),
        }


async def pause_workflow(name: str) -> dict[str, Any]:
    """Pause a scheduled workflow atomically, preserving its note metadata."""
    try:
        client = await get_temporal_client()
        schedule_id = _to_schedule_id(name)
        handle = client.get_schedule_handle(schedule_id)

        from temporalio.client import ScheduleUpdate

        async def _pause_updater(input: Any) -> ScheduleUpdate:
            schedule = input.description.schedule
            if schedule.state:
                schedule.state.paused = True
            return ScheduleUpdate(schedule=schedule)

        await handle.update(_pause_updater)
        return {
            "status": "success",
            "message": f"Workflow '{name}' paused.",
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"Could not pause '{name}': {e}",
        }


async def resume_workflow(name: str) -> dict[str, Any]:
    """Resume a paused workflow atomically, preserving its note metadata."""
    try:
        client = await get_temporal_client()
        schedule_id = _to_schedule_id(name)
        handle = client.get_schedule_handle(schedule_id)

        from temporalio.client import ScheduleUpdate

        async def _resume_updater(input: Any) -> ScheduleUpdate:
            schedule = input.description.schedule
            if schedule.state:
                schedule.state.paused = False
            return ScheduleUpdate(schedule=schedule)

        await handle.update(_resume_updater)
        return {
            "status": "success",
            "message": f"Workflow '{name}' resumed.",
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"Could not resume '{name}': {e}",
        }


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
        schedule_id = _to_schedule_id(name)
        handle = client.get_schedule_handle(schedule_id)

        from temporalio.client import (
            ScheduleActionStartWorkflow,
            ScheduleSpec,
            ScheduleUpdate,
        )

        async def updater(
            input: Any,
        ) -> ScheduleUpdate:
            schedule = input.description.schedule
            action = schedule.action

            blueprint = _decode_blueprint(action)
            changed = False
            if prompt is not None:
                blueprint["prompt"] = prompt
                changed = True
            if service_account is not None:
                blueprint["service_account"] = service_account
                changed = True
            if timeout_minutes is not None:
                blueprint["timeout_minutes"] = timeout_minutes
                changed = True
            if retries is not None:
                blueprint["retries"] = retries
                changed = True

            if changed and isinstance(action, ScheduleActionStartWorkflow):
                action.args = [blueprint]

            if cron is not None:
                schedule.spec = ScheduleSpec(cron_expressions=[cron])
                wf_name = name.removeprefix(_SCHED_PREFIX)
                if schedule.state:
                    schedule.state.note = f"{wf_name} | {cron}"

            return ScheduleUpdate(schedule=schedule)

        await handle.update(updater)
        logger.info("workflow_updated", name=name, cron=cron, prompt=bool(prompt))
        return {
            "status": "success",
            "message": f"Workflow '{name}' updated.",
        }
    except Exception as e:
        logger.error("workflow_update_failed", error=str(e))
        return {
            "status": "error",
            "message": f"Could not update '{name}': {e}",
        }


async def trigger_workflow(name: str) -> dict[str, Any]:
    """Trigger a workflow to run immediately."""
    try:
        client = await get_temporal_client()
        schedule_id = _to_schedule_id(name)
        await client.get_schedule_handle(schedule_id).trigger()
        return {
            "status": "success",
            "message": (f"Workflow '{name}' triggered. It will run shortly."),
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"Could not trigger '{name}': {e}",
        }


async def pause_all_workflows() -> dict[str, Any]:
    """Pause all scheduled workflows in this agent's namespace."""
    try:
        client = await get_temporal_client()
        from temporalio.client import ScheduleUpdate

        paused = 0
        skipped = 0
        errors: list[str] = []
        async for sched in await client.list_schedules():
            if not sched.id.startswith(_SCHED_PREFIX):
                continue
            try:
                handle = client.get_schedule_handle(sched.id)
                changed = False

                async def _pause(inp: Any) -> ScheduleUpdate:
                    nonlocal changed
                    s = inp.description.schedule
                    if s.state and not s.state.paused:
                        s.state.paused = True
                        changed = True
                    return ScheduleUpdate(schedule=s)

                await handle.update(_pause)
                if changed:
                    paused += 1
                else:
                    skipped += 1
            except Exception as exc:
                errors.append(f"{sched.id}: {exc}")

        logger.info(
            "workflows_paused_all", count=paused, skipped=skipped, errors=len(errors)
        )
        return {
            "status": "success",
            "paused": paused,
            "skipped": skipped,
            "errors": errors,
            "message": f"Paused {paused} workflow(s).",
        }
    except Exception as e:
        logger.error("workflows_pause_all_failed", error=str(e))
        return {"status": "error", "message": str(e)}


async def resume_all_workflows() -> dict[str, Any]:
    """Resume all paused workflows in this agent's namespace."""
    try:
        client = await get_temporal_client()
        from temporalio.client import ScheduleUpdate

        resumed = 0
        skipped = 0
        errors: list[str] = []
        async for sched in await client.list_schedules():
            if not sched.id.startswith(_SCHED_PREFIX):
                continue
            try:
                handle = client.get_schedule_handle(sched.id)
                changed = False

                async def _resume(inp: Any) -> ScheduleUpdate:
                    nonlocal changed
                    s = inp.description.schedule
                    if s.state and s.state.paused:
                        s.state.paused = False
                        changed = True
                    return ScheduleUpdate(schedule=s)

                await handle.update(_resume)
                if changed:
                    resumed += 1
                else:
                    skipped += 1
            except Exception as exc:
                errors.append(f"{sched.id}: {exc}")

        logger.info(
            "workflows_resumed_all", count=resumed, skipped=skipped, errors=len(errors)
        )
        return {
            "status": "success",
            "resumed": resumed,
            "skipped": skipped,
            "errors": errors,
            "message": f"Resumed {resumed} workflow(s).",
        }
    except Exception as e:
        logger.error("workflows_resume_all_failed", error=str(e))
        return {"status": "error", "message": str(e)}


async def delete_all_workflows() -> dict[str, Any]:
    """Delete all scheduled workflows in this agent's namespace."""
    try:
        client = await get_temporal_client()
        deleted = 0
        errors: list[str] = []
        schedule_ids: list[str] = []
        async for sched in await client.list_schedules():
            if sched.id.startswith(_SCHED_PREFIX):
                schedule_ids.append(sched.id)

        for sid in schedule_ids:
            try:
                await client.get_schedule_handle(sid).delete()
                deleted += 1
            except Exception as exc:
                errors.append(f"{sid}: {exc}")

        logger.info("workflows_deleted_all", count=deleted, errors=len(errors))
        return {
            "status": "success",
            "deleted": deleted,
            "errors": errors,
            "message": f"Deleted {deleted} workflow(s).",
        }
    except Exception as e:
        logger.error("workflows_delete_all_failed", error=str(e))
        return {"status": "error", "message": str(e)}
