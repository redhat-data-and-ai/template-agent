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


_OVERLAP_POLICIES = {
    "skip": "SKIP",
    "allow": "ALLOW_ALL",
    "cancel": "CANCEL_OTHER",
    "terminate": "TERMINATE_OTHER",
}


def _parse_note(note: str) -> dict[str, str]:
    """Parse schedule note ``name | cron | created_by`` into a dict."""
    parts = note.split(" | ")
    result: dict[str, str] = {}
    if len(parts) >= 1:
        result["name"] = parts[0]
    if len(parts) >= 2:
        result["cron"] = parts[1]
    if len(parts) >= 3:
        result["created_by"] = parts[2]
    return result


async def count_user_workflows(user_id: str) -> int:
    """Count how many workflow schedules a user owns.

    Raises on Temporal errors so the caller fails closed (denies creation)
    rather than silently allowing unlimited workflows.
    """
    client = await get_temporal_client()
    count = 0
    async for sched in await client.list_schedules():
        if not sched.id.startswith(_SCHED_PREFIX):
            continue
        state = getattr(getattr(sched, "schedule", None), "state", None)
        note = getattr(state, "note", "") or ""
        parsed = _parse_note(note)
        if parsed.get("created_by") == user_id:
            count += 1
    return count


async def create_workflow(
    name: str,
    prompt: str,
    cron: str,
    service_account: str = "",
    metadata: dict[str, Any] | None = None,
    timeout_minutes: int = 30,
    retries: int = 3,
    description: str = "",
    timezone: str = "UTC",
    overlap_policy: str = "skip",
    paused: bool = False,
    notification: dict[str, Any] | None = None,
    created_by: str = "",
) -> dict[str, Any]:
    """Create a scheduled workflow that runs the agent on a cron schedule."""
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

        if overlap_policy not in _OVERLAP_POLICIES:
            return {
                "status": "error",
                "message": f"Invalid overlap_policy '{overlap_policy}'. "
                f"Must be one of: {', '.join(sorted(_OVERLAP_POLICIES))}",
            }
        policy_name = _OVERLAP_POLICIES[overlap_policy]
        temporal_overlap = getattr(ScheduleOverlapPolicy, policy_name)

        blueprint: dict[str, Any] = {
            "name": name,
            "description": description,
            "prompt": prompt,
            "service_account": service_account,
            "agent": _AGENT_NAME,
            "org": _AGENT_ORG,
            "environment": _AGENT_ENV,
            "timeout_minutes": timeout_minutes,
            "retries": retries,
            "schedule": {
                "cron": cron,
                "timezone": timezone,
                "overlap_policy": overlap_policy,
            },
            "metadata": metadata or {},
        }
        if notification:
            blueprint["notification"] = notification

        schedule_id = _to_schedule_id(name)
        await client.create_schedule(
            id=schedule_id,
            schedule=Schedule(
                action=ScheduleActionStartWorkflow(
                    workflow="BlueprintWorkflow",
                    arg=blueprint,
                    id=(f"wf-{name}-{{{{.ScheduledTime.Format `20060102-150405`}}}}"),
                    task_queue=temporal_config.task_queue,
                ),
                spec=ScheduleSpec(
                    cron_expressions=[cron],
                    time_zone_name=timezone if timezone != "UTC" else None,
                ),
                policy=SchedulePolicy(overlap=temporal_overlap),
                state=ScheduleState(
                    note=f"{name} | {cron} | {created_by}"
                    if created_by
                    else f"{name} | {cron}",
                    paused=paused,
                ),
            ),
        )
        logger.info("workflow_created", name=name, cron=cron, created_by=created_by)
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
            parsed_note = _parse_note(note)
            workflows.append(
                {
                    "name": sched.id.removeprefix(_SCHED_PREFIX),
                    "id": sched.id,
                    "status": "paused" if paused else "active",
                    "cron": cron,
                    "next_run": (str(next_runs[0]) if next_runs else "not scheduled"),
                    "last_run": (str(recent[-1].started_at) if recent else "never"),
                    "created_by": parsed_note.get("created_by"),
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
    description: str | None = None,
    notification: dict[str, Any] | None = None,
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
            if description is not None:
                blueprint["description"] = description
                changed = True
            if notification is not None:
                blueprint["notification"] = notification
                changed = True

            if changed and isinstance(action, ScheduleActionStartWorkflow):
                action.args = [blueprint]

            if cron is not None:
                schedule.spec = ScheduleSpec(cron_expressions=[cron])
                wf_name = name.removeprefix(_SCHED_PREFIX)
                if schedule.state:
                    existing = _parse_note(schedule.state.note or "")
                    owner = existing.get("created_by", "")
                    schedule.state.note = (
                        f"{wf_name} | {cron} | {owner}"
                        if owner
                        else f"{wf_name} | {cron}"
                    )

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


async def _list_schedule_ids() -> list[str]:
    """List all sched-prefixed schedule IDs in this namespace."""
    client = await get_temporal_client()
    ids: list[str] = []
    async for sched in await client.list_schedules():
        if sched.id.startswith(_SCHED_PREFIX):
            ids.append(sched.id)
    return ids


async def pause_all_workflows() -> dict[str, Any]:
    """Pause all scheduled workflows using the single-workflow pause API."""
    try:
        schedule_ids = await _list_schedule_ids()
        paused = 0
        errors: list[str] = []
        for sid in schedule_ids:
            result = await pause_workflow(sid)
            if result["status"] == "success":
                paused += 1
            else:
                errors.append(f"{sid}: {result['message']}")

        logger.info("workflows_paused_all", count=paused, errors=len(errors))
        return {
            "status": "success",
            "paused": paused,
            "errors": errors,
            "message": f"Paused {paused} workflow(s).",
        }
    except Exception as e:
        logger.error("workflows_pause_all_failed", error=str(e))
        return {"status": "error", "message": str(e)}


async def resume_all_workflows() -> dict[str, Any]:
    """Resume all paused workflows using the single-workflow resume API."""
    try:
        schedule_ids = await _list_schedule_ids()
        resumed = 0
        errors: list[str] = []
        for sid in schedule_ids:
            result = await resume_workflow(sid)
            if result["status"] == "success":
                resumed += 1
            else:
                errors.append(f"{sid}: {result['message']}")

        logger.info("workflows_resumed_all", count=resumed, errors=len(errors))
        return {
            "status": "success",
            "resumed": resumed,
            "errors": errors,
            "message": f"Resumed {resumed} workflow(s).",
        }
    except Exception as e:
        logger.error("workflows_resume_all_failed", error=str(e))
        return {"status": "error", "message": str(e)}


async def delete_all_workflows() -> dict[str, Any]:
    """Delete all scheduled workflows using the single-workflow delete API."""
    try:
        schedule_ids = await _list_schedule_ids()
        deleted = 0
        errors: list[str] = []
        for sid in schedule_ids:
            result = await delete_workflow(sid)
            if result["status"] == "success":
                deleted += 1
            else:
                errors.append(f"{sid}: {result['message']}")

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
