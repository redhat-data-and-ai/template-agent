"""Workflow management tools — CRUD on Temporal schedules.

Used by workflow_routes.py REST API for form-based management.
All tools share the same Temporal Client singleton.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import structlog
from pydantic import BaseModel

from deep_agent.temporal.client import get_temporal_client
from deep_agent.temporal.config import temporal_config
from deep_agent.temporal.identity import identity
from deep_agent.temporal.identity.constants import ID_SEPARATOR as _ID_SEPARATOR
from deep_agent.temporal.identity.entities import Owner

logger = structlog.get_logger()

_SCHED_PREFIX = "sched-"
_MAX_SCHEDULE_ID_LENGTH = 1000  # Temporal's default ID length limit
_MEMO_AGENT = "agent"
_MEMO_ORG = "org"
_MEMO_OWNER = "owner"  # owner's ``sub``: the stable ownership ID


def schedule_id_for(created_by: str, name: str) -> str:
    """Schedule ID ``sched-<org>:<agent>:<created_by>:<name>``.

    Unique per org, agent and user, so two users (or agents) can use the same
    workflow name. ``:`` cannot appear in any part, which keeps IDs
    unambiguous. Raises ``ValueError`` for a part that would break that.
    """
    schedule_id = _owner_prefix(created_by) + _checked_part("workflow name", name)
    if len(schedule_id) > _MAX_SCHEDULE_ID_LENGTH:
        raise ValueError("Workflow name is too long")
    return schedule_id


def _owner_prefix(created_by: str) -> str:
    """``sched-<org>:<agent>:<created_by>:``, the start of all of a user's IDs."""
    namespace = identity.settings.namespace
    parts = (
        namespace.org,  # "" when there is no org
        _checked_part("agent name", namespace.agent),
        _checked_part("username", created_by),
    )
    return _SCHED_PREFIX + _ID_SEPARATOR.join(parts) + _ID_SEPARATOR


def _checked_part(label: str, value: str) -> str:
    if not value:
        raise ValueError(f"Schedule ID needs a {label}")
    if _ID_SEPARATOR in value:
        raise ValueError(f"The {label} must not contain '{_ID_SEPARATOR}'")
    return value


def workflow_name(schedule_id: str) -> str:
    """The workflow name: the last part of the schedule ID, kept whole."""
    return schedule_id.rsplit(_ID_SEPARATOR, 1)[-1]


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


def schedule_memo(owner: Owner) -> dict[str, str]:
    """Schedule memo: the agent and org it belongs to, and the owner's ``sub``.

    Listing returns the memo (not the blueprint), so the ``sub`` here lets
    list, quota and bulk actions check ownership without a call per schedule.
    """
    namespace = identity.settings.namespace
    return {
        _MEMO_AGENT: namespace.agent,
        _MEMO_ORG: namespace.org,
        _MEMO_OWNER: owner.sub,
    }


def agent_task_queue() -> str:
    """Task queue for this agent: ``<TEMPORAL_TASK_QUEUE>:<org>:<agent>``.

    Schedules are created on it and only this agent's Worker polls it, so a
    run never lands on another agent's (or org's) Worker.
    """
    namespace = identity.settings.namespace
    return _ID_SEPARATOR.join(
        (temporal_config.task_queue, namespace.org, namespace.agent)
    )


def belongs_to_agent(memo: Mapping[str, Any]) -> bool:
    """True only if the memo records this agent and org. No memo → not ours."""
    namespace = identity.settings.namespace
    return memo.get(_MEMO_AGENT) == namespace.agent and (
        memo.get(_MEMO_ORG) == namespace.org
    )


def _owned_by(memo: Mapping[str, Any], owner: Owner) -> bool:
    """This agent's schedule, and its stored owner ``sub`` is ``owner``'s.

    The username in the schedule ID only narrows the search: usernames can be
    renamed or reassigned, ``sub`` can't.
    """
    return (
        bool(owner.sub)
        and memo.get(_MEMO_OWNER) == owner.sub
        and belongs_to_agent(memo)
    )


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


async def count_user_workflows(owner: Owner) -> int:
    """Count how many workflow schedules a user owns.

    Raises on Temporal errors so the caller fails closed (denies creation)
    rather than silently allowing unlimited workflows.
    """
    return len(await _owned_schedule_ids(owner))


async def _owned_schedule_ids(owner: Owner) -> list[str]:
    """Return the schedule IDs ``owner`` owns on this agent (checked by ``sub``)."""
    if not owner.ldap_uid or not owner.sub:
        return []
    prefix = _owner_prefix(owner.ldap_uid)
    client = await get_temporal_client()
    ids: list[str] = []
    async for sched in await client.list_schedules():
        if sched.id.startswith(prefix) and _owned_by(await sched.memo(), owner):
            ids.append(sched.id)
    return ids


class ScheduleConfig(BaseModel):
    """Schedule configuration for a workflow."""

    cron: str = ""
    timezone: str = "UTC"
    overlap_policy: str | None = None
    paused: bool = False


async def create_workflow(
    name: str,
    prompt: str,
    cron: str,
    service_account: str,
    owner: Owner,
    metadata: dict[str, Any] | None = None,
    timeout_minutes: int = 30,
    retries: int = 3,
    description: str = "",
    schedule: ScheduleConfig | None = None,
    notification: dict[str, Any] | None = None,
    auto_approve: bool = False,
) -> dict[str, Any]:
    """Create a schedule that runs the agent on ``cron``.

    ``owner`` comes from the caller's validated JWT; ``created_by`` in the
    schedule note is derived from it.
    """
    from deep_agent.headless.preflight import unattended_blockers

    blocker = unattended_blockers()
    if blocker:
        return {"status": "error", "message": blocker}
    config = schedule if schedule is not None else ScheduleConfig(cron=cron)
    cron, timezone = config.cron, config.timezone
    overlap_policy = config.overlap_policy or "skip"
    created_by = owner.ldap_uid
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

        schedule_id = schedule_id_for(created_by, name)
        namespace = identity.settings.namespace
        blueprint: dict[str, Any] = {
            "name": name,
            "description": description,
            "prompt": prompt,
            "service_account": service_account,
            "owner": owner.as_claims(),
            "schedule_id": schedule_id,
            # Same values the vault path uses ("" when no org).
            "agent": namespace.agent,
            "org": namespace.org,
            "environment": temporal_config.agent_env,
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
        blueprint["auto_approve"] = auto_approve

        await client.create_schedule(
            id=schedule_id,
            memo=schedule_memo(owner),
            schedule=Schedule(
                action=ScheduleActionStartWorkflow(
                    workflow="BlueprintWorkflow",
                    arg=blueprint,
                    # Unique per user too, so same-named schedules never clash.
                    id=(
                        f"wf-{schedule_id.removeprefix(_SCHED_PREFIX)}-"
                        "{{.ScheduledTime.Format `20060102-150405`}}"
                    ),
                    task_queue=agent_task_queue(),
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
                    paused=config.paused,
                ),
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


def _summarize_schedule(sched: Any) -> dict[str, Any]:
    state = sched.schedule.state
    note = _parse_note(state.note if state else "")
    next_runs = sched.info.next_action_times or []
    recent = sched.info.recent_actions or []
    spec = sched.schedule.spec
    cron_exprs = spec.cron_expressions if spec else []
    return {
        "name": workflow_name(sched.id),
        "id": sched.id,
        "status": "paused" if state and state.paused else "active",
        "cron": cron_exprs[0] if cron_exprs else note.get("cron"),
        "next_run": str(next_runs[0]) if next_runs else "not scheduled",
        "last_run": str(recent[-1].started_at) if recent else "never",
        "created_by": note.get("created_by"),
    }


async def list_workflows(owner: Owner) -> dict[str, Any]:
    """List the schedules ``owner`` owns on this agent (checked by ``sub``)."""
    try:
        created_by = owner.ldap_uid
        prefix = _owner_prefix(created_by) if created_by and owner.sub else ""
        client = await get_temporal_client()
        workflows = []
        async for sched in await client.list_schedules():
            if not prefix or not sched.id.startswith(prefix):
                continue
            if not _owned_by(await sched.memo(), owner):
                continue
            workflows.append(_summarize_schedule(sched))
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


async def delete_workflow(schedule_id: str) -> dict[str, Any]:
    """Delete a scheduled workflow."""
    name = workflow_name(schedule_id)
    try:
        client = await get_temporal_client()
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


async def pause_workflow(schedule_id: str) -> dict[str, Any]:
    """Pause a scheduled workflow atomically, preserving its note metadata."""
    name = workflow_name(schedule_id)
    try:
        client = await get_temporal_client()
        handle = client.get_schedule_handle(schedule_id)

        from temporalio.client import ScheduleUpdate

        def _pause_updater(input: Any) -> ScheduleUpdate:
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


async def resume_workflow(schedule_id: str) -> dict[str, Any]:
    """Resume a paused workflow atomically, preserving its note metadata."""
    name = workflow_name(schedule_id)
    try:
        client = await get_temporal_client()
        handle = client.get_schedule_handle(schedule_id)

        from temporalio.client import ScheduleUpdate

        def _resume_updater(input: Any) -> ScheduleUpdate:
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


def _update_schedule_cron(schedule: Any, name: str, cron: str) -> None:
    from temporalio.client import ScheduleSpec

    tz_name = None
    if schedule.spec and hasattr(schedule.spec, "time_zone_name"):
        tz_name = schedule.spec.time_zone_name
    schedule.spec = ScheduleSpec(
        cron_expressions=[cron],
        time_zone_name=tz_name,
    )
    if schedule.state:
        existing = _parse_note(schedule.state.note or "")
        owner = existing.get("created_by", "")
        schedule.state.note = (
            f"{name} | {cron} | {owner}" if owner else f"{name} | {cron}"
        )


async def update_workflow(
    schedule_id: str,
    prompt: str | None = None,
    cron: str | None = None,
    service_account: str | None = None,
    timeout_minutes: int | None = None,
    retries: int | None = None,
    description: str | None = None,
    notification: dict[str, Any] | None = None,
    overlap_policy: str | None = None,
) -> dict[str, Any]:
    """Update cron, prompt or settings.

    ``service_account`` can change but not be cleared. The owner never changes.
    """
    if service_account is not None and not service_account:
        return {"status": "error", "message": "service_account cannot be cleared"}
    name = workflow_name(schedule_id)
    try:
        client = await get_temporal_client()
        handle = client.get_schedule_handle(schedule_id)

        from temporalio.client import (
            ScheduleActionStartWorkflow,
            ScheduleUpdate,
        )

        def updater(
            input: Any,
        ) -> ScheduleUpdate:
            schedule = input.description.schedule
            action = schedule.action

            changes = {
                key: value
                for key, value in {
                    "prompt": prompt,
                    "service_account": service_account,
                    "timeout_minutes": timeout_minutes,
                    "retries": retries,
                    "description": description,
                    "notification": notification,
                }.items()
                if value is not None
            }
            if isinstance(action, ScheduleActionStartWorkflow) and changes:
                blueprint = _decode_blueprint(action)
                blueprint.update(changes)
                action.args = [blueprint]
                action.task_queue = agent_task_queue()

            if cron is not None:
                _update_schedule_cron(schedule, name, cron)

            if overlap_policy is not None and overlap_policy in _OVERLAP_POLICIES:
                from temporalio.client import ScheduleOverlapPolicy

                policy_name = _OVERLAP_POLICIES[overlap_policy]
                schedule.policy.overlap = getattr(ScheduleOverlapPolicy, policy_name)
                if isinstance(action, ScheduleActionStartWorkflow):
                    blueprint = _decode_blueprint(action)
                    blueprint.setdefault("schedule", {})["overlap_policy"] = (
                        overlap_policy
                    )
                    action.args = [blueprint]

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


async def trigger_workflow(schedule_id: str) -> dict[str, Any]:
    """Trigger a workflow to run immediately."""
    name = workflow_name(schedule_id)
    try:
        client = await get_temporal_client()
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


async def pause_all_workflows(owner: Owner) -> dict[str, Any]:
    """Pause every schedule ``owner`` owns (checked by ``sub``); others are untouched."""
    try:
        schedule_ids = await _owned_schedule_ids(owner)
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


async def resume_all_workflows(owner: Owner) -> dict[str, Any]:
    """Resume every schedule ``owner`` owns (checked by ``sub``); others are untouched."""
    try:
        schedule_ids = await _owned_schedule_ids(owner)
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


async def delete_all_workflows(owner: Owner) -> dict[str, Any]:
    """Delete every schedule ``owner`` owns (checked by ``sub``); others are untouched."""
    try:
        schedule_ids = await _owned_schedule_ids(owner)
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
