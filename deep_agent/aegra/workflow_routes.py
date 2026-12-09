"""Workflow and schedule management routes — REST API for Template-UI form.

Uses the shared Temporal Client from deep_agent.temporal.client.
Same Client is used by the MCP tools and the Worker.

Routes:
  POST   /api/workflows              Create a workflow + schedule
  GET    /api/workflows              List workflows
  GET    /api/workflows/{id}         Get workflow details
  PUT    /api/workflows/{id}         Update workflow
  DELETE /api/workflows/{id}         Delete workflow + schedule
  POST   /api/workflows/{id}/trigger Trigger a run now
  POST   /api/workflows/{id}/pause   Pause the schedule
  POST   /api/workflows/{id}/resume  Resume the schedule
  GET    /api/workflows/{id}/runs    List past runs
"""

from __future__ import annotations

import re
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from deep_agent.src.personalization.repository import PersonalizationRepository
from deep_agent.src.settings import settings
from deep_agent.temporal.client import get_temporal_client
from deep_agent.temporal.config import temporal_config
from deep_agent.temporal.identity import identity
from deep_agent.temporal.identity.entities import Owner
from deep_agent.temporal.tools.workflow_tools import ScheduleConfig as ScheduleConfig
from deep_agent.temporal.tools.workflow_tools import (
    _decode_blueprint,
    belongs_to_agent,
    count_user_workflows,
    schedule_id_for,
)
from deep_agent.temporal.tools.workflow_tools import (
    create_workflow as _create_wf,
)
from deep_agent.temporal.tools.workflow_tools import (
    delete_all_workflows as _delete_all_wf,
)
from deep_agent.temporal.tools.workflow_tools import (
    delete_workflow as _delete_wf,
)
from deep_agent.temporal.tools.workflow_tools import (
    list_workflows as _list_wf,
)
from deep_agent.temporal.tools.workflow_tools import (
    pause_all_workflows as _pause_all_wf,
)
from deep_agent.temporal.tools.workflow_tools import (
    pause_workflow as _pause_wf,
)
from deep_agent.temporal.tools.workflow_tools import (
    resume_all_workflows as _resume_all_wf,
)
from deep_agent.temporal.tools.workflow_tools import (
    resume_workflow as _resume_wf,
)
from deep_agent.temporal.tools.workflow_tools import (
    trigger_workflow as _trigger_wf,
)
from deep_agent.temporal.tools.workflow_tools import (
    update_workflow as _update_wf,
)
from deep_agent.utils.pylogger import get_python_logger

logger = get_python_logger()

router = APIRouter(prefix="/api/workflows", tags=["workflows"])

_WORKFLOW_NOT_FOUND = "Workflow not found"
_TEMPORAL_UNAVAILABLE = "Temporal unavailable"
_INVALID_WORKFLOW_REQUEST = "Invalid workflow request"

_SAFE_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]+$")


def _check_temporal() -> None:
    """Raise 503 if Temporal is not configured."""
    if not temporal_config.enabled:
        raise HTTPException(
            status_code=503,
            detail="Temporal not configured for this agent",
        )


def _schedule_id(created_by: str, workflow_id: str) -> str:
    """The user's schedule ID for ``workflow_id``. 400 if it can't be built."""
    try:
        return schedule_id_for(created_by, workflow_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


async def _schedule_owner(schedule_id: str) -> Owner:
    """Owner stored in the schedule. Empty ``sub`` (legacy) means nobody can manage it.

    404 if the schedule belongs to a different agent or org.
    """
    try:
        client = await get_temporal_client()
        desc = await client.get_schedule_handle(schedule_id).describe()
    except Exception as exc:
        if "not found" in str(exc).lower():
            raise HTTPException(status_code=404, detail=_WORKFLOW_NOT_FOUND) from None
        raise HTTPException(status_code=503, detail=_TEMPORAL_UNAVAILABLE) from None
    if not belongs_to_agent(await desc.memo()):
        raise HTTPException(status_code=404, detail=_WORKFLOW_NOT_FOUND)
    owner = _decode_blueprint(desc.schedule.action).get("owner") or {}
    return Owner(**owner) if owner.get("sub") else Owner(sub="")


async def _require_manager(request: Request, workflow_id: str) -> tuple[Owner, str]:
    """Allow the schedule owner only. Returns the owner and the schedule ID.

    The ID is built from the caller's username, so another user's schedule
    is never even looked up: it is simply not found (404).
    """
    _check_temporal()
    _validate_name(workflow_id)
    caller = await identity.authorizer.developer(request)
    schedule_id = _schedule_id(caller.owner.ldap_uid, workflow_id)
    owner = await _schedule_owner(schedule_id)
    identity.authorizer.ensure_owner(caller, owner.sub)
    return owner, schedule_id


def _validate_name(name: str) -> None:
    """Reject workflow names that are not safe identifiers."""
    if not _SAFE_NAME_RE.fullmatch(name):
        raise HTTPException(
            status_code=400,
            detail="Workflow name must contain only alphanumeric characters, hyphens, and underscores.",
        )


_VALID_OVERLAP_POLICIES = {"skip", "allow", "cancel", "terminate"}


class NotificationConfig(BaseModel):
    """Notification settings for workflow events."""

    on_success: bool = False
    on_failure: bool = True
    on_timeout: bool = True
    channels: list[str] = Field(default_factory=list)
    email_recipients: str = ""
    slack_webhook: str = ""


class CreateWorkflowRequest(BaseModel):
    """Request body for creating a new workflow schedule."""

    name: str
    prompt: str
    cron: str = ""
    description: str = ""
    service_account: str = Field(
        default="", description="Registered SA name (required)"
    )
    metadata: dict = Field(default_factory=dict)
    timeout_minutes: int = Field(default=30, gt=0)
    retries: int = Field(default=3, ge=1)
    schedule: ScheduleConfig | None = None
    notification: NotificationConfig | None = None
    auto_approve: bool = Field(
        default=False,
        description="Auto-approve HITL tool interrupts during headless execution",
    )
    consent_accepted: bool = Field(
        default=False,
        description="User must accept responsibility for automated execution by SA",
    )


class UpdateWorkflowRequest(BaseModel):
    """Request body for updating an existing workflow schedule."""

    prompt: str | None = None
    cron: str | None = None
    description: str | None = None
    service_account: str | None = None
    timeout_minutes: int | None = Field(default=None, gt=0)
    retries: int | None = Field(default=None, ge=1)
    schedule: ScheduleConfig | None = None
    notification: NotificationConfig | None = None


class WorkflowSummary(BaseModel):
    """Workflow schedule summary returned by the list endpoint."""

    id: str
    name: str
    status: str = "active"
    cron: str | None = None
    next_run: str | None = None
    last_run: str | None = None
    created_by: str | None = None


class WorkflowRunSummary(BaseModel):
    """Past workflow execution summary."""

    run_id: str
    workflow_id: str
    status: str
    start_time: str
    close_time: str | None = None


@router.get("/quota", responses={503: {"description": _TEMPORAL_UNAVAILABLE}})
async def get_quota(request: Request) -> dict[str, Any]:
    """Caller's workflow usage and limit (developers only)."""
    _check_temporal()
    caller = await identity.authorizer.developer(request)
    limit = temporal_config.max_workflows_per_user
    used = await count_user_workflows(caller.owner)
    return {
        "used": used,
        "limit": limit,
        "remaining": max(0, limit - used) if limit > 0 else -1,
        "can_create": limit == 0 or used < limit,
    }


def _creation_schedule(req: CreateWorkflowRequest) -> ScheduleConfig:
    cron = req.cron
    timezone = "UTC"
    overlap_policy = "skip"
    paused = False
    if req.schedule:
        cron = req.schedule.cron or cron
        timezone = req.schedule.timezone
        overlap_policy = req.schedule.overlap_policy
        paused = req.schedule.paused

    if not cron:
        raise HTTPException(
            status_code=400,
            detail="Cron expression is required (either top-level or in schedule).",
        )
    if overlap_policy not in _VALID_OVERLAP_POLICIES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid overlap_policy '{overlap_policy}'. Must be one of: {', '.join(sorted(_VALID_OVERLAP_POLICIES))}",
        )
    return ScheduleConfig(
        cron=cron, timezone=timezone, overlap_policy=overlap_policy, paused=paused
    )


@router.post(
    "",
    response_model=dict,
    responses={
        400: {"description": "Invalid workflow settings or missing consent"},
        409: {"description": "Workflow already exists"},
        422: {"description": "Workflow cannot run unattended"},
        429: {"description": "Workflow quota exceeded"},
        500: {"description": "Workflow creation failed"},
        503: {"description": _TEMPORAL_UNAVAILABLE},
    },
)
async def create_workflow(
    request: Request, req: CreateWorkflowRequest
) -> dict[str, Any]:
    """Create a schedule. The caller becomes the owner; an SA is required."""
    _check_temporal()
    _validate_name(req.name)
    owner = await identity.authorizer.authorize_schedule(request, req.service_account)
    if not req.consent_accepted:
        raise HTTPException(
            status_code=400,
            detail="You must accept the consent to use agent by SA triggering this workflow.",
        )
    _schedule_id(owner.ldap_uid, req.name)  # 400 early if no valid ID can be built

    from deep_agent.headless.preflight import unattended_blockers

    blocker = unattended_blockers()
    if blocker:
        raise HTTPException(status_code=422, detail=blocker)

    limit = temporal_config.max_workflows_per_user
    if limit > 0:
        used = await count_user_workflows(owner)
        if used >= limit:
            raise HTTPException(
                status_code=429,
                detail=f"Workflow limit reached ({used}/{limit}). Delete an existing workflow to create a new one.",
            )

    schedule = _creation_schedule(req)

    repo = PersonalizationRepository(settings.database_uri)
    await repo.store_consent(owner.ldap_uid, "approved", scope="workflow")

    result = await _create_wf(
        req.name,
        req.prompt,
        schedule.cron,
        req.service_account,
        owner,
        req.metadata,
        timeout_minutes=req.timeout_minutes,
        retries=req.retries,
        description=req.description,
        schedule=schedule,
        notification=req.notification.model_dump() if req.notification else None,
        auto_approve=req.auto_approve,
    )
    if result.get("status") == "error":
        status_code = 409 if "already exists" in result.get("message", "") else 500
        raise HTTPException(status_code=status_code, detail=result["message"])

    await _enforce_created_workflow_quota(owner, req.name, limit)
    return result


async def _enforce_created_workflow_quota(owner: Owner, name: str, limit: int) -> None:
    if limit > 0:
        try:
            actual = await count_user_workflows(owner)
        except Exception:
            logger.warning("workflow_quota_recount_failed", workflow_name=name)
            return
        if actual > limit:
            sid = _schedule_id(owner.ldap_uid, name)
            rollback = await _delete_wf(sid)
            if rollback.get("status") == "error":
                logger.error("workflow_quota_rollback_failed")
                pause_result = await _pause_wf(sid)
                if pause_result.get("status") == "error":
                    logger.error("workflow_quota_pause_fallback_failed")
            raise HTTPException(
                status_code=429,
                detail=f"Workflow limit reached ({limit}). Delete an existing workflow to create a new one.",
            )


@router.get(
    "",
    responses={
        500: {"description": "Workflow listing failed"},
        503: {"description": _TEMPORAL_UNAVAILABLE},
    },
)
async def list_workflows_route(
    request: Request,
) -> list[WorkflowSummary]:
    """List the caller's own schedules (developers only)."""
    caller = await identity.authorizer.developer(request)
    _check_temporal()
    result = await _list_wf(caller.owner)
    if result.get("status") == "error":
        raise HTTPException(status_code=500, detail=result["message"])
    workflows = result.get("workflows", [])
    return [
        WorkflowSummary(
            id=w.get("id", ""),
            name=w.get("name", ""),
            status=w.get("status", "active"),
            cron=w.get("cron"),
            next_run=w.get("next_run"),
            last_run=w.get("last_run"),
            created_by=w.get("created_by"),
        )
        for w in workflows
    ]


@router.post("/pause-all", responses={503: {"description": _TEMPORAL_UNAVAILABLE}})
async def pause_all(request: Request) -> dict[str, Any]:
    """Pause all of the caller's schedules. Other users' are untouched."""
    _check_temporal()
    caller = await identity.authorizer.developer(request)
    return await _pause_all_wf(caller.owner)


@router.post("/resume-all", responses={503: {"description": _TEMPORAL_UNAVAILABLE}})
async def resume_all(request: Request) -> dict[str, Any]:
    """Resume all of the caller's schedules. Other users' are untouched."""
    _check_temporal()
    caller = await identity.authorizer.developer(request)
    return await _resume_all_wf(caller.owner)


@router.post("/delete-all", responses={503: {"description": _TEMPORAL_UNAVAILABLE}})
async def delete_all(request: Request) -> dict[str, Any]:
    """Delete all of the caller's schedules. Other users' are untouched."""
    _check_temporal()
    caller = await identity.authorizer.developer(request)
    return await _delete_all_wf(caller.owner)


@router.get(
    "/{workflow_id}",
    responses={
        400: {"description": _INVALID_WORKFLOW_REQUEST},
        404: {"description": _WORKFLOW_NOT_FOUND},
        503: {"description": _TEMPORAL_UNAVAILABLE},
    },
)
async def get_workflow(request: Request, workflow_id: str) -> dict[str, Any]:
    """Get workflow details including blueprint prompt and settings."""
    _, sid = await _require_manager(request, workflow_id)
    try:
        client = await get_temporal_client()
        handle = client.get_schedule_handle(sid)
        desc = await handle.describe()
    except HTTPException:
        raise
    except Exception as exc:
        if "not found" in str(exc).lower():
            raise HTTPException(status_code=404, detail=_WORKFLOW_NOT_FOUND)
        raise HTTPException(status_code=503, detail=_TEMPORAL_UNAVAILABLE)

    blueprint = _decode_blueprint(desc.schedule.action)

    cron_exprs = desc.schedule.spec.cron_expressions if desc.schedule.spec else []
    if cron_exprs:
        cron = cron_exprs[0]
    else:
        note = desc.schedule.state.note if desc.schedule.state else ""
        parts = note.split(" | ")
        cron = parts[1] if len(parts) >= 2 else None

    schedule_config = blueprint.get("schedule", {})

    return {
        "id": sid,
        "name": workflow_id,
        "prompt": blueprint.get("prompt", ""),
        "description": blueprint.get("description", ""),
        "cron": cron,
        "service_account": blueprint.get("service_account", ""),
        "timeout_minutes": blueprint.get("timeout_minutes", 30),
        "retries": blueprint.get("retries", 3),
        "paused": (desc.schedule.state.paused if desc.schedule.state else False),
        "schedule": {
            "cron": cron,
            "timezone": schedule_config.get("timezone", "UTC"),
            "overlap_policy": schedule_config.get("overlap_policy", "skip"),
        },
        "notification": blueprint.get("notification"),
        "metadata": blueprint.get("metadata", {}),
        "num_actions": desc.info.num_actions,
        "next_action_times": [str(t) for t in (desc.info.next_action_times or [])],
    }


@router.put(
    "/{workflow_id}",
    responses={
        400: {"description": _INVALID_WORKFLOW_REQUEST},
        404: {"description": _WORKFLOW_NOT_FOUND},
        503: {"description": _TEMPORAL_UNAVAILABLE},
    },
)
async def update_workflow(
    request: Request,
    workflow_id: str,
    req: UpdateWorkflowRequest,
) -> dict[str, Any]:
    """Update an existing workflow's cron, prompt, or settings."""
    schedule_owner, sid = await _require_manager(request, workflow_id)
    if req.service_account is not None:
        # The Worker reads the owner's folder, so the SA must be the owner's.
        await identity.authorizer.authorize_sa_for(schedule_owner, req.service_account)
    cron = req.cron
    if req.schedule and req.schedule.cron:
        cron = req.schedule.cron

    result = await _update_wf(
        sid,
        prompt=req.prompt,
        cron=cron,
        service_account=req.service_account,
        timeout_minutes=req.timeout_minutes,
        retries=req.retries,
        description=req.description,
        notification=req.notification.model_dump() if req.notification else None,
    )
    if result.get("status") == "error":
        raise HTTPException(status_code=400, detail=result["message"])
    return result


@router.delete(
    "/{workflow_id}",
    responses={
        400: {"description": _INVALID_WORKFLOW_REQUEST},
        404: {"description": _WORKFLOW_NOT_FOUND},
        503: {"description": _TEMPORAL_UNAVAILABLE},
    },
)
async def delete_workflow(request: Request, workflow_id: str) -> dict[str, str]:
    """Delete a workflow schedule."""
    _, sid = await _require_manager(request, workflow_id)
    result = await _delete_wf(sid)
    if result.get("status") == "error":
        logger.warning("workflow_delete_failed", error=result.get("message"))
        raise HTTPException(status_code=503, detail="Failed to delete workflow")
    return result


@router.post(
    "/{workflow_id}/trigger",
    responses={
        400: {"description": _INVALID_WORKFLOW_REQUEST},
        404: {"description": _WORKFLOW_NOT_FOUND},
        503: {"description": _TEMPORAL_UNAVAILABLE},
    },
)
async def trigger_workflow(request: Request, workflow_id: str) -> dict[str, str]:
    """Trigger an immediate workflow run."""
    _, sid = await _require_manager(request, workflow_id)
    result = await _trigger_wf(sid)
    if result.get("status") == "error":
        logger.warning("workflow_trigger_failed", error=result.get("message"))
        raise HTTPException(status_code=503, detail="Failed to trigger workflow")
    return result


@router.post(
    "/{workflow_id}/pause",
    responses={
        400: {"description": _INVALID_WORKFLOW_REQUEST},
        404: {"description": _WORKFLOW_NOT_FOUND},
        503: {"description": _TEMPORAL_UNAVAILABLE},
    },
)
async def pause_workflow(request: Request, workflow_id: str) -> dict[str, str]:
    """Pause a workflow schedule."""
    _, sid = await _require_manager(request, workflow_id)
    result = await _pause_wf(sid)
    if result.get("status") == "error":
        logger.warning("workflow_pause_failed", error=result.get("message"))
        raise HTTPException(status_code=503, detail="Failed to pause workflow")
    return result


@router.post(
    "/{workflow_id}/resume",
    responses={
        400: {"description": _INVALID_WORKFLOW_REQUEST},
        404: {"description": _WORKFLOW_NOT_FOUND},
        503: {"description": _TEMPORAL_UNAVAILABLE},
    },
)
async def resume_workflow(request: Request, workflow_id: str) -> dict[str, str]:
    """Resume a paused workflow schedule."""
    _, sid = await _require_manager(request, workflow_id)
    result = await _resume_wf(sid)
    if result.get("status") == "error":
        logger.warning("workflow_resume_failed", error=result.get("message"))
        raise HTTPException(status_code=503, detail="Failed to resume workflow")
    return result


@router.get(
    "/{workflow_id}/runs",
    responses={
        400: {"description": "Invalid workflow ID"},
        404: {"description": _WORKFLOW_NOT_FOUND},
        503: {"description": "Temporal or run history unavailable"},
    },
)
async def list_runs(request: Request, workflow_id: str) -> list[WorkflowRunSummary]:
    """List past runs for a workflow."""
    _, sid = await _require_manager(request, workflow_id)
    safe_sid = sid.replace("\\", "\\\\").replace('"', '\\"')
    try:
        client = await get_temporal_client()
    except Exception:
        raise HTTPException(status_code=503, detail=_TEMPORAL_UNAVAILABLE)
    runs: list[WorkflowRunSummary] = []
    try:
        async for wf in client.list_workflows(
            query=f'TemporalScheduledById = "{safe_sid}"',
        ):
            runs.append(
                WorkflowRunSummary(
                    run_id=wf.run_id or wf.id,
                    workflow_id=workflow_id,
                    status=str(wf.status),
                    start_time=str(wf.start_time),
                    close_time=(str(wf.close_time) if wf.close_time else None),
                )
            )
    except Exception:
        raise HTTPException(status_code=503, detail="Failed to fetch run history")
    return runs
