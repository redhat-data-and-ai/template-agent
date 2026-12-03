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

from deep_agent.aegra.auth_helpers import authenticated_user_id, memory_user_id
from deep_agent.temporal.client import get_temporal_client
from deep_agent.temporal.config import temporal_config
from deep_agent.temporal.tools.workflow_tools import (
    _decode_blueprint,
    _to_schedule_id,
    count_user_workflows,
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

_SAFE_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]+$")


def _check_temporal() -> None:
    """Raise 503 if Temporal is not configured."""
    if not temporal_config.enabled:
        raise HTTPException(
            status_code=503,
            detail="Temporal not configured for this agent",
        )


async def _require_auth(request: Request) -> str:
    """Require authenticated user. Returns user_id or raises 401."""
    return await authenticated_user_id(request, reject_anonymous=True)


def _validate_name(name: str) -> None:
    """Reject workflow names that are not safe identifiers."""
    if not _SAFE_NAME_RE.match(name):
        raise HTTPException(
            status_code=400,
            detail="Workflow name must contain only alphanumeric characters, hyphens, and underscores.",
        )


_VALID_OVERLAP_POLICIES = {"skip", "allow", "cancel", "terminate"}


class ScheduleConfig(BaseModel):
    """Schedule configuration for a workflow."""

    cron: str
    timezone: str = "UTC"
    overlap_policy: str = "skip"
    paused: bool = False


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
    service_account: str = ""
    metadata: dict = Field(default_factory=dict)
    timeout_minutes: int = Field(default=30, gt=0)
    retries: int = Field(default=3, ge=1)
    schedule: ScheduleConfig | None = None
    notification: NotificationConfig | None = None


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


@router.get("/quota")
async def get_quota(request: Request) -> dict[str, Any]:
    """Return the current user's workflow usage and limit."""
    await _require_auth(request)
    _check_temporal()
    username = await memory_user_id(request)
    limit = temporal_config.max_workflows_per_user
    used = await count_user_workflows(username)
    return {
        "used": used,
        "limit": limit,
        "remaining": max(0, limit - used) if limit > 0 else -1,
        "can_create": limit == 0 or used < limit,
    }


@router.post("", response_model=dict)
async def create_workflow(
    request: Request, req: CreateWorkflowRequest
) -> dict[str, Any]:
    """Create a new workflow schedule."""
    await _require_auth(request)
    _check_temporal()
    _validate_name(req.name)

    username = await memory_user_id(request)

    from deep_agent.headless.preflight import unattended_blockers

    blocker = unattended_blockers()
    if blocker:
        raise HTTPException(status_code=422, detail=blocker)

    limit = temporal_config.max_workflows_per_user
    if limit > 0:
        used = await count_user_workflows(username)
        if used >= limit:
            raise HTTPException(
                status_code=429,
                detail=f"Workflow limit reached ({used}/{limit}). Delete an existing workflow to create a new one.",
            )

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

    result = await _create_wf(
        req.name,
        req.prompt,
        cron,
        req.service_account,
        req.metadata,
        timeout_minutes=req.timeout_minutes,
        retries=req.retries,
        description=req.description,
        timezone=timezone,
        overlap_policy=overlap_policy,
        paused=paused,
        notification=req.notification.model_dump() if req.notification else None,
        created_by=username,
    )
    if result.get("status") == "error":
        status_code = 409 if "already exists" in result.get("message", "") else 500
        raise HTTPException(status_code=status_code, detail=result["message"])
    return result


@router.get("", response_model=list[WorkflowSummary])
async def list_workflows_route(
    request: Request,
) -> list[WorkflowSummary]:
    """List all workflow schedules."""
    await _require_auth(request)
    _check_temporal()
    result = await _list_wf()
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


@router.post("/pause-all")
async def pause_all(request: Request) -> dict[str, Any]:
    """Pause all workflow schedules (agent undeploy lifecycle)."""
    await _require_auth(request)
    _check_temporal()
    return await _pause_all_wf()


@router.post("/resume-all")
async def resume_all(request: Request) -> dict[str, Any]:
    """Resume all paused workflow schedules (agent redeploy lifecycle)."""
    await _require_auth(request)
    _check_temporal()
    return await _resume_all_wf()


@router.post("/delete-all")
async def delete_all(request: Request) -> dict[str, Any]:
    """Delete all workflow schedules (agent deletion lifecycle)."""
    await _require_auth(request)
    _check_temporal()
    return await _delete_all_wf()


@router.get("/{workflow_id}")
async def get_workflow(request: Request, workflow_id: str) -> dict[str, Any]:
    """Get workflow details including blueprint prompt and settings."""
    await _require_auth(request)
    _check_temporal()
    _validate_name(workflow_id)
    sid = _to_schedule_id(workflow_id)
    try:
        client = await get_temporal_client()
        handle = client.get_schedule_handle(sid)
        desc = await handle.describe()
    except HTTPException:
        raise
    except Exception as exc:
        if "not found" in str(exc).lower():
            raise HTTPException(status_code=404, detail="Workflow not found")
        raise HTTPException(status_code=503, detail=f"Temporal unavailable: {exc}")

    blueprint = _decode_blueprint(desc.schedule.action)

    note = desc.schedule.state.note if desc.schedule.state else ""
    cron = note.split(" | ", 1)[1] if " | " in note else None
    cron_exprs = desc.schedule.spec.cron_expressions if desc.schedule.spec else []
    if cron_exprs:
        cron = cron_exprs[0]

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


@router.put("/{workflow_id}")
async def update_workflow(
    request: Request,
    workflow_id: str,
    req: UpdateWorkflowRequest,
) -> dict[str, Any]:
    """Update an existing workflow's cron, prompt, or settings."""
    await _require_auth(request)
    _check_temporal()
    cron = req.cron
    if req.schedule and req.schedule.cron:
        cron = req.schedule.cron

    result = await _update_wf(
        workflow_id,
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


@router.delete("/{workflow_id}")
async def delete_workflow(request: Request, workflow_id: str) -> dict[str, str]:
    """Delete a workflow schedule."""
    await _require_auth(request)
    _check_temporal()
    return await _delete_wf(workflow_id)


@router.post("/{workflow_id}/trigger")
async def trigger_workflow(request: Request, workflow_id: str) -> dict[str, str]:
    """Trigger an immediate workflow run."""
    await _require_auth(request)
    _check_temporal()
    return await _trigger_wf(workflow_id)


@router.post("/{workflow_id}/pause")
async def pause_workflow(request: Request, workflow_id: str) -> dict[str, str]:
    """Pause a workflow schedule."""
    await _require_auth(request)
    _check_temporal()
    return await _pause_wf(workflow_id)


@router.post("/{workflow_id}/resume")
async def resume_workflow(request: Request, workflow_id: str) -> dict[str, str]:
    """Resume a paused workflow schedule."""
    await _require_auth(request)
    _check_temporal()
    return await _resume_wf(workflow_id)


@router.get("/{workflow_id}/runs", response_model=list[WorkflowRunSummary])
async def list_runs(request: Request, workflow_id: str) -> list[WorkflowRunSummary]:
    """List past runs for a workflow."""
    await _require_auth(request)
    _check_temporal()
    _validate_name(workflow_id)
    sid = _to_schedule_id(workflow_id)
    safe_sid = sid.replace("\\", "\\\\").replace('"', '\\"')
    try:
        client = await get_temporal_client()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Temporal unavailable: {exc}")
    runs: list[WorkflowRunSummary] = []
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
    return runs
