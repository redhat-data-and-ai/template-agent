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

from deep_agent.src.audit.context import bind_audit_context
from deep_agent.src.audit.emitter import emit_audit_event
from deep_agent.src.personalization.repository import PersonalizationRepository
from deep_agent.src.settings import settings
from deep_agent.temporal.client import get_temporal_client
from deep_agent.temporal.config import temporal_config
from deep_agent.temporal.identity import identity
from deep_agent.temporal.identity.authorizer import trace_id_from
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

# Audit event types for workflow CRUD (RHITAIF-2076). The caller, org and
# trace id are filled in by the emitter from the context the Temporal
# authorizer binds; only the operation's own fields are passed here.
#
# Never pass `prompt`, `description` or `metadata`: they are user-supplied
# free text, the emitter redacts by key NAME only, and stdout is collected
# verbatim into a 90-day Sumo partition. Length, not body.
_WF_CREATED = "temporal_workflow_created"
_WF_UPDATED = "temporal_workflow_updated"
_WF_DELETED = "temporal_workflow_deleted"
_WF_TRIGGERED = "temporal_workflow_triggered"
_WF_PAUSED = "temporal_workflow_paused"
_WF_RESUMED = "temporal_workflow_resumed"
_WF_BULK = "temporal_workflow_bulk_operation"
_WF_REJECTED = "temporal_workflow_rejected"

# Both rejections below run before authentication, so the name is an
# unauthenticated caller's string headed for a 90-day partition. The regex
# restricts the characters but not the length.
_MAX_NAME_LEN = 120


def _bind_trace(request: Request) -> None:
    """Put the caller's trace id on events raised before authentication.

    The authorizer binds it too, but only once the caller is identified.
    Name validation runs before that, so without this the emitter falls
    through to the OTel span id and one request produces two different
    trace ids -- the rejection event then cannot be joined to the rest of
    that request in Sumo.
    """
    bind_audit_context(trace_id=trace_id_from(request))


def _audit_rejected(reason: str, name: str) -> None:
    """Record an operation refused before it reached the schedule.

    Without this, a rejected create or a trigger against a workflow that
    does not exist left no trace at all, while every accepted operation --
    and every other kind of failure -- did.
    """
    emit_audit_event(
        _WF_REJECTED,
        workflow_name=(name[:_MAX_NAME_LEN] + "...truncated")
        if len(name) > _MAX_NAME_LEN
        else name,
        reason=reason,
        outcome="failure",
    )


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
            _audit_rejected("not_found", schedule_id)
            raise HTTPException(status_code=404, detail=_WORKFLOW_NOT_FOUND) from None
        # A 503 is Temporal being down, not an action by the caller: the
        # structlog line covers it, and it is not an audit record.
        raise HTTPException(status_code=503, detail=_TEMPORAL_UNAVAILABLE) from None
    if not belongs_to_agent(await desc.memo()):
        _audit_rejected("wrong_agent", schedule_id)
        raise HTTPException(status_code=404, detail=_WORKFLOW_NOT_FOUND)
    owner = _decode_blueprint(desc.schedule.action).get("owner") or {}
    return Owner(**owner) if owner.get("sub") else Owner(sub="")


async def _require_manager(request: Request, workflow_id: str) -> tuple[Owner, str]:
    """Allow the schedule owner only. Returns the owner and the schedule ID.

    The ID is built from the caller's username, so another user's schedule
    is never even looked up: it is simply not found (404).
    """
    _check_temporal()
    _bind_trace(request)
    _validate_name(workflow_id)
    caller = await identity.authorizer.developer(request)
    schedule_id = _schedule_id(caller.owner.ldap_uid, workflow_id)
    owner = await _schedule_owner(schedule_id)
    identity.authorizer.ensure_owner(caller, owner.sub)
    return owner, schedule_id


def _validate_name(name: str) -> None:
    """Reject workflow names that are not safe identifiers."""
    if not _SAFE_NAME_RE.fullmatch(name):
        _audit_rejected("invalid_name", name)
        raise HTTPException(
            status_code=400,
            detail="Workflow name must contain only alphanumeric characters, hyphens, and underscores.",
        )


_VALID_OVERLAP_POLICIES = {"skip", "allow", "cancel", "terminate"}

# --- Cron expression validation ------------------------------------------------
# Temporal's server-side ScheduleSpec rejects out-of-range fields with a generic
# gRPC error that surfaces as a 500 to the caller.  Validating here turns that
# into a 400 with a human-readable message *before* the schedule is created.

_MONTH_NAMES = {
    "JAN": 1,
    "JANUARY": 1,
    "FEB": 2,
    "FEBRUARY": 2,
    "MAR": 3,
    "MARCH": 3,
    "APR": 4,
    "APRIL": 4,
    "MAY": 5,
    "JUN": 6,
    "JUNE": 6,
    "JUL": 7,
    "JULY": 7,
    "AUG": 8,
    "AUGUST": 8,
    "SEP": 9,
    "SEPTEMBER": 9,
    "OCT": 10,
    "OCTOBER": 10,
    "NOV": 11,
    "NOVEMBER": 11,
    "DEC": 12,
    "DECEMBER": 12,
}
_DOW_NAMES = {
    "SUN": 0,
    "SUNDAY": 0,
    "MON": 1,
    "MONDAY": 1,
    "TUE": 2,
    "TUESDAY": 2,
    "WED": 3,
    "WEDNESDAY": 3,
    "THU": 4,
    "THURSDAY": 4,
    "FRI": 5,
    "FRIDAY": 5,
    "SAT": 6,
    "SATURDAY": 6,
}

_CRON_FIELDS: list[tuple[str, int, int, dict[str, int], int]] = [
    ("minute", 0, 59, {}, 0),
    ("hour", 0, 23, {}, 0),
    ("day-of-month", 1, 31, {}, 0),
    ("month", 1, 12, _MONTH_NAMES, 3),
    ("day-of-week", 0, 7, _DOW_NAMES, 2),
]


def _validate_cron(cron: str) -> None:
    """Raise 400 if *cron* is not a valid 5-field cron expression."""
    if not _ASCII_TOKEN_RE.fullmatch(cron):
        raise HTTPException(
            status_code=400,
            detail="Cron expression must contain only printable ASCII characters.",
        )
    parts = cron.split()
    if len(parts) != 5:
        safe_cron = cron[:80] + ("…" if len(cron) > 80 else "")
        raise HTTPException(
            status_code=400,
            detail=f"Invalid cron expression '{safe_cron}': expected 5 fields "
            f"(minute hour day-of-month month day-of-week), got {len(parts)}.",
        )
    for token, (field_name, lo, hi, aliases, min_prefix) in zip(parts, _CRON_FIELDS):
        _validate_cron_field(token, field_name, lo, hi, aliases, min_prefix)


def _validate_cron_field(
    token: str, name: str, lo: int, hi: int, aliases: dict[str, int], min_prefix: int
) -> None:
    """Validate a single cron field (supports ``*``, step, range, list)."""
    for item in token.split(","):
        step_parts = item.split("/", 1)
        value_part = step_parts[0]

        if value_part == "*":
            if len(step_parts) == 2:
                _parse_cron_step(step_parts[1], name)
            continue

        if "-" in value_part:
            range_parts = value_part.split("-", 1)
            range_lo = _parse_cron_int(
                range_parts[0], name, lo, hi, aliases, min_prefix
            )
            range_hi = _parse_cron_int(
                range_parts[1], name, lo, hi, aliases, min_prefix
            )
            if range_lo > range_hi:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid cron {name}: range start ({range_parts[0]}) "
                    f"must be <= range end ({range_parts[1]}).",
                )
        else:
            _parse_cron_int(value_part, name, lo, hi, aliases, min_prefix)

        if len(step_parts) == 2:
            _parse_cron_step(step_parts[1], name)


_NUMERIC_RE = re.compile(
    r"^[0-9]+$"  # NOSONAR S6353 — ASCII-only; \d accepts non-ASCII digits
)
_ASCII_TOKEN_RE = re.compile(r"^[\t\x20-\x7E]+$")


def _resolve_alias(raw: str, aliases: dict[str, int], min_prefix: int) -> int | None:
    """Resolve a named alias, supporting prefix matching like Temporal."""
    upper = raw.upper()
    exact = aliases.get(upper)
    if exact is not None:
        return exact
    if len(upper) < min_prefix:
        return None
    matches = {val for name, val in aliases.items() if name.startswith(upper)}
    if len(matches) == 1:
        return next(iter(matches))
    return None


def _safe_int(raw: str) -> int:
    """Convert ASCII digit string to int, stripping leading zeros safely."""
    stripped = raw.lstrip("0") or "0"
    if len(stripped) > 10:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid cron: numeric value too large ({len(raw)} digits).",
        )
    return int(stripped)


def _parse_cron_step(raw: str, field: str) -> int:
    """Parse a step value — must be a positive integer (no aliases)."""
    if not _NUMERIC_RE.fullmatch(raw):
        safe_raw = raw[:40] + ("…" if len(raw) > 40 else "")
        raise HTTPException(
            status_code=400,
            detail=f"Invalid cron {field}: step must be a positive integer, got '{safe_raw}'.",
        )
    value = _safe_int(raw)
    if value < 1:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid cron: {field} step must be >= 1, got {value}.",
        )
    if value > 2_147_483_647:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid cron: {field} step must be <= 2147483647, got {value}.",
        )
    return value


def _parse_cron_int(
    raw: str,
    field: str,
    lo: int,
    hi: int,
    aliases: dict[str, int],
    min_prefix: int = 0,
) -> int:
    """Parse *raw* as an integer in [lo, hi], resolving named aliases."""
    resolved = (
        _resolve_alias(raw, aliases, min_prefix)
        if aliases and _ASCII_TOKEN_RE.fullmatch(raw)
        else None
    )
    if resolved is not None:
        return resolved
    if not _NUMERIC_RE.fullmatch(raw):
        allowed_names = ", ".join(sorted(aliases)) if aliases else ""
        hint = f" or one of {allowed_names}" if allowed_names else ""
        safe_raw = raw[:40] + ("…" if len(raw) > 40 else "")
        raise HTTPException(
            status_code=400,
            detail=f"Invalid cron {field}: expected a number ({lo}-{hi}){hint}, "
            f"got '{safe_raw}'.",
        ) from None
    value = _safe_int(raw)
    if value < lo or value > hi:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid cron: {field} must be {lo}-{hi}, got {value}.",
        )
    return value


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
    _validate_cron(cron)
    if overlap_policy not in _VALID_OVERLAP_POLICIES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid overlap_policy '{overlap_policy}'. Must be one of: {', '.join(sorted(_VALID_OVERLAP_POLICIES))}",
        )
    logger.info("schedule_cron_resolved", cron=cron, timezone=timezone)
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
    _bind_trace(request)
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
            # A quota refusal is a policy decision taken against a named
            # user, which is exactly what the audit trail is for.
            emit_audit_event(
                _WF_CREATED,
                workflow_name=req.name,
                status_code=429,
                reason="quota_exceeded",
                used=used,
                limit=limit,
                outcome="failure",
            )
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
        emit_audit_event(
            _WF_CREATED,
            workflow_name=req.name,
            status_code=status_code,
            outcome="failure",
        )
        raise HTTPException(status_code=status_code, detail=result["message"])

    # After the quota check, not before: a creation refused for breaching the
    # limit is audited by the failure event inside that call, not as a
    # success here.
    await _enforce_created_workflow_quota(owner, req.name, limit)
    emit_audit_event(
        _WF_CREATED,
        workflow_name=req.name,
        schedule_id=result.get("id"),
        cron=schedule.cron,
        timezone=schedule.timezone,
        overlap_policy=schedule.overlap_policy,
        paused=schedule.paused,
        service_account=req.service_account,
        prompt_len=len(req.prompt),
        outcome="success",
    )
    return result


async def _enforce_created_workflow_quota(owner: Owner, name: str, limit: int) -> None:
    if limit > 0:
        try:
            actual = await count_user_workflows(owner)
        except Exception:
            # Recount unavailable: keep the schedule rather than roll back a
            # creation that succeeded. None rather than a number, so nothing
            # below can read this as a real count.
            logger.warning("workflow_quota_recount_failed", workflow_name=name)
            actual = None
        if actual is not None and actual > limit:
            sid = _schedule_id(owner.ldap_uid, name)
            rollback = await _delete_wf(sid)
            withdrawn = rollback.get("status") != "error"
            if not withdrawn:
                logger.error("workflow_quota_rollback_failed", schedule_id=sid)
                pause_result = await _pause_wf(sid)
                if pause_result.get("status") == "error":
                    logger.error("workflow_quota_pause_fallback_failed")
            # This request did create a schedule on the cluster before being
            # refused, so silence here would hide it entirely. `withdrawn`
            # separates the rolled-back case from the one where the delete
            # failed and the schedule is still there.
            emit_audit_event(
                _WF_CREATED,
                workflow_name=name,
                schedule_id=sid,
                status_code=429,
                reason="quota_exceeded_after_create",
                used=actual,
                limit=limit,
                withdrawn=withdrawn,
                outcome="failure",
            )
            raise HTTPException(
                status_code=429,
                detail=f"Workflow limit reached ({actual}/{limit}). Delete an existing workflow to create a new one.",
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


def _audit_bulk(operation: str, count_key: str, result: dict) -> None:
    """Audit a bulk schedule operation.

    These three are also the agent teardown path: agent-engine calls
    delete-all on agent delete and pause-all on undeploy. The person in the
    audit record is whoever's token was forwarded, which on those paths is
    not necessarily the person who owns the schedules -- so the operation and
    the counts matter as much as the caller.

    Each tool reports its own count under its own key -- `paused`, `resumed`,
    `deleted` -- and none of them under a shared one, so the caller names it.
    """
    # `status` alone is not the outcome: these tools return "success" with a
    # populated `errors` list even when every schedule failed, so reading it
    # on its own records a clean sweep for a run that changed nothing. A
    # batch with nothing to do and no errors is still a success.
    errors = len(result.get("errors") or [])
    emit_audit_event(
        _WF_BULK,
        operation=operation,
        affected=result.get(count_key),
        errors=errors,
        outcome=(
            "success"
            if result.get("status") == "success" and errors == 0
            else "failure"
        ),
    )


@router.post("/pause-all", responses={503: {"description": _TEMPORAL_UNAVAILABLE}})
async def pause_all(request: Request) -> dict[str, Any]:
    """Pause all of the caller's schedules. Other users' are untouched."""
    _check_temporal()
    caller = await identity.authorizer.developer(request)
    result = await _pause_all_wf(caller.owner)
    _audit_bulk("pause_all", "paused", result)
    return result


@router.post("/resume-all", responses={503: {"description": _TEMPORAL_UNAVAILABLE}})
async def resume_all(request: Request) -> dict[str, Any]:
    """Resume all of the caller's schedules. Other users' are untouched."""
    _check_temporal()
    caller = await identity.authorizer.developer(request)
    result = await _resume_all_wf(caller.owner)
    _audit_bulk("resume_all", "resumed", result)
    return result


@router.post("/delete-all", responses={503: {"description": _TEMPORAL_UNAVAILABLE}})
async def delete_all(request: Request) -> dict[str, Any]:
    """Delete all of the caller's schedules. Other users' are untouched."""
    _check_temporal()
    caller = await identity.authorizer.developer(request)
    result = await _delete_all_wf(caller.owner)
    _audit_bulk("delete_all", "deleted", result)
    return result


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
        emit_audit_event(
            _WF_UPDATED,
            workflow_name=workflow_id,
            schedule_id=sid,
            status_code=400,
            outcome="failure",
        )
        raise HTTPException(status_code=400, detail=result["message"])
    emit_audit_event(
        _WF_UPDATED,
        workflow_name=workflow_id,
        schedule_id=sid,
        cron=cron,
        service_account=req.service_account,
        # Which fields were supplied, never their values -- `prompt` and
        # `description` are user free text.
        fields_changed=sorted(req.model_dump(exclude_none=True).keys()),
        prompt_len=len(req.prompt) if req.prompt is not None else None,
        outcome="success",
    )
    return result


def _audit_schedule_op(event: str, workflow_id: str, sid: str, result: dict) -> None:
    """Audit a single-schedule operation using the tool's own reported status.

    The outcome comes from the payload rather than from whether the handler
    returned, because the tools report failure in the dict. Callers invoke
    this before raising on that failure, so the attempt is recorded either
    way.
    """
    emit_audit_event(
        event,
        workflow_name=workflow_id,
        schedule_id=sid,
        outcome=("success" if result.get("status") == "success" else "failure"),
    )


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
    _audit_schedule_op(_WF_DELETED, workflow_id, sid, result)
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
    _audit_schedule_op(_WF_TRIGGERED, workflow_id, sid, result)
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
    _audit_schedule_op(_WF_PAUSED, workflow_id, sid, result)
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
    _audit_schedule_op(_WF_RESUMED, workflow_id, sid, result)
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
