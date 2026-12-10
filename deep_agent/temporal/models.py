"""Pydantic models for Temporal workflows."""

from __future__ import annotations

from pydantic import BaseModel, Field

from deep_agent.temporal.identity.entities import Owner


class RunAuth(BaseModel):
    """Owner and SA for a scheduled run. No secrets: tokens are fetched per activity."""

    owner: Owner
    service_account: str
    schedule_id: str = ""


class AgentCall(BaseModel):
    """Input for one agent step of a scheduled run."""

    agent: str
    org: str = ""
    environment: str = "preprod"
    message: str
    timeout: int = 300
    step_id: str = "invoke"
    workflow_name: str = ""
    auth: RunAuth
    # Optional per-workflow auto-approve narrowing ({"mode", "tools"}); it can
    # only narrow the agent-level policy (HEADLESS_APPROVE_MODE/TOOLS).
    approve_policy: dict | None = None
    max_approvals: int | None = None
    # Blueprint "auto_approve" flag. False stops the run at the first approval
    # prompt; schedules created before the flag existed keep auto-approving.
    auto_approve: bool = True


class StepResponse(BaseModel):
    """Output from a single workflow step."""

    step_id: str = ""
    step_type: str = "agent"
    output: str = ""
    raw: dict | None = None
    error: str | None = None


class StatusUpdateInput(BaseModel):
    """Input for updating thread metadata with workflow status."""

    auth: RunAuth
    thread_id: str
    workflow_status: str


class ApprovalDecision(BaseModel):
    """Human approval decision sent via Temporal Signal."""

    approved: bool
    reviewer: str
    reason: str = ""


class NotificationInput(BaseModel):
    """Input for the send_notification activity."""

    workflow_name: str
    status: str
    thread_id: str = ""
    error_message: str = ""
    agent_org: str = ""
    agent_name: str = ""
    notification_config: dict = Field(default_factory=dict)
    # Optional with a default on purpose: an in-flight workflow replaying
    # from a history written before this field must still deserialise.
    auth: RunAuth | None = None


class WorkflowState(BaseModel):
    """Workflow execution state returned by BlueprintWorkflow."""

    workflow_name: str
    current_step: str
    steps_completed: list[str] = Field(default_factory=list)
    step_outputs: dict[str, str] = Field(default_factory=dict)
    waiting_for_approval: bool = False
    approval: dict | None = None
    error: str | None = None
    notification_error: str | None = None
