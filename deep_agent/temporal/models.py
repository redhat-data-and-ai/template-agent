"""Pydantic models for Temporal workflows."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AgentCall(BaseModel):
    """Input for invoking an agent directly (same pod)."""

    agent: str
    org: str = ""
    environment: str = "preprod"
    message: str
    timeout: int = 300
    service_account: str = ""
    workflow_name: str = ""


class StepResponse(BaseModel):
    """Output from a single workflow step."""

    step_id: str = ""
    step_type: str = "agent"
    output: str = ""
    raw: dict | None = None
    error: str | None = None


class SubmitResult(BaseModel):
    """Result from submitting an agent invoke."""

    thread_id: str
    run_id: str
    invoke_data: dict | None = None


class PollInput(BaseModel):
    """Input for polling agent run status."""

    agent: str = ""
    org: str = ""
    environment: str = ""
    thread_id: str
    run_id: str


class PollResult(BaseModel):
    """Result from polling agent run status."""

    status: str
    run_data: dict | None = None


class ResultInput(BaseModel):
    """Input for getting agent result."""

    agent: str = ""
    org: str = ""
    environment: str = ""
    thread_id: str


class StatusUpdateInput(BaseModel):
    """Input for updating thread metadata with workflow status."""

    thread_id: str
    workflow_status: str


class NotificationInput(BaseModel):
    """Input for sending a workflow status notification."""

    workflow_name: str
    status: str
    thread_id: str = ""
    run_id: str = ""
    error_message: str = ""
    output_preview: str = ""
    notification_config: dict | None = None


class ApprovalDecision(BaseModel):
    """Human approval decision sent via Temporal Signal."""

    approved: bool
    reviewer: str
    reason: str = ""


class WorkflowState(BaseModel):
    """Workflow execution state returned by BlueprintWorkflow."""

    workflow_name: str
    current_step: str
    steps_completed: list[str] = Field(default_factory=list)
    step_outputs: dict[str, str] = Field(default_factory=dict)
    waiting_for_approval: bool = False
    approval: dict | None = None
    error: str | None = None
