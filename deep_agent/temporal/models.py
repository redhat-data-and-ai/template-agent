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

    auth: RunAuth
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

    auth: RunAuth
    agent: str = ""
    org: str = ""
    environment: str = ""
    thread_id: str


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


class WorkflowState(BaseModel):
    """Workflow execution state returned by BlueprintWorkflow."""

    workflow_name: str
    current_step: str
    steps_completed: list[str] = Field(default_factory=list)
    step_outputs: dict[str, str] = Field(default_factory=dict)
    waiting_for_approval: bool = False
    approval: dict | None = None
    error: str | None = None
