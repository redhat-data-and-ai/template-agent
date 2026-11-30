"""Pydantic models for Temporal workflows."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AgentCall(BaseModel):
    """Input for invoking an agent via Gateway."""

    agent: str
    org: str = "aurora"
    environment: str = "preprod"
    message: str
    timeout: int = 300


class StepResponse(BaseModel):
    """Output from a single workflow step."""

    step_id: str = ""
    step_type: str = "agent"
    output: str = ""
    raw: dict | None = None
    error: str | None = None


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
