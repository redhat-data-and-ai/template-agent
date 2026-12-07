"""Unit tests for Temporal Pydantic models."""

from deep_agent.temporal.identity.entities import Owner
from deep_agent.temporal.models import (
    AgentCall,
    ApprovalDecision,
    RunAuth,
    StepResponse,
    WorkflowState,
)

AUTH = RunAuth(owner=Owner(sub="owner-sub"), service_account="team-sa")


class TestAgentCall:
    def test_required_fields(self):
        call = AgentCall(agent="test-agent", message="hello", auth=AUTH)
        assert call.agent == "test-agent"
        assert call.message == "hello"

    def test_defaults(self):
        call = AgentCall(agent="a", message="m", auth=AUTH)
        assert call.org == ""
        assert call.environment == "preprod"
        assert call.timeout == 300

    def test_custom_values(self):
        call = AgentCall(
            agent="a",
            org="acme",
            environment="prod",
            message="m",
            timeout=600,
            auth=AUTH,
        )
        assert call.org == "acme"
        assert call.environment == "prod"
        assert call.timeout == 600


class TestStepResponse:
    def test_defaults(self):
        resp = StepResponse()
        assert resp.step_id == ""
        assert resp.step_type == "agent"
        assert resp.output == ""
        assert resp.raw is None
        assert resp.error is None

    def test_with_error(self):
        resp = StepResponse(step_id="s1", error="boom", raw={"status": "failed"})
        assert resp.error == "boom"
        assert resp.raw == {"status": "failed"}

    def test_with_output(self):
        resp = StepResponse(step_id="invoke", output="AI response here")
        assert resp.output == "AI response here"


class TestApprovalDecision:
    def test_approved(self):
        d = ApprovalDecision(approved=True, reviewer="bob@rh.com")
        assert d.approved is True
        assert d.reviewer == "bob@rh.com"
        assert d.reason == ""

    def test_rejected_with_reason(self):
        d = ApprovalDecision(approved=False, reviewer="alice", reason="needs fix")
        assert d.approved is False
        assert d.reason == "needs fix"


class TestWorkflowState:
    def test_defaults(self):
        state = WorkflowState(workflow_name="wf1", current_step="init")
        assert state.workflow_name == "wf1"
        assert state.current_step == "init"
        assert state.steps_completed == []
        assert state.step_outputs == {}
        assert state.waiting_for_approval is False
        assert state.approval is None
        assert state.error is None

    def test_mutable_defaults_independent(self):
        s1 = WorkflowState(workflow_name="a", current_step="x")
        s2 = WorkflowState(workflow_name="b", current_step="y")
        s1.steps_completed.append("step1")
        assert s2.steps_completed == []

    def test_model_dump(self):
        state = WorkflowState(
            workflow_name="wf",
            current_step="completed",
            steps_completed=["invoke"],
            step_outputs={"invoke": "done"},
        )
        d = state.model_dump()
        assert d["workflow_name"] == "wf"
        assert d["steps_completed"] == ["invoke"]
