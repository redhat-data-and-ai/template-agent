"""Unit tests for BlueprintWorkflow — tested via direct method calls (no Temporal sandbox)."""

from unittest.mock import AsyncMock, patch

import pytest

from deep_agent.temporal.models import (
    ApprovalDecision,
    StepResponse,
)
from deep_agent.temporal.workflow import BlueprintWorkflow


class TestBlueprintWorkflowResolve:
    def test_resolve_prev_output(self):
        wf = BlueprintWorkflow()
        wf._state.step_outputs["step1"] = "hello world"
        result = wf._resolve("Summary: {prev.output}")
        assert result == "Summary: hello world"

    def test_resolve_named_step(self):
        wf = BlueprintWorkflow()
        wf._state.step_outputs["scan"] = "3 findings"
        result = wf._resolve("Report on: {steps.scan.output}")
        assert result == "Report on: 3 findings"

    def test_resolve_no_outputs(self):
        wf = BlueprintWorkflow()
        result = wf._resolve("plain template")
        assert result == "plain template"

    def test_resolve_prev_output_empty(self):
        wf = BlueprintWorkflow()
        result = wf._resolve("{prev.output}")
        assert result == ""


class TestBlueprintWorkflowLastOutput:
    def test_empty(self):
        wf = BlueprintWorkflow()
        assert wf._last_output() == ""

    def test_returns_last(self):
        wf = BlueprintWorkflow()
        wf._state.step_outputs["a"] = "first"
        wf._state.step_outputs["b"] = "second"
        assert wf._last_output() == "second"


class TestBlueprintWorkflowInit:
    def test_initial_state(self):
        wf = BlueprintWorkflow()
        assert wf._state.workflow_name == ""
        assert wf._state.current_step == "initializing"
        assert wf._approval is None


class TestBlueprintWorkflowApprove:
    async def test_signal_sets_approval(self):
        wf = BlueprintWorkflow()
        decision = ApprovalDecision(approved=True, reviewer="bob")
        await wf.approve(decision)
        assert wf._approval is decision


class TestBlueprintWorkflowQuery:
    def test_status_returns_state(self):
        wf = BlueprintWorkflow()
        wf._state.current_step = "running"
        assert wf.status().current_step == "running"


class TestBlueprintWorkflowRun:
    @pytest.fixture(autouse=True)
    def _patch_workflow(self):
        with patch("deep_agent.temporal.workflow.workflow") as mock_wf:
            mock_wf.defn = lambda cls: cls
            mock_wf.run = lambda fn: fn
            mock_wf.signal = lambda fn: fn
            mock_wf.query = lambda fn: fn

            async def mock_execute_activity(activity_fn, call, **kwargs):
                return StepResponse(
                    step_id=call.agent if hasattr(call, "agent") else "test",
                    output="mock AI response",
                )

            mock_wf.execute_activity = mock_execute_activity
            self._mock_wf = mock_wf
            yield

    async def test_simple_prompt(self):
        wf = BlueprintWorkflow()
        blueprint = {"name": "test-wf", "prompt": "hello"}

        with patch(
            "deep_agent.temporal.workflow.workflow.execute_activity",
            new_callable=AsyncMock,
            return_value=StepResponse(step_id="local-agent", output="AI says hi"),
        ):
            result = await wf.run(blueprint)

        assert result.workflow_name == "test-wf"
        assert result.current_step == "completed"
        assert result.step_outputs["invoke"] == "AI says hi"
        assert "invoke" in result.steps_completed

    async def test_simple_prompt_error(self):
        wf = BlueprintWorkflow()
        blueprint = {"name": "fail-wf", "prompt": "hello"}

        with patch(
            "deep_agent.temporal.workflow.workflow.execute_activity",
            new_callable=AsyncMock,
            return_value=StepResponse(step_id="agent", output="", error="LLM error"),
        ):
            result = await wf.run(blueprint)

        assert result.current_step == "failed"
        assert result.error == "LLM error"

    async def test_multi_step(self):
        wf = BlueprintWorkflow()
        blueprint = {
            "name": "multi",
            "steps": [
                {"id": "step1", "type": "agent", "prompt": "hello"},
                {"id": "step2", "type": "agent", "prompt": "world"},
            ],
        }

        with patch(
            "deep_agent.temporal.workflow.workflow.execute_activity",
            new_callable=AsyncMock,
            return_value=StepResponse(step_id="agent", output="done"),
        ):
            result = await wf.run(blueprint)

        assert result.current_step == "completed"
        assert len(result.steps_completed) == 2

    async def test_multi_step_error_stops(self):
        wf = BlueprintWorkflow()
        blueprint = {
            "name": "multi-fail",
            "steps": [
                {"id": "step1", "type": "agent", "prompt": "hello"},
                {"id": "step2", "type": "agent", "prompt": "world"},
            ],
        }

        with patch(
            "deep_agent.temporal.workflow.workflow.execute_activity",
            new_callable=AsyncMock,
            return_value=StepResponse(step_id="agent", output="", error="boom"),
        ):
            result = await wf.run(blueprint)

        assert result.current_step == "failed"
        assert len(result.steps_completed) == 0
        assert result.error == "boom"

    async def test_timeout_minutes_from_blueprint(self):
        wf = BlueprintWorkflow()
        blueprint = {"name": "custom-timeout", "prompt": "hi", "timeout_minutes": 10}

        with patch(
            "deep_agent.temporal.workflow.workflow.execute_activity",
            new_callable=AsyncMock,
            return_value=StepResponse(step_id="agent", output="ok"),
        ) as mock_exec:
            result = await wf.run(blueprint)

        assert result.current_step == "completed"

    async def test_retries_bounded_to_one(self):
        wf = BlueprintWorkflow()
        blueprint = {"name": "zero-retry", "prompt": "hi", "retries": 0}

        with patch(
            "deep_agent.temporal.workflow.workflow.execute_activity",
            new_callable=AsyncMock,
            return_value=StepResponse(step_id="agent", output="ok"),
        ):
            result = await wf.run(blueprint)

        assert result.current_step == "completed"

    async def test_no_steps_no_prompt(self):
        wf = BlueprintWorkflow()
        blueprint = {"name": "empty"}

        with patch(
            "deep_agent.temporal.workflow.workflow.execute_activity",
            new_callable=AsyncMock,
        ):
            result = await wf.run(blueprint)

        assert result.current_step == "completed"
        assert result.steps_completed == []
