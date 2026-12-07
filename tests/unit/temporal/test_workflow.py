"""Unit tests for BlueprintWorkflow — tested via direct method calls (no Temporal sandbox)."""

from unittest.mock import AsyncMock, patch

import pytest

from deep_agent.temporal.models import (
    ApprovalDecision,
    PollResult,
    StepResponse,
    SubmitResult,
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


AUTH = {
    "owner": {
        "sub": "owner-sub",
        "email": "jdoe@example.com",
        "preferred_username": "jdoe",
    },
    "service_account": "team-sa",
    "schedule_id": "sched-test",
}


def _mock_split_activities(
    submit_result=None,
    poll_result=None,
    get_result=None,
):
    """Build a side_effect for workflow.execute_activity that handles split activities."""
    from deep_agent.temporal.activities import (
        get_agent_result,
        poll_agent_status,
        submit_agent_invoke,
        update_thread_status,
    )

    submit = submit_result or SubmitResult(thread_id="t1", run_id="r1")
    poll = poll_result or PollResult(status="success")
    get_resp = get_result or StepResponse(step_id="agent", output="AI response")

    async def side_effect(activity_fn, arg, **kwargs):
        if activity_fn is submit_agent_invoke:
            return submit
        if activity_fn is poll_agent_status:
            return poll
        if activity_fn is get_agent_result:
            return get_resp
        if activity_fn is update_thread_status:
            return None
        return StepResponse(step_id="unknown", output="unknown")

    return side_effect


class TestBlueprintWorkflowRun:
    @pytest.fixture(autouse=True)
    def _patch_workflow(self):
        with patch("deep_agent.temporal.workflow.workflow") as mock_wf:
            mock_wf.defn = lambda cls: cls
            mock_wf.run = lambda fn: fn
            mock_wf.signal = lambda fn: fn
            mock_wf.query = lambda fn: fn
            mock_wf.sleep = AsyncMock()
            mock_wf.execute_activity = AsyncMock(side_effect=_mock_split_activities())
            self._mock_wf = mock_wf
            yield

    async def test_simple_prompt(self):
        wf = BlueprintWorkflow()
        blueprint = {**AUTH, "name": "test-wf", "prompt": "hello"}

        result = await wf.run(blueprint)

        assert result.workflow_name == "test-wf"
        assert result.current_step == "completed"
        assert result.step_outputs["invoke"] == "AI response"
        assert "invoke" in result.steps_completed

    async def test_simple_prompt_error(self):
        wf = BlueprintWorkflow()
        blueprint = {**AUTH, "name": "fail-wf", "prompt": "hello"}

        self._mock_wf.execute_activity = AsyncMock(
            side_effect=_mock_split_activities(
                poll_result=PollResult(
                    status="error",
                    run_data={"error_message": "LLM error"},
                ),
            )
        )

        result = await wf.run(blueprint)

        assert result.current_step == "failed"
        assert result.error == "LLM error"

    async def test_multi_step(self):
        wf = BlueprintWorkflow()
        blueprint = {
            **AUTH,
            "name": "multi",
            "steps": [
                {"id": "step1", "type": "agent", "prompt": "hello"},
                {"id": "step2", "type": "agent", "prompt": "world"},
            ],
        }

        result = await wf.run(blueprint)

        assert result.current_step == "completed"
        assert len(result.steps_completed) == 2

    async def test_unnamed_steps_get_distinct_ids(self):
        """Two steps without id must not share a thread (and so a run)."""
        from deep_agent.temporal.activities import submit_agent_invoke

        wf = BlueprintWorkflow()
        blueprint = {
            **AUTH,
            "name": "unnamed",
            "steps": [
                {"type": "agent", "prompt": "first"},
                {"type": "agent", "prompt": "second"},
            ],
        }

        result = await wf.run(blueprint)

        submits = [
            c.args[1]
            for c in self._mock_wf.execute_activity.await_args_list
            if c.args[0] is submit_agent_invoke
        ]
        assert [c.step_id for c in submits] == ["agent-0", "agent-1"]
        assert result.steps_completed == ["agent-0", "agent-1"]

    async def test_multi_step_error_stops(self):
        wf = BlueprintWorkflow()
        blueprint = {
            **AUTH,
            "name": "multi-fail",
            "steps": [
                {"id": "step1", "type": "agent", "prompt": "hello"},
                {"id": "step2", "type": "agent", "prompt": "world"},
            ],
        }

        self._mock_wf.execute_activity = AsyncMock(
            side_effect=_mock_split_activities(
                poll_result=PollResult(
                    status="failed",
                    run_data={"error_message": "boom"},
                ),
            )
        )

        result = await wf.run(blueprint)

        assert result.current_step == "failed"
        assert len(result.steps_completed) == 0
        assert result.error == "boom"

    async def test_timeout_minutes_from_blueprint(self):
        wf = BlueprintWorkflow()
        blueprint = {
            **AUTH,
            "name": "custom-timeout",
            "prompt": "hi",
            "timeout_minutes": 10,
        }

        calls: list = []

        original = _mock_split_activities()

        async def capture(activity_fn, arg, **kwargs):
            calls.append((activity_fn, arg, kwargs))
            return await original(activity_fn, arg, **kwargs)

        with patch(
            "deep_agent.temporal.workflow.workflow.execute_activity",
            new_callable=AsyncMock,
            side_effect=capture,
        ):
            result = await wf.run(blueprint)

        assert result.current_step == "completed"
        from deep_agent.temporal.activities import submit_agent_invoke

        submit_calls = [c for c in calls if c[0] is submit_agent_invoke]
        assert submit_calls
        agent_call = submit_calls[0][1]
        assert agent_call.timeout == 600

    async def test_retries_bounded_to_one(self):
        wf = BlueprintWorkflow()
        blueprint = {**AUTH, "name": "zero-retry", "prompt": "hi", "retries": 0}

        calls: list = []

        original = _mock_split_activities()

        async def capture(activity_fn, arg, **kwargs):
            calls.append((activity_fn, arg, kwargs))
            return await original(activity_fn, arg, **kwargs)

        with patch(
            "deep_agent.temporal.workflow.workflow.execute_activity",
            new_callable=AsyncMock,
            side_effect=capture,
        ):
            result = await wf.run(blueprint)

        assert result.current_step == "completed"
        from deep_agent.temporal.activities import submit_agent_invoke

        submit_calls = [c for c in calls if c[0] is submit_agent_invoke]
        assert submit_calls
        retry_policy = submit_calls[0][2].get("retry_policy")
        assert retry_policy is not None
        assert retry_policy.maximum_attempts == 1
        assert retry_policy.maximum_attempts == 1

    async def test_no_steps_no_prompt(self):
        wf = BlueprintWorkflow()
        blueprint = {**AUTH, "name": "empty"}

        result = await wf.run(blueprint)

        assert result.current_step == "completed"
        assert result.steps_completed == []

    async def test_poll_timeout(self):
        wf = BlueprintWorkflow()
        blueprint = {**AUTH, "name": "timeout-wf", "prompt": "hi", "timeout_minutes": 1}

        self._mock_wf.execute_activity = AsyncMock(
            side_effect=_mock_split_activities(
                poll_result=PollResult(status="running"),
            )
        )

        result = await wf.run(blueprint)

        assert result.current_step == "failed"
        assert "timed out" in result.error

    async def test_update_status_called_on_success(self):
        wf = BlueprintWorkflow()
        blueprint = {**AUTH, "name": "status-wf", "prompt": "hi"}

        calls = []
        original_side_effect = _mock_split_activities()

        async def tracking_side_effect(activity_fn, arg, **kwargs):
            from deep_agent.temporal.activities import update_thread_status

            if activity_fn is update_thread_status:
                calls.append(arg.workflow_status)
                return None
            return await original_side_effect(activity_fn, arg, **kwargs)

        self._mock_wf.execute_activity = AsyncMock(side_effect=tracking_side_effect)

        result = await wf.run(blueprint)

        assert result.current_step == "completed"
        assert "success" in calls

    async def test_missing_owner_fails_without_fallback(self):
        wf = BlueprintWorkflow()
        result = await wf.run(
            {"name": "legacy", "prompt": "hi", "service_account": "team-sa"}
        )
        assert result.current_step == "failed"
        assert "service account" in result.error
        self._mock_wf.execute_activity.assert_not_called()

    async def test_status_update_skipped_without_owner(self):
        wf = BlueprintWorkflow()
        await wf._update_status("thread-1", "success")  # no owner → no activity
        self._mock_wf.execute_activity.assert_not_called()
