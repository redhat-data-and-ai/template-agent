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
    """Legacy submit/poll/get chain — still replayed by pre-patch workflows."""

    @pytest.fixture(autouse=True)
    def _patch_workflow(self):
        with patch("deep_agent.temporal.workflow.workflow") as mock_wf:
            mock_wf.defn = lambda cls: cls
            mock_wf.run = lambda fn: fn
            mock_wf.signal = lambda fn: fn
            mock_wf.query = lambda fn: fn
            mock_wf.patched = lambda _patch_id: False
            mock_wf.sleep = AsyncMock()
            mock_wf.execute_activity = AsyncMock(side_effect=_mock_split_activities())
            self._mock_wf = mock_wf
            yield

    async def test_simple_prompt(self):
        wf = BlueprintWorkflow()
        blueprint = {"name": "test-wf", "prompt": "hello"}

        result = await wf.run(blueprint)

        assert result.workflow_name == "test-wf"
        assert result.current_step == "completed"
        assert result.step_outputs["invoke"] == "AI response"
        assert "invoke" in result.steps_completed

    async def test_simple_prompt_error(self):
        wf = BlueprintWorkflow()
        blueprint = {"name": "fail-wf", "prompt": "hello"}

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
            "name": "multi",
            "steps": [
                {"id": "step1", "type": "agent", "prompt": "hello"},
                {"id": "step2", "type": "agent", "prompt": "world"},
            ],
        }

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
        blueprint = {"name": "custom-timeout", "prompt": "hi", "timeout_minutes": 10}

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
        blueprint = {"name": "zero-retry", "prompt": "hi", "retries": 0}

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
        blueprint = {"name": "empty"}

        result = await wf.run(blueprint)

        assert result.current_step == "completed"
        assert result.steps_completed == []

    async def test_poll_timeout(self):
        wf = BlueprintWorkflow()
        blueprint = {"name": "timeout-wf", "prompt": "hi", "timeout_minutes": 1}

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
        blueprint = {"name": "status-wf", "prompt": "hi"}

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


class TestBlueprintWorkflowHeadlessRun:
    """Patched path: one heartbeating run_agent_headless activity per step."""

    @pytest.fixture(autouse=True)
    def _patch_workflow(self):
        from deep_agent.temporal.activities import (
            run_agent_headless,
            update_thread_status,
        )

        self.calls: list[tuple[object, object, dict]] = []
        self.step_response = StepResponse(
            step_id="agent", output="AI response", raw={"thread_id": "t1"}
        )

        async def side_effect(activity_fn, arg, **kwargs):
            self.calls.append((activity_fn, arg, kwargs))
            if activity_fn is run_agent_headless:
                return self.step_response
            if activity_fn is update_thread_status:
                return None
            raise AssertionError(f"unexpected activity {activity_fn}")

        with patch("deep_agent.temporal.workflow.workflow") as mock_wf:
            mock_wf.defn = lambda cls: cls
            mock_wf.run = lambda fn: fn
            mock_wf.signal = lambda fn: fn
            mock_wf.query = lambda fn: fn
            mock_wf.patched = lambda _patch_id: True
            mock_wf.execute_activity = AsyncMock(side_effect=side_effect)
            self._run_activity = run_agent_headless
            self._status_activity = update_thread_status
            yield

    async def test_success_uses_single_activity_and_marks_success(self):
        wf = BlueprintWorkflow()
        result = await wf.run({"name": "wf", "prompt": "hello", "timeout_minutes": 2})

        assert result.current_step == "completed"
        assert result.step_outputs["invoke"] == "AI response"
        run_calls = [c for c in self.calls if c[0] is self._run_activity]
        assert len(run_calls) == 1
        _fn, call, kwargs = run_calls[0]
        assert call.timeout == 120
        assert kwargs["heartbeat_timeout"].total_seconds() == 60
        assert kwargs["start_to_close_timeout"].total_seconds() == 240
        status_calls = [c for c in self.calls if c[0] is self._status_activity]
        assert status_calls[0][1].workflow_status == "success"

    async def test_stop_reason_fails_workflow_and_marks_failed(self):
        self.step_response = StepResponse(
            step_id="agent",
            output="",
            error="Stopped (mcp_auth_required): connect it first",
            raw={"thread_id": "t1"},
        )
        wf = BlueprintWorkflow()
        result = await wf.run({"name": "wf", "prompt": "hello"})

        assert result.current_step == "failed"
        assert "mcp_auth_required" in result.error
        status_calls = [c for c in self.calls if c[0] is self._status_activity]
        assert status_calls[0][1].workflow_status == "failed"

    async def test_blueprint_approve_policy_reaches_activity(self):
        wf = BlueprintWorkflow()
        await wf.run(
            {
                "name": "wf",
                "prompt": "hello",
                "approve_policy": {"mode": "allowlist", "tools": ["search"]},
                "max_approvals": 7,
            }
        )
        call = next(c[1] for c in self.calls if c[0] is self._run_activity)
        assert call.approve_policy == {"mode": "allowlist", "tools": ["search"]}
        assert call.max_approvals == 7

    async def test_step_level_policy_overrides_blueprint(self):
        wf = BlueprintWorkflow()
        await wf.run(
            {
                "name": "wf",
                "approve_policy": {"mode": "all"},
                "steps": [
                    {
                        "id": "s1",
                        "type": "agent",
                        "prompt": "go",
                        "approve_policy": {"mode": "none"},
                    }
                ],
            }
        )
        call = next(c[1] for c in self.calls if c[0] is self._run_activity)
        assert call.approve_policy == {"mode": "none"}


class TestHeadlessActivityFailure:
    """A raised headless activity must still mark its thread failed."""

    @pytest.fixture(autouse=True)
    def _patch_workflow(self):
        from temporalio.exceptions import ApplicationError

        from deep_agent.temporal.activities import (
            run_agent_headless,
            update_thread_status,
        )

        self.status_calls: list = []

        class WrappedActivityError(Exception):
            """Stands in for temporalio's ActivityError (cause = app error)."""

            def __init__(self, cause):
                super().__init__("activity failed")
                self.cause = cause

        async def side_effect(activity_fn, arg, **kwargs):
            if activity_fn is run_agent_headless:
                raise WrappedActivityError(
                    ApplicationError(
                        "Agent call failed: HTTP 403",
                        {"thread_id": "t-failed"},
                        non_retryable=True,
                    )
                )
            if activity_fn is update_thread_status:
                self.status_calls.append((arg.thread_id, arg.workflow_status))
                return None
            raise AssertionError(activity_fn)

        with patch("deep_agent.temporal.workflow.workflow") as mock_wf:
            mock_wf.defn = lambda cls: cls
            mock_wf.run = lambda fn: fn
            mock_wf.signal = lambda fn: fn
            mock_wf.query = lambda fn: fn
            mock_wf.patched = lambda _patch_id: True
            mock_wf.execute_activity = AsyncMock(side_effect=side_effect)
            yield

    async def test_thread_marked_failed_from_error_details(self):
        result = await BlueprintWorkflow().run({"name": "wf", "prompt": "hi"})
        assert result.current_step == "failed"
        assert self.status_calls == [("t-failed", "failed")]


class TestThreadIdFromFailure:
    def test_walks_cause_chain(self):
        from temporalio.exceptions import ApplicationError

        from deep_agent.temporal.workflow import _thread_id_from_failure

        inner = ApplicationError("x", {"thread_id": "t1"})
        outer = Exception("wrapped")
        outer.cause = inner  # type: ignore[attr-defined]
        assert _thread_id_from_failure(outer) == "t1"

    def test_uses_dunder_cause_and_handles_missing(self):
        from temporalio.exceptions import ApplicationError

        from deep_agent.temporal.workflow import _thread_id_from_failure

        try:
            try:
                raise ApplicationError("x", {"thread_id": "t2"})
            except ApplicationError as app:
                raise RuntimeError("outer") from app
        except RuntimeError as exc:
            assert _thread_id_from_failure(exc) == "t2"
        assert _thread_id_from_failure(RuntimeError("plain")) == ""
        assert _thread_id_from_failure(ApplicationError("x", "not-a-dict")) == ""
