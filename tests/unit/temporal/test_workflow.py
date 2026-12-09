"""Unit tests for BlueprintWorkflow — tested via direct method calls (no Temporal sandbox)."""

from datetime import timedelta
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


AUTH = {
    "owner": {
        "sub": "owner-sub",
        "email": "jdoe@example.com",
        "preferred_username": "jdoe",
    },
    "service_account": "team-sa",
    "schedule_id": "sched-test",
}


class TestBlueprintWorkflowRun:
    """Each agent step runs as one heartbeating run_agent_headless activity."""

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
            mock_wf.execute_activity = AsyncMock(side_effect=side_effect)
            self._run_activity = run_agent_headless
            self._status_activity = update_thread_status
            yield mock_wf

    async def test_success_uses_single_activity_and_marks_success(self):
        wf = BlueprintWorkflow()
        result = await wf.run(
            {**AUTH, "name": "wf", "prompt": "hello", "timeout_minutes": 2}
        )

        assert result.current_step == "completed"
        assert result.step_outputs["invoke"] == "AI response"
        run_calls = [c for c in self.calls if c[0] is self._run_activity]
        assert len(run_calls) == 1
        _fn, call, kwargs = run_calls[0]
        assert call.timeout == 120
        assert kwargs["heartbeat_timeout"].total_seconds() == 60
        assert kwargs["start_to_close_timeout"].total_seconds() == 240
        status_calls = [c for c in self.calls if c[0] is self._status_activity]
        assert [(c[1].thread_id, c[1].workflow_status) for c in status_calls] == [
            ("t1", "success")
        ]

    async def test_stop_reason_fails_workflow_and_marks_failed(self):
        self.step_response = StepResponse(
            step_id="agent",
            output="",
            error="Stopped (mcp_auth_required): connect it first",
            raw={"thread_id": "t1"},
        )
        wf = BlueprintWorkflow()
        result = await wf.run({**AUTH, "name": "wf", "prompt": "hello"})

        assert result.current_step == "failed"
        assert "mcp_auth_required" in result.error
        status_calls = [c for c in self.calls if c[0] is self._status_activity]
        assert [(c[1].thread_id, c[1].workflow_status) for c in status_calls] == [
            ("t1", "failed")
        ]

    async def test_blueprint_approve_policy_reaches_activity(self):
        wf = BlueprintWorkflow()
        await wf.run(
            {
                **AUTH,
                "name": "wf",
                "prompt": "hello",
                "approve_policy": {"mode": "allowlist", "tools": ["search"]},
                "max_approvals": 7,
            }
        )
        call = next(c[1] for c in self.calls if c[0] is self._run_activity)
        assert call.approve_policy == {"mode": "allowlist", "tools": ["search"]}
        assert call.max_approvals == 7

    async def test_auto_approve_flag_reaches_activity(self):
        wf = BlueprintWorkflow()
        await wf.run({**AUTH, "name": "wf", "prompt": "hi", "auto_approve": False})
        call = next(c[1] for c in self.calls if c[0] is self._run_activity)
        assert call.auto_approve is False

    async def test_schedule_without_flag_keeps_auto_approving(self):
        wf = BlueprintWorkflow()
        await wf.run({**AUTH, "name": "wf", "prompt": "hi"})
        call = next(c[1] for c in self.calls if c[0] is self._run_activity)
        assert call.auto_approve is True

    async def test_step_auto_approve_overrides_blueprint(self):
        wf = BlueprintWorkflow()
        await wf.run(
            {
                **AUTH,
                "name": "wf",
                "auto_approve": False,
                "steps": [
                    {"id": "s1", "type": "agent", "prompt": "go", "auto_approve": True}
                ],
            }
        )
        call = next(c[1] for c in self.calls if c[0] is self._run_activity)
        assert call.auto_approve is True

    async def test_step_level_policy_overrides_blueprint(self):
        wf = BlueprintWorkflow()
        await wf.run(
            {
                **AUTH,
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

    async def test_multi_step_runs_each_step(self):
        wf = BlueprintWorkflow()
        result = await wf.run(
            {
                **AUTH,
                "name": "multi",
                "steps": [
                    {"id": "step1", "type": "agent", "prompt": "hello"},
                    {"id": "step2", "type": "agent", "prompt": "{prev.output}!"},
                ],
            }
        )
        assert result.current_step == "completed"
        assert result.steps_completed == ["step1", "step2"]
        calls = [c[1] for c in self.calls if c[0] is self._run_activity]
        assert [c.message for c in calls] == ["hello", "AI response!"]

    @pytest.mark.parametrize("approved", [True, False])
    async def test_approval_controls_next_step(self, approved, _patch_workflow):
        wf = BlueprintWorkflow()
        decision = ApprovalDecision(approved=approved, reviewer="bob")

        async def receive_approval(condition, *, timeout):
            assert timeout == timedelta(hours=3)
            assert wf.status().waiting_for_approval
            assert not condition()
            await wf.approve(decision)
            assert condition()

        _patch_workflow.wait_condition = AsyncMock(side_effect=receive_approval)
        result = await wf.run(
            {
                **AUTH,
                "steps": [
                    {"id": "gate", "type": "approval", "timeout_hours": 3},
                    {"id": "send", "type": "agent", "prompt": "send the update"},
                ],
            }
        )

        assert not result.waiting_for_approval
        assert result.approval == decision.model_dump()
        if approved:
            assert result.current_step == "completed"
            assert result.steps_completed == ["gate", "send"]
            assert result.step_outputs["send"] == "AI response"
        else:
            assert result.current_step == "rejected"
            assert result.steps_completed == ["gate"]
            assert result.error == "Rejected by bob"
            assert not self.calls

    async def test_approval_timeout_stops_workflow(self, _patch_workflow):
        wf = BlueprintWorkflow()
        _patch_workflow.wait_condition = AsyncMock(side_effect=TimeoutError)
        result = await wf.run(
            {
                **AUTH,
                "steps": [
                    {"id": "gate", "type": "approval"},
                    {"id": "send", "type": "agent", "prompt": "send the update"},
                ],
            }
        )

        assert result.current_step == "timed_out"
        assert result.error == "Approval timed out"
        assert not result.waiting_for_approval
        assert not result.steps_completed
        assert not self.calls

    async def test_multi_step_error_stops(self):
        self.step_response = StepResponse(
            step_id="agent", output="", error="boom", raw={"thread_id": "t1"}
        )
        wf = BlueprintWorkflow()
        result = await wf.run(
            {
                **AUTH,
                "name": "multi-fail",
                "steps": [
                    {"id": "step1", "type": "agent", "prompt": "hello"},
                    {"id": "step2", "type": "agent", "prompt": "world"},
                ],
            }
        )
        assert result.current_step == "failed"
        assert result.steps_completed == []
        assert result.error == "boom"
        assert len([c for c in self.calls if c[0] is self._run_activity]) == 1

    async def test_retries_bounded_to_one(self):
        wf = BlueprintWorkflow()
        await wf.run({**AUTH, "name": "zero-retry", "prompt": "hi", "retries": 0})
        kwargs = next(c[2] for c in self.calls if c[0] is self._run_activity)
        assert kwargs["retry_policy"].maximum_attempts == 1

    async def test_no_steps_no_prompt(self):
        wf = BlueprintWorkflow()
        result = await wf.run({**AUTH, "name": "empty"})
        assert result.current_step == "completed"
        assert result.steps_completed == []
        assert self.calls == []

    async def test_run_auth_reaches_activity_and_status(self):
        wf = BlueprintWorkflow()
        await wf.run({**AUTH, "name": "wf", "prompt": "hello"})
        call = next(c[1] for c in self.calls if c[0] is self._run_activity)
        status = next(c[1] for c in self.calls if c[0] is self._status_activity)
        assert call.auth.owner.sub == "owner-sub"
        assert call.auth.service_account == "team-sa"
        assert call.auth.schedule_id == "sched-test"
        assert status.auth == call.auth

    async def test_unnamed_steps_get_distinct_ids(self):
        """Two steps without id must not share a step id (and so a thread)."""
        wf = BlueprintWorkflow()
        result = await wf.run(
            {
                **AUTH,
                "name": "unnamed",
                "steps": [
                    {"type": "agent", "prompt": "first"},
                    {"type": "agent", "prompt": "second"},
                ],
            }
        )
        calls = [c[1] for c in self.calls if c[0] is self._run_activity]
        assert [c.step_id for c in calls] == ["agent-0", "agent-1"]
        assert result.steps_completed == ["agent-0", "agent-1"]

    async def test_missing_owner_fails_without_fallback(self):
        wf = BlueprintWorkflow()
        result = await wf.run(
            {"name": "legacy", "prompt": "hi", "service_account": "team-sa"}
        )
        assert result.current_step == "failed"
        assert "service account" in result.error
        assert self.calls == []

    async def test_status_update_skipped_without_owner(self):
        wf = BlueprintWorkflow()
        await wf._update_status("thread-1", "success")  # no owner → no activity
        assert self.calls == []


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
            mock_wf.execute_activity = AsyncMock(side_effect=side_effect)
            yield

    async def test_thread_marked_failed_from_error_details(self):
        result = await BlueprintWorkflow().run({**AUTH, "name": "wf", "prompt": "hi"})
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

    def test_reads_last_heartbeat_from_timeout(self):
        from temporalio.exceptions import TimeoutError as TemporalTimeout
        from temporalio.exceptions import TimeoutType

        from deep_agent.temporal.workflow import _thread_id_from_failure

        timeout = TemporalTimeout(
            "heartbeat timeout",
            type=TimeoutType.HEARTBEAT,
            last_heartbeat_details=["t-hb", "r1", 2, 1000.0],
        )
        outer = Exception("activity failed")
        outer.cause = timeout  # type: ignore[attr-defined]
        assert _thread_id_from_failure(outer) == "t-hb"

    def test_timeout_without_heartbeat_has_no_thread(self):
        from temporalio.exceptions import TimeoutError as TemporalTimeout
        from temporalio.exceptions import TimeoutType

        from deep_agent.temporal.workflow import _thread_id_from_failure

        for beat in ([], ["", "r1"], [7, "r1"]):
            timeout = TemporalTimeout(
                "start-to-close",
                type=TimeoutType.START_TO_CLOSE,
                last_heartbeat_details=beat,
            )
            assert _thread_id_from_failure(timeout) == ""
