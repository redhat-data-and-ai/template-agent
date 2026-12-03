"""BlueprintWorkflow — single Temporal workflow that executes any workflow config.

Step types:
  - agent: invoke the agent directly (same pod) via the headless runner,
    which auto-approves HITL pauses by policy
  - approval: human gate with Signals (zero CPU/RAM while waiting)
"""

from __future__ import annotations

import asyncio
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy

with workflow.unsafe.imports_passed_through():
    from deep_agent.temporal.activities import (
        get_agent_result,
        poll_agent_status,
        run_agent_headless,
        submit_agent_invoke,
        update_thread_status,
    )
    from deep_agent.temporal.models import (
        AgentCall,
        ApprovalDecision,
        PollInput,
        ResultInput,
        StatusUpdateInput,
        StepResponse,
        WorkflowState,
    )

DEFAULT_RETRY = RetryPolicy(
    maximum_attempts=3,
    initial_interval=timedelta(seconds=5),
    backoff_coefficient=2.0,
    maximum_interval=timedelta(minutes=1),
)

# Patch marker for the headless-runner path. Workflows started before it keep
# replaying the legacy submit/poll/get activity chain.
HEADLESS_RUNNER_PATCH = "headless-runner-v1"
# Headroom beyond the agent timeout for cancel + bookkeeping.
_HEADLESS_TIMEOUT_BUFFER_S = 120
_HEADLESS_HEARTBEAT_TIMEOUT = timedelta(seconds=60)


def _thread_id_from_failure(exc: BaseException) -> str:
    """Return the thread_id a failed headless activity attached to its error.

    ``run_agent_headless`` raises ``ApplicationError(msg, {"thread_id": ...})``;
    Temporal wraps it in an ``ActivityError`` whose ``cause`` carries the
    details, so walk the cause chain.
    """
    current: BaseException | None = exc
    for _ in range(5):
        if current is None:
            break
        for detail in getattr(current, "details", None) or ():
            if isinstance(detail, dict) and detail.get("thread_id"):
                return str(detail["thread_id"])
        current = getattr(current, "cause", None) or current.__cause__
    return ""


@workflow.defn
class BlueprintWorkflow:
    """Single generic workflow that interprets a blueprint config dict."""

    def __init__(self) -> None:
        """Initialize workflow state."""
        self._state = WorkflowState(workflow_name="", current_step="initializing")
        self._approval: ApprovalDecision | None = None

    @workflow.signal
    async def approve(self, decision: ApprovalDecision) -> None:
        """Receive a human approval decision via Temporal Signal."""
        self._approval = decision

    @workflow.query
    def status(self) -> WorkflowState:
        """Return current workflow state for external queries."""
        return self._state

    @workflow.run
    async def run(self, blueprint: dict) -> WorkflowState:
        """Execute the blueprint — agent steps and optional approval gates."""
        self._state.workflow_name = blueprint.get("name", "workflow")

        timeout_s = blueprint.get("timeout_minutes", 5) * 60
        max_attempts = max(int(blueprint.get("retries", 3)), 1)
        retry = RetryPolicy(
            maximum_attempts=max_attempts,
            initial_interval=timedelta(seconds=5),
            backoff_coefficient=2.0,
            maximum_interval=timedelta(minutes=1),
        )

        if "steps" not in blueprint and "prompt" in blueprint:
            call = AgentCall(
                agent=blueprint.get("agent", "local-agent"),
                org=blueprint.get("org", ""),
                environment=blueprint.get("environment", "preprod"),
                message=blueprint["prompt"],
                timeout=timeout_s,
                service_account=blueprint.get("service_account", ""),
                workflow_name=self._state.workflow_name,
                approve_policy=blueprint.get("approve_policy"),
                max_approvals=blueprint.get("max_approvals"),
            )
            self._state.current_step = "invoke"
            resp = await self._invoke_agent(call, retry)
            self._state.step_outputs["invoke"] = resp.output
            if resp.error:
                self._state.error = resp.error
                self._state.current_step = "failed"
                return self._state
            self._state.steps_completed.append("invoke")
            self._state.current_step = "completed"
            return self._state

        for step in blueprint.get("steps", []):
            step_type = step.get("type", "agent")
            step_id = step.get("id", step_type)

            if step_type == "agent":
                self._state.current_step = step_id
                message = self._resolve(
                    step.get("message_template", step.get("prompt", ""))
                )
                step_timeout = step.get("timeout", timeout_s)
                call = AgentCall(
                    agent=step.get("agent", blueprint.get("agent", "local-agent")),
                    org=step.get("org", blueprint.get("org", "")),
                    environment=step.get(
                        "environment",
                        blueprint.get("environment", "preprod"),
                    ),
                    message=message,
                    timeout=step_timeout,
                    service_account=step.get(
                        "service_account",
                        blueprint.get("service_account", ""),
                    ),
                    workflow_name=self._state.workflow_name,
                    approve_policy=step.get(
                        "approve_policy", blueprint.get("approve_policy")
                    ),
                    max_approvals=step.get(
                        "max_approvals", blueprint.get("max_approvals")
                    ),
                )
                resp = await self._invoke_agent(call, retry)
                if resp.error:
                    self._state.step_outputs[step_id] = resp.output
                    self._state.error = resp.error
                    self._state.current_step = "failed"
                    return self._state
                self._state.step_outputs[step_id] = resp.output
                self._state.steps_completed.append(step_id)

            elif step_type == "approval":
                self._state.current_step = step_id
                self._state.waiting_for_approval = True
                self._approval = None
                try:
                    timeout_hours = step.get("timeout_hours", 24)
                    await workflow.wait_condition(
                        lambda: self._approval is not None,
                        timeout=timedelta(hours=timeout_hours),
                    )
                except asyncio.TimeoutError:
                    self._state.waiting_for_approval = False
                    self._state.current_step = "timed_out"
                    self._state.error = "Approval timed out"
                    return self._state

                self._state.waiting_for_approval = False
                decision: ApprovalDecision | None = self._approval  # noqa: E501
                self._approval = None
                self._state.approval = decision.model_dump() if decision else None
                self._state.steps_completed.append(step_id)

                if decision is not None:
                    if not decision.approved:
                        self._state.current_step = "rejected"
                        self._state.error = f"Rejected by {decision.reviewer}"
                        return self._state

        self._state.current_step = "completed"
        return self._state

    async def _invoke_agent(self, call: AgentCall, retry: RetryPolicy) -> StepResponse:
        """Submit -> poll -> get result using three separate activities.

        Each activity has its own retry and short timeout. Poll uses
        workflow.sleep (deterministic replay safe) between attempts.
        Catches terminal activity failures (e.g. non-retryable 401) and
        records failed status on the thread before returning an error.
        """
        self._last_thread_id = ""
        try:
            return await self._invoke_agent_inner(call, retry)
        except Exception as exc:
            if not self._last_thread_id:
                self._last_thread_id = _thread_id_from_failure(exc)
            if self._last_thread_id:
                await self._update_status(self._last_thread_id, "failed")
            return StepResponse(
                step_id=call.agent,
                output="",
                error=f"Activity failed: {exc}",
            )

    async def _invoke_agent_inner(
        self, call: AgentCall, retry: RetryPolicy
    ) -> StepResponse:
        """Run the agent step (headless runner, or legacy chain on replay)."""
        if workflow.patched(HEADLESS_RUNNER_PATCH):
            return await self._invoke_agent_headless(call, retry)
        return await self._invoke_agent_legacy(call, retry)

    async def _invoke_agent_headless(
        self, call: AgentCall, retry: RetryPolicy
    ) -> StepResponse:
        """One heartbeating activity runs the agent and auto-approves by policy.

        A single long-running activity keeps the event history small
        (versus one activity per poll) and a retried attempt resumes from
        its last heartbeat instead of starting a duplicate run.
        """
        resp: StepResponse = await workflow.execute_activity(
            run_agent_headless,
            call,
            start_to_close_timeout=timedelta(
                seconds=call.timeout + _HEADLESS_TIMEOUT_BUFFER_S
            ),
            heartbeat_timeout=_HEADLESS_HEARTBEAT_TIMEOUT,
            retry_policy=retry,
        )
        thread_id = str((resp.raw or {}).get("thread_id") or "")
        self._last_thread_id = thread_id
        if thread_id:
            await self._update_status(thread_id, "failed" if resp.error else "success")
        return resp

    async def _invoke_agent_legacy(
        self, call: AgentCall, retry: RetryPolicy
    ) -> StepResponse:
        """Execute the submit/poll/get activity chain (pre-patch workflows)."""
        submit = await workflow.execute_activity(
            submit_agent_invoke,
            call,
            start_to_close_timeout=timedelta(seconds=60),
            retry_policy=retry,
        )
        self._last_thread_id = submit.thread_id

        poll_input = PollInput(
            agent=call.agent,
            org=call.org,
            environment=call.environment,
            thread_id=submit.thread_id,
            run_id=submit.run_id,
        )

        max_polls = call.timeout // 5
        for _ in range(max_polls):
            poll = await workflow.execute_activity(
                poll_agent_status,
                poll_input,
                start_to_close_timeout=timedelta(seconds=30),
                retry_policy=retry,
            )

            if poll.status in ("success", "completed"):
                break

            if poll.status in ("error", "failed"):
                error_msg = "Agent failed"
                if poll.run_data:
                    error_msg = poll.run_data.get(
                        "error_message", f"Failed: {poll.status}"
                    )
                await self._update_status(submit.thread_id, "failed")
                return StepResponse(
                    step_id=call.agent,
                    output="",
                    error=error_msg,
                    raw=poll.run_data,
                )

            await workflow.sleep(timedelta(seconds=5))
        else:
            await self._update_status(submit.thread_id, "failed")
            return StepResponse(
                step_id=call.agent,
                output="",
                error=f"Polling timed out after {max_polls} attempts",
            )

        result_input = ResultInput(
            agent=call.agent,
            org=call.org,
            environment=call.environment,
            thread_id=submit.thread_id,
        )
        result = await workflow.execute_activity(
            get_agent_result,
            result_input,
            start_to_close_timeout=timedelta(seconds=30),
            retry_policy=retry,
        )
        await self._update_status(
            submit.thread_id, "failed" if result.error else "success"
        )
        result_response: StepResponse = result
        return result_response

    async def _update_status(self, thread_id: str, status: str) -> None:
        """Update thread metadata with workflow_status."""
        try:
            await workflow.execute_activity(
                update_thread_status,
                StatusUpdateInput(thread_id=thread_id, workflow_status=status),
                start_to_close_timeout=timedelta(seconds=15),
                retry_policy=DEFAULT_RETRY,
            )
        except Exception:
            pass

    def _resolve(self, template: str) -> str:
        """Resolve template variables like {prev.output}."""
        result = template
        if "{prev.output}" in result:
            result = result.replace("{prev.output}", self._last_output())
        for step_id, output in self._state.step_outputs.items():
            result = result.replace(f"{{steps.{step_id}.output}}", output)
        return result

    def _last_output(self) -> str:
        """Return the most recent step output."""
        if not self._state.step_outputs:
            return ""
        return list(self._state.step_outputs.values())[-1]
