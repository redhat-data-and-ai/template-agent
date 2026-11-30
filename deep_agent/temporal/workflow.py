"""BlueprintWorkflow — single Temporal workflow that executes any workflow config.

Step types:
  - agent: invoke the agent directly (split activities)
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
        send_notification,
        submit_agent_invoke,
        update_thread_status,
    )
    from deep_agent.temporal.models import (
        AgentCall,
        ApprovalDecision,
        NotificationInput,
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
        """Execute the blueprint and send notification on completion."""
        self._state.workflow_name = blueprint.get("name", "workflow")
        self._blueprint = blueprint
        result = await self._execute(blueprint)
        await self._send_notification(result)
        return result

    async def _execute(self, blueprint: dict) -> WorkflowState:
        """Execute the blueprint — agent steps and optional approval gates."""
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

    async def _send_notification(self, state: WorkflowState) -> None:
        """Send email notification based on workflow outcome."""
        notification_config = self._blueprint.get("notification", {})
        if not notification_config:
            return

        status = "success" if state.current_step == "completed" else "failed"
        if status == "success" and not notification_config.get("on_success", True):
            return
        if status == "failed" and not notification_config.get("on_failure", True):
            return

        email_config = {}
        if notification_config.get("email_enabled"):
            email_config = {
                "smtp_host": notification_config.get("email_smtp_host", ""),
                "smtp_port": notification_config.get("email_smtp_port", "25"),
                "from": notification_config.get("email_from", ""),
                "recipients": notification_config.get("email_recipients", ""),
            }

        output_preview = ""
        if state.step_outputs:
            output_preview = list(state.step_outputs.values())[-1][:200]

        try:
            await workflow.execute_activity(
                send_notification,
                NotificationInput(
                    workflow_name=state.workflow_name,
                    status=status,
                    error_message=state.error or "",
                    output_preview=output_preview,
                    notification_config={"email": email_config}
                    if email_config
                    else None,
                ),
                start_to_close_timeout=timedelta(seconds=15),
                retry_policy=DEFAULT_RETRY,
            )
        except Exception:
            workflow.logger.warning(
                "notification_activity_failed",
                workflow_name=state.workflow_name,
            )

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
        """Execute the submit/poll/get activity chain."""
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
