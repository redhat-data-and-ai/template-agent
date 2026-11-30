"""BlueprintWorkflow — single Temporal workflow that executes any workflow config.

Step types:
  - agent: invoke AIF agent via GW -> AE
  - approval: human gate with Signals (zero CPU/RAM while waiting)
"""

from __future__ import annotations

import asyncio
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy

with workflow.unsafe.imports_passed_through():
    from deep_agent.temporal.activities import invoke_aif_agent
    from deep_agent.temporal.models import (
        AgentCall,
        ApprovalDecision,
        StepResponse,
        WorkflowState,
    )

RETRY = RetryPolicy(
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
        """Execute the blueprint — agent steps and optional approval gates."""
        self._state.workflow_name = blueprint.get("name", "workflow")

        if "steps" not in blueprint and "prompt" in blueprint:
            call = AgentCall(
                agent=blueprint.get("agent", "local-agent"),
                org=blueprint.get("org", "aurora"),
                environment=blueprint.get("environment", "preprod"),
                message=blueprint["prompt"],
            )
            self._state.current_step = "invoke"
            resp: StepResponse = await workflow.execute_activity(
                invoke_aif_agent,
                call,
                start_to_close_timeout=timedelta(seconds=call.timeout + 30),
                retry_policy=RETRY,
            )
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
                call = AgentCall(
                    agent=step.get("agent", blueprint.get("agent", "local-agent")),
                    org=step.get("org", blueprint.get("org", "aurora")),
                    environment=step.get(
                        "environment", blueprint.get("environment", "preprod")
                    ),
                    message=message,
                    timeout=step.get("timeout", 300),
                )
                resp = await workflow.execute_activity(
                    invoke_aif_agent,
                    call,
                    start_to_close_timeout=timedelta(seconds=call.timeout + 30),
                    retry_policy=RETRY,
                )
                self._state.step_outputs[step_id] = resp.output
                if resp.error:
                    self._state.error = resp.error
                    self._state.current_step = "failed"
                    return self._state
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
                self._state.approval = (
                    self._approval.model_dump() if self._approval else None
                )
                self._state.steps_completed.append(step_id)

                if not self._approval.approved:  # type: ignore[attr-defined]
                    self._state.current_step = "rejected"
                    self._state.error = f"Rejected by {self._approval.reviewer}"  # type: ignore[attr-defined]
                    return self._state

        self._state.current_step = "completed"
        return self._state

    def _resolve(self, template: str) -> str:
        result = template
        if "{prev.output}" in result:
            result = result.replace("{prev.output}", self._last_output())
        for step_id, output in self._state.step_outputs.items():
            result = result.replace(f"{{steps.{step_id}.output}}", output)
        return result

    def _last_output(self) -> str:
        if not self._state.step_outputs:
            return ""
        return list(self._state.step_outputs.values())[-1]
