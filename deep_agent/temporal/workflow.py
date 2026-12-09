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
        run_agent_headless,
        send_notification,
        update_thread_status,
    )
    from deep_agent.temporal.models import (
        AgentCall,
        ApprovalDecision,
        NotificationInput,
        RunAuth,
        StatusUpdateInput,
        StepResponse,
        WorkflowState,
    )

MISSING_AUTH_ERROR = "Schedule has no owner/service account. Re-create it: scheduled runs require a service account."

DEFAULT_RETRY = RetryPolicy(
    maximum_attempts=3,
    initial_interval=timedelta(seconds=5),
    backoff_coefficient=2.0,
    maximum_interval=timedelta(minutes=1),
)

# Headroom beyond the agent timeout for cancel + bookkeeping.
_HEADLESS_TIMEOUT_BUFFER_S = 120
_HEADLESS_HEARTBEAT_TIMEOUT = timedelta(seconds=60)


def _thread_id_from_failure(exc: BaseException) -> str:
    """Return the thread_id a failed headless activity left behind.

    ``run_agent_headless`` raises ``ApplicationError(msg, {"thread_id": ...})``;
    Temporal wraps it in an ``ActivityError`` whose ``cause`` carries the
    details, so walk the cause chain. When the last attempt timed out instead
    (no error raised), the ``TimeoutError`` cause carries the last heartbeat,
    ``(thread_id, run_id, ...)``.
    """
    current: BaseException | None = exc
    for _ in range(5):
        if current is None:
            break
        for detail in getattr(current, "details", None) or ():
            if isinstance(detail, dict) and detail.get("thread_id"):
                return str(detail["thread_id"])
        beat = getattr(current, "last_heartbeat_details", None) or ()
        if beat and isinstance(beat[0], str) and beat[0]:
            return beat[0]
        current = getattr(current, "cause", None) or current.__cause__
    return ""


@workflow.defn
class BlueprintWorkflow:
    """Single generic workflow that interprets a blueprint config dict."""

    def __init__(self) -> None:
        """Initialize workflow state."""
        self._state = WorkflowState(workflow_name="", current_step="initializing")
        self._approval: ApprovalDecision | None = None
        self._auth: RunAuth | None = None
        self._notification_config: dict = {}
        self._blueprint: dict = {}
        self._last_thread_id: str = ""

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
        self._blueprint = blueprint
        self._notification_config = blueprint.get("notification") or {}

        timeout_s = blueprint.get("timeout_minutes", 5) * 60
        max_attempts = max(int(blueprint.get("retries", 3)), 1)
        retry = RetryPolicy(
            maximum_attempts=max_attempts,
            initial_interval=timedelta(seconds=5),
            backoff_coefficient=2.0,
            maximum_interval=timedelta(minutes=1),
        )

        self._auth = self._run_auth(blueprint)
        if self._auth is None:
            self._state.error = MISSING_AUTH_ERROR
            self._state.current_step = "failed"
            await self._notify()
            return self._state

        if "steps" not in blueprint and "prompt" in blueprint:
            call = AgentCall(
                agent=blueprint.get("agent", "local-agent"),
                org=blueprint.get("org", ""),
                environment=blueprint.get("environment", "preprod"),
                message=blueprint["prompt"],
                timeout=timeout_s,
                workflow_name=self._state.workflow_name,
                auth=self._auth,
                approve_policy=blueprint.get("approve_policy"),
                max_approvals=blueprint.get("max_approvals"),
                auto_approve=blueprint.get("auto_approve", True),
            )
            self._state.current_step = "invoke"
            resp = await self._invoke_agent(call, retry)
            self._state.step_outputs["invoke"] = resp.output
            if resp.error:
                self._state.error = resp.error
                self._state.current_step = "failed"
                await self._notify()
                return self._state
            self._state.steps_completed.append("invoke")
            self._state.current_step = "completed"
            await self._notify()
            return self._state

        for index, step in enumerate(blueprint.get("steps", [])):
            step_type = step.get("type", "agent")
            # The step ID keys the run's thread; without an id, use the position
            # so two unnamed agent steps don't share a thread (and a run).
            step_id = step.get("id") or f"{step_type}-{index}"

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
                    step_id=step_id,
                    workflow_name=self._state.workflow_name,
                    auth=self._auth,
                    approve_policy=step.get(
                        "approve_policy", blueprint.get("approve_policy")
                    ),
                    max_approvals=step.get(
                        "max_approvals", blueprint.get("max_approvals")
                    ),
                    auto_approve=step.get(
                        "auto_approve", blueprint.get("auto_approve", True)
                    ),
                )
                resp = await self._invoke_agent(call, retry)
                if resp.error:
                    self._state.step_outputs[step_id] = resp.output
                    self._state.error = resp.error
                    self._state.current_step = "failed"
                    await self._notify()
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
                    await self._notify()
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
                        await self._notify()
                        return self._state

        self._state.current_step = "completed"
        await self._notify()
        return self._state

    async def _invoke_agent(self, call: AgentCall, retry: RetryPolicy) -> StepResponse:
        """Run one agent step and record its status on the thread.

        Catches terminal activity failures (e.g. non-retryable 401) and
        records failed status on the thread before returning an error.
        """
        self._last_thread_id = ""
        try:
            return await self._invoke_agent_headless(call, retry)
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

    async def _notify(self) -> None:
        """Send notification based on workflow outcome and notification config.

        Non-critical: failures are silently ignored so the workflow result
        is never affected by notification errors. Only runs for blueprints
        that include a notification block — older runs without one skip this.
        """
        if not self._notification_config:
            return
        if not workflow.patched("workflow-notifications-v1"):
            return
        channels = self._notification_config.get("channels") or []
        if "email" not in channels:
            return
        try:
            await workflow.execute_activity(
                send_notification,
                NotificationInput(
                    workflow_name=self._state.workflow_name,
                    status=self._state.current_step,
                    thread_id=self._last_thread_id,
                    error_message=self._state.error or "",
                    agent_org=self._blueprint.get("org", ""),
                    agent_name=self._blueprint.get("agent", ""),
                    notification_config=self._notification_config,
                ),
                start_to_close_timeout=timedelta(seconds=60),
                retry_policy=RetryPolicy(maximum_attempts=1),
            )
        except asyncio.TimeoutError:
            workflow.logger.warning("notification_activity_timed_out")
            self._state.notification_error = (
                "Email notification delivery unknown (timed out)"
            )
        except Exception:
            workflow.logger.warning("notification_activity_failed")
            self._state.notification_error = "Email notification failed"

    async def _update_status(self, thread_id: str, status: str) -> None:
        """Update thread metadata with workflow_status."""
        if self._auth is None:
            return
        try:
            await workflow.execute_activity(
                update_thread_status,
                StatusUpdateInput(
                    auth=self._auth, thread_id=thread_id, workflow_status=status
                ),
                start_to_close_timeout=timedelta(seconds=15),
                retry_policy=DEFAULT_RETRY,
            )
        except Exception:
            pass

    @staticmethod
    def _run_auth(blueprint: dict) -> RunAuth | None:
        """Owner and SA from the schedule, or ``None`` if either is missing."""
        owner = blueprint.get("owner")
        service_account = blueprint.get("service_account")
        if not owner or not service_account:
            return None
        return RunAuth(
            owner=owner,
            service_account=service_account,
            schedule_id=blueprint.get("schedule_id", ""),
        )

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
