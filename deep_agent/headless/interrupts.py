"""Classify pending interrupts and build approval resumes for headless runs.

Headless callers (``POST /invoke``, the Temporal worker) have no human to
answer interrupts. This module decides, default-deny, which interrupts may be
auto-approved:

* HITL tool approvals are approved when every requested tool is allowed by
  the policy and the interrupt allows an ``approve`` decision. Both
  ``HumanInTheLoopMiddleware`` modes are understood: ``batched`` (one
  interrupt listing ``action_requests``, answered with ``{"decisions": [...]}``)
  and ``per_call`` (one ``{"type": "tool_approval"}`` interrupt per tool call,
  answered with a single decision). ``per_call`` is planned to become
  langchain's default.
* MCP login prompts (``mcp_auth_required``) stop the run: approving them does
  not log anyone in.
* User questions (``user_question``) stop the run: they need a real answer.
* Anything else stops the run, so new interrupt types are never approved by
  accident.

Resumes are keyed by interrupt ID, which the checkpoint resume guard
(``deep_agent/aegra/interrupt_resume.py``) requires for every approval.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from deep_agent.headless.policy import ApprovePolicy

MCP_AUTH_TYPE = "mcp_auth_required"
USER_QUESTION_TYPE = "user_question"
PER_CALL_APPROVAL_TYPE = "tool_approval"


class InterruptKind(StrEnum):
    """What a pending interrupt is asking for."""

    TOOL_APPROVAL = "tool_approval"
    MCP_AUTH = "mcp_auth"
    USER_QUESTION = "user_question"
    UNKNOWN = "unknown"


class StopReason(StrEnum):
    """Why a headless run stopped instead of being auto-approved."""

    AUTO_APPROVE_DISABLED = "auto_approve_disabled"
    DISALLOWED_TOOL = "disallowed_tool"
    MCP_AUTH_REQUIRED = "mcp_auth_required"
    USER_QUESTION = "user_question"
    UNKNOWN_INTERRUPT = "unknown_interrupt"
    MISSING_INTERRUPT_ID = "missing_interrupt_id"
    MAX_APPROVALS_EXCEEDED = "max_approvals_exceeded"


@dataclass(frozen=True)
class Decision:
    """Outcome of inspecting the pending interrupts of one paused run."""

    approve: bool
    resume: dict[str, Any] = field(default_factory=dict)
    action_count: int = 0
    tools: tuple[str, ...] = ()
    stop_reason: StopReason | None = None
    detail: str = ""


def parse_value(value: Any) -> Any:
    """Return an interrupt payload, decoding JSON strings into dicts."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def extract_interrupts(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the pending interrupts from a thread state or run response.

    Accepts the ``GET /threads/{id}/state`` shape (``interrupts`` or
    ``tasks[].interrupts``) and the ``/runs/wait`` shape (``__interrupt__``).
    """
    for candidate in (
        state.get("interrupts"),
        state.get("__interrupt__"),
        (state.get("values") or {}).get("__interrupt__"),
    ):
        if isinstance(candidate, list) and candidate:
            return [item for item in candidate if isinstance(item, dict)]
    return [
        item
        for task in state.get("tasks") or []
        if isinstance(task, dict)
        for item in task.get("interrupts") or []
        if isinstance(item, dict)
    ]


def classify(interrupt: dict[str, Any]) -> InterruptKind:
    """Return the kind of a single interrupt."""
    value = parse_value(interrupt.get("value"))
    if not isinstance(value, dict):
        return InterruptKind.UNKNOWN
    kind = value.get("type")
    if kind == MCP_AUTH_TYPE:
        return InterruptKind.MCP_AUTH
    if kind == USER_QUESTION_TYPE:
        return InterruptKind.USER_QUESTION
    if kind == PER_CALL_APPROVAL_TYPE and isinstance(value.get("name"), str):
        return InterruptKind.TOOL_APPROVAL
    if isinstance(value.get("action_requests"), list) and value["action_requests"]:
        return InterruptKind.TOOL_APPROVAL
    return InterruptKind.UNKNOWN


def _action_names(value: dict[str, Any]) -> list[str]:
    if value.get("type") == PER_CALL_APPROVAL_TYPE:
        return [str(value.get("name") or "")]
    return [
        str(action.get("name") or "")
        for action in value.get("action_requests") or []
        if isinstance(action, dict)
    ]


def _approve_allowed(value: dict[str, Any]) -> bool:
    """Return False when a review config forbids the ``approve`` decision."""
    for review in value.get("review_configs") or []:
        if not isinstance(review, dict):
            continue
        allowed = review.get("allowed_decisions")
        if isinstance(allowed, list) and "approve" not in allowed:
            return False
    return True


def _stop(reason: StopReason, detail: str, tools: tuple[str, ...] = ()) -> Decision:
    return Decision(approve=False, stop_reason=reason, detail=detail, tools=tools)


def _unsupported_interrupt(kind: InterruptKind, value: Any) -> Decision | None:
    if kind is InterruptKind.MCP_AUTH:
        name = value.get("mcp_name", "") if isinstance(value, dict) else ""
        return _stop(
            StopReason.MCP_AUTH_REQUIRED,
            f"MCP server '{name}' needs a browser login; connect it in the UI first",
        )
    if kind is InterruptKind.USER_QUESTION:
        return _stop(StopReason.USER_QUESTION, "agent asked a question")
    if kind is InterruptKind.UNKNOWN:
        label = value.get("type", "") if isinstance(value, dict) else ""
        return _stop(
            StopReason.UNKNOWN_INTERRUPT,
            f"unrecognised interrupt type {label or type(value).__name__!r}",
        )
    return None


def decide(interrupts: list[dict[str, Any]], policy: ApprovePolicy) -> Decision:
    """Decide whether every pending interrupt can be auto-approved.

    All interrupts must be approvable; one unapprovable interrupt stops the
    run, since a partial resume would leave the run paused anyway.
    """
    resume: dict[str, Any] = {}
    tools: list[str] = []
    count = 0
    for interrupt in interrupts:
        kind = classify(interrupt)
        value = parse_value(interrupt.get("value"))
        invalid = _unsupported_interrupt(kind, value)
        if invalid is not None:
            return invalid

        names = _action_names(value)
        blocked = tuple(name for name in names if not policy.allows(name))
        if blocked or not _approve_allowed(value):
            return _stop(
                StopReason.DISALLOWED_TOOL,
                f"tools not allowed for auto-approve: {', '.join(blocked or names)}",
                blocked or tuple(names),
            )
        interrupt_id = interrupt.get("id")
        if not isinstance(interrupt_id, str) or not interrupt_id:
            return _stop(StopReason.MISSING_INTERRUPT_ID, "interrupt has no id")
        if value.get("type") == PER_CALL_APPROVAL_TYPE:
            # per_call: one decision per interrupt. Allowed decisions live in
            # the interrupt's response_schema, which LangGraph enforces itself.
            resume[interrupt_id] = {"type": "approve"}
        else:
            resume[interrupt_id] = {"decisions": [{"type": "approve"} for _ in names]}
        tools.extend(names)
        count += len(names)

    if not resume:
        return _stop(StopReason.UNKNOWN_INTERRUPT, "no pending interrupts")
    return Decision(approve=True, resume=resume, action_count=count, tools=tuple(tools))
