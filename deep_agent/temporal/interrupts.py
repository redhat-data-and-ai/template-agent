"""Interrupt parsing for headless auto-approve.

Ported from DVA's headless/interrupts.py — handles multi-tool
decision counting, MCP auth detection, and resume body building.
"""

from __future__ import annotations

import json
from typing import Any


def _interrupt_value(interrupt: Any) -> Any:
    """Extract the payload from an interrupt, handling string or dict."""
    if isinstance(interrupt, dict) and "value" in interrupt:
        value = interrupt["value"]
    else:
        value = interrupt
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return value
    return value


def find_mcp_auth(interrupts: list[Any]) -> dict[str, Any] | None:
    """Return the MCP-auth interrupt if the agent needs a browser login."""
    for interrupt in interrupts:
        value = _interrupt_value(interrupt)
        if isinstance(value, dict) and value.get("type") == "mcp_auth_required":
            return value
    return None


def count_actions(interrupts: list[Any]) -> int:
    """Count HITL decisions needed to resume — one per action_request."""
    count = 0
    for interrupt in interrupts:
        value = _interrupt_value(interrupt)
        if isinstance(value, dict):
            actions = value.get("action_requests") or []
            count += len(actions) if actions else 1
        else:
            count += 1
    return count


def build_resume_body(action_count: int) -> dict[str, Any]:
    """Build a resume command that approves all pending tool actions."""
    return {
        "assistant_id": "agent",
        "command": {
            "resume": {"decisions": [{"type": "approve"}] * action_count},
        },
    }


def parse_interrupts_from_state(state: dict[str, Any]) -> list[Any]:
    """Extract interrupt values from thread state."""
    interrupts: list[Any] = []
    for task in state.get("tasks", []):
        for intr in task.get("interrupts", []):
            interrupts.append(intr)
    return interrupts
