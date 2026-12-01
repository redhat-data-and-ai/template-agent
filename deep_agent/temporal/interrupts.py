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


def build_resume_body(interrupts: list[Any]) -> dict[str, Any]:
    """Build a resume command keyed by interrupt ID with approve decisions."""
    responses: dict[str, Any] = {}
    for interrupt in interrupts:
        interrupt_id = interrupt.get("id") if isinstance(interrupt, dict) else None
        if not interrupt_id:
            continue
        value = _interrupt_value(interrupt)
        actions = value.get("action_requests") if isinstance(value, dict) else None
        num = len(actions) if isinstance(actions, list) else 1
        responses[interrupt_id] = {
            "decisions": [{"type": "approve"} for _ in range(num)],
        }
    return {
        "assistant_id": "agent",
        "command": {"resume": responses},
    }


def parse_interrupts_from_state(state: dict[str, Any]) -> list[Any]:
    """Extract interrupt dicts from thread state (tasks or __interrupt__)."""
    interrupts = state.get("__interrupt__") or state.get("values", {}).get(
        "__interrupt__"
    )
    if isinstance(interrupts, list):
        return interrupts
    result: list[Any] = []
    for task in state.get("tasks", []):
        for intr in task.get("interrupts", []):
            result.append(intr)
    return result
