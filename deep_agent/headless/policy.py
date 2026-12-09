"""Auto-approve policy for headless runs.

The agent-level policy comes from settings (``HEADLESS_APPROVE_MODE`` and
``HEADLESS_APPROVE_TOOLS``). A caller may send its own policy, but it can only
narrow the agent-level policy, never widen it.

Modes, from most to least permissive:

* ``all`` — approve every tool.
* ``allowlist`` — approve only the listed tools.
* ``none`` — never auto-approve.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

ApproveMode = Literal["all", "allowlist", "none"]

MAX_APPROVALS_LIMIT = 1000


class ApprovePolicy(BaseModel):
    """Which tools a headless run may auto-approve."""

    mode: ApproveMode = "all"
    tools: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _tools_require_allowlist(self) -> ApprovePolicy:
        if self.tools and self.mode not in ("allowlist", "none"):
            self.mode = "allowlist"
        return self

    def allows(self, tool_name: str) -> bool:
        """Return True when ``tool_name`` may be auto-approved."""
        if self.mode == "all":
            return True
        if self.mode == "allowlist":
            return tool_name in self.tools
        return False

    def narrow(self, requested: ApprovePolicy | None) -> ApprovePolicy:
        """Return the stricter combination of this policy and ``requested``."""
        if requested is None or requested.mode == "all":
            # Asking for "all" is capped at whatever the agent allows.
            return ApprovePolicy(mode=self.mode, tools=list(self.tools))
        if requested.mode == "none" or self.mode == "none":
            return ApprovePolicy(mode="none")
        if self.mode == "all":
            return ApprovePolicy(mode="allowlist", tools=list(requested.tools))
        allowed = [tool for tool in requested.tools if tool in self.tools]
        return ApprovePolicy(mode="allowlist", tools=allowed)


def agent_policy() -> ApprovePolicy:
    """Return the agent-level policy configured in settings."""
    from deep_agent.src.settings import settings

    tools = [t.strip() for t in settings.HEADLESS_APPROVE_TOOLS.split(",") if t.strip()]
    return ApprovePolicy(mode=settings.HEADLESS_APPROVE_MODE, tools=tools)


def clamp_max_approvals(requested: int | None) -> int:
    """Return a ``max_approvals`` within 1..MAX_APPROVALS_LIMIT."""
    from deep_agent.src.settings import settings

    value = requested if requested is not None else settings.HEADLESS_MAX_APPROVALS
    return max(1, min(int(value), MAX_APPROVALS_LIMIT))
