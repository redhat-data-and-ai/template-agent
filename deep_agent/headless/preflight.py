"""Check that an agent can run unattended before a schedule is accepted.

MCP servers that need a per-user browser login (``oauth`` / ``dcr`` with an
authorization-code flow) cannot be used by a scheduled run: the run would
reach the tool, raise an ``mcp_auth_required`` interrupt and stop. Rejecting
the schedule up front tells the person creating it, instead of failing at the
first scheduled run.

``sso``, ``client_credentials`` and static-credential modes (``api_key``,
``bearer``, ``basic``) work unattended.
"""

from __future__ import annotations


def interactive_mcp_servers() -> list[str]:
    """Return enabled MCP servers that need a per-user browser login."""
    from deep_agent.aegra.mcp_oauth_handlers import _interactive_oauth_servers

    return [name for name, _cfg in _interactive_oauth_servers()]


def unattended_blockers() -> str | None:
    """Return why this agent can't run unattended, or None when it can."""
    servers = interactive_mcp_servers()
    if not servers:
        return None
    return (
        "This agent can't run on a schedule: MCP server(s) "
        f"{', '.join(servers)} need a per-user browser login (oauth/dcr). "
        "Use sso, client_credentials or a static credential for scheduled agents."
    )
