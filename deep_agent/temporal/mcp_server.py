"""Temporal MCP server — runs as separate process alongside the agent.

Exposes 6 workflow management tools via MCP protocol. The agent
discovers these tools via ``mcp.json``. Guarded by ``TEMPORAL_HOST``.

Start: ``python -m deep_agent.temporal.mcp_server``
Default port: 5003 (configurable via ``TEMPORAL_MCP_PORT``).
"""

from __future__ import annotations

import os
from typing import Any

from deep_agent.temporal.config import temporal_config


def create_mcp_server() -> Any:
    """Create a FastMCP server with 6 workflow management tools."""
    from fastmcp import FastMCP

    from deep_agent.temporal.tools.workflow_tools import (
        create_workflow as _create,
    )
    from deep_agent.temporal.tools.workflow_tools import (
        delete_workflow as _delete,
    )
    from deep_agent.temporal.tools.workflow_tools import (
        list_workflows as _list,
    )
    from deep_agent.temporal.tools.workflow_tools import (
        pause_workflow as _pause,
    )
    from deep_agent.temporal.tools.workflow_tools import (
        resume_workflow as _resume,
    )
    from deep_agent.temporal.tools.workflow_tools import (
        trigger_workflow as _trigger,
    )

    mcp = FastMCP("temporal-workflows")

    @mcp.tool()
    async def create_workflow(
        name: str,
        prompt: str,
        cron: str,
        service_account: str = "",
    ) -> dict[str, Any]:
        """Create a scheduled workflow that runs the agent on a cron schedule.

        Args:
            name: Unique workflow name (e.g. ``weekly-sales-report``).
            prompt: The message to send to the agent on each run.
            cron: Cron expression (e.g. ``0 9 * * MON`` = every Monday 9 AM).
            service_account: Optional service account name for headless auth.
        """
        return await _create(name, prompt, cron, service_account)

    @mcp.tool()
    async def list_workflows() -> dict[str, Any]:
        """List all scheduled workflows with status and next/last run times."""
        return await _list()

    @mcp.tool()
    async def delete_workflow(name: str) -> dict[str, Any]:
        """Delete a scheduled workflow by name.

        Args:
            name: Workflow name to delete.
        """
        return await _delete(name)

    @mcp.tool()
    async def pause_workflow(name: str) -> dict[str, Any]:
        """Pause a scheduled workflow so it stops firing.

        Args:
            name: Workflow name to pause.
        """
        return await _pause(name)

    @mcp.tool()
    async def resume_workflow(name: str) -> dict[str, Any]:
        """Resume a paused workflow.

        Args:
            name: Workflow name to resume.
        """
        return await _resume(name)

    @mcp.tool()
    async def trigger_workflow(name: str) -> dict[str, Any]:
        """Trigger a workflow to run immediately, outside its cron schedule.

        Args:
            name: Workflow name to trigger.
        """
        return await _trigger(name)

    return mcp


def main() -> None:
    """Run the Temporal MCP server as a standalone process."""
    if not temporal_config.enabled:
        print("TEMPORAL_HOST not set — MCP server disabled.")
        return

    port = int(os.environ.get("TEMPORAL_MCP_PORT", "5003"))
    mcp = create_mcp_server()
    mcp.run(transport="streamable-http", host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
