"""Tests for the unattended-run preflight and where it is enforced."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from deep_agent.headless.preflight import unattended_blockers

_SERVERS = "deep_agent.aegra.mcp_oauth_handlers._interactive_oauth_servers"


class TestUnattendedBlockers:
    def test_none_when_no_interactive_servers(self):
        with patch(_SERVERS, return_value=[]):
            assert unattended_blockers() is None

    def test_names_interactive_servers(self):
        with patch(_SERVERS, return_value=[("jira", {}), ("gdrive", {})]):
            msg = unattended_blockers()
        assert msg and "jira, gdrive" in msg


class TestEnforcement:
    async def test_tool_returns_error(self):
        from deep_agent.temporal.tools.workflow_tools import create_workflow

        with (
            patch(_SERVERS, return_value=[("jira", {})]),
            patch(
                "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
                new_callable=AsyncMock,
            ) as client,
        ):
            result = await create_workflow("wf", "hi", "0 9 * * *")
        assert result["status"] == "error"
        assert "jira" in result["message"]
        client.assert_not_called()

    async def test_route_returns_422(self):
        from deep_agent.aegra.workflow_routes import (
            CreateWorkflowRequest,
            create_workflow,
        )

        request = MagicMock()
        request.headers = {"authorization": "Bearer x"}
        req = CreateWorkflowRequest(name="wf", prompt="hi", cron="0 9 * * *")
        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
            patch("deep_agent.aegra.workflow_routes.temporal_config") as cfg,
            patch(_SERVERS, return_value=[("jira", {})]),
            pytest.raises(HTTPException) as exc,
        ):
            cfg.enabled = True
            await create_workflow(request, req)
        assert exc.value.status_code == 422
