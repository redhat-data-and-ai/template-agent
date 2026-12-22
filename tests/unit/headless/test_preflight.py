"""Tests for the unattended-run preflight and where it is enforced."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from deep_agent.headless.preflight import unattended_blockers
from deep_agent.temporal.identity.entities import Owner

_SERVERS = "deep_agent.aegra.mcp_oauth_handlers._interactive_oauth_servers"
ALICE = Owner(sub="alice-sub", preferred_username="alice")


class TestUnattendedBlockers:
    def test_none_when_no_interactive_servers(self):
        with patch(_SERVERS, return_value=[]):
            assert unattended_blockers() is None

    def test_names_interactive_servers(self):
        with patch(_SERVERS, return_value=[("jira", {}), ("gdrive", {})]):
            msg = unattended_blockers()
        assert msg
        assert "jira, gdrive" in msg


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
            result = await create_workflow("wf", "hi", "0 9 * * *", "team-bot", ALICE)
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
        req = CreateWorkflowRequest(
            name="wf",
            prompt="hi",
            cron="0 9 * * *",
            service_account="team-bot",
            consent_accepted=True,
        )
        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
            patch("deep_agent.aegra.workflow_routes.temporal_config") as cfg,
            patch("deep_agent.aegra.workflow_routes.identity") as identity,
            patch(_SERVERS, return_value=[("jira", {})]),
        ):
            cfg.enabled = True
            identity.authorizer.authorize_schedule = AsyncMock(return_value=ALICE)
            with pytest.raises(HTTPException) as exc:
                await create_workflow(request, req)
        assert exc.value.status_code == 422
        assert "jira" in exc.value.detail
        assert "browser login" in exc.value.detail
