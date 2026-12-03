"""Unit tests for update_thread_status calling the agent directly."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import httpx
import pytest

from deep_agent.temporal.activities import update_thread_status
from deep_agent.temporal.models import StatusUpdateInput


class TestUpdateThreadStatus:
    @pytest.mark.asyncio
    async def test_patches_metadata(self):
        resp = httpx.Response(
            200,
            json={},
            request=httpx.Request("PATCH", "http://localhost:5002/threads/t"),
        )
        mock_client = AsyncMock()
        mock_client.patch = AsyncMock(return_value=resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        mock_auth = AsyncMock()
        mock_auth.agent_headers = AsyncMock(return_value={})

        update = StatusUpdateInput(thread_id="t-1", workflow_status="success")

        with (
            patch(
                "deep_agent.temporal.activities.get_auth_provider",
                return_value=mock_auth,
            ),
            patch("httpx.AsyncClient", return_value=mock_client),
        ):
            await update_thread_status(update)

        mock_client.patch.assert_awaited_once()
        call_kwargs = mock_client.patch.call_args
        assert "t-1" in str(call_kwargs)
        assert "success" in str(call_kwargs)

    @pytest.mark.asyncio
    async def test_does_not_raise_on_error(self):
        mock_auth = AsyncMock()
        mock_auth.agent_headers = AsyncMock(side_effect=Exception("auth failed"))

        update = StatusUpdateInput(thread_id="t-1", workflow_status="failed")

        with patch(
            "deep_agent.temporal.activities.get_auth_provider",
            return_value=mock_auth,
        ):
            await update_thread_status(update)
