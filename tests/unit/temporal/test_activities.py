"""Unit tests for the update_thread_status Temporal activity."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from temporalio.exceptions import ApplicationError

from deep_agent.temporal.models import StatusUpdateInput


def _mock_auth(enabled=False):
    auth = AsyncMock()
    auth.enabled = enabled
    auth.agent_headers = AsyncMock(return_value={"Content-Type": "application/json"})
    return auth


def _make_response(status_code=200, json_data=None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data or {}
    resp.raise_for_status = MagicMock()
    return resp


class TestUpdateThreadStatus:
    """Tests for the update_thread_status activity."""

    @pytest.fixture(autouse=True)
    def _patch_activity(self):
        with patch("deep_agent.temporal.activities.activity") as mock_activity:
            mock_activity.logger = MagicMock()
            mock_activity.logger.info = MagicMock()
            mock_activity.logger.warning = MagicMock()
            self._activity = mock_activity
            yield

    @pytest.fixture(autouse=True)
    def _patch_auth(self):
        with patch(
            "deep_agent.temporal.activities.get_auth_provider",
            return_value=_mock_auth(enabled=True),
        ):
            yield

    async def test_success(self):
        update = StatusUpdateInput(thread_id="t1", workflow_status="success")
        patch_resp = _make_response(200, {})

        mock_client = AsyncMock()
        mock_client.patch = AsyncMock(return_value=patch_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "deep_agent.temporal.activities.httpx.AsyncClient",
            return_value=mock_client,
        ):
            from deep_agent.temporal.activities import update_thread_status

            await update_thread_status(update)

        self._activity.logger.info.assert_called()

    async def test_failure_logs_warning(self):
        update = StatusUpdateInput(thread_id="t1", workflow_status="failed")
        patch_resp = _make_response(500, {})

        mock_client = AsyncMock()
        mock_client.patch = AsyncMock(return_value=patch_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "deep_agent.temporal.activities.httpx.AsyncClient",
            return_value=mock_client,
        ):
            from deep_agent.temporal.activities import update_thread_status

            with pytest.raises(ApplicationError):
                await update_thread_status(update)

        self._activity.logger.warning.assert_called()
