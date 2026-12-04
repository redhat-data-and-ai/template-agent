"""Unit tests for update_thread_status calling the agent directly."""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from temporalio.exceptions import ApplicationError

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
    async def test_auth_error_is_retryable(self):
        mock_auth = AsyncMock()
        mock_auth.agent_headers = AsyncMock(side_effect=Exception("auth failed"))

        update = StatusUpdateInput(thread_id="t-1", workflow_status="failed")

        with (
            patch(
                "deep_agent.temporal.activities.get_auth_provider",
                return_value=mock_auth,
            ),
            pytest.raises(ApplicationError) as err,
        ):
            await update_thread_status(update)
        assert not err.value.non_retryable

    @pytest.mark.asyncio
    async def test_transport_error_is_retryable(self):
        mock_client = _client(side_effect=httpx.ConnectError("refused"))
        with _patched(mock_client), pytest.raises(ApplicationError) as err:
            await update_thread_status(_update())
        assert not err.value.non_retryable

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [429, 500, 503])
    async def test_transient_status_is_retryable(self, status):
        with _patched(_client(_resp(status))), pytest.raises(ApplicationError) as err:
            await update_thread_status(_update())
        assert not err.value.non_retryable
        assert str(status) in str(err.value)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [400, 403, 404])
    async def test_client_error_is_dropped(self, status):
        mock_client = _client(_resp(status))
        with _patched(mock_client):
            await update_thread_status(_update())
        mock_client.patch.assert_awaited_once()


def _update() -> StatusUpdateInput:
    return StatusUpdateInput(thread_id="t-1", workflow_status="success")


def _resp(status: int) -> httpx.Response:
    return httpx.Response(
        status,
        json={},
        request=httpx.Request("PATCH", "http://localhost:5002/threads/t-1"),
    )


def _client(resp=None, side_effect=None) -> AsyncMock:
    mock_client = AsyncMock()
    mock_client.patch = AsyncMock(return_value=resp, side_effect=side_effect)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    return mock_client


@contextmanager
def _patched(mock_client):
    mock_auth = AsyncMock()
    mock_auth.agent_headers = AsyncMock(return_value={})
    with (
        patch(
            "deep_agent.temporal.activities.get_auth_provider",
            return_value=mock_auth,
        ),
        patch("httpx.AsyncClient", return_value=mock_client),
    ):
        yield
