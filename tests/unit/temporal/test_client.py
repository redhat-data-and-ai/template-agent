"""Unit tests for the shared Temporal Client singleton."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import deep_agent.temporal.client as client_mod
from deep_agent.temporal.auth import TemporalAuthProvider


@pytest.fixture(autouse=True)
def _reset_singletons():
    """Reset module-level singletons between tests."""
    client_mod._client = None
    client_mod._auth = None
    yield
    client_mod._client = None
    client_mod._auth = None


class TestGetAuthProvider:
    def test_creates_singleton(self):
        p1 = client_mod.get_auth_provider()
        p2 = client_mod.get_auth_provider()
        assert p1 is p2
        assert isinstance(p1, TemporalAuthProvider)

    def test_returns_same_instance(self):
        p = client_mod.get_auth_provider()
        client_mod.get_auth_provider()
        assert client_mod._auth is p


class TestGetTemporalClient:
    async def test_creates_client_on_first_call(self, monkeypatch):
        monkeypatch.setenv("TEMPORAL_HOST", "localhost:7233")
        mock_client = MagicMock()
        mock_client.rpc_metadata = {}

        with patch.object(
            TemporalAuthProvider,
            "temporal_metadata",
            new_callable=AsyncMock,
            return_value={},
        ):
            with patch(
                "deep_agent.temporal.client.Client.connect",
                new_callable=AsyncMock,
                return_value=mock_client,
            ) as mock_connect:
                result = await client_mod.get_temporal_client()

        assert result is mock_client
        mock_connect.assert_called_once()

    async def test_returns_cached_client(self, monkeypatch):
        mock_client = MagicMock()
        mock_client.rpc_metadata = {}
        monkeypatch.setattr(client_mod, "_client", mock_client)

        with patch.object(
            TemporalAuthProvider,
            "temporal_metadata",
            new_callable=AsyncMock,
            return_value={},
        ):
            result = await client_mod.get_temporal_client()

        assert result is mock_client

    async def test_refreshes_metadata_on_cached_client(self, monkeypatch):
        mock_client = MagicMock()
        mock_client.rpc_metadata = {"old": "meta"}
        monkeypatch.setattr(client_mod, "_client", mock_client)

        new_meta = {"authorization": "Bearer refreshed"}
        with patch.object(
            TemporalAuthProvider,
            "temporal_metadata",
            new_callable=AsyncMock,
            return_value=new_meta,
        ):
            result = await client_mod.get_temporal_client()

        assert result.rpc_metadata == new_meta


class TestEnsureNamespace:
    @pytest.fixture(autouse=True)
    def _clear_namespace_cache(self):
        client_mod._namespace_ensured.clear()
        yield
        client_mod._namespace_ensured.clear()

    async def test_creates_namespace(self):
        mock_client = MagicMock()
        mock_client.workflow_service.register_namespace = AsyncMock()

        await client_mod._ensure_namespace(mock_client, "test-ns")

        mock_client.workflow_service.register_namespace.assert_awaited_once()
        assert "test-ns" in client_mod._namespace_ensured

    async def test_handles_already_exists(self):
        mock_client = MagicMock()
        mock_client.workflow_service.register_namespace = AsyncMock(
            side_effect=Exception('Namespace "test-ns" already exists')
        )

        await client_mod._ensure_namespace(mock_client, "test-ns")

        assert "test-ns" in client_mod._namespace_ensured

    async def test_handles_already_registered(self):
        mock_client = MagicMock()
        mock_client.workflow_service.register_namespace = AsyncMock(
            side_effect=Exception("Namespace already registered")
        )

        await client_mod._ensure_namespace(mock_client, "test-ns")

        assert "test-ns" in client_mod._namespace_ensured

    async def test_skips_when_cached(self):
        client_mod._namespace_ensured.add("cached-ns")
        mock_client = MagicMock()
        mock_client.workflow_service.register_namespace = AsyncMock()

        await client_mod._ensure_namespace(mock_client, "cached-ns")

        mock_client.workflow_service.register_namespace.assert_not_awaited()

    async def test_does_not_cache_on_unknown_error(self):
        mock_client = MagicMock()
        mock_client.workflow_service.register_namespace = AsyncMock(
            side_effect=Exception("Permission denied")
        )

        await client_mod._ensure_namespace(mock_client, "test-ns")

        assert "test-ns" not in client_mod._namespace_ensured


class TestCloseTemporalClient:
    async def test_clears_singleton(self, monkeypatch):
        monkeypatch.setattr(client_mod, "_client", MagicMock())
        await client_mod.close_temporal_client()
        assert client_mod._client is None

    async def test_noop_when_no_client(self):
        await client_mod.close_temporal_client()
        assert client_mod._client is None
