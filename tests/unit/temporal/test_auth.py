"""Unit tests for TemporalAuthProvider."""

import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from deep_agent.temporal.auth import TemporalAuthProvider


@pytest.fixture()
def _auth_env(monkeypatch):
    monkeypatch.setenv("AGENT_AUTH_ENABLED", "true")
    monkeypatch.setenv("SSO_TOKEN_URL", "https://sso.example/token")
    monkeypatch.setenv("SSO_CLIENT_ID", "test-client")
    monkeypatch.setenv("SSO_CLIENT_SECRET", "test-secret")
    monkeypatch.setenv("AGENT_AUTH_USERNAME", "sa-user")
    monkeypatch.setenv("AGENT_AUTH_PASSWORD", "sa-pass")
    monkeypatch.setenv("TEMPORAL_AUTH_ENABLED", "true")
    monkeypatch.delenv("TEMPORAL_AUTH_USERNAME", raising=False)
    monkeypatch.delenv("TEMPORAL_AUTH_PASSWORD", raising=False)
    monkeypatch.delenv("TEMPORAL_AUTH_GRANT_TYPE", raising=False)


@pytest.fixture()
def _no_auth_env(monkeypatch):
    for key in [
        "SSO_TOKEN_URL",
        "SSO_CLIENT_ID",
        "SSO_CLIENT_SECRET",
        "TEMPORAL_AUTH_USERNAME",
        "TEMPORAL_AUTH_PASSWORD",
        "TEMPORAL_AUTH_GRANT_TYPE",
    ]:
        monkeypatch.delenv(key, raising=False)


class TestEnabled:
    def test_enabled_when_configured(self, _auth_env):
        auth = TemporalAuthProvider()
        assert auth.enabled is True

    def test_disabled_when_no_token_url(self, _no_auth_env):
        auth = TemporalAuthProvider()
        assert auth.enabled is False

    def test_disabled_when_no_client_id(self, monkeypatch):
        monkeypatch.setenv("SSO_TOKEN_URL", "https://sso/token")
        monkeypatch.delenv("SSO_CLIENT_ID", raising=False)
        monkeypatch.delenv("SSO_CLIENT_ID", raising=False)
        auth = TemporalAuthProvider()
        assert auth.enabled is False


class TestTemporalAuthEnabled:
    def test_true_when_flag_set(self, monkeypatch):
        monkeypatch.setenv("TEMPORAL_AUTH_ENABLED", "true")
        auth = TemporalAuthProvider()
        assert auth.temporal_auth_enabled is True

    def test_true_when_flag_one(self, monkeypatch):
        monkeypatch.setenv("TEMPORAL_AUTH_ENABLED", "1")
        auth = TemporalAuthProvider()
        assert auth.temporal_auth_enabled is True

    def test_false_when_flag_not_set(self, monkeypatch):
        monkeypatch.delenv("TEMPORAL_AUTH_ENABLED", raising=False)
        auth = TemporalAuthProvider()
        assert auth.temporal_auth_enabled is False

    def test_false_when_flag_false(self, monkeypatch):
        monkeypatch.setenv("TEMPORAL_AUTH_ENABLED", "false")
        auth = TemporalAuthProvider()
        assert auth.temporal_auth_enabled is False

    def test_reads_temporal_creds_from_env(self, monkeypatch):
        monkeypatch.delenv("TEMPORAL_AUTH_USERNAME", raising=False)
        monkeypatch.delenv("TEMPORAL_AUTH_PASSWORD", raising=False)
        monkeypatch.setenv("SSO_CLIENT_ID", "test-client")
        monkeypatch.setenv("SSO_CLIENT_SECRET", "test-secret")
        auth = TemporalAuthProvider()
        assert auth._temporal_client_id == "test-client"
        assert auth._temporal_client_secret == "test-secret"


class TestAgentHeaders:
    async def test_returns_default_when_disabled(self, _no_auth_env):
        auth = TemporalAuthProvider()
        headers = await auth.agent_headers()
        assert headers == {"Content-Type": "application/json"}
        assert "Authorization" not in headers

    async def test_returns_bearer_when_enabled(self, _auth_env):
        auth = TemporalAuthProvider()
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "access_token": "tok123",
            "refresh_token": "ref456",
            "expires_in": 300,
        }
        mock_resp.raise_for_status = MagicMock()

        with patch("deep_agent.temporal.auth.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            headers = await auth.agent_headers()

        assert headers["Authorization"] == "Bearer tok123"
        assert headers["X-User-Refresh-Token"] == "ref456"
        assert headers["Content-Type"] == "application/json"

    async def test_caches_token(self, _auth_env):
        auth = TemporalAuthProvider()
        auth._agent_token = "cached-tok"
        auth._agent_refresh = "cached-ref"
        auth._agent_expires_at = time.time() + 300

        headers = await auth.agent_headers()
        assert headers["Authorization"] == "Bearer cached-tok"

    async def test_refreshes_expired_token(self, _auth_env):
        auth = TemporalAuthProvider()
        auth._agent_token = "old-tok"
        auth._agent_expires_at = time.time() - 10

        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "access_token": "new-tok",
            "expires_in": 300,
        }
        mock_resp.raise_for_status = MagicMock()

        with patch("deep_agent.temporal.auth.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            headers = await auth.agent_headers()

        assert headers["Authorization"] == "Bearer new-tok"


class TestTemporalMetadata:
    async def test_returns_empty_when_disabled(self, _no_auth_env):
        auth = TemporalAuthProvider()
        metadata = await auth.temporal_metadata()
        assert metadata == {}

    async def test_returns_bearer_when_enabled(self, monkeypatch):
        monkeypatch.setenv("SSO_TOKEN_URL", "https://sso/token")
        monkeypatch.setenv("TEMPORAL_AUTH_ENABLED", "true")
        monkeypatch.setenv("SSO_CLIENT_ID", "same")
        monkeypatch.setenv("SSO_CLIENT_SECRET", "same")
        auth = TemporalAuthProvider()
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"access_token": "jwt-tok", "expires_in": 300}
        mock_resp.raise_for_status = MagicMock()

        with patch("deep_agent.temporal.auth.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            metadata = await auth.temporal_metadata()

        assert metadata == {"authorization": "Bearer jwt-tok"}

    async def test_returns_bearer_with_dedicated_creds(self, _auth_env):
        auth = TemporalAuthProvider()
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"access_token": "jwt-tok", "expires_in": 300}
        mock_resp.raise_for_status = MagicMock()

        with patch("deep_agent.temporal.auth.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            metadata = await auth.temporal_metadata()

        assert metadata == {"authorization": "Bearer jwt-tok"}

    async def test_caches_temporal_token(self, _auth_env):
        auth = TemporalAuthProvider()
        auth._temporal_token = "cached-jwt"
        auth._temporal_expires_at = time.time() + 300

        metadata = await auth.temporal_metadata()
        assert metadata == {"authorization": "Bearer cached-jwt"}


class TestPasswordGrant:
    async def test_posts_correct_data(self, _auth_env):
        auth = TemporalAuthProvider()
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "access_token": "tok",
            "refresh_token": "ref",
            "expires_in": 300,
        }
        mock_resp.raise_for_status = MagicMock()

        with patch("deep_agent.temporal.auth.httpx.AsyncClient") as mock_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_cls.return_value = mock_client

            await auth._agent_token_grant()

        call_args = mock_client.post.call_args
        assert call_args[0][0] == "https://sso.example/token"
        data = call_args[1]["data"]
        assert data["grant_type"] == "password"
        assert data["client_id"] == "test-client"
        assert data["username"] == "sa-user"
        assert auth._agent_token == "tok"
        assert auth._agent_refresh == "ref"


class TestClientCredentialsGrant:
    async def test_client_credentials_when_temporal_username_set(
        self, _auth_env, monkeypatch
    ):
        monkeypatch.setenv("TEMPORAL_AUTH_USERNAME", "aif-keystone-sa")
        monkeypatch.setenv("TEMPORAL_AUTH_PASSWORD", "keystone-secret")
        auth = TemporalAuthProvider()
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"access_token": "jwt", "expires_in": 300}
        mock_resp.raise_for_status = MagicMock()

        with patch("deep_agent.temporal.auth.httpx.AsyncClient") as mock_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_cls.return_value = mock_client

            await auth._temporal_token_grant()

        call_args = mock_client.post.call_args
        data = call_args[1]["data"]
        assert data["grant_type"] == "client_credentials"
        assert data["client_id"] == "aif-keystone-sa"
        assert data["client_secret"] == "keystone-secret"
        assert "username" not in data
        assert auth._temporal_token == "jwt"

    async def test_falls_back_to_sso_client_for_client_credentials(self, _auth_env):
        auth = TemporalAuthProvider()
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"access_token": "jwt", "expires_in": 300}
        mock_resp.raise_for_status = MagicMock()

        with patch("deep_agent.temporal.auth.httpx.AsyncClient") as mock_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_cls.return_value = mock_client

            await auth._temporal_token_grant()

        data = mock_client.post.call_args[1]["data"]
        assert data["grant_type"] == "client_credentials"
        assert data["client_id"] == "test-client"
        assert data["client_secret"] == "test-secret"
        assert "username" not in data
