"""Unified auth provider for Temporal gRPC (JWT) and agent HTTP (Bearer + Refresh)."""

from __future__ import annotations

import asyncio
import os
import time

import httpx
import structlog

from deep_agent.temporal.config import temporal_config

logger = structlog.get_logger()


class TemporalAuthProvider:
    """Single auth wrapper for all Temporal connections.

    - temporal_metadata(): JWT for Temporal Server gRPC
    - agent_headers(): Bearer + Refresh for agent HTTP calls
    """

    def __init__(self) -> None:
        """Load auth settings from environment variables."""
        self._agent_auth_enabled = os.environ.get(
            "AGENT_AUTH_ENABLED", "false"
        ).lower() in ("true", "1")
        self._agent_grant_type = os.environ.get("AGENT_AUTH_GRANT_TYPE", "password")
        sso_issuer = os.environ.get("SSO_ISSUER_URL", "")
        self._token_url = os.environ.get(
            "SSO_TOKEN_URL",
            f"{sso_issuer}/protocol/openid-connect/token" if sso_issuer else "",
        )
        self._client_id = os.environ.get("SSO_CLIENT_ID", "")
        self._client_secret = os.environ.get("SSO_CLIENT_SECRET", "")
        self._username = os.environ.get("AGENT_AUTH_USERNAME", "")
        self._password = os.environ.get("AGENT_AUTH_PASSWORD", "")
        self._scope = os.environ.get(
            "AGENT_AUTH_SCOPE", "openid email profile session:role-any"
        )

        self._temporal_auth_enabled = os.environ.get(
            "TEMPORAL_AUTH_ENABLED", "false"
        ).lower() in ("true", "1")
        self._temporal_grant_type = os.environ.get(
            "TEMPORAL_AUTH_GRANT_TYPE", "client_credentials"
        )
        self._temporal_client_id = os.environ.get("SSO_CLIENT_ID", "")
        self._temporal_client_secret = os.environ.get("SSO_CLIENT_SECRET", "")
        self._temporal_username = os.environ.get("TEMPORAL_AUTH_USERNAME", "")
        self._temporal_password = os.environ.get("TEMPORAL_AUTH_PASSWORD", "")

        self._agent_token: str = ""
        self._agent_refresh: str = ""
        self._agent_expires_at: float = 0

        self._temporal_token: str = ""
        self._temporal_expires_at: float = 0

        self._lock = asyncio.Lock()

    @property
    def enabled(self) -> bool:
        """True when AGENT_AUTH_ENABLED=true."""
        return self._agent_auth_enabled

    async def agent_headers(self) -> dict[str, str]:
        """Bearer + Refresh headers for agent HTTP calls."""
        if not self.enabled:
            return {"Content-Type": "application/json"}

        async with self._lock:
            if time.time() > self._agent_expires_at - 60:
                await self._agent_token_grant()

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._agent_token}",
        }
        if self._agent_refresh:
            headers["X-User-Refresh-Token"] = self._agent_refresh
        return headers

    @property
    def temporal_auth_enabled(self) -> bool:
        """True when TEMPORAL_AUTH_ENABLED=true."""
        return self._temporal_auth_enabled

    async def temporal_metadata(self) -> dict[str, str]:
        """JWT metadata for Temporal Server gRPC calls."""
        if not self.temporal_auth_enabled:
            return {}
        async with self._lock:
            if time.time() > self._temporal_expires_at - 60:
                await self._temporal_token_grant()
        return {"authorization": f"Bearer {self._temporal_token}"}

    async def _agent_token_grant(self) -> None:
        """Acquire token for agent HTTP calls using configured grant type."""
        grant_type = self._agent_grant_type
        logger.info(
            "agent_token_acquiring",
            token_url=self._token_url,
            grant_type=grant_type,
        )
        ssl_verify = temporal_config.ssl_verify

        data: dict[str, str] = {
            "grant_type": grant_type,
            "client_id": self._client_id,
            "client_secret": self._client_secret,
        }
        if grant_type == "password":
            data["username"] = self._username
            data["password"] = self._password
            data["scope"] = self._scope

        async with httpx.AsyncClient(timeout=15, verify=ssl_verify) as client:
            resp = await client.post(self._token_url, data=data)
            resp.raise_for_status()
            token_data = resp.json()

        self._agent_token = token_data["access_token"]
        self._agent_refresh = token_data.get("refresh_token", "")
        self._agent_expires_at = time.time() + token_data.get("expires_in", 300)
        logger.info(
            "agent_token_acquired",
            grant_type=grant_type,
            expires_in=token_data.get("expires_in", 300),
        )

    async def _temporal_token_grant(self) -> None:
        """Acquire token for Temporal Server using configured grant type."""
        grant_type = self._temporal_grant_type
        logger.info(
            "temporal_token_acquiring",
            token_url=self._token_url,
            grant_type=grant_type,
        )
        ssl_verify = temporal_config.ssl_verify

        data: dict[str, str] = {
            "grant_type": grant_type,
            "client_id": self._temporal_client_id,
            "client_secret": self._temporal_client_secret,
        }
        if grant_type == "password":
            data["username"] = self._temporal_username
            data["password"] = self._temporal_password
            data["scope"] = self._scope

        async with httpx.AsyncClient(timeout=15, verify=ssl_verify) as client:
            resp = await client.post(self._token_url, data=data)
            resp.raise_for_status()
            token_data = resp.json()

        self._temporal_token = token_data["access_token"]
        self._temporal_expires_at = time.time() + token_data.get("expires_in", 300)
        logger.info(
            "temporal_token_acquired",
            grant_type=grant_type,
            expires_in=token_data.get("expires_in", 300),
        )
