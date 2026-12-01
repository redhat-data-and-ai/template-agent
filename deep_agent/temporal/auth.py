"""Unified auth provider for Temporal gRPC (JWT) and Gateway HTTP (Bearer + Refresh)."""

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
        self._token_url = os.environ.get(
            "AIF_AUTH_TOKEN_URL",
            os.environ.get("AIF_TOKEN_URL", ""),
        )
        self._gw_client_id = os.environ.get(
            "AIF_AUTH_GW_CLIENT_ID",
            os.environ.get("AIF_CLIENT_ID", ""),
        )
        self._gw_client_secret = os.environ.get(
            "AIF_AUTH_GW_CLIENT_SECRET",
            os.environ.get("AIF_CLIENT_SECRET", ""),
        )
        self._gw_username = os.environ.get(
            "AIF_AUTH_GW_USERNAME",
            os.environ.get("AIF_USERNAME", ""),
        )
        self._gw_password = os.environ.get(
            "AIF_AUTH_GW_PASSWORD",
            os.environ.get("AIF_PASSWORD", ""),
        )
        self._gw_scope = os.environ.get(
            "AIF_AUTH_GW_SCOPE", "openid email profile session:role-any"
        )
        self._temporal_client_id = os.environ.get("AIF_AUTH_TEMPORAL_CLIENT_ID", "")
        self._temporal_client_secret = os.environ.get(
            "AIF_AUTH_TEMPORAL_CLIENT_SECRET", ""
        )

        self._gw_token: str = ""
        self._gw_refresh: str = ""
        self._gw_expires_at: float = 0

        self._temporal_token: str = ""
        self._temporal_expires_at: float = 0

        self._lock = asyncio.Lock()

    @property
    def enabled(self) -> bool:
        """True when auth credentials are configured."""
        return bool(self._token_url and self._gw_client_id)

    async def agent_headers(self) -> dict[str, str]:
        """Bearer + Refresh headers for agent HTTP calls.

        Acquires SA token from Keycloak. The agent uses these for
        downstream SSO passthrough (MCP auth, external APIs).
        Refreshes token if within 60s of expiry. Thread-safe.
        """
        if not self.enabled:
            return {"Content-Type": "application/json"}

        async with self._lock:
            if time.time() > self._gw_expires_at - 60:
                await self._password_grant()

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._gw_token}",
        }
        if self._gw_refresh:
            headers["X-User-Refresh-Token"] = self._gw_refresh
        return headers

    @property
    def temporal_auth_enabled(self) -> bool:
        """True when Temporal Server auth is configured with dedicated credentials.

        Requires AIF_AUTH_TEMPORAL_CLIENT_ID and AIF_AUTH_TEMPORAL_CLIENT_SECRET
        to be set to values DIFFERENT from the GW credentials.
        """
        if not self._temporal_client_id or not self._temporal_client_secret:
            return False
        if (
            self._temporal_client_id == self._gw_client_id
            and self._temporal_client_secret == self._gw_client_secret
        ):
            return False
        return True

    async def temporal_metadata(self) -> dict[str, str]:
        """JWT metadata for Temporal Server gRPC calls.

        Refreshes token if within 60s of expiry.
        Returns empty dict when Temporal auth is not configured (dev server).
        """
        if not self.temporal_auth_enabled:
            return {}
        async with self._lock:
            if time.time() > self._temporal_expires_at - 60:
                await self._client_credentials_grant()
        return {"authorization": f"Bearer {self._temporal_token}"}

    async def _password_grant(self) -> None:
        logger.info("temporal_gw_token_acquiring", token_url=self._token_url)
        ssl_verify = temporal_config.ssl_verify
        async with httpx.AsyncClient(timeout=15, verify=ssl_verify) as client:
            resp = await client.post(
                self._token_url,
                data={
                    "grant_type": "password",
                    "client_id": self._gw_client_id,
                    "client_secret": self._gw_client_secret,
                    "username": self._gw_username,
                    "password": self._gw_password,
                    "scope": self._gw_scope,
                },
            )
            resp.raise_for_status()
            data = resp.json()

        self._gw_token = data["access_token"]
        self._gw_refresh = data.get("refresh_token", "")
        self._gw_expires_at = time.time() + data.get("expires_in", 300)
        logger.info(
            "temporal_gw_token_acquired",
            expires_in=data.get("expires_in", 300),
        )

    async def _client_credentials_grant(self) -> None:
        logger.info("temporal_jwt_acquiring", token_url=self._token_url)
        ssl_verify = temporal_config.ssl_verify
        async with httpx.AsyncClient(timeout=15, verify=ssl_verify) as client:
            resp = await client.post(
                self._token_url,
                data={
                    "grant_type": "client_credentials",
                    "client_id": self._temporal_client_id,
                    "client_secret": self._temporal_client_secret,
                },
            )
            resp.raise_for_status()
            data = resp.json()

        self._temporal_token = data["access_token"]
        self._temporal_expires_at = time.time() + data.get("expires_in", 300)
        logger.info("temporal_jwt_acquired", expires_in=data.get("expires_in", 300))
