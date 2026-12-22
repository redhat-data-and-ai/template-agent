"""Unified auth provider for Temporal gRPC (JWT) and agent HTTP (Bearer + Refresh)."""

from __future__ import annotations

import asyncio
import os
import time

import httpx
import structlog

from deep_agent.src.audit.emitter import emit_audit_event
from deep_agent.temporal.config import temporal_config

logger = structlog.get_logger()

# Audit event types for Temporal token acquisition. RHITAIF-2076 requires
# success, failure and refresh to be distinguishable for audit compliance.
# Plain strings rather than entries in AuditEventType: that namespace is
# agent-side and this ticket is scoped to the Temporal components.
_TOKEN_ACQUIRED = "temporal_token_acquired"
_TOKEN_REFRESHED = "temporal_token_refreshed"
_TOKEN_FAILED = "temporal_token_failed"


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
        temporal_issuer = os.environ.get("TEMPORAL_AUTH_ISSUER_URL", "") or sso_issuer
        self._temporal_token_url = (
            f"{temporal_issuer}/protocol/openid-connect/token"
            if temporal_issuer
            else ""
        )
        self._temporal_grant_type = os.environ.get(
            "TEMPORAL_AUTH_GRANT_TYPE", "client_credentials"
        )
        self._temporal_username = os.environ.get("TEMPORAL_AUTH_USERNAME", "")
        self._temporal_password = os.environ.get("TEMPORAL_AUTH_PASSWORD", "")
        if (
            self._temporal_username
            and self._temporal_grant_type == "client_credentials"
        ):
            self._temporal_client_id = self._temporal_username
            self._temporal_client_secret = self._temporal_password
        else:
            self._temporal_client_id = os.environ.get("SSO_CLIENT_ID", "")
            self._temporal_client_secret = os.environ.get("SSO_CLIENT_SECRET", "")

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
        # A token already held means this is a renewal, not a first
        # acquisition. RHITAIF-2076 requires the two to be distinguishable.
        is_refresh = bool(self._agent_token)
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

        try:
            async with httpx.AsyncClient(timeout=15, verify=ssl_verify) as client:
                resp = await client.post(self._token_url, data=data)
                resp.raise_for_status()
                token_data = resp.json()
        except Exception as exc:
            # raise_for_status() aborted here with nothing recorded before.
            # Never the response body: it can echo the credentials back.
            self._emit_token_failure(
                grant_type, exc, purpose="agent", client_id=self._client_id
            )
            raise

        self._agent_token = token_data["access_token"]
        self._agent_refresh = token_data.get("refresh_token", "")
        self._agent_expires_at = time.time() + token_data.get("expires_in", 300)
        logger.info(
            "agent_token_acquired",
            grant_type=grant_type,
            expires_in=token_data.get("expires_in", 300),
        )
        emit_audit_event(
            _TOKEN_REFRESHED if is_refresh else _TOKEN_ACQUIRED,
            purpose="agent",
            grant_type=grant_type,
            client_id=self._client_id,
            issuer_url=self._token_url,
            expires_in=token_data.get("expires_in", 300),
            outcome="success",
        )

    async def _temporal_token_grant(self) -> None:
        """Acquire token for Temporal Server using configured grant type."""
        grant_type = self._temporal_grant_type
        is_refresh = bool(self._temporal_token)
        logger.info(
            "temporal_token_acquiring",
            token_url=self._temporal_token_url,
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

        try:
            async with httpx.AsyncClient(timeout=15, verify=ssl_verify) as client:
                resp = await client.post(self._temporal_token_url, data=data)
                resp.raise_for_status()
                token_data = resp.json()
        except Exception as exc:
            self._emit_token_failure(
                grant_type,
                exc,
                purpose="temporal_server",
                client_id=self._temporal_client_id,
            )
            raise

        self._temporal_token = token_data["access_token"]
        self._temporal_expires_at = time.time() + token_data.get("expires_in", 300)
        logger.info(
            "temporal_token_acquired",
            grant_type=grant_type,
            expires_in=token_data.get("expires_in", 300),
        )
        emit_audit_event(
            _TOKEN_REFRESHED if is_refresh else _TOKEN_ACQUIRED,
            purpose="temporal_server",
            grant_type=grant_type,
            client_id=self._temporal_client_id,
            issuer_url=self._temporal_token_url,
            expires_in=token_data.get("expires_in", 300),
            outcome="success",
        )

    def _emit_token_failure(
        self, grant_type: str, exc: Exception, *, purpose: str, client_id: str
    ) -> None:
        """Audit a failed token acquisition.

        Records the HTTP status where there is one, never the response body:
        an auth error body can echo the submitted credentials back.

        ``purpose`` and ``client_id`` are passed in rather than derived from
        ``grant_type``. Both grants are configurable now, so a grant type no
        longer identifies which credential was being acquired.
        """
        status_code = None
        if isinstance(exc, httpx.HTTPStatusError):
            status_code = exc.response.status_code
        logger.warning(
            "temporal_token_failed",
            purpose=purpose,
            grant_type=grant_type,
            status_code=status_code,
            error_type=type(exc).__name__,
        )
        emit_audit_event(
            _TOKEN_FAILED,
            purpose=purpose,
            grant_type=grant_type,
            client_id=client_id,
            issuer_url=self._temporal_token_url
            if purpose == "temporal_server"
            else self._token_url,
            status_code=status_code,
            error_type=type(exc).__name__,
            outcome="failure",
        )
