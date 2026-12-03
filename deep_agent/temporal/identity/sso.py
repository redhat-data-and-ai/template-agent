"""SSO client for SA password logins and token refreshes.

The token endpoint comes from, in order: an explicit ``SSO_TOKEN_URL``; OIDC
discovery (``<issuer>/.well-known/openid-configuration``); the Keycloak path
as a last resort. Works with any OIDC provider.
"""

from __future__ import annotations

from typing import Any

import httpx
import structlog

from deep_agent.temporal.identity.constants import (
    DEFAULT_SSO_SCOPE,
    DEFAULT_TOKEN_TTL_SECONDS,
    SSO_DISCOVERY_PATH,
    SSO_HTTP_TIMEOUT_SECONDS,
    SSO_TOKEN_PATH,
)
from deep_agent.temporal.identity.entities import SACredentials, TokenBundle
from deep_agent.temporal.identity.errors import SALoginFailed

logger = structlog.get_logger()


class SSOClient:
    """OIDC token endpoint client. Raises :class:`SALoginFailed` on failure."""

    def __init__(
        self,
        issuer_url: str,
        client_id: str,
        client_secret: str = "",
        *,
        token_url: str = "",
        verify_ssl: bool = True,
    ) -> None:
        """Issuer and client credentials; ``token_url`` skips discovery."""
        self._issuer = issuer_url.rstrip("/")
        self._token_url = token_url
        self._client_id = client_id
        self._client_secret = client_secret
        self._verify_ssl = verify_ssl

    async def login(self, credentials: SACredentials) -> TokenBundle:
        """Password grant for the SA."""
        return await self._grant(
            {
                "grant_type": "password",
                "username": credentials.username,
                "password": credentials.password,
                "scope": DEFAULT_SSO_SCOPE,
            }
        )

    async def refresh(self, refresh_token: str) -> TokenBundle:
        """Refresh grant."""
        return await self._grant(
            {"grant_type": "refresh_token", "refresh_token": refresh_token}
        )

    async def token_endpoint(self) -> str:
        """Resolve the token endpoint once and cache it."""
        if self._token_url:
            return self._token_url
        if not self._issuer:
            raise SALoginFailed("SSO_ISSUER_URL / SSO_CLIENT_ID not configured")
        self._token_url = await self._discover() or f"{self._issuer}{SSO_TOKEN_PATH}"
        return self._token_url

    async def _discover(self) -> str:
        """``token_endpoint`` from OIDC discovery, or "" if unavailable."""
        try:
            async with httpx.AsyncClient(
                timeout=SSO_HTTP_TIMEOUT_SECONDS, verify=self._verify_ssl
            ) as client:
                resp = await client.get(f"{self._issuer}{SSO_DISCOVERY_PATH}")
                resp.raise_for_status()
                endpoint = str(resp.json().get("token_endpoint", ""))
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            logger.warning("sso_discovery_failed", reason=type(exc).__name__)
            return ""
        if not endpoint:
            logger.warning("sso_discovery_failed", reason="no token_endpoint")
        return endpoint

    async def _grant(self, form: dict[str, str]) -> TokenBundle:
        if not self._client_id:
            raise SALoginFailed("SSO_ISSUER_URL / SSO_CLIENT_ID not configured")
        token_url = await self.token_endpoint()
        form["client_id"] = self._client_id
        if self._client_secret:
            form["client_secret"] = self._client_secret
        try:
            async with httpx.AsyncClient(
                timeout=SSO_HTTP_TIMEOUT_SECONDS, verify=self._verify_ssl
            ) as client:
                resp = await client.post(token_url, data=form)
                resp.raise_for_status()
                data: dict[str, Any] = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            # Never include the body: it may echo the password.
            raise SALoginFailed(f"SSO grant failed: {type(exc).__name__}") from None
        if "access_token" not in data:
            raise SALoginFailed("SSO response missing access_token")
        return TokenBundle.from_sso_response(data, DEFAULT_TOKEN_TTL_SECONDS)
