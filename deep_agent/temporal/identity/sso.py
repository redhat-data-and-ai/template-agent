"""SSO client for SA password logins and token refreshes."""

from __future__ import annotations

from typing import Any

import httpx

from deep_agent.temporal.identity.constants import (
    DEFAULT_SSO_SCOPE,
    DEFAULT_TOKEN_TTL_SECONDS,
    SSO_HTTP_TIMEOUT_SECONDS,
)
from deep_agent.temporal.identity.entities import SACredentials, TokenBundle
from deep_agent.temporal.identity.errors import SALoginFailed


class SSOClient:
    """OIDC token endpoint client. Raises :class:`SALoginFailed` on failure."""

    def __init__(
        self,
        token_url: str,
        client_id: str,
        client_secret: str = "",
        *,
        verify_ssl: bool = True,
    ) -> None:
        """Token endpoint and client credentials."""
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

    async def _grant(self, form: dict[str, str]) -> TokenBundle:
        if not self._token_url or not self._client_id:
            raise SALoginFailed("SSO_ISSUER_URL / SSO_CLIENT_ID not configured")
        form["client_id"] = self._client_id
        if self._client_secret:
            form["client_secret"] = self._client_secret
        try:
            async with httpx.AsyncClient(
                timeout=SSO_HTTP_TIMEOUT_SECONDS, verify=self._verify_ssl
            ) as client:
                resp = await client.post(self._token_url, data=form)
                resp.raise_for_status()
                data: dict[str, Any] = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            # Never include the body: it may echo the password.
            raise SALoginFailed(f"SSO grant failed: {type(exc).__name__}") from None
        if "access_token" not in data:
            raise SALoginFailed("SSO response missing access_token")
        return TokenBundle.from_sso_response(data, DEFAULT_TOKEN_TTL_SECONDS)
