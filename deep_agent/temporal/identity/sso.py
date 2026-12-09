"""SSO client for SA password logins and token refreshes.

The token endpoint comes from, in order: an explicit ``SSO_TOKEN_URL``; OIDC
discovery (``<issuer>/.well-known/openid-configuration``); the Keycloak path
as a last resort. Works with any OIDC provider. TLS is always verified.

Only a successful discovery is cached; after a failure the fallback is used
for that call and discovery is tried again on the next one. With an HTTPS
issuer the endpoint must be HTTPS too, so credentials are never sent in
plain text. Plain HTTP works only when the issuer itself is HTTP (local dev).
"""

from __future__ import annotations

from http import HTTPStatus
from typing import Any
from urllib.parse import urlsplit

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
from deep_agent.temporal.identity.errors import SALoginFailed, SSOUnavailable

logger = structlog.get_logger()

_HTTPS = "https"


class SSOClient:
    """OIDC token endpoint client. Raises :class:`SALoginFailed` on failure."""

    def __init__(
        self,
        issuer_url: str,
        client_id: str,
        client_secret: str = "",
        *,
        token_url: str = "",
    ) -> None:
        """Issuer and client credentials; ``token_url`` skips discovery."""
        self._issuer = issuer_url.rstrip("/")
        self._token_url = token_url  # explicit override, or a discovered endpoint
        self._client_id = client_id
        self._client_secret = client_secret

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
        """Resolve the token endpoint; cache it only if discovery succeeded."""
        if self._token_url:
            return self._require_secure(self._token_url)
        if not self._issuer:
            raise SALoginFailed("SSO_ISSUER_URL / SSO_CLIENT_ID not configured")
        discovered = await self._discover()
        if not discovered:
            return self._require_secure(f"{self._issuer}{SSO_TOKEN_PATH}")
        self._token_url = self._require_secure(discovered)
        return self._token_url

    def _require_secure(self, endpoint: str) -> str:
        """Reject a plain HTTP endpoint when the issuer uses HTTPS."""
        issuer_https = urlsplit(self._issuer).scheme == _HTTPS
        if issuer_https and urlsplit(endpoint).scheme != _HTTPS:
            logger.error("sso_token_endpoint_insecure")
            raise SALoginFailed("SSO token endpoint must use HTTPS")
        return endpoint

    async def _discover(self) -> str:
        """``token_endpoint`` from OIDC discovery, or "" if unavailable."""
        try:
            async with httpx.AsyncClient(
                timeout=SSO_HTTP_TIMEOUT_SECONDS, verify=True
            ) as client:
                resp = await client.get(f"{self._issuer}{SSO_DISCOVERY_PATH}")
                resp.raise_for_status()
                endpoint = str(resp.json().get("token_endpoint", ""))
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            if code >= 500:
                raise SSOUnavailable(f"SSO discovery failed: HTTP {code}") from None
            logger.warning("sso_discovery_failed", reason=f"HTTP {code}")
            return ""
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
                timeout=SSO_HTTP_TIMEOUT_SECONDS, verify=True
            ) as client:
                resp = await client.post(token_url, data=form)
                resp.raise_for_status()
                data: dict[str, Any] = resp.json()
        except httpx.HTTPStatusError as exc:
            # Never include the body: it may echo the password.
            code = exc.response.status_code
            if code >= 500 or code == HTTPStatus.TOO_MANY_REQUESTS:
                # SSO down or throttling us: not the credentials, retry later.
                raise SSOUnavailable(f"SSO grant failed: HTTP {code}") from None
            raise SALoginFailed(f"SSO grant failed: HTTP {code}") from None
        except (httpx.HTTPError, ValueError) as exc:
            # Network error, timeout or unreadable response: SSO's side.
            raise SSOUnavailable(f"SSO grant failed: {type(exc).__name__}") from None
        if "access_token" not in data:
            raise SALoginFailed("SSO response missing access_token")
        try:
            return TokenBundle.from_sso_response(data, DEFAULT_TOKEN_TTL_SECONDS)
        except (TypeError, ValueError, KeyError) as exc:
            raise SSOUnavailable(
                f"SSO response malformed: {type(exc).__name__}"
            ) from None
