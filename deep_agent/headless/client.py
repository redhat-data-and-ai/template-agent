"""Loopback client for the agent's own LangGraph API, plus token sources.

Headless runs always call the agent on ``127.0.0.1`` (same pod). They never
build URLs from the incoming request, so internal calls never leave the pod
through the public route.

Every call carries a real Keycloak token so the agent authenticates it exactly
as it does chat (JWT validation, LDAP role) and can pass it on to MCP servers
using ``auth_mode: sso``. Token sources refresh the token before it expires so
long runs keep working.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Protocol

import httpx
import jwt

from deep_agent.utils.pylogger import get_python_logger

logger = get_python_logger()

_REFRESH_BEFORE_EXPIRY_S = 60
_DEFAULT_TIMEOUT_S = 30.0


class TokenSource(Protocol):
    """Supplies auth headers for loopback calls."""

    async def headers(self) -> dict[str, str]:
        """Return headers carrying a currently valid token."""
        ...


class NoAuthToken:
    """Token source for local development (``ENABLE_AUTH=false``)."""

    async def headers(self) -> dict[str, str]:
        """Return no auth headers."""
        return {}


class CallerToken:
    """The external caller's token, refreshed with their refresh token.

    Refresh goes to the agent's own configured issuer (``SSO_ISSUER_URL``),
    never to an issuer taken from the token, so a crafted token cannot point
    the refresh at another host.

    A refreshed token must belong to the same user (``sub``) as the original
    access token, which is the identity the request was authenticated and
    consent-checked as. A refresh token for anyone else is rejected.
    """

    def __init__(self, access_token: str, refresh_token: str = "") -> None:
        """Store the caller's tokens and the user they belong to."""
        self._access = access_token
        self._refresh = refresh_token
        self._subject = str(self._claims(access_token).get("sub") or "")
        self._lock = asyncio.Lock()

    @staticmethod
    def _claims(token: str) -> dict[str, Any]:
        try:
            claims: dict[str, Any] = jwt.decode(
                token, options={"verify_signature": False}
            )
            return claims
        except jwt.PyJWTError:
            return {}

    async def headers(self) -> dict[str, str]:
        """Return the caller's token, refreshing it when close to expiry.

        Raises:
            LoopbackError: 401 when the refreshed token is for another user.
        """
        async with self._lock:
            expires_at = float(self._claims(self._access).get("exp") or 0)
            if self._refresh and expires_at - time.time() < _REFRESH_BEFORE_EXPIRY_S:
                await self._refresh_tokens()
        headers = {"Authorization": f"Bearer {self._access}"}
        if self._refresh:
            headers["X-User-Refresh-Token"] = self._refresh
        return headers

    async def _refresh_tokens(self) -> None:
        from deep_agent.aegra.auth import _oidc_refresh

        try:
            access, refresh = await _oidc_refresh(self._refresh)
        except httpx.HTTPError:
            logger.warning("headless_caller_token_refresh_failed")
            return
        subject = str(self._claims(access).get("sub") or "")
        if not self._subject or subject != self._subject:
            logger.warning("headless_caller_token_subject_mismatch")
            raise LoopbackError(401, "refreshed token belongs to a different user")
        self._access, self._refresh = access, refresh
        logger.info("headless_caller_token_refreshed")


class CallableToken:
    """Adapts an async header factory (e.g. the Temporal service account)."""

    def __init__(self, factory: Callable[[], Awaitable[dict[str, str]]]) -> None:
        """Store the header factory."""
        self._factory = factory

    async def headers(self) -> dict[str, str]:
        """Return headers from the factory, keeping only auth headers."""
        raw = await self._factory()
        return {
            key: value
            for key, value in raw.items()
            if key.lower() in ("authorization", "x-user-refresh-token")
        }


class LoopbackError(Exception):
    """A loopback call returned a non-success status."""

    def __init__(self, status_code: int, detail: str) -> None:
        """Store the HTTP status and a short detail string."""
        super().__init__(f"HTTP {status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail


def loopback_base_url() -> str:
    """Return the agent's own API base URL on the loopback interface."""
    from deep_agent.src.settings import settings

    return f"http://127.0.0.1:{settings.AGENT_PORT}"


class LoopbackClient:
    """Thin async client for the agent's LangGraph API on ``127.0.0.1``."""

    def __init__(
        self,
        tokens: TokenSource,
        *,
        base_url: str | None = None,
        timeout: float = _DEFAULT_TIMEOUT_S,
    ) -> None:
        """Create the client; call :meth:`aclose` when done."""
        self._tokens = tokens
        self._base = (base_url or loopback_base_url()).rstrip("/")
        self._http = httpx.AsyncClient(timeout=timeout)

    async def aclose(self) -> None:
        """Close the underlying HTTP client."""
        await self._http.aclose()

    async def __aenter__(self) -> LoopbackClient:
        """Return self for ``async with``."""
        return self

    async def __aexit__(self, *_exc: object) -> None:
        """Close on exit."""
        await self.aclose()

    async def _request(
        self, method: str, path: str, *, json: Any = None, params: Any = None
    ) -> Any:
        headers = {"Content-Type": "application/json", **await self._tokens.headers()}
        resp = await self._http.request(
            method, f"{self._base}{path}", json=json, params=params, headers=headers
        )
        if resp.status_code >= 400:
            raise LoopbackError(resp.status_code, _short_detail(resp))
        if not resp.content:
            return None
        return resp.json()

    async def create_thread(self, metadata: dict[str, Any]) -> dict[str, Any]:
        """Create a thread with ``metadata``."""
        result: dict[str, Any] = await self._request(
            "POST", "/threads", json={"metadata": metadata}
        )
        return result

    async def get_thread(self, thread_id: str) -> dict[str, Any]:
        """Return a thread (404 when it doesn't exist or isn't the caller's)."""
        result: dict[str, Any] = await self._request("GET", f"/threads/{thread_id}")
        return result

    async def patch_thread_metadata(
        self, thread_id: str, metadata: dict[str, Any]
    ) -> None:
        """Merge ``metadata`` into a thread's metadata."""
        await self._request(
            "PATCH", f"/threads/{thread_id}", json={"metadata": metadata}
        )

    async def start_run(self, thread_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Start a background run on a thread."""
        result: dict[str, Any] = await self._request(
            "POST", f"/threads/{thread_id}/runs", json=body
        )
        return result

    async def get_run(self, thread_id: str, run_id: str) -> dict[str, Any]:
        """Return one run."""
        result: dict[str, Any] = await self._request(
            "GET", f"/threads/{thread_id}/runs/{run_id}"
        )
        return result

    async def latest_run(self, thread_id: str) -> dict[str, Any] | None:
        """Return the newest run on a thread, or None."""
        runs = await self._request(
            "GET", f"/threads/{thread_id}/runs", params={"limit": 1}
        )
        return runs[0] if isinstance(runs, list) and runs else None

    async def get_state(self, thread_id: str) -> dict[str, Any]:
        """Return the thread's current state (values, tasks, interrupts)."""
        result: dict[str, Any] = await self._request(
            "GET", f"/threads/{thread_id}/state"
        )
        return result

    async def cancel_run(self, thread_id: str, run_id: str) -> None:
        """Cancel a run; best-effort."""
        try:
            await self._request("POST", f"/threads/{thread_id}/runs/{run_id}/cancel")
        except (LoopbackError, httpx.HTTPError):
            logger.warning("headless_cancel_failed", run_id=run_id)

    async def stream_run(self, thread_id: str, run_id: str) -> AsyncIterator[bytes]:
        """Yield the raw SSE bytes of a run until it ends."""
        headers = {"Accept": "text/event-stream", **await self._tokens.headers()}
        async with self._http.stream(
            "GET",
            f"{self._base}/threads/{thread_id}/runs/{run_id}/stream",
            headers=headers,
            timeout=None,
        ) as resp:
            if resp.status_code >= 400:
                await resp.aread()
                raise LoopbackError(resp.status_code, _short_detail(resp))
            async for chunk in resp.aiter_bytes():
                yield chunk


def _short_detail(resp: httpx.Response) -> str:
    """Return a short error detail that never echoes request headers."""
    try:
        body = resp.json()
    except ValueError:
        return str(resp.text)[:200]
    if isinstance(body, dict):
        return str(body.get("detail") or body.get("message") or body)[:200]
    return str(body)[:200]
