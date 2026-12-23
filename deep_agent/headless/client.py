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
from urllib.parse import quote

import httpx
import jwt

from deep_agent.headless import refresh_store
from deep_agent.utils.pylogger import get_python_logger

logger = get_python_logger()

_REFRESH_BEFORE_EXPIRY_S = 60
_DEFAULT_TIMEOUT_S = 30.0
_KEY_LOOKUP_ERRORS = (jwt.PyJWKClientConnectionError, RuntimeError)


class TokenSource(Protocol):
    """Supplies auth headers for loopback calls."""

    async def headers(self) -> dict[str, str]:
        """Return headers carrying a currently valid token."""
        ...


class NoAuthToken(TokenSource):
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
        self._original_refresh = refresh_token
        self._subject: str | None = None
        self._expires_at = 0.0
        self._pending_refresh = False
        self._lock = asyncio.Lock()

    @staticmethod
    async def _claims(token: str, *, verify_expiry: bool = True) -> dict[str, Any]:
        from deep_agent.aegra.auth import _decode_token

        try:
            return await asyncio.to_thread(
                _decode_token, token, verify_expiry=verify_expiry
            )
        except _KEY_LOOKUP_ERRORS:
            raise
        except jwt.PyJWTError:
            return {}

    async def headers(self) -> dict[str, str]:
        """Return the caller's token, refreshing it when close to expiry.

        Raises:
            LoopbackError: 401 for a rejected refresh or 503 when signing keys
                are unavailable and there is no usable access token.
        """
        async with self._lock:
            if self._refresh:
                try:
                    await self._refresh_if_needed()
                except _KEY_LOOKUP_ERRORS:
                    logger.warning("headless_caller_token_key_lookup_failed")
                    if self._expires_at <= time.time():
                        raise LoopbackError(
                            503, "token signing keys unavailable"
                        ) from None
            return self._current_headers()

    def _current_headers(self) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self._access}"}
        if self._refresh and not self._pending_refresh:
            headers["X-User-Refresh-Token"] = self._refresh
        return headers

    async def recover_pending(self) -> dict[str, str] | None:
        """Recover an expired request only when its own exchange is on record."""
        if not self._access or not self._original_refresh:
            return None
        async with self._lock:
            try:
                await self._read_original_claims()
                if self._subject and await self._refresh_tokens(recover_only=True):
                    return self._current_headers()
            except _KEY_LOOKUP_ERRORS:
                raise LoopbackError(503, "token signing keys unavailable") from None
        return None

    async def _read_original_claims(self) -> None:
        if self._subject is None:
            claims = await self._claims(self._access, verify_expiry=False)
            self._subject = str(claims.get("sub") or "")
            self._expires_at = float(claims.get("exp") or 0)

    async def _refresh_if_needed(self) -> None:
        await self._read_original_claims()
        if self._expires_at - time.time() < _REFRESH_BEFORE_EXPIRY_S:
            await self._refresh_tokens()

    async def _refresh_tokens(self, *, recover_only: bool = False) -> bool:
        """Refresh under the same per-user lock and cache as the MCP SSO refresh.

        With refresh-token rotation a refresh token works once, so this and
        the MCP refresh inside the agent run (``aegra.mcp``) must not both
        spend it. Both take the ``sso:refresh:<sub>`` lock and share
        ``_user_token_cache``: whoever refreshes first stores the new pair,
        and the other adopts it instead of refreshing again.
        """
        from deep_agent.aegra import mcp
        from deep_agent.aegra.redis import distributed_lock

        subject = self._subject
        if not subject:
            logger.warning("headless_caller_token_no_subject")
            raise LoopbackError(401, "cannot refresh a token with no subject")
        async with distributed_lock(
            f"sso:refresh:{subject}", ttl_seconds=15, wait_seconds=10
        ) as state:
            if state == "no_redis":
                async with mcp._sso_refresh_lock:
                    return await self._refresh_locked(
                        subject, recover_only=recover_only, shared=False
                    )
            if state == "held":
                return await self._refresh_locked(
                    subject, recover_only=recover_only, shared=True
                )
            if recover_only:
                raise LoopbackError(503, "token refresh is still in progress")
            if await self._adopt_cached(subject):
                return True
            logger.warning("headless_caller_token_refresh_lock_timeout")
            return False

    async def _adopt_cached(self, subject: str) -> bool:
        """Use a fresher token pair another refresher already stored."""
        from deep_agent.aegra.mcp import _user_token_cache

        cached = _user_token_cache.get(subject)
        if not cached or cached[0] == self._access:
            return False
        claims = await self._claims(cached[0])
        fresh = float(claims.get("exp") or 0) - time.time() > _REFRESH_BEFORE_EXPIRY_S
        if not fresh or claims.get("sub") != subject:
            return False
        self._access, self._refresh = cached
        self._expires_at = float(claims["exp"])
        self._pending_refresh = False
        logger.info("headless_caller_token_adopted")
        return True

    async def _refresh_locked(
        self, subject: str, *, recover_only: bool, shared: bool
    ) -> bool:
        from deep_agent.aegra.mcp import _user_token_cache

        # An authenticated caller can reuse a fresher verified token from MCP.
        # An expired caller must prove it has a matching session entry first.
        if not recover_only and await self._adopt_cached(subject):
            return True
        key = refresh_store.session_key(subject, self._original_refresh)
        pending = await refresh_store.load(key, shared=shared)
        if pending is None:
            if recover_only:
                return False
            cached = _user_token_cache.get(subject)
            # The cache holds the newest refresh token if MCP rotated it.
            refresh_token = (cached[1] if cached else "") or self._refresh
            pending = await self._exchange_refresh(refresh_token)
            if pending is None:
                return False
            await refresh_store.save(key, pending, shared=shared)
        # The exchange may already have spent the old refresh token. Keep the
        # response private until verification succeeds or definitively fails.
        self._pending_refresh = True
        access, refresh = pending
        expires_at = await self._verified_refresh_expiry(
            pending, subject, key, shared=shared
        )
        if expires_at <= time.time():
            # Recover with the rotated refresh token if key lookup was down
            # long enough for its access token to expire.
            renewed = await self._exchange_refresh(refresh)
            if renewed is None:
                raise LoopbackError(503, "could not renew expired access token")
            await refresh_store.save(key, renewed, shared=shared)
            access, refresh = renewed
            expires_at = await self._verified_refresh_expiry(
                renewed, subject, key, shared=shared
            )
            if expires_at <= time.time():
                raise LoopbackError(503, "renewed access token has expired")

        await refresh_store.discard(key, (access, refresh), shared=shared)
        self._pending_refresh = False
        _user_token_cache[subject] = (access, refresh)
        self._access, self._refresh = access, refresh
        self._expires_at = expires_at
        logger.info("headless_caller_token_refreshed")
        return True

    async def _verified_refresh_expiry(
        self, pair: tuple[str, str], subject: str, key: str, *, shared: bool
    ) -> int:
        claims = await self._claims(pair[0], verify_expiry=False)
        if claims.get("sub") != subject:
            await refresh_store.discard(key, pair, shared=shared)
            logger.warning("headless_caller_token_subject_mismatch")
            raise LoopbackError(401, "refreshed token belongs to a different user")
        try:
            return int(claims["exp"])
        except (KeyError, TypeError, ValueError, OverflowError):
            await refresh_store.discard(key, pair, shared=shared)
            raise LoopbackError(401, "refreshed token has an invalid expiry") from None

    @staticmethod
    async def _exchange_refresh(refresh: str) -> tuple[str, str] | None:
        from deep_agent.aegra.auth import _oidc_refresh

        try:
            return await _oidc_refresh(refresh)
        except (httpx.HTTPError, ValueError, KeyError):
            logger.warning("headless_caller_token_refresh_failed")
            return None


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


def check_path_segment(value: str) -> str:
    """Return ``value`` if it is safe as one URL path segment, else raise.

    Percent-encoding alone is not enough: ASGI servers decode ``%2F`` before
    routing, and httpx drops ``.``/``..`` segments, so either could reach
    another route.

    Raises:
        ValueError: ``value`` is empty, ``.``/``..``, or contains ``/``.
    """
    if not value or value in {".", ".."} or "/" in value:
        raise ValueError("must be a non-empty ID without '/' and not '.' or '..'")
    return value


def _thread_path(thread_id: str, *rest: str) -> str:
    """Build a ``/threads/<id>/...`` path from validated, encoded segments.

    Each segment is checked with :func:`check_path_segment` and then
    percent-encoded for the remaining reserved characters (``?``, ``#``, ...).
    """
    segments = (thread_id, *rest)
    return "/".join(
        ["/threads", *(quote(check_path_segment(seg), safe="") for seg in segments)]
    )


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
        # trust_env=False: never route loopback calls (which carry the
        # caller's tokens) through HTTP_PROXY/ALL_PROXY or read .netrc.
        self._http = httpx.AsyncClient(timeout=timeout, trust_env=False)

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

    async def create_thread(
        self, metadata: dict[str, Any], *, thread_id: str | None = None
    ) -> dict[str, Any]:
        """Create a thread with ``metadata``.

        With ``thread_id`` the call is idempotent: if the caller already owns
        a thread with that ID, it is returned instead of a 409.
        """
        body: dict[str, Any] = {"metadata": metadata}
        if thread_id:
            body.update(thread_id=thread_id, if_exists="do_nothing")
        result: dict[str, Any] = await self._request("POST", "/threads", json=body)
        return result

    async def get_thread(self, thread_id: str) -> dict[str, Any]:
        """Return a thread (404 when it doesn't exist or isn't the caller's)."""
        result: dict[str, Any] = await self._request("GET", _thread_path(thread_id))
        return result

    async def patch_thread_metadata(
        self, thread_id: str, metadata: dict[str, Any]
    ) -> None:
        """Merge ``metadata`` into a thread's metadata."""
        await self._request(
            "PATCH", _thread_path(thread_id), json={"metadata": metadata}
        )

    async def start_run(self, thread_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Start a background run on a thread."""
        result: dict[str, Any] = await self._request(
            "POST", _thread_path(thread_id, "runs"), json=body
        )
        return result

    async def get_run(self, thread_id: str, run_id: str) -> dict[str, Any]:
        """Return one run."""
        result: dict[str, Any] = await self._request(
            "GET", _thread_path(thread_id, "runs", run_id)
        )
        return result

    async def latest_run(self, thread_id: str) -> dict[str, Any] | None:
        """Return the newest run on a thread, or None."""
        runs = await self._request(
            "GET", _thread_path(thread_id, "runs"), params={"limit": 1}
        )
        return runs[0] if isinstance(runs, list) and runs else None

    async def get_state(self, thread_id: str) -> dict[str, Any]:
        """Return the thread's current state (values, tasks, interrupts)."""
        result: dict[str, Any] = await self._request(
            "GET", _thread_path(thread_id, "state")
        )
        return result

    async def cancel_run(self, thread_id: str, run_id: str) -> bool:
        """Cancel a run; best-effort. Return whether the agent accepted it."""
        try:
            await self._request(
                "POST", _thread_path(thread_id, "runs", run_id, "cancel")
            )
        except (LoopbackError, httpx.HTTPError):
            logger.warning("headless_cancel_failed", run_id=run_id)
            return False
        return True

    async def stream_run(self, thread_id: str, run_id: str) -> AsyncIterator[bytes]:
        """Yield the raw SSE bytes of a run until it ends."""
        headers = {"Accept": "text/event-stream", **await self._tokens.headers()}
        async with self._http.stream(
            "GET",
            self._base + _thread_path(thread_id, "runs", run_id, "stream"),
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
