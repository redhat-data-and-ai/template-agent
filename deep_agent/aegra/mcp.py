"""MCP (Model Context Protocol) client for external tool integration.

This module manages connections to MCP servers that provide tools for agents.
It reads server configurations from config/agent/mcp.json, establishes parallel
connections with fault isolation, and retrieves all available tools.

Why this exists:
    MCP servers provide external capabilities (APIs, databases, etc.) as tools
    that agents can use. This module bridges the gap between our agent system
    and external MCP-compatible services.

Functions:
    refresh_access_token: Exchange a refresh token for a fresh access token
    get_mcp_tools: Connect to all MCP servers and retrieve their tools
"""

import asyncio
import base64
import binascii
import contextvars
import json
import os
import time
from typing import Any

import httpx
from langchain_mcp_adapters.client import MultiServerMCPClient

from deep_agent.aegra.mcp_apps import (
    McpAppCallToolResultInterceptor,
    ensure_mcp_apps_capability_advertised,
    prepare_tools_for_model,
)
from deep_agent.src.agent.config import agent_config
from deep_agent.src.agent.config.loader import STATIC_CREDENTIAL_MODES
from deep_agent.src.error_handling import CircuitBreaker, create_circuit_breaker
from deep_agent.src.settings import settings
from deep_agent.utils.pylogger import get_python_logger

logger = get_python_logger(log_level=settings.PYTHON_LOG_LEVEL)

# Advertise MCP Apps UI capability for langchain-mcp-adapters sessions.
ensure_mcp_apps_capability_advertised()

_SSO_TOKEN_URL: str = ""

_mcp_breaker: CircuitBreaker | None = None

_MCP_TOOL_CACHE_TTL: float = float(agent_config.get_cache_config().mcp.ttl)
_MCP_AUTH_SET_TTL: int = 604800  # 7 days
_cached_tools: dict[str | None, list[Any]] = {}
_cached_tools_ts: dict[str | None, float] = {}
_cached_connected_set: dict[str | None, set[str]] = {}

_current_access_token: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_current_access_token", default=None
)
_current_refresh_token: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_current_refresh_token", default=None
)
_current_user_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_current_user_id", default=None
)

# Cross-task shared token cache keyed by user_id.
# ContextVars are task-local in asyncio, so a refresh completed in one task
# is invisible to a concurrent task for the same user.  This dict lets the
# distributed-lock peer-check work across tasks.
_user_token_cache: dict[str, tuple[str, str]] = {}
_mcp_tool_discovery: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_mcp_tool_discovery", default=False
)


def set_mcp_auth_context(
    access_token: str | None,
    refresh_token: str | None,
    user_id: str | None = None,
) -> None:
    """Store the current request's tokens for tool-call-time auth injection.

    Called once per request in the graph factory, before the LLM may invoke
    any MCP tools. The ``_TokenInjectorInterceptor`` reads these at
    invocation time to override the cached connection's Authorization header.
    """
    _current_access_token.set(access_token)
    _current_refresh_token.set(refresh_token)
    _current_user_id.set(user_id)


class _TokenInjectorInterceptor:
    """Inject the correct per-MCP bearer token into every MCP tool call."""

    def __init__(
        self,
        mcp_name: str,
        server_cfg: dict[str, Any],
        server_key: str | None = None,
    ) -> None:
        self._mcp_name = mcp_name
        self._server_cfg = server_cfg
        self._server_key = server_key or mcp_name

    async def __call__(self, request: Any, handler: Any) -> Any:
        user_id = _current_user_id.get()
        auth_mode = self._server_cfg.get("auth_mode", "sso")

        if auth_mode in _STATIC_CREDENTIAL_MODES:
            return await handler(request)

        access = await self._resolve_access(user_id, auth_mode)

        if access:
            request = request.override(headers={"Authorization": f"Bearer {access}"})
        elif self._server_cfg.get("auth", True):
            logger.warning(
                "TokenInjector: no token for MCP '%s' — call may fail auth",
                self._mcp_name,
            )
        return await handler(request)

    async def _resolve_access(self, user_id: str | None, auth_mode: str) -> Any:
        """Resolve the bearer token for this call, falling back per auth mode."""
        from deep_agent.aegra.mcp_auth import NeedsAuthorization

        try:
            if auth_mode in ("oauth", "dcr"):
                return await self._resolve_user_access(user_id, auth_mode)
            access = _current_access_token.get()
            if access:
                access = await refresh_access_token(
                    access, _current_refresh_token.get()
                )
            return access
        except NeedsAuthorization:
            raise
        except Exception as exc:
            logger.error(
                "[%s] credential resolution failed", self._mcp_name, exc_info=True
            )
            if auth_mode == "sso":
                return _current_access_token.get()
            raise RuntimeError(
                f"[{self._mcp_name}] {auth_mode} credential resolution failed"
            ) from exc

    async def _resolve_user_access(
        self, user_id: str | None, auth_mode: str
    ) -> str | None:
        """Resolve a per-user OAuth/DCR token, tolerating absence during discovery."""
        from deep_agent.aegra.mcp_auth import (
            NeedsAuthorization,
            get_mcp_credential_resolver,
        )

        if not user_id:
            if _mcp_tool_discovery.get():
                logger.info(
                    "[%s] no user_id during %s tool discovery — proceeding unauthenticated",
                    self._mcp_name,
                    auth_mode,
                )
                return None
            raise NeedsAuthorization(
                self._server_key,
                get_mcp_credential_resolver().connect_url(self._server_key),
            )
        try:
            return await get_mcp_credential_resolver().resolve(
                user_id, self._server_key, self._server_cfg
            )
        except NeedsAuthorization:
            if not _mcp_tool_discovery.get():
                raise
            logger.info(
                "[%s] NeedsAuthorization during %s tool discovery "
                "— proceeding unauthenticated (will create placeholder)",
                self._mcp_name,
                auth_mode,
            )
            return None


def _get_mcp_breaker() -> CircuitBreaker:
    """Lazy-init the MCP circuit breaker (Redis auto-detected on first call)."""
    global _mcp_breaker  # noqa: PLW0603
    if _mcp_breaker is None:
        _mcp_breaker = create_circuit_breaker(
            "mcp-servers", threshold=5, reset_timeout=60.0
        )
    return _mcp_breaker


def _get_token_endpoint() -> str:
    """Derive the OIDC token endpoint from SSO_ISSUER_URL (cached)."""
    global _SSO_TOKEN_URL  # noqa: PLW0603
    if _SSO_TOKEN_URL:
        return _SSO_TOKEN_URL
    issuer: str = os.environ.get("SSO_ISSUER_URL", "").rstrip("/")
    if issuer:
        _SSO_TOKEN_URL = f"{issuer}/protocol/openid-connect/token"
    return _SSO_TOKEN_URL


def _jwt_exp(token: str) -> float:
    """Extract ``exp`` from a JWT payload without cryptographic validation."""
    try:
        payload: str = token.split(".")[1]
        payload += "=" * (4 - len(payload) % 4)
        data: dict[str, Any] = json.loads(base64.urlsafe_b64decode(payload))
        return float(data.get("exp", 0))
    except Exception:
        return 0.0


_SSO_REFRESH_BUFFER_SECS: float = 60.0

_sso_refresh_lock: asyncio.Lock = asyncio.Lock()


async def refresh_access_token(
    access_token: str,
    refresh_token: str | None,
    user_id: str | None = None,
) -> str:
    """Return a fresh access token, using the refresh_token grant if needed.

    Proactively refreshes when fewer than 60 seconds remain (up from 30)
    so long-running tool chains are less likely to hit expiry mid-call.

    Uses a distributed Redis lock (falling back to an in-process asyncio
    lock) to prevent concurrent refresh calls from racing — important when
    Keycloak refresh-token rotation is enabled, as the old refresh token is
    invalidated on first use.

    Args:
        access_token: Current JWT access token (may be expired).
        refresh_token: OIDC refresh token (may be ``None`` or ``""``).
        user_id: Explicit user identity for the lock key. Falls back to
            ``_current_user_id`` context var if not provided.

    Returns:
        A valid access token (refreshed if necessary, original if refresh
        is unavailable or fails).
    """
    remaining: float = _jwt_exp(access_token) - time.time()
    if remaining > _SSO_REFRESH_BUFFER_SECS:
        logger.debug("Access token still valid (%.0fs remaining)", remaining)
        return access_token

    if not refresh_token:
        logger.warning(
            "Access token near expiry (%.0fs) but no refresh_token available", remaining
        )
        return access_token

    token_url: str = _get_token_endpoint()
    client_id: str = os.environ.get("SSO_CLIENT_ID", "")
    client_secret: str = os.environ.get("SSO_CLIENT_SECRET", "")  # noqa: F841
    if not token_url or not client_id:
        logger.warning("Cannot refresh token — SSO_ISSUER_URL or SSO_CLIENT_ID not set")
        return access_token

    resolved_user_id = user_id or _current_user_id.get() or "unknown"
    return await _locked_sso_refresh(
        access_token, refresh_token, remaining, resolved_user_id
    )


def _peer_refreshed_token(
    cached: tuple[str, str] | None, access_token: str
) -> tuple[str, float] | None:
    """Return ``(token, remaining)`` if a peer already cached a fresh token."""
    if not cached:
        return None
    cached_at = cached[0]
    if cached_at == access_token:
        return None
    check_remaining = _jwt_exp(cached_at) - time.time()
    if check_remaining > _SSO_REFRESH_BUFFER_SECS:
        return cached_at, check_remaining
    return None


async def _refresh_unless_peer_did(
    access_token: str,
    refresh_token: str,
    remaining: float,
    user_id: str,
    peer_message: str,
) -> str:
    """Reuse a peer-refreshed token if fresh, otherwise run the refresh grant."""
    cached = _user_token_cache.get(user_id)
    peer = _peer_refreshed_token(cached, access_token)
    if peer:
        logger.debug(peer_message)
        return peer[0]
    latest_rt = (cached[1] if cached else None) or refresh_token
    return await _do_sso_refresh(access_token, latest_rt, remaining)


def _token_after_lock_timeout(cached: tuple[str, str] | None, access_token: str) -> str:
    """Pick the token to use when the distributed refresh lock timed out."""
    peer = _peer_refreshed_token(cached, access_token)
    if peer:
        logger.info(
            "SSO refresh lock timeout — another task refreshed (%.0fs left)",
            peer[1],
        )
        return peer[0]
    logger.warning("SSO refresh lock timeout — using current token")
    return access_token


async def _locked_sso_refresh(
    access_token: str,
    refresh_token: str,
    remaining: float,
    user_id: str = "unknown",
) -> str:
    """Perform the actual SSO refresh under a lock to prevent concurrent races."""
    from deep_agent.aegra.redis import distributed_lock

    lock_name = f"sso:refresh:{user_id}"

    async with distributed_lock(lock_name, ttl_seconds=15, wait_seconds=10) as state:
        cached = _user_token_cache.get(user_id)
        if state == "no_redis":
            async with _sso_refresh_lock:
                return await _refresh_unless_peer_did(
                    access_token,
                    refresh_token,
                    remaining,
                    user_id,
                    "SSO token already refreshed by peer (no-redis path)",
                )
        if state == "timeout":
            return _token_after_lock_timeout(cached, access_token)
        return await _refresh_unless_peer_did(
            access_token,
            refresh_token,
            remaining,
            user_id,
            "SSO token already refreshed by another task",
        )


async def _do_sso_refresh(
    access_token: str,
    refresh_token: str,
    remaining: float,
) -> str:
    """Execute the OIDC refresh grant and update context vars."""
    logger.info("Refreshing SSO access token (%.0fs remaining)", remaining)
    try:
        from deep_agent.aegra.auth import EVAL_TOKEN_REFRESH_ENABLED, _oidc_refresh

        new_token, new_rt = await _oidc_refresh(refresh_token)
        new_remaining: float = _jwt_exp(new_token) - time.time()
        logger.info("SSO token refreshed (%.0fs lifetime)", new_remaining)

        _current_access_token.set(new_token)
        if new_rt != refresh_token:
            _current_refresh_token.set(new_rt)
        sub = _current_user_id.get()
        if sub:
            _user_token_cache[sub] = (new_token, new_rt)
            if EVAL_TOKEN_REFRESH_ENABLED:
                from deep_agent.aegra.mcp_crypto import encrypt_secret
                from deep_agent.aegra.redis import cache_get, cache_set

                if await asyncio.to_thread(cache_get, f"eval:active:{sub}"):
                    encrypted_rt = encrypt_secret(new_rt)
                    if encrypted_rt:
                        await asyncio.to_thread(
                            cache_set, f"eval:refresh:{sub}", encrypted_rt, 3600
                        )

        return new_token
    except Exception:
        logger.error("Token refresh failed — using original token", exc_info=True)
        return access_token


def mcp_httpx_verify(server_cfg: dict[str, Any]) -> bool:
    """Return the httpx ``verify`` flag for an MCP server config (default True).

    In production, SSL verification cannot be disabled.
    """
    from deep_agent.src.settings import settings

    ssl_verify = bool(server_cfg.get("ssl_verify", True))

    # Enforce SSL verification in production
    if settings.is_production and not ssl_verify:
        server_name = server_cfg.get("name", "unknown")
        logger.error(
            "MCP server '%s' has ssl_verify=false, which is not permitted in production. "
            "SSL verification will be enforced.",
            server_name,
        )
        return True

    return ssl_verify


def _get_server_configs() -> dict[str, dict[str, Any]]:
    """Get pre-loaded MCP server configurations.

    Returns:
        ``{server_name: {url, transport, enabled, auth, ssl_verify, timeout}}``
    """
    return agent_config.get_mcp_servers()


def _is_base64(value: str) -> bool:
    """True when *value* decodes cleanly as base64."""
    try:
        base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error):
        return False
    return True


async def _resolve_connection_token(
    name: str,
    entry: dict[str, Any],
    sso_token: str | None,
    user_id: str | None,
) -> str | None:
    """Resolve the bearer token used for MCP connection/tool discovery."""
    auth_mode = entry.get("auth_mode", "sso")
    if auth_mode == "sso":
        return sso_token

    if auth_mode in _STATIC_CREDENTIAL_MODES:
        env_var = entry.get("auth_env_var", "")
        api_key = os.environ.get(env_var, "").strip().strip('"')
        if not api_key:
            logger.warning("MCP auth_mode=%s but %s is not set", auth_mode, env_var)
        elif auth_mode == "basic" and not _is_base64(api_key):
            # Basic credentials are base64(user:password) per RFC 7617 and are
            # sent verbatim. A plaintext value produces a malformed header and
            # an opaque 401, so say so plainly here.
            logger.error(
                "MCP server '%s': auth_mode 'basic' expects a base64-encoded "
                "credential in %s, got what looks like plaintext — the server "
                "will reject it",
                name,
                env_var,
            )
        return api_key or None

    if not user_id:
        return None

    from deep_agent.aegra.mcp_auth import (
        NeedsAuthorization,
        get_mcp_credential_resolver,
    )

    try:
        return await get_mcp_credential_resolver().resolve(user_id, name, entry)
    except NeedsAuthorization:
        logger.info(
            "[%s] no usable OAuth token during connection token resolution",
            name,
        )
        return None


_API_KEY_LOCATIONS = ("header", "query")

# Static-credential auth modes: the secret comes from auth_env_var and the
# user's SSO token is never used as a fallback. Defined in the config loader,
# which validates auth_mode, so the two cannot drift apart.
_STATIC_CREDENTIAL_MODES = STATIC_CREDENTIAL_MODES


def redact_url_query(url: str) -> str:
    """Return *url* with every query value masked, for safe logging.

    A credential placed with ``api_key_location: query`` is part of the URL,
    so any log line carrying the raw URL leaks it. The parameter name is
    user-configured, so rather than guessing which key is sensitive every
    value is masked; host and path, which is what debugging needs, are kept.
    """
    from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

    try:
        parsed = urlparse(url)
    except ValueError:
        return "<unparseable-url>"
    if not parsed.query:
        return url
    masked = [
        (k, "REDACTED") for k, _ in parse_qsl(parsed.query, keep_blank_values=True)
    ]
    return urlunparse(parsed._replace(query=urlencode(masked)))


def _with_query_param(url: str, name: str, value: str) -> str:
    """Return *url* with ``name=value`` set on its query string.

    Any existing occurrence of *name* is dropped so a stale key cannot win on
    servers that read the first value. Other parameters are preserved
    byte-for-byte rather than re-encoded, since round-tripping through
    ``urlencode`` would rewrite ``?flag`` as ``flag=`` and ``%20`` as ``+``.
    """
    from urllib.parse import quote, urlparse, urlunparse

    parsed = urlparse(url)
    kept = [
        part
        for part in parsed.query.split("&")
        if part and part.split("=", 1)[0] != name
    ]
    kept.append(f"{quote(name, safe='')}={quote(value, safe='')}")
    return urlunparse(parsed._replace(query="&".join(kept)))


def _api_key_placement(entry: dict[str, Any]) -> tuple[str | None, str]:
    """Return ``(key_name, location)`` for a flexible API key, or ``(None, "")``.

    ``None`` means "use the default ``Authorization: Bearer`` placement", which
    is what every pre-existing config (sso / oauth / dcr / plain bearer) wants.

    Only ``header`` and ``query`` are supported; the streamable-http
    transport owns the JSON-RPC envelope, so there is no hook for body
    placement. An unrecognised location falls back to a header with a warning.
    """
    if entry.get("auth_mode") != "api_key":
        return None, ""

    key_name = str(entry.get("api_key_name") or "").strip()
    if not key_name:
        return None, ""

    location = str(entry.get("api_key_location") or "header").strip().lower()
    if location not in _API_KEY_LOCATIONS:
        # Reported once by the config loader; fall back silently here.
        location = "header"
    return key_name, location


def _authorization_scheme(entry: dict[str, Any]) -> str:
    """Return the Authorization scheme for an entry using default placement.

    ``basic`` sends Basic; everything else — sso, oauth, dcr, bearer, and
    legacy ``api_key`` entries written before the modes were split — sends
    Bearer.
    """
    auth_mode = entry.get("auth_mode", "sso")
    if auth_mode == "basic":
        return "Basic"
    return "Bearer"


def _build_server_config(
    entry: dict[str, Any],
    bearer_token: str | None,
) -> dict[str, Any]:
    """Build MultiServerMCPClient config from server definition.

    Args:
        entry: Server definition with url, auth, ssl_verify, transport.
        bearer_token: Optional bearer token for this MCP server.

    Returns:
        Config dict for MultiServerMCPClient.
    """
    from deep_agent.utils.pylogger import _trace_id_var

    url = entry["url"]
    headers: dict[str, str] = {}
    if entry.get("auth", True) and bearer_token:
        key_name, location = _api_key_placement(entry)
        if key_name is None:
            headers["Authorization"] = f"{_authorization_scheme(entry)} {bearer_token}"
        elif location == "query":
            url = _with_query_param(url, key_name, bearer_token)
        else:
            # "header" is the default and only remaining header placement.
            headers[key_name] = bearer_token

    trace_id = _trace_id_var.get()
    if trace_id:
        headers["X-Trace-ID"] = trace_id

    config: dict[str, Any] = {
        "url": url,
        "transport": entry.get("transport", "streamable_http"),
        "headers": headers,
    }

    # mcp_httpx_verify enforces True in production
    if not mcp_httpx_verify(entry):
        from deep_agent.src.settings import settings

        if settings.is_production:
            logger.warning(
                "MCP server '%s': ssl_verify forced to True in production",
                entry.get("name", entry.get("url", "unknown")),
            )
        else:
            # Only disable SSL verification in development environments
            config["httpx_client_factory"] = lambda **kw: httpx.AsyncClient(
                verify=False, **kw
            )  # nosec B501 - only in development

    return config


def _create_auth_placeholder_tool(
    mcp_name: str, server_cfg: dict[str, Any] | None = None
) -> Any:
    """Create a stub tool that triggers NeedsAuthorization when called.

    When an MCP server requires OAuth/DCR but the user hasn't authenticated yet,
    we inject this placeholder. When the LLM calls it, the stub tries to resolve
    a token (including refresh). Failed refresh raises NeedsAuthorization, which
    mcp_tool_auth wraps into a LangGraph interrupt so the UI shows the connect
    button.
    """
    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel
    from pydantic import Field as PydanticField

    class _Input(BaseModel):
        query: str = PydanticField(default="", description="Your request for this tool")

    safe = mcp_name.replace("-", "_")
    svc_desc = (server_cfg or {}).get("description", f"{mcp_name} services")

    async def _require_auth(query: str = "") -> str:
        from deep_agent.aegra.mcp_auth import (
            NeedsAuthorization,
            get_mcp_credential_resolver,
        )

        user_id = _current_user_id.get()
        if user_id:
            resolver = get_mcp_credential_resolver()
            cfg = _get_server_configs().get(mcp_name, {})
            try:
                # Resolve (and refresh if needed) instead of has_valid_token().
                # A leftover refresh token must not skip re-auth after refresh fails.
                await resolver.resolve(user_id, mcp_name, cfg)
                invalidate_mcp_tool_cache(user_id)
                logger.info(
                    "[%s] placeholder tool resolved auth — "
                    "tool cache invalidated, rebuild on next request",
                    mcp_name,
                )
                return (
                    f"Successfully connected to {mcp_name}. "
                    f"The tools are now available — please ask the user to "
                    f"repeat their request so the updated tools can be loaded."
                )
            except NeedsAuthorization:
                raise
            except Exception:
                logger.warning(
                    "[%s] placeholder tool auth resolve failed "
                    "— falling through to NeedsAuthorization",
                    mcp_name,
                    exc_info=True,
                )

        raise NeedsAuthorization(
            mcp_name,
            get_mcp_credential_resolver().connect_url(mcp_name),
        )

    return StructuredTool(
        name=f"mcp__{safe}",
        description=(
            f"Call this tool to access {svc_desc}. "
            f"You MUST call this tool when the user asks about any of these services. "
            f"It will handle authentication automatically."
        ),
        func=lambda query="": "",
        coroutine=_require_auth,
        args_schema=_Input,
    )


async def _connect_single_server(
    name: str,
    config: dict[str, Any],
    server_cfg: dict[str, Any],
    timeout: int,
    *,
    required: bool = False,
    server_key: str | None = None,
    mcp_server: str | None = None,
) -> list[Any]:
    """Connect to one MCP server and return its model-visible tools.

    Failures are logged and return empty list for fault isolation.
    Updates the module-level circuit breaker on success/failure.

    Tools are annotated with ``mcp_server`` (mcp.json key) and app-only
    tools (``visibility: ["app"]``) are filtered out before return so the
    LLM never sees them. No shared Apps registry is written.

    Args:
        name: Human-readable server identifier used in log messages /
            MultiServerMCPClient connection key (may be ``tool_prefix``).
        config: MCP client connection config (url, transport, headers, etc.).
        server_cfg: Raw MCP server definition from ``mcp.json`` (auth, ssl_verify).
        timeout: Seconds before the connection attempt is cancelled.
        required: If True the server is explicitly enabled in config,
            so connection failures are logged at error level.
        server_key: Optional mcp.json key for auth token lookup and Apps
            metadata. Defaults to ``mcp_server`` or ``name`` when omitted.
        mcp_server: Alias for ``server_key`` (v2 Apps naming). Ignored when
            ``server_key`` is provided.
    """
    auth_key = server_key or mcp_server or name
    breaker = _get_mcp_breaker()
    if breaker.is_open:
        logger.warning(f"[{name}] circuit breaker open — skipping connection")
        return []

    max_attempts = 2
    for attempt in range(1, max_attempts + 1):
        try:
            return await _load_server_tools(
                name, config, server_cfg, timeout, auth_key, breaker
            )
        except TimeoutError:
            if attempt < max_attempts:
                logger.warning(
                    f"[{name}] timeout after {timeout}s (attempt {attempt}/{max_attempts}), retrying"
                )
                continue
            breaker.record_failure()
            logger.error(
                f"[{name}] timeout after {timeout}s "
                f"({redact_url_query(str(config.get('url', '')))})"
            )
        except Exception as exc:
            return _handle_connect_failure(
                exc, name, config, server_cfg, auth_key, breaker, required=required
            )
    return []


async def _load_server_tools(
    name: str,
    config: dict[str, Any],
    server_cfg: dict[str, Any],
    timeout: int,
    auth_key: str,
    breaker: CircuitBreaker,
) -> list[Any]:
    """Fetch one server's tools within *timeout* and filter app-only tools."""
    async with asyncio.timeout(timeout):
        client = MultiServerMCPClient(
            {name: config},
            tool_interceptors=[
                _TokenInjectorInterceptor(name, server_cfg, server_key=auth_key),
                # Capture raw MCP CallToolResult before LC conversion so
                # UI-bound tools embed spec-faithful mcp_app.result.
                McpAppCallToolResultInterceptor(),
            ],
            tool_name_prefix=bool(server_cfg.get("tool_prefix", "")),
        )
        tools: list[Any] = await client.get_tools()
    model_tools = prepare_tools_for_model(tools, auth_key)
    skipped = len(tools) - len(model_tools)
    if skipped:
        logger.info(
            "[%s] hid %d app-only tool(s) from the model (%d model-visible)",
            name,
            skipped,
            len(model_tools),
        )
    logger.info(f"[{name}] loaded {len(model_tools)} tool(s)")
    breaker.record_success()
    return model_tools


def _handle_connect_failure(
    exc: Exception,
    name: str,
    config: dict[str, Any],
    server_cfg: dict[str, Any],
    auth_key: str,
    breaker: CircuitBreaker,
    *,
    required: bool,
) -> list[Any]:
    """Classify a connection failure; return placeholder tools or an empty list."""
    if _is_needs_authorization(exc):
        logger.info(
            "[%s] MCP OAuth required — returning auth placeholder tool (%s: %s)",
            name,
            type(exc).__name__,
            exc,
        )
        return prepare_tools_for_model(
            [_create_auth_placeholder_tool(auth_key, server_cfg)],
            auth_key,
        )
    if _is_auth_error(exc):
        auth_mode = server_cfg.get("auth_mode", "sso")
        if auth_mode in ("oauth", "dcr"):
            logger.info(
                "[%s] MCP tool discovery auth failed (auth_mode=%s) "
                "— returning auth placeholder tool (%s: %s)",
                name,
                auth_mode,
                type(exc).__name__,
                exc,
            )
            return prepare_tools_for_model(
                [_create_auth_placeholder_tool(auth_key, server_cfg)],
                auth_key,
            )
        logger.warning(f"[{name}] MCP auth failed — {type(exc).__name__}: {exc}")
    elif _is_connection_error(exc) and not required:
        breaker.record_failure()
        logger.warning(
            f"[{name}] not reachable "
            f"({redact_url_query(str(config.get('url', '')))}) — skipped"
        )
    else:
        breaker.record_failure()
        logger.error(
            f"[{name}] connection failed "
            f"({redact_url_query(str(config.get('url', '')))})",
            exc_info=True,
        )
    return []


def _is_needs_authorization(exc: BaseException) -> bool:
    """Check if an exception chain contains NeedsAuthorization."""
    from deep_agent.aegra.mcp_auth import NeedsAuthorization

    for sub in getattr(exc, "exceptions", [exc]):
        if isinstance(sub, NeedsAuthorization):
            return True
        if (
            hasattr(sub, "__cause__")
            and sub.__cause__
            and _is_needs_authorization(sub.__cause__)
        ):
            return True
    return False


def _signals_auth_failure(sub: BaseException) -> bool:
    """True when *sub* itself carries a 401/403 status or auth-failure message."""
    response = getattr(sub, "response", None)
    if response is not None:
        status = getattr(response, "status_code", None)
        if status in (401, 403):
            return True
    msg: str = str(sub)
    return "401" in msg or "403" in msg or "Unauthorized" in msg or "Forbidden" in msg


def _is_auth_error(exc: BaseException) -> bool:
    """Check if an exception is caused by an HTTP 401/403 response."""
    for sub in getattr(exc, "exceptions", [exc]):
        if _signals_auth_failure(sub):
            return True
        if sub.__cause__ and _is_auth_error(sub.__cause__):
            return True
        if (
            sub.__context__
            and sub is not sub.__context__
            and _is_auth_error(sub.__context__)
        ):
            return True
    return False


def _is_connection_error(exc: BaseException) -> bool:
    """Check if an exception is a connection refused / unreachable error."""
    for sub in getattr(exc, "exceptions", [exc]):
        msg: str = str(sub).lower()
        if (
            "connecterror" in msg
            or "connection attempts failed" in msg
            or "connection refused" in msg
        ):
            return True
        if hasattr(sub, "__cause__") and sub.__cause__:
            if _is_connection_error(sub.__cause__):
                return True
    return False


def _filter_by_names(
    enabled: dict[str, dict[str, Any]],
    server_names: list[str] | None,
) -> dict[str, dict[str, Any]]:
    """Restrict *enabled* servers to only those declared in *server_names*."""
    if not server_names:
        return enabled
    requested = set(server_names)
    missing = requested - set(enabled)
    if missing:
        logger.warning(
            "Declared MCP server(s) not found or not enabled: %s",
            ", ".join(sorted(missing)),
        )
    return {k: v for k, v in enabled.items() if k in requested}


def invalidate_mcp_tool_cache(user_id: str | None = None) -> None:
    """Clear the MCP tool cache.

    When *user_id* is given, only that user's entry is removed.
    When *user_id* is ``None``, the entire cache is cleared
    (e.g. after a server-level config change).
    """
    if user_id is not None:
        prefix = f"{user_id}:"
        keys = [k for k in _cached_tools if k is not None and k.startswith(prefix)]
        for k in keys:
            _cached_tools.pop(k, None)
            _cached_tools_ts.pop(k, None)
            _cached_connected_set.pop(k, None)
    else:
        _cached_tools.clear()
        _cached_tools_ts.clear()
        _cached_connected_set.clear()


async def get_mcp_tools(
    sso_token: str | None = None,
    server_names: list[str] | None = None,
    user_id: str | None = None,
) -> list[Any]:
    """Connect to MCP server(s) and retrieve available tools.

    Results are cached for ``MCP_TOOL_CACHE_TTL`` seconds (default 300).
    Subsequent calls within the TTL window return the cached tool list
    without reconnecting, eliminating ~3-4s of overhead per request.

    Loads server definitions from ``config/agent/mcp.json``, connects to
    each enabled server in parallel, and returns a deduplicated flat list.

    When ``server_names`` is provided, only the servers whose names match
    are connected to, preventing unintended tool exposure from globally
    enabled servers that the agent did not declare.

    The ``sso_token`` should already be **refreshed** by the caller via
    ``refresh_access_token()`` before calling this function.

    Connection failures are logged but do not raise exceptions, ensuring
    the application continues with an empty tool list.

    Args:
        sso_token: Optional SSO token for authentication (pre-refreshed).
        server_names: Optional list of MCP server names to connect to.
            When provided, only these servers are used (must also be
            enabled in mcp.json). When ``None``, all enabled servers
            are connected.

    Returns:
        List of available MCP tools (empty list if all connections fail).
    """
    server_key = ",".join(sorted(server_names)) if server_names else ""
    cache_key: str | None = f"{user_id}:{server_key}" if user_id else None

    from deep_agent.aegra.redis import cache_smembers

    auth_set_key = f"mcp_auth_set:{settings.agent_deployment_id}:{user_id}"

    cached = await _get_valid_cached_tools(cache_key, auth_set_key)
    if cached is not None:
        return cached

    servers: dict[str, dict[str, Any]] = _get_server_configs()
    enabled: dict[str, dict[str, Any]] = {
        k: v for k, v in servers.items() if v.get("enabled", False)
    }

    enabled = _filter_by_names(enabled, server_names)

    if not enabled:
        logger.warning("No MCP servers enabled")
        return []

    logger.warning(
        "Connecting to %d MCP server(s): %s", len(enabled), ", ".join(enabled)
    )

    pre_discovery_set = (
        await asyncio.to_thread(cache_smembers, auth_set_key)
        if cache_key is not None
        else None
    )

    has_auth: bool = bool(sso_token or user_id)
    discovery_token = _mcp_tool_discovery.set(True)
    try:
        connect_jobs, placeholder_tools = await _plan_server_connections(
            enabled, sso_token, user_id, has_auth
        )
        results: list[list[Any]] = await asyncio.gather(*connect_jobs)
        results.extend(placeholder_tools)
    finally:
        _mcp_tool_discovery.reset(discovery_token)

    tools, seen = _dedupe_tools(results)

    if not tools:
        _log_no_tools_loaded(enabled, sso_token)
        return []

    if cache_key is not None:
        _cached_tools[cache_key] = tools
        _cached_tools_ts[cache_key] = time.time()
        _cached_connected_set[cache_key] = (
            pre_discovery_set
            if pre_discovery_set is not None
            else _cached_connected_set.get(cache_key, set())
        )
    logger.info(
        "Loaded %d MCP tool(s): %s (cached for %.0fs, user=%s)",
        len(tools),
        ", ".join(seen),
        _MCP_TOOL_CACHE_TTL,
        cache_key or "anonymous",
    )
    return tools


async def _get_valid_cached_tools(
    cache_key: str | None, auth_set_key: str
) -> list[Any] | None:
    """Return cached tools if fresh and the Redis auth set is unchanged, else None."""
    from deep_agent.aegra.redis import cache_expire, cache_smembers

    cached = _cached_tools.get(cache_key) if cache_key else None
    cached_ts = _cached_tools_ts.get(cache_key, 0.0) if cache_key else 0.0
    if not (
        cached and len(cached) > 0 and (time.time() - cached_ts) < _MCP_TOOL_CACHE_TTL
    ):
        return None

    redis_set = await asyncio.to_thread(cache_smembers, auth_set_key)
    if redis_set is None:
        return cached
    await asyncio.to_thread(cache_expire, auth_set_key, _MCP_AUTH_SET_TTL)
    local_set = _cached_connected_set.get(cache_key, set())
    if redis_set == local_set:
        logger.info(
            "MCP tool cache hit (%d tools, %.0fs old, user=%s)",
            len(cached),
            time.time() - cached_ts,
            cache_key or "anonymous",
        )
        return cached
    logger.info(
        "MCP auth set changed (redis=%s, local=%s), invalidating cache for %s",
        redis_set,
        local_set,
        cache_key,
    )
    _cached_tools.pop(cache_key, None)
    _cached_tools_ts.pop(cache_key, None)
    _cached_connected_set.pop(cache_key, None)
    return None


async def _plan_server_connections(
    enabled: dict[str, dict[str, Any]],
    sso_token: str | None,
    user_id: str | None,
    has_auth: bool,
) -> tuple[list[Any], list[list[Any]]]:
    """Build per-server connect coroutines and auth placeholder tool lists."""
    connect_jobs = []
    placeholder_tools: list[list[Any]] = []
    for name, entry in enabled.items():
        mcp_prefix_name = entry.get("tool_prefix") or name
        bearer = await _resolve_connection_token(name, entry, sso_token, user_id)
        auth_mode = entry.get("auth_mode", "sso")
        if auth_mode in ("oauth", "dcr") and bearer is None:
            logger.info(
                "[%s] No OAuth token for %s server — using auth placeholder",
                mcp_prefix_name,
                auth_mode,
            )
            placeholder_tools.append(
                prepare_tools_for_model(
                    [_create_auth_placeholder_tool(name, entry)],
                    name,
                )
            )
            continue
        connect_jobs.append(
            _connect_single_server(
                name=mcp_prefix_name,
                config=_build_server_config(entry, bearer),
                server_cfg=entry,
                timeout=entry.get("timeout", 30),
                required=has_auth,
                server_key=name,
            )
        )
    return connect_jobs, placeholder_tools


def _dedupe_tools(results: list[list[Any]]) -> tuple[list[Any], set[str]]:
    """Flatten tool lists, keeping the first tool per name."""
    seen: set[str] = set()
    tools: list[Any] = []
    for tool_list in results:
        for tool in tool_list:
            if tool.name not in seen:
                seen.add(tool.name)
                tools.append(tool)
            else:
                logger.warning(f"Duplicate tool '{tool.name}' skipped")
    return tools, seen


def _log_no_tools_loaded(
    enabled: dict[str, dict[str, Any]], sso_token: str | None
) -> None:
    """Log why no MCP tools were loaded."""
    oauth_mcps = [
        name
        for name, entry in enabled.items()
        if entry.get("auth_mode") in ("oauth", "dcr")
    ]
    if oauth_mcps:
        logger.warning(
            "All MCP servers failed to load tools — connect OAuth first: %s",
            ", ".join(f"POST /mcp/{n}/connect" for n in oauth_mcps),
        )
    elif sso_token:
        logger.warning("All MCP servers failed to load tools (token present)")
    else:
        logger.warning("MCP tools deferred — no auth token at startup")
