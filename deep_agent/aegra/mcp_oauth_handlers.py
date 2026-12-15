"""OAuth connect/callback/status handlers for per-MCP DCR and oauth flows."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import html
import json
import secrets
from typing import Any
from urllib.parse import urlencode

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse

from deep_agent.aegra.mcp import mcp_httpx_verify
from deep_agent.aegra.mcp_auth import (
    get_mcp_credential_resolver,
    resolve_oauth_client_secret,
)
from deep_agent.aegra.mcp_oauth_scopes import (
    parse_token_scopes,
    requested_scopes,
    validate_granted_scopes,
)
from deep_agent.aegra.mcp_token_store import McpTokenStore
from deep_agent.aegra.redis import cache_get, cache_sadd, cache_set, cache_srem
from deep_agent.src.agent.config import agent_config
from deep_agent.src.settings import settings
from deep_agent.utils.pylogger import get_python_logger

_MCP_AUTH_SET_TTL: int = 604800  # 7 days

logger = get_python_logger()

_OAUTH_STATE_TTL_SECONDS = 300


def _callback_redirect_uri(request: Request) -> str:
    """Reconstruct the OAuth callback URL using the canonical public base URL.

    Behind a reverse proxy (e.g. MCP ingress with nginx rewrite-target),
    request.url.path is the rewritten pod-local path, not the original
    public path.  Use AGENT_PUBLIC_BASE_URL so the URI matches what was
    registered during DCR / authorization.
    """
    return settings.oauth_callback_url


def _pkce_pair() -> tuple[str, str]:
    """Generate a PKCE code verifier and S256 challenge pair."""
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode()).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return verifier, challenge


def _get_mcp_server_config(mcp_name: str) -> dict[str, Any]:
    """Return the enabled MCP server config or raise 404."""
    servers = agent_config.get_mcp_servers()
    cfg = servers.get(mcp_name)
    if not isinstance(cfg, dict) or not cfg.get("enabled", False):
        raise HTTPException(
            status_code=404, detail=f"MCP server '{mcp_name}' not found"
        )
    return cfg


async def _register_dcr_client(
    agent_name: str,
    mcp_name: str,
    oauth_cfg: dict[str, Any],
    server_cfg: dict[str, Any],
) -> tuple[str, str | None]:
    """Perform Dynamic Client Registration and persist the client credentials."""
    registration_endpoint = oauth_cfg.get("registration_endpoint")
    if not registration_endpoint:
        raise HTTPException(
            status_code=400,
            detail=f"MCP '{mcp_name}' is missing oauth.registration_endpoint",
        )

    scopes = requested_scopes(oauth_cfg)
    redirect_uri = settings.oauth_callback_url

    body = {
        "client_name": f"{agent_name}-{mcp_name}",
        "redirect_uris": [redirect_uri],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
    }
    if scopes:
        body["scope"] = " ".join(scopes)

    async with httpx.AsyncClient(verify=mcp_httpx_verify(server_cfg)) as client:
        resp = await client.post(registration_endpoint, json=body, timeout=30)
        if not resp.is_success:
            logger.error(
                "DCR registration failed for '%s' (agent '%s'): %s %s",
                mcp_name,
                agent_name,
                resp.status_code,
                resp.text,
            )
            raise HTTPException(
                status_code=502,
                detail=f"MCP client registration failed: {resp.text}",
            )
        data = resp.json()

    client_id = data.get("client_id")
    if not client_id:
        raise HTTPException(status_code=502, detail="DCR response missing client_id")

    client_secret = data.get("client_secret")
    store = McpTokenStore(settings.database_uri)
    await store.upsert_client(
        agent_name=agent_name,
        mcp_name=mcp_name,
        client_id=client_id,
        client_secret=client_secret,
        registration_data=data,
    )
    return client_id, client_secret


async def handle_mcp_connect(
    user_id: str, mcp_name: str, *, caller_origin: str | None = None
) -> dict[str, str]:
    """Start the OAuth authorization flow for *mcp_name*."""
    server_cfg = _get_mcp_server_config(mcp_name)
    _require_interactive_oauth(mcp_name, server_cfg)
    auth_mode = server_cfg.get("auth_mode", "sso")
    oauth_cfg = server_cfg.get("oauth") or {}

    for field in ("authorization_endpoint", "token_endpoint"):
        if not oauth_cfg.get(field):
            raise HTTPException(
                status_code=400,
                detail=f"MCP '{mcp_name}' missing oauth.{field}",
            )

    redirect_uri = settings.oauth_callback_url
    current_agent_name = settings.agent_deployment_id

    store = McpTokenStore(settings.database_uri)
    if auth_mode == "dcr":
        client = await store.get_client(current_agent_name, mcp_name)
        if client is None:
            await _register_dcr_client(
                current_agent_name, mcp_name, oauth_cfg, server_cfg
            )
            client = await store.get_client(current_agent_name, mcp_name)
        client_id = client.client_id if client else None
    else:
        client_id = oauth_cfg.get("client_id")

    if not client_id:
        raise HTTPException(
            status_code=400, detail=f"No OAuth client_id for '{mcp_name}'"
        )

    scopes = requested_scopes(oauth_cfg)

    code_verifier, code_challenge = _pkce_pair()
    state = secrets.token_urlsafe(32)

    state_data_dict: dict[str, str] = {
        "user_id": user_id,
        "mcp_name": mcp_name,
        "code_verifier": code_verifier,
    }
    if caller_origin and caller_origin == settings.resolved_ui_origin:
        state_data_dict["caller_origin"] = caller_origin
    state_payload = json.dumps(state_data_dict)
    if not cache_set(
        f"mcp_oauth_state:{state}", state_payload, _OAUTH_STATE_TTL_SECONDS
    ):
        raise HTTPException(status_code=503, detail="OAuth state storage unavailable")

    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    if scopes:
        params["scope"] = " ".join(scopes)
    authorize_url = f"{oauth_cfg['authorization_endpoint']}?{urlencode(params)}"
    return {"authorize_url": authorize_url}


async def handle_mcp_oauth_callback(
    code: str | None,
    state: str | None,
    request: Request,
    error: str | None = None,
    error_description: str | None = None,
) -> HTMLResponse:
    """Exchange authorization code and persist tokens, then notify the opener.

    ``error`` and ``error_description`` are the RFC 6749 §4.1.2.1 failure
    response. The authorization server sends them *instead of* ``code`` when
    the user declines consent or the request is rejected. Handling them
    separately matters: without it a cancelled consent is indistinguishable
    from a malformed request, and the user is told "Missing code or state
    parameter", which describes nothing they did.
    """
    if error:
        # Distinguish the user's own choice from a server-side refusal, since
        # only one of them is worth retrying.
        cancelled = error in {"access_denied", "consent_required", "login_required"}
        detail = (error_description or "").strip()
        message = (
            "Authorization was cancelled. You can close this window and try "
            "again when you are ready."
            if cancelled
            else "Authorization failed. Please close this window and try again."
        )
        # `error_description` is supplied by whoever controls the redirect and
        # this route is unauthenticated, so it is NEVER put on the page. It is
        # escaped (`html.escape` in `_callback_html`) so it was not XSS, but a
        # reflected sentence is a phishing surface on a trusted internal
        # hostname: a probe rendered "Your Red Hat session has expired. Call IT
        # support on +1-555-0100". The BFF re-serves this body verbatim, so it
        # would also appear on the UI's own origin.
        #
        # It is still logged, where operators need it and users cannot see it.
        logger.info(
            "OAuth callback returned an error response: error=%s description=%s",
            error,
            detail or "(none)",
        )
        # 400 either way: no token was issued. The page text is what changes.
        return HTMLResponse(_callback_html(error=message), status_code=400)

    if not code or not state:
        return HTMLResponse(
            _callback_html(error="Missing code or state parameter"),
            status_code=400,
        )

    raw = cache_get(f"mcp_oauth_state:{state}")
    if not raw:
        return HTMLResponse(
            _callback_html(error="OAuth state expired or invalid"),
            status_code=400,
        )

    try:
        state_data = json.loads(raw)
        user_id = state_data["user_id"]
        mcp_name = state_data["mcp_name"]
        code_verifier = state_data["code_verifier"]
        caller_origin = state_data.get("caller_origin")
    except (json.JSONDecodeError, KeyError):
        return HTMLResponse(
            _callback_html(error="Corrupt OAuth state"),
            status_code=400,
        )

    server_cfg = _get_mcp_server_config(mcp_name)
    oauth_cfg = server_cfg.get("oauth") or {}
    token_endpoint = oauth_cfg.get("token_endpoint")
    redirect_uri = settings.oauth_callback_url
    if not token_endpoint:
        return HTMLResponse(
            _callback_html(error="MCP OAuth is not configured"),
            status_code=500,
        )

    callback_uri = _callback_redirect_uri(request)
    if callback_uri != redirect_uri:
        logger.warning(
            "OAuth callback redirect_uri mismatch for '%s': expected %r, got %r",
            mcp_name,
            redirect_uri,
            callback_uri,
        )
        return HTMLResponse(
            _callback_html(error="OAuth redirect URI mismatch"),
            status_code=400,
        )

    store = McpTokenStore(settings.database_uri)
    auth_mode = server_cfg.get("auth_mode", "sso")
    current_agent_name = settings.agent_deployment_id
    if auth_mode == "oauth":
        client_id = oauth_cfg.get("client_id")
        client_secret = resolve_oauth_client_secret(oauth_cfg, mcp_name)
    else:
        client = await store.get_client(current_agent_name, mcp_name)
        client_id = client.client_id if client else None
        client_secret = client.client_secret if client else None

    if not client_id:
        return HTMLResponse(
            _callback_html(error="OAuth client not registered"),
            status_code=400,
        )

    data: dict[str, str] = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": redirect_uri,
        "client_id": client_id,
        "code_verifier": code_verifier,
    }
    if client_secret:
        data["client_secret"] = client_secret

    try:
        async with httpx.AsyncClient(verify=mcp_httpx_verify(server_cfg)) as client:
            resp = await client.post(token_endpoint, data=data, timeout=30)
            resp.raise_for_status()
            body: dict[str, Any] = resp.json()
            if body.get("ok") is False:
                error_msg = body.get("error", "unknown error")
                logger.error(
                    "OAuth token exchange failed for '%s': %s",
                    mcp_name,
                    error_msg,
                )
                return HTMLResponse(
                    _callback_html(error=f"Authentication failed: {error_msg}"),
                    status_code=502,
                )
    except Exception:
        logger.error("OAuth token exchange failed for '%s'", mcp_name, exc_info=True)
        return HTMLResponse(
            _callback_html(error="Authentication failed. Please try again."),
            status_code=502,
        )

    access_token = body.get("access_token")
    if not access_token:
        authed_user = body.get("authed_user")
        if isinstance(authed_user, dict):
            access_token = authed_user.get("access_token")
    if not access_token:
        logger.error(
            "Token response missing access_token for '%s': keys=%s",
            mcp_name,
            list(body.keys()),
        )
        return HTMLResponse(
            _callback_html(error="Token response missing access_token"),
            status_code=502,
        )

    expires_at = McpTokenStore.expires_at_from_token_response(body)
    requested_scope_list = requested_scopes(oauth_cfg)
    scopes = validate_granted_scopes(
        parse_token_scopes(body),
        requested_scope_list,
        mcp_name,
    )
    if scopes is None and requested_scope_list:
        return HTMLResponse(
            _callback_html(
                error="Authentication failed. Required permissions were not granted."
            ),
            status_code=502,
        )

    await store.upsert_token(
        agent_name=current_agent_name,
        user_id=user_id,
        mcp_name=mcp_name,
        access_token=access_token,
        refresh_token=body.get("refresh_token"),
        expires_at=expires_at,
        scopes=scopes,
    )
    await asyncio.to_thread(
        cache_sadd,
        f"mcp_auth_set:{current_agent_name}:{user_id}",
        mcp_name,
        ttl_seconds=_MCP_AUTH_SET_TTL,
    )
    get_mcp_credential_resolver().invalidate_cache(user_id, mcp_name)
    from deep_agent.aegra.mcp import invalidate_mcp_tool_cache

    invalidate_mcp_tool_cache(user_id=user_id)
    try:
        from deep_agent.aegra.graph import invalidate_graph_cache

        invalidate_graph_cache()
    except Exception:
        logger.warning(
            "Graph cache invalidation failed in OAuth callback", exc_info=True
        )

    opener_origin = caller_origin or settings.resolved_ui_origin
    return HTMLResponse(_callback_html(mcp_name=mcp_name, opener_origin=opener_origin))


def _interactive_oauth_servers() -> list[tuple[str, dict[str, Any]]]:
    """Enabled OAuth/DCR servers that require a user authorization-code flow."""
    servers = agent_config.get_mcp_servers()
    allowed_auth_modes = {"oauth", "dcr"} if settings.MCP_DCR_ENABLED else {"oauth"}
    result: list[tuple[str, dict[str, Any]]] = []
    for name, cfg in sorted(servers.items()):
        if not isinstance(cfg, dict) or not cfg.get("enabled"):
            continue
        if cfg.get("auth_mode") not in allowed_auth_modes:
            continue
        if (cfg.get("oauth") or {}).get("grant_type") == "client_credentials":
            continue
        result.append((name, cfg))
    return result


def _require_interactive_oauth(mcp_name: str, server_cfg: dict[str, Any]) -> None:
    """Reject MCP servers that cannot be user-connected or disconnected."""
    auth_mode = server_cfg.get("auth_mode", "sso")
    if auth_mode not in ("oauth", "dcr"):
        raise HTTPException(
            status_code=400,
            detail=f"MCP '{mcp_name}' does not use OAuth/DCR authentication",
        )
    if (server_cfg.get("oauth") or {}).get("grant_type") == "client_credentials":
        raise HTTPException(
            status_code=400,
            detail=(
                f"MCP '{mcp_name}' uses client_credentials grant — "
                "manual authorization is not required"
            ),
        )


async def handle_mcp_reregister(mcp_name: str) -> dict[str, Any]:
    """Re-register DCR client credentials with current config URLs.

    Call this when any DCR-related URL changes (authorization_endpoint,
    token_endpoint, registration_endpoint, server url, or redirect_uri)
    so that stale client_id/client_secret are replaced.

    Uses upsert semantics — the new registration atomically replaces the
    stored record only after a successful response from the authorization
    server, so existing credentials remain intact on failure.
    """
    server_cfg = _get_mcp_server_config(mcp_name)
    auth_mode = server_cfg.get("auth_mode", "sso")
    if auth_mode != "dcr":
        raise HTTPException(
            status_code=400,
            detail=f"MCP '{mcp_name}' is not using DCR authentication",
        )

    oauth_cfg = server_cfg.get("oauth") or {}
    current_agent_name = settings.agent_deployment_id

    client_id, _ = await _register_dcr_client(
        current_agent_name, mcp_name, oauth_cfg, server_cfg
    )
    logger.info(
        "DCR re-registration for '%s' (agent '%s'): new client_id=%s",
        mcp_name,
        current_agent_name,
        client_id,
    )

    return {"mcp_name": mcp_name, "re_registered": True, "client_id": client_id}


async def handle_mcp_status(user_id: str, mcp_name: str) -> dict[str, Any]:
    """Return whether the user has a usable token for *mcp_name*."""
    server_cfg = _get_mcp_server_config(mcp_name)
    resolver = get_mcp_credential_resolver()
    connected = await resolver.has_valid_token(user_id, mcp_name, server_cfg)
    return {"mcp_name": mcp_name, "connected": connected}


async def handle_mcp_connections(user_id: str) -> dict[str, Any]:
    """Return OAuth/DCR MCP connection status for the current user."""
    resolver = get_mcp_credential_resolver()
    connections: list[dict[str, Any]] = []
    for mcp_name, server_cfg in _interactive_oauth_servers():
        description = server_cfg.get("description")
        display_name = server_cfg.get("display_name")
        connected = await resolver.has_valid_token(user_id, mcp_name, server_cfg)
        connections.append(
            {
                "mcp_name": mcp_name,
                "auth_mode": server_cfg.get("auth_mode"),
                "description": description if isinstance(description, str) else "",
                "display_name": display_name if isinstance(display_name, str) else "",
                "connected": connected,
            }
        )
    return {"connections": connections}


async def handle_mcp_disconnect(user_id: str, mcp_name: str) -> dict[str, Any]:
    """Clear stored OAuth tokens for *mcp_name* for the current user."""
    server_cfg = _get_mcp_server_config(mcp_name)
    if server_cfg.get("auth_mode") == "dcr" and not settings.MCP_DCR_ENABLED:
        raise HTTPException(status_code=403, detail="DCR is disabled")
    _require_interactive_oauth(mcp_name, server_cfg)

    store = McpTokenStore(settings.database_uri)
    await store.delete_token(settings.agent_deployment_id, user_id, mcp_name)
    await asyncio.to_thread(
        cache_srem,
        f"mcp_auth_set:{settings.agent_deployment_id}:{user_id}",
        mcp_name,
    )
    get_mcp_credential_resolver().invalidate_cache(user_id, mcp_name)
    from deep_agent.aegra.mcp import invalidate_mcp_tool_cache

    invalidate_mcp_tool_cache(user_id=user_id)
    try:
        from deep_agent.aegra.graph import invalidate_graph_cache

        invalidate_graph_cache()
    except Exception:
        logger.debug("Graph cache invalidation skipped", exc_info=True)
    return {"mcp_name": mcp_name, "connected": False}


def _callback_html(
    mcp_name: str | None = None,
    error: str | None = None,
    opener_origin: str | None = None,
) -> str:
    """Return the HTML page shown after OAuth callback completes."""
    if error:
        safe_error = html.escape(error)
        return f"""<!DOCTYPE html>
<html><head><title>MCP OAuth Error</title></head>
<body><p>{safe_error}</p></body></html>"""

    safe_name = json.dumps(mcp_name)
    if opener_origin:
        target_origin = json.dumps(opener_origin)
        post_message_script = (
            f"if (window.opener) {{"
            f" window.opener.postMessage("
            f"{{ type: 'mcp_oauth_done', mcp_name: {safe_name} }}, {target_origin});"
            f" }}"
        )
    else:
        logger.warning(
            "No UI_ORIGIN configured — skipping postMessage for MCP '%s'",
            mcp_name,
        )
        post_message_script = ""
    return f"""<!DOCTYPE html>
<html><head><title>MCP Connected</title></head>
<body>
<p>Connected. You can close this window.</p>
<script>
  {post_message_script}
  window.close();
</script>
</body></html>"""
