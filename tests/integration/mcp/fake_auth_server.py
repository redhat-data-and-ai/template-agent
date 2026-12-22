"""A fake OAuth 2.0 / RFC 7591 authorization server for integration tests.

One server covers all three MCP auth modes, because they differ in *which*
endpoints are hit, not in the server:

==========  ======================================================
Mode        Endpoints exercised
==========  ======================================================
``sso``     ``/token`` (OIDC refresh only)
``dcr``     ``/register`` → ``/authorize`` → ``/token``
``oauth``   ``/authorize`` → ``/token`` (client pre-registered)
==========  ======================================================

Request shapes are taken from the agent, not from the spec:

* registration body: ``deep_agent/aegra/mcp_oauth_handlers.py:88-95``
  (note: no ``software_statement`` is ever sent)
* code exchange: ``mcp_oauth_handlers.py:265-273`` (form-encoded, with
  ``code_verifier``; a JSON body of ``{"ok": false}`` is also treated as a
  failure by the caller)
* refresh grant: ``mcp_auth.py:381-382``
* client-credentials grant: ``mcp_auth.py:198-206``

There is deliberately **no** ``/revoke`` endpoint: the agent has no RFC 7009
token-revocation path, so one would be dead code. Revocation is exercised
instead through ``DELETE /mcp/{name}/disconnect`` and through the MCP server
rejecting a stale token.
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import socket
import threading
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qs, urlencode

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse
from starlette.routing import Route


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _s256(verifier: str) -> str:
    """RFC 7636 S256 challenge for *verifier*."""
    digest = hashlib.sha256(verifier.encode()).digest()
    return base64.urlsafe_b64encode(digest).decode().rstrip("=")


@dataclass
class _AuthCode:
    code: str
    client_id: str
    redirect_uri: str
    code_challenge: str | None
    scope: str


@dataclass
class _IssuedToken:
    access_token: str
    refresh_token: str | None
    scope: str
    expires_at: float
    uses: int = 0


@dataclass
class _Failures:
    """Knobs that make the server misbehave in specific, named ways."""

    reject_registration: bool = False
    registration_status: int = 400
    registration_omits_client_id: bool = False
    reject_refresh: bool = False
    omit_scope_in_response: bool = False
    expire_after_n_uses: int | None = None
    stall_seconds: float = 0.0
    token_error_ok_false: bool = False


class _ThreadedServer(uvicorn.Server):
    def install_signal_handlers(self) -> None:
        return


class FakeAuthServer:
    """OAuth 2.0 + DCR authorization server on a real ephemeral port.

    Usage::

        with FakeAuthServer() as auth:
            auth.failures.reject_registration = True
            ...
    """

    def __init__(self) -> None:
        self.port = _free_port()
        self.failures = _Failures()
        self.registered_clients: dict[str, dict[str, Any]] = {}
        # client_id -> secret. DCR clients land here on registration; a static
        # client is added with ``register_static_client``. A client with a
        # known secret must present it, as a real confidential client would.
        self._client_secrets: dict[str, str] = {}
        self.registration_requests: list[dict[str, Any]] = []
        self.token_requests: list[dict[str, str]] = []
        self.authorize_requests: list[dict[str, str]] = []
        self.default_scope = "openid email profile"
        self._codes: dict[str, _AuthCode] = {}
        self._tokens: dict[str, _IssuedToken] = {}
        self._refresh_index: dict[str, str] = {}
        self._server: _ThreadedServer | None = None
        self._thread: threading.Thread | None = None

    # ---- endpoint URLs for mcp.json -------------------------------------

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def issuer_url(self) -> str:
        """Use as ``SSO_ISSUER_URL``; the agent appends the OIDC token path."""
        return self.base_url

    @property
    def registration_endpoint(self) -> str:
        return f"{self.base_url}/register"

    @property
    def authorization_endpoint(self) -> str:
        return f"{self.base_url}/authorize"

    @property
    def token_endpoint(self) -> str:
        return f"{self.base_url}/token"

    def oauth_config(self, scopes: list[str] | None = None) -> dict[str, Any]:
        """The ``oauth`` block to drop into a test's ``mcp.json``."""
        cfg: dict[str, Any] = {
            "authorization_endpoint": self.authorization_endpoint,
            "token_endpoint": self.token_endpoint,
            "registration_endpoint": self.registration_endpoint,
        }
        if scopes:
            cfg["scopes"] = scopes
        return cfg

    # ---- assertions ------------------------------------------------------

    def is_live(self, access_token: str) -> bool:
        """True when *access_token* was issued here and has not expired."""
        issued = self._tokens.get(access_token)
        return issued is not None and issued.expires_at > time.time()

    def force_expire(self, access_token: str) -> None:
        """Expire an already-issued token, to drive the refresh path."""
        if access_token in self._tokens:
            self._tokens[access_token].expires_at = time.time() - 1

    def grant_scopes_for(self, access_token: str) -> set[str]:
        issued = self._tokens.get(access_token)
        return set(issued.scope.split()) if issued else set()

    def register_static_client(self, client_id: str, client_secret: str) -> None:
        """Pre-register a confidential client, as ``oauth`` mode config does."""
        self._client_secrets[client_id] = client_secret

    def issue_refresh_token(self) -> str:
        """Mint a refresh token the server will honour, for SSO fixtures.

        SSO tests never run the authorize leg, so they have no refresh token
        the server issued. Unknown tokens are rejected, so seed one here.
        """
        payload = json.loads(self._issue(scope=self.default_scope).body)
        return payload["refresh_token"]

    def reset(self) -> None:
        self.registration_requests.clear()
        self.token_requests.clear()
        self.authorize_requests.clear()

    # ---- handlers --------------------------------------------------------

    async def _register(self, request: Request) -> JSONResponse:
        """RFC 7591 dynamic client registration."""
        body = await request.json()
        self.registration_requests.append(body)

        if self.failures.stall_seconds:
            time.sleep(self.failures.stall_seconds)

        if self.failures.reject_registration:
            return JSONResponse(
                {"error": "invalid_client_metadata"},
                status_code=self.failures.registration_status,
            )

        client_id = f"dcr-client-{secrets.token_hex(6)}"
        client_secret = f"dcr-secret-{secrets.token_hex(8)}"
        record = {
            "client_id": client_id,
            "client_secret": client_secret,
            "client_name": body.get("client_name"),
            "redirect_uris": body.get("redirect_uris", []),
            "grant_types": body.get("grant_types", []),
            "scope": body.get("scope", self.default_scope),
        }
        self.registered_clients[client_id] = record
        self._client_secrets[client_id] = client_secret

        if self.failures.registration_omits_client_id:
            # Exercises the "DCR response missing client_id" 502 branch.
            return JSONResponse({"client_secret": client_secret}, status_code=201)

        return JSONResponse(record, status_code=201)

    async def _authorize(self, request: Request) -> RedirectResponse:
        """Issue an authorization code and redirect back to the agent."""
        params = dict(request.query_params)
        self.authorize_requests.append(params)

        code = f"code-{secrets.token_hex(8)}"
        self._codes[code] = _AuthCode(
            code=code,
            client_id=params.get("client_id", ""),
            redirect_uri=params.get("redirect_uri", ""),
            code_challenge=params.get("code_challenge"),
            scope=params.get("scope", self.default_scope),
        )
        query = urlencode({"code": code, "state": params.get("state", "")})
        return RedirectResponse(
            f"{params.get('redirect_uri', '')}?{query}", status_code=302
        )

    async def _token(self, request: Request) -> JSONResponse:
        """Handle authorization_code, refresh_token and client_credentials."""
        raw = (await request.body()).decode()
        form = {k: v[0] for k, v in parse_qs(raw).items()}
        self.token_requests.append(form)

        if self.failures.stall_seconds:
            time.sleep(self.failures.stall_seconds)

        if self.failures.token_error_ok_false:
            # The callback treats a JSON body of {"ok": false} as a failure
            # even on HTTP 200 (mcp_oauth_handlers.py:278).
            return JSONResponse({"ok": False, "error": "consent_required"})

        grant = form.get("grant_type")
        if grant == "authorization_code":
            return self._grant_authorization_code(form)
        if grant == "refresh_token":
            return self._grant_refresh(form)
        if grant == "client_credentials":
            return self._grant_client_credentials(form)
        return JSONResponse({"error": "unsupported_grant_type"}, status_code=400)

    def _grant_authorization_code(self, form: dict[str, str]) -> JSONResponse:
        record = self._codes.pop(form.get("code", ""), None)
        if record is None:
            return JSONResponse({"error": "invalid_grant"}, status_code=400)

        # RFC 6749 4.1.3: the code is bound to the client and redirect_uri it
        # was issued for.
        if form.get("client_id") != record.client_id:
            return JSONResponse({"error": "invalid_grant"}, status_code=400)
        if form.get("redirect_uri") != record.redirect_uri:
            return JSONResponse({"error": "invalid_grant"}, status_code=400)
        if not self._client_authenticates(form):
            return JSONResponse({"error": "invalid_client"}, status_code=401)

        # PKCE: the agent always sends code_verifier.
        verifier = form.get("code_verifier")
        if record.code_challenge:
            if not verifier or _s256(verifier) != record.code_challenge:
                return JSONResponse({"error": "invalid_grant"}, status_code=400)

        return self._issue(scope=record.scope)

    def _grant_refresh(self, form: dict[str, str]) -> JSONResponse:
        if self.failures.reject_refresh:
            return JSONResponse({"error": "invalid_grant"}, status_code=400)
        if not self._client_authenticates(form):
            return JSONResponse({"error": "invalid_client"}, status_code=401)
        old_access = self._refresh_index.get(form.get("refresh_token", ""))
        if old_access is None:
            return JSONResponse({"error": "invalid_grant"}, status_code=400)
        return self._issue(scope=self._tokens[old_access].scope)

    def _client_authenticates(self, form: dict[str, str]) -> bool:
        """True when the client is public/unknown, or its secret matches."""
        expected = self._client_secrets.get(form.get("client_id", ""))
        return expected is None or form.get("client_secret") == expected

    def _grant_client_credentials(self, form: dict[str, str]) -> JSONResponse:
        return self._issue(
            scope=form.get("scope", self.default_scope), with_refresh=False
        )

    def _issue(self, *, scope: str, with_refresh: bool = True) -> JSONResponse:
        access = f"at-{secrets.token_hex(10)}"
        refresh = f"rt-{secrets.token_hex(10)}" if with_refresh else None
        expires_in = 3600
        self._tokens[access] = _IssuedToken(
            access_token=access,
            refresh_token=refresh,
            scope=scope,
            expires_at=time.time() + expires_in,
        )
        if refresh:
            self._refresh_index[refresh] = access

        payload: dict[str, Any] = {
            "access_token": access,
            "token_type": "Bearer",
            "expires_in": expires_in,
        }
        if refresh:
            payload["refresh_token"] = refresh
        if not self.failures.omit_scope_in_response:
            payload["scope"] = scope
        # Omitting scope exercises RFC 6749 §5.1: the client must assume the
        # requested scope was granted. See
        # cursor-wiki/references/rfc6749-scope-validation-fix.md
        return JSONResponse(payload)

    # ---- lifecycle -------------------------------------------------------

    def _build_app(self) -> Starlette:
        return Starlette(
            routes=[
                Route("/register", self._register, methods=["POST"]),
                Route("/authorize", self._authorize, methods=["GET"]),
                Route("/token", self._token, methods=["POST"]),
                # The SSO refresh path does not use /token. `_get_token_endpoint`
                # (mcp.py:185-193) builds its URL as
                # `{SSO_ISSUER_URL}/protocol/openid-connect/token`, so pointing
                # SSO_ISSUER_URL at this server only works if that exact path
                # exists. Same handler: the grant body is identical.
                Route(
                    "/protocol/openid-connect/token",
                    self._token,
                    methods=["POST"],
                ),
            ]
        )

    def start(self, timeout: float = 20.0) -> FakeAuthServer:
        config = uvicorn.Config(
            self._build_app(),
            host="127.0.0.1",
            port=self.port,
            log_level="error",
            # See fake_mcp_server.py: uvicorn otherwise waits forever for an
            # in-flight request during shutdown.
            timeout_graceful_shutdown=1,
        )
        self._server = _ThreadedServer(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()

        deadline = time.time() + timeout
        while not self._server.started and time.time() < deadline:
            time.sleep(0.02)
        if not self._server.started:
            raise RuntimeError(f"fake auth server did not start within {timeout}s")
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=10)

    def __enter__(self) -> FakeAuthServer:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()
