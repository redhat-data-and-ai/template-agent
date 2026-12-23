"""AC3 — token lifecycle for **each** flow, not just OAuth.

The acceptance criterion says "initial auth, token refresh, session expiry
validated for each flow". Before this module only the OAuth branch was
covered, which left two real gaps:

* **SSO refresh never ran.** `_resolve_sso` calls `refresh_access_token`
  (`mcp_auth.py:142-151`), which returns early unless a refresh token is in
  the `_current_refresh_token` contextvar (`mcp.py:243-247`). No test set it,
  so the near-expiry branch, the OIDC call and the distributed lock around it
  were all dead code as far as this suite was concerned.
* **DCR refresh never ran.** `_resolve_client_credentials` has two branches:
  config credentials for `oauth` (`mcp_auth.py:448`) and the Postgres-stored
  DCR client for `dcr` (`mcp_auth.py:457`). Only the first was exercised, so
  nothing proved a DCR-issued client_id could actually sign a refresh grant.

Both now run against the real fake IdP, real Postgres and real Redis.
"""

from __future__ import annotations

import time
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import jwt
import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from tests.integration.mcp.fake_auth_server import FakeAuthServer
from tests.integration.mcp.fake_mcp_server import FakeMcpServer

pytestmark = pytest.mark.integration

SSO_MCP = "sso-refresh-mcp"
DCR_MCP = "dcr-refresh-mcp"
USER_ID = "refresh-user-1"


@pytest.fixture
def agent_name(unique_agent_name: str, monkeypatch: pytest.MonkeyPatch) -> str:
    from deep_agent.src.settings import settings

    monkeypatch.setattr(settings, "DEPLOYED_AGENT_ORG", None, raising=False)
    monkeypatch.setattr(settings, "DEPLOYED_AGENT_NAME", unique_agent_name)
    return unique_agent_name


@pytest.fixture
def route_client() -> TestClient:
    from deep_agent.aegra.mcp_routes import router

    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


# --------------------------------------------------------------------------
# SSO refresh
# --------------------------------------------------------------------------


class TestSsoTokenRefresh:
    """The SSO half of AC3, previously unreachable from any test."""

    @pytest.fixture(autouse=True)
    def _sso_env(
        self,
        fake_auth: FakeAuthServer,
        fake_mcp: FakeMcpServer,
        mcp_config: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Two mechanisms, and BOTH are required.
        #
        # `_get_token_endpoint` and the client-id lookup read os.environ at
        # call time (mcp.py:191, mcp.py:250), so setenv covers those.
        #
        # `_oidc_refresh` does not. It uses `auth.SSO_ISSUER_URL`, a
        # module-level constant assigned at import (auth.py:55). Because
        # `auth` is imported *lazily* inside `_do_sso_refresh` (mcp.py:323),
        # whether setenv reaches it depends on whether anything imported
        # `auth` earlier in the session. Run this file alone and the constant
        # picks up the fake IdP; run it after almost anything else and it is
        # frozen to whatever was in the developer's .env.
        #
        # On this machine that value is `https://auth.redhat.com/...`, so the
        # losing order does not just fail: it sends a refresh grant to Red
        # Hat's production SSO from a test run. Patching the module attribute
        # makes the target deterministic and keeps the suite offline.
        from deep_agent.aegra import auth as agent_auth

        monkeypatch.setenv("SSO_ISSUER_URL", fake_auth.issuer_url)
        monkeypatch.setenv("SSO_CLIENT_ID", "sso-test-client")
        monkeypatch.setattr(agent_auth, "SSO_ISSUER_URL", fake_auth.issuer_url)
        monkeypatch.setattr(agent_auth, "SSO_CLIENT_ID", "sso-test-client")
        monkeypatch.setattr(agent_auth, "SSO_CLIENT_SECRET", "sso-test-secret")
        # Without this the fake treats sso-test-client as public, so a refresh
        # that sent no secret at all would still succeed.
        fake_auth.register_static_client("sso-test-client", "sso-test-secret")
        mcp_config(
            {
                SSO_MCP: {
                    "url": fake_mcp.url,
                    "transport": "streamable_http",
                    "enabled": True,
                    "auth": True,
                    "auth_mode": "sso",
                    "ssl_verify": False,
                    "timeout": 10,
                }
            }
        )

    @staticmethod
    def _near_expiry_jwt(seconds_left: int = 5) -> str:
        """A JWT inside the refresh buffer, so the near-expiry branch runs."""
        now = int(time.time())
        return jwt.encode(
            {"sub": USER_ID, "iat": now - 60, "exp": now + seconds_left},
            "rhitaif1478-test-signing-secret!",
            algorithm="HS256",
        )

    async def test_a_near_expiry_token_is_refreshed_before_use(
        self, live_services: None, fake_auth: FakeAuthServer
    ) -> None:
        from deep_agent.aegra.mcp import refresh_access_token, set_mcp_auth_context

        stale = self._near_expiry_jwt()
        rt = fake_auth.issue_refresh_token()
        set_mcp_auth_context(stale, rt, USER_ID)

        refreshed = await refresh_access_token(stale, rt)

        grants = [r["grant_type"] for r in fake_auth.token_requests]
        assert "refresh_token" in grants, (
            "no refresh grant reached the IdP; the near-expiry branch did not run"
        )
        assert refreshed != stale, "the stale token was returned unchanged"
        assert fake_auth.is_live(refreshed)

    async def test_a_healthy_token_is_not_refreshed(
        self, live_services: None, fake_auth: FakeAuthServer
    ) -> None:
        """The buffer must not cause a refresh on every single call."""
        from deep_agent.aegra.mcp import refresh_access_token, set_mcp_auth_context

        now = int(time.time())
        healthy = jwt.encode(
            {"sub": USER_ID, "iat": now, "exp": now + 3600},
            "rhitaif1478-test-signing-secret!",
            algorithm="HS256",
        )
        set_mcp_auth_context(healthy, "sso-refresh-token", USER_ID)

        returned = await refresh_access_token(healthy, "sso-refresh-token")

        assert returned == healthy
        assert fake_auth.token_requests == [], "refreshed a token that was still valid"

    async def test_the_refresh_is_sent_to_the_oidc_token_endpoint(
        self, live_services: None, fake_auth: FakeAuthServer
    ) -> None:
        """Pins the URL shape the agent derives from SSO_ISSUER_URL.

        `_get_token_endpoint` appends `/protocol/openid-connect/token`
        (mcp.py:191-192) and caches it in a module global. If that shape ever
        changes, a real deployment silently stops refreshing.
        """
        from deep_agent.aegra.mcp import (
            _get_token_endpoint,
            refresh_access_token,
            set_mcp_auth_context,
        )

        assert _get_token_endpoint() == (
            f"{fake_auth.issuer_url}/protocol/openid-connect/token"
        )

        stale = self._near_expiry_jwt()
        set_mcp_auth_context(stale, "sso-refresh-token", USER_ID)
        await refresh_access_token(stale, "sso-refresh-token")

        assert any(r["grant_type"] == "refresh_token" for r in fake_auth.token_requests)

    async def test_a_refusal_from_the_idp_leaves_the_session_usable(
        self, live_services: None, fake_auth: FakeAuthServer
    ) -> None:
        """A failed refresh must degrade, not raise into the request path."""
        from deep_agent.aegra.mcp import refresh_access_token, set_mcp_auth_context

        fake_auth.failures.reject_refresh = True
        stale = self._near_expiry_jwt()
        set_mcp_auth_context(stale, "sso-refresh-token", USER_ID)

        returned = await refresh_access_token(stale, "sso-refresh-token")

        assert returned == stale, (
            "a rejected refresh should fall back to the existing token, "
            "leaving the MCP server to reject it, rather than raising here"
        )


class TestSsoRefreshViaProductionCallers:
    """AC3's real gap: the *callers*, not just ``refresh_access_token``.

    The tests above prove the refresh function works. They do not prove a
    running agent ever reaches it, and coverage said it did not: with the
    whole suite green, ``_resolve_sso`` (``mcp_auth.py:142-151``) and the
    TokenInjector's SSO branch (``mcp.py:147-152``) were both at **0%**.

    Two entry points, both driven here for real:

    * ``McpCredentialResolver.resolve()`` dispatches to ``_resolve_sso`` when
      ``auth_mode`` is sso (``mcp_auth.py:95-98``).
    * The tool-call interceptor takes its ``else`` branch for sso and calls
      ``refresh_access_token`` with the contextvars (``mcp.py:147-152``).

    Every other SSO test in this suite calls ``set_mcp_auth_context(None,
    None, user)``, which is why that branch never executed.
    """

    @pytest.fixture(autouse=True)
    def _sso_env(
        self,
        fake_auth: FakeAuthServer,
        fake_mcp: FakeMcpServer,
        mcp_config: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from deep_agent.aegra import auth as agent_auth

        monkeypatch.setenv("SSO_ISSUER_URL", fake_auth.issuer_url)
        monkeypatch.setenv("SSO_CLIENT_ID", "sso-test-client")
        monkeypatch.setattr(agent_auth, "SSO_ISSUER_URL", fake_auth.issuer_url)
        monkeypatch.setattr(agent_auth, "SSO_CLIENT_ID", "sso-test-client")
        monkeypatch.setattr(agent_auth, "SSO_CLIENT_SECRET", "sso-test-secret")
        # Without this the fake treats sso-test-client as public, so a refresh
        # that sent no secret at all would still succeed.
        fake_auth.register_static_client("sso-test-client", "sso-test-secret")
        mcp_config(
            {
                SSO_MCP: {
                    "url": fake_mcp.url,
                    "transport": "streamable_http",
                    "enabled": True,
                    "auth": True,
                    "auth_mode": "sso",
                    "ssl_verify": False,
                    "timeout": 10,
                }
            }
        )

    async def test_the_resolver_refreshes_a_near_expiry_sso_token(
        self, live_services: None, fake_auth: FakeAuthServer
    ) -> None:
        """Drives ``_resolve_sso`` through the public resolver entry point."""
        from deep_agent.aegra.mcp import set_mcp_auth_context
        from deep_agent.aegra.mcp_auth import get_mcp_credential_resolver
        from deep_agent.src.agent.config import agent_config

        stale = TestSsoTokenRefresh._near_expiry_jwt()
        set_mcp_auth_context(stale, fake_auth.issue_refresh_token(), USER_ID)

        resolved = await get_mcp_credential_resolver().resolve(
            USER_ID, SSO_MCP, agent_config.get_mcp_servers()[SSO_MCP]
        )

        assert any(
            r["grant_type"] == "refresh_token" for r in fake_auth.token_requests
        ), "the resolver did not reach the refresh; _resolve_sso was not entered"
        assert resolved
        assert resolved != stale
        assert fake_auth.is_live(resolved)

    async def test_the_resolver_returns_empty_when_no_token_is_in_context(
        self, live_services: None
    ) -> None:
        """The anonymous-call branch of ``_resolve_sso`` (``mcp_auth.py:146-150``)."""
        from deep_agent.aegra.mcp import set_mcp_auth_context
        from deep_agent.aegra.mcp_auth import get_mcp_credential_resolver
        from deep_agent.src.agent.config import agent_config

        set_mcp_auth_context(None, None, USER_ID)

        resolved = await get_mcp_credential_resolver().resolve(
            USER_ID, SSO_MCP, agent_config.get_mcp_servers()[SSO_MCP]
        )

        assert resolved == ""

    async def test_a_tool_call_refreshes_the_sso_token_before_invoking(
        self, live_services: None, fake_auth: FakeAuthServer, fake_mcp: FakeMcpServer
    ) -> None:
        """The path a real request takes: interceptor -> refresh -> tool call.

        This is the one that was missing. It proves the agent refreshes a
        near-expiry SSO token *at tool-call time* and sends the **new** token
        to the MCP server, not the stale one it started with.
        """
        from deep_agent.aegra.mcp import get_mcp_tools, set_mcp_auth_context

        fresh = TestSsoTokenRefresh._near_expiry_jwt(seconds_left=3600)
        rt = fake_auth.issue_refresh_token()
        set_mcp_auth_context(fresh, rt, USER_ID)
        tools = await get_mcp_tools(
            sso_token=fresh, server_names=[SSO_MCP], user_id=USER_ID
        )
        assert sorted(t.name for t in tools) == ["add", "echo"]

        # Now age the context token so the interceptor must refresh.
        stale = TestSsoTokenRefresh._near_expiry_jwt(seconds_left=5)
        set_mcp_auth_context(stale, rt, USER_ID)
        fake_mcp.reset()

        echo = next(t for t in tools if t.name == "echo")
        assert "echo:live" in str(await echo.ainvoke({"text": "live"}))

        refreshes = [
            r for r in fake_auth.token_requests if r["grant_type"] == "refresh_token"
        ]
        assert refreshes, (
            "the tool call did not refresh; the interceptor's SSO branch "
            "(mcp.py:147-152) was not entered"
        )
        sent = {a.removeprefix("Bearer ") for a in fake_mcp.seen_authorizations}
        assert stale not in sent, "the stale token was sent to the MCP server"
        assert any(fake_auth.is_live(t) for t in sent), (
            f"no freshly-issued token reached the server; saw {sent}"
        )


# --------------------------------------------------------------------------
# DCR refresh
# --------------------------------------------------------------------------


class TestDcrTokenRefresh:
    """The DCR half of AC3: refresh signed with the Postgres-stored client."""

    @pytest.fixture(autouse=True)
    def _dcr_env(
        self, fake_auth: FakeAuthServer, fake_mcp: FakeMcpServer, mcp_config: Any
    ) -> None:
        mcp_config(
            {
                DCR_MCP: {
                    "url": fake_mcp.url,
                    "transport": "streamable_http",
                    "enabled": True,
                    "auth": True,
                    "auth_mode": "dcr",
                    "ssl_verify": False,
                    "timeout": 10,
                    "oauth": fake_auth.oauth_config(scopes=["openid"]),
                }
            }
        )

    async def _authorize(self, route_client: TestClient) -> None:
        from deep_agent.aegra.mcp_oauth_handlers import handle_mcp_connect

        url = (await handle_mcp_connect(USER_ID, DCR_MCP))["authorize_url"]
        redirect = httpx.get(url, follow_redirects=False)
        query = parse_qs(urlparse(redirect.headers["location"]).query)
        resp = route_client.get(
            "/mcp/oauth/callback",
            params={"code": query["code"][0], "state": query["state"][0]},
        )
        assert resp.status_code == 200, resp.text

    @staticmethod
    async def _expire_stored_token(agent_name: str) -> None:
        import json
        from datetime import datetime, timedelta, timezone

        from deep_agent.aegra.mcp_token_store import McpTokenStore
        from deep_agent.aegra.redis import cache_get, cache_set_persistent

        key = McpTokenStore._token_key(agent_name, USER_ID, DCR_MCP)
        raw = cache_get(key)
        assert raw is not None, f"no stored token at {key}"
        payload = json.loads(raw)
        payload["expires_at"] = (
            datetime.now(timezone.utc) - timedelta(hours=1)
        ).isoformat()
        assert cache_set_persistent(key, json.dumps(payload))

    async def test_refresh_uses_the_dcr_client_registered_in_postgres(
        self,
        live_services: None,
        agent_name: str,
        fake_auth: FakeAuthServer,
        route_client: TestClient,
    ) -> None:
        """The branch at mcp_auth.py:457, distinct from the oauth one at :448.

        A DCR deployment has no `client_id` in `mcp.json`; it only exists as a
        Postgres row. If that read broke, refresh would silently fall back to
        an empty client id and every DCR user would be forced to re-authorise.
        """
        from deep_agent.aegra.mcp_auth import get_mcp_credential_resolver
        from deep_agent.aegra.mcp_token_store import McpTokenStore
        from deep_agent.src.agent.config import agent_config
        from deep_agent.src.settings import settings

        await self._authorize(route_client)
        stored_client = await McpTokenStore(settings.database_uri).get_client(
            agent_name, DCR_MCP
        )
        assert stored_client is not None

        await self._expire_stored_token(agent_name)
        token = await get_mcp_credential_resolver().resolve(
            USER_ID, DCR_MCP, agent_config.get_mcp_servers()[DCR_MCP]
        )

        refreshes = [
            r for r in fake_auth.token_requests if r["grant_type"] == "refresh_token"
        ]
        assert len(refreshes) == 1, "no refresh grant was sent"
        assert refreshes[0]["client_id"] == stored_client.client_id, (
            "the refresh was signed with the wrong client: expected the "
            f"DCR-registered {stored_client.client_id!r}, got "
            f"{refreshes[0].get('client_id')!r}"
        )
        assert token
        assert fake_auth.is_live(token)

    async def test_the_refreshed_token_is_written_back_to_the_store(
        self,
        live_services: None,
        agent_name: str,
        fake_auth: FakeAuthServer,
        route_client: TestClient,
    ) -> None:
        """A rotation that is not persisted re-refreshes on every single call.

        With refresh-token rotation the old refresh token is consumed, so a
        silent persistence failure eventually forces the user to re-authorise.
        """
        from deep_agent.aegra.mcp_auth import get_mcp_credential_resolver
        from deep_agent.aegra.mcp_token_store import McpTokenStore
        from deep_agent.src.agent.config import agent_config
        from deep_agent.src.settings import settings

        await self._authorize(route_client)
        store = McpTokenStore(settings.database_uri)
        before = await store.get_token(agent_name, USER_ID, DCR_MCP)
        assert before is not None

        await self._expire_stored_token(agent_name)
        resolved = await get_mcp_credential_resolver().resolve(
            USER_ID, DCR_MCP, agent_config.get_mcp_servers()[DCR_MCP]
        )

        after = await store.get_token(agent_name, USER_ID, DCR_MCP)
        assert after is not None
        assert after.access_token == resolved, (
            "the refreshed token was handed to the caller but never persisted"
        )
        assert after.access_token != before.access_token

    async def test_a_rejected_dcr_refresh_requires_reauthorization(
        self,
        live_services: None,
        agent_name: str,
        fake_auth: FakeAuthServer,
        route_client: TestClient,
    ) -> None:
        from deep_agent.aegra.mcp_auth import (
            NeedsAuthorization,
            get_mcp_credential_resolver,
        )
        from deep_agent.src.agent.config import agent_config

        await self._authorize(route_client)
        await self._expire_stored_token(agent_name)
        fake_auth.failures.reject_refresh = True

        server_cfg = agent_config.get_mcp_servers()[DCR_MCP]
        resolver = get_mcp_credential_resolver()
        with pytest.raises(NeedsAuthorization):
            await resolver.resolve(USER_ID, DCR_MCP, server_cfg)
