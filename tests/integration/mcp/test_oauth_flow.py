"""TC-OAuth-01 .. TC-OAuth-04 — the OAuth MCP flow, end to end.

``oauth`` mode differs from ``dcr`` in one respect: the client is
pre-registered in ``mcp.json`` rather than created at connect time. The
authorize, callback, exchange and refresh legs are shared.

TC-OAuth-04 is rewritten against the code that exists. The ticket asks for
"token revocation", but the agent has no RFC 7009 revocation path; the real
ways a connection ends are ``DELETE /mcp/{name}/disconnect`` and the MCP
server rejecting a token it no longer accepts. Both are covered here. See the
runbook for the recorded gap.

The browser leg of TC-OAuth-01 (a human clicking Allow on a real IdP) is the
one agreed manual case. Everything from the authorize redirect to the stored
token is automated below.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from tests.integration.mcp.fake_auth_server import FakeAuthServer
from tests.integration.mcp.fake_mcp_server import FakeMcpServer

pytestmark = pytest.mark.integration

MCP_NAME = "oauth-mcp"
USER_ID = "oauth-user-1"
CLIENT_ID = "preregistered-client"


@pytest.fixture()
def oauth_config(
    fake_mcp: FakeMcpServer,
    fake_auth: FakeAuthServer,
    mcp_config: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    """Register the fake MCP as an oauth-mode server with a static client."""
    monkeypatch.setenv("OAUTH_TEST_CLIENT_SECRET", "preregistered-secret")

    def _apply(**oauth_overrides: Any) -> None:
        oauth = fake_auth.oauth_config(scopes=["openid", "email"])
        oauth["client_id"] = CLIENT_ID
        oauth["client_secret_env"] = "OAUTH_TEST_CLIENT_SECRET"
        oauth.update(oauth_overrides)
        mcp_config(
            {
                MCP_NAME: {
                    "url": fake_mcp.url,
                    "transport": "streamable_http",
                    "enabled": True,
                    "auth": True,
                    "auth_mode": "oauth",
                    "ssl_verify": False,
                    "timeout": 10,
                    "oauth": oauth,
                }
            }
        )

    _apply()
    return _apply


@pytest.fixture()
def route_client() -> TestClient:
    from deep_agent.aegra.mcp_routes import router

    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


@pytest.fixture()
def agent_name(unique_agent_name: str, monkeypatch: pytest.MonkeyPatch) -> str:
    from deep_agent.src.settings import settings

    monkeypatch.setattr(settings, "DEPLOYED_AGENT_ORG", None, raising=False)
    monkeypatch.setattr(settings, "DEPLOYED_AGENT_NAME", unique_agent_name)
    return unique_agent_name


async def _authorize_and_callback(
    route_client: TestClient, user_id: str = USER_ID
) -> Any:
    """Run the whole flow: connect, consent, callback. Returns the response."""
    from deep_agent.aegra.mcp_oauth_handlers import handle_mcp_connect

    url = (await handle_mcp_connect(user_id, MCP_NAME))["authorize_url"]
    redirect = httpx.get(url, follow_redirects=False)
    query = parse_qs(urlparse(redirect.headers["location"]).query)
    return route_client.get(
        "/mcp/oauth/callback",
        params={"code": query["code"][0], "state": query["state"][0]},
    )


async def _stored_token(agent_name: str, user_id: str = USER_ID) -> Any:
    from deep_agent.aegra.mcp_token_store import McpTokenStore
    from deep_agent.src.settings import settings

    store = McpTokenStore(settings.database_uri)
    return await store.get_token(agent_name, user_id, MCP_NAME)


class TestOauth01ConnectionAndAuthorization:
    """TC-OAuth-01: redirect, consent, code callback, token exchange."""

    async def test_connect_builds_an_authorize_url_for_the_static_client(
        self, live_services: None, oauth_config: Any, agent_name: str
    ) -> None:
        from deep_agent.aegra.mcp_oauth_handlers import handle_mcp_connect

        url = (await handle_mcp_connect(USER_ID, MCP_NAME))["authorize_url"]
        params = parse_qs(urlparse(url).query)

        assert params["client_id"] == [CLIENT_ID]
        assert params["response_type"] == ["code"]
        assert params["code_challenge_method"] == ["S256"]
        assert params["redirect_uri"] == [
            "http://agent.test.local:8000/mcp/oauth/callback"
        ]

    async def test_no_dcr_registration_happens_in_oauth_mode(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        fake_auth: FakeAuthServer,
    ) -> None:
        from deep_agent.aegra.mcp_oauth_handlers import handle_mcp_connect

        await handle_mcp_connect(USER_ID, MCP_NAME)
        assert fake_auth.registration_requests == []

    async def test_callback_exchanges_the_code_and_stores_a_token(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        fake_auth: FakeAuthServer,
        route_client: TestClient,
    ) -> None:
        resp = await _authorize_and_callback(route_client)
        assert resp.status_code == 200

        exchanges = [
            r
            for r in fake_auth.token_requests
            if r["grant_type"] == "authorization_code"
        ]
        assert len(exchanges) == 1
        assert exchanges[0]["client_id"] == CLIENT_ID
        assert exchanges[0]["code_verifier"], "PKCE verifier was not sent"

        stored = await _stored_token(agent_name)
        assert stored is not None
        assert fake_auth.is_live(stored.access_token)

    async def test_the_callback_page_posts_back_to_the_configured_ui_origin(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        route_client: TestClient,
    ) -> None:
        resp = await _authorize_and_callback(route_client)
        assert "postMessage" in resp.text
        assert "http://ui.test.local:3000" in resp.text

    async def test_a_failed_exchange_reports_502_and_stores_nothing(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        fake_auth: FakeAuthServer,
        route_client: TestClient,
    ) -> None:
        fake_auth.failures.token_error_ok_false = True
        resp = await _authorize_and_callback(route_client)

        assert resp.status_code == 502
        assert await _stored_token(agent_name) is None


class TestOauth02TokenRefresh:
    """TC-OAuth-02: refresh before tool execution, without disrupting the user."""

    async def test_an_expired_token_is_refreshed_automatically(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        fake_auth: FakeAuthServer,
        route_client: TestClient,
    ) -> None:
        await _authorize_and_callback(route_client)
        original = await _stored_token(agent_name)
        assert original is not None

        await _force_stored_token_expiry(agent_name)

        from deep_agent.aegra.mcp_auth import get_mcp_credential_resolver
        from deep_agent.src.agent.config import agent_config

        resolver = get_mcp_credential_resolver()
        token = await resolver.resolve(
            USER_ID, MCP_NAME, agent_config.get_mcp_servers()[MCP_NAME]
        )

        refreshes = [
            r for r in fake_auth.token_requests if r["grant_type"] == "refresh_token"
        ]
        assert len(refreshes) == 1, "no refresh grant was sent"
        assert token and token != original.access_token, "token was not rotated"

    async def test_the_suite_is_not_silently_on_the_no_redis_lock_path(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        route_client: TestClient,
    ) -> None:
        """Guards against silently testing the 'no_redis' degraded branch.

        ``distributed_lock`` yields ``"no_redis"`` when ``get_redis_client()``
        returns None (``redis.py:265``). If this ever fails, the suite has lost
        its Redis and every refresh assertion above is worthless.
        """
        from deep_agent.aegra.redis import distributed_lock, get_redis_client

        assert get_redis_client() is not None

        async with distributed_lock("rhitaif1478-probe", ttl_seconds=5) as state:
            assert state != "no_redis", (
                "refresh tests are running on the degraded no-Redis path"
            )

    async def test_a_rejected_refresh_surfaces_as_needing_authorization(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        fake_auth: FakeAuthServer,
        route_client: TestClient,
    ) -> None:
        from deep_agent.aegra.mcp_auth import (
            NeedsAuthorization,
            get_mcp_credential_resolver,
        )
        from deep_agent.src.agent.config import agent_config

        await _authorize_and_callback(route_client)
        await _force_stored_token_expiry(agent_name)
        fake_auth.failures.reject_refresh = True

        server_cfg = agent_config.get_mcp_servers()[MCP_NAME]
        resolver = get_mcp_credential_resolver()
        with pytest.raises(NeedsAuthorization):
            await resolver.resolve(USER_ID, MCP_NAME, server_cfg)


class TestOauth03ScopedAccess:
    """TC-OAuth-03: tool execution with an OAuth token, and scope handling."""

    async def test_tool_executes_with_the_oauth_token(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        fake_mcp: FakeMcpServer,
        fake_auth: FakeAuthServer,
        route_client: TestClient,
    ) -> None:
        await _authorize_and_callback(route_client)
        fake_mcp.reset()

        from deep_agent.aegra.mcp import get_mcp_tools, set_mcp_auth_context

        tools = await get_mcp_tools(server_names=[MCP_NAME], user_id=USER_ID)
        assert sorted(t.name for t in tools) == ["add", "echo"]

        set_mcp_auth_context(None, None, USER_ID)
        echo = next(t for t in tools if t.name == "echo")
        assert "echo:scoped" in str(await echo.ainvoke({"text": "scoped"}))

        token = next(iter(fake_mcp.seen_authorizations)).removeprefix("Bearer ")
        assert fake_auth.is_live(token)

    async def test_a_server_requiring_an_ungranted_scope_refuses(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        fake_mcp: FakeMcpServer,
        fake_auth: FakeAuthServer,
        route_client: TestClient,
    ) -> None:
        await _authorize_and_callback(route_client)
        stored = await _stored_token(agent_name)
        assert stored is not None

        fake_mcp.require_scope(
            "tools:admin", granted={stored.access_token: {"openid", "email"}}
        )

        from deep_agent.aegra.mcp import get_mcp_tools

        tools = await get_mcp_tools(server_names=[MCP_NAME], user_id=USER_ID)

        # The agent attempts the connection with the token it holds, is
        # refused for scope, and falls back to the auth placeholder so the UI
        # can prompt a reconnect. No real tool is exposed.
        assert fake_mcp.seen_authorizations == {f"Bearer {stored.access_token}"}
        names = [t.name for t in tools]
        assert names == ["mcp__oauth_mcp"], names
        assert "echo" not in names and "add" not in names

    async def test_a_token_response_without_scope_is_accepted(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        fake_auth: FakeAuthServer,
        route_client: TestClient,
    ) -> None:
        """RFC 6749 section 5.1: an omitted scope means the request was granted.

        Regression guard for the fix recorded in
        cursor-wiki/references/rfc6749-scope-validation-fix.md, where an
        omitted scope was treated as "nothing granted" and broke Smartsheet.
        """
        fake_auth.failures.omit_scope_in_response = True
        resp = await _authorize_and_callback(route_client)

        assert resp.status_code == 200, (
            "a token response omitting 'scope' must not fail validation"
        )
        assert await _stored_token(agent_name) is not None


class TestOauth04CancellationAndDisconnect:
    """TC-OAuth-04: the user backs out, or the connection is torn down."""

    async def test_a_callback_without_code_or_state_is_rejected(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        route_client: TestClient,
    ) -> None:
        """A callback carrying neither ``code`` nor ``error``.

        This guards the generic missing-parameter path only. Cancellation is
        a *different* path now and has its own tests below: the route accepts
        ``error``/``error_description`` and reports a declined consent as a
        cancellation.

        Kept separate on purpose. An earlier version of this test passed
        ``error=access_denied`` while the route discarded it, so it passed
        identically with ``params={}`` and proved nothing about cancellation.
        """
        from deep_agent.aegra.mcp_oauth_handlers import handle_mcp_connect

        await handle_mcp_connect(USER_ID, MCP_NAME)
        resp = route_client.get("/mcp/oauth/callback", params={})

        assert resp.status_code == 400
        assert "Missing" in resp.text
        assert await _stored_token(agent_name) is None

    async def test_a_declined_consent_is_reported_as_a_cancellation(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        route_client: TestClient,
    ) -> None:
        """TC-OAuth-04: the user presses Deny on the IdP.

        RFC 6749 section 4.1.2.1: the server redirects with ``error`` and no
        ``code``. Before this was handled, the parameter was absent from the
        route signature, FastAPI discarded it, and the user saw "Missing code
        or state parameter" for an action they took deliberately.
        """
        from deep_agent.aegra.mcp_oauth_handlers import handle_mcp_connect

        await handle_mcp_connect(USER_ID, MCP_NAME)
        resp = route_client.get(
            "/mcp/oauth/callback", params={"error": "access_denied"}
        )

        assert resp.status_code == 400
        assert "cancelled" in resp.text.lower()
        assert "Missing code or state" not in resp.text, (
            "a declined consent is still falling through to the generic "
            "missing-parameter guard"
        )
        assert await _stored_token(agent_name) is None

    async def test_a_cancellation_is_distinguishable_from_a_blank_callback(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        route_client: TestClient,
    ) -> None:
        """The two must not produce identical pages.

        This is the inverse of the gap-pin that used to live here, which
        asserted the responses were the same and failed the moment the
        handling landed. Keeping the comparison, with the expectation
        flipped, means a regression that drops ``error`` handling again shows
        up here rather than going quiet.
        """
        from deep_agent.aegra.mcp_oauth_handlers import handle_mcp_connect

        await handle_mcp_connect(USER_ID, MCP_NAME)
        cancelled = route_client.get(
            "/mcp/oauth/callback", params={"error": "access_denied"}
        )
        blank = route_client.get("/mcp/oauth/callback", params={})

        assert cancelled.status_code == blank.status_code == 400
        assert cancelled.text != blank.text
        assert "Missing code or state" in blank.text

    async def test_a_server_side_refusal_reads_differently_from_a_cancellation(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        route_client: TestClient,
    ) -> None:
        """An IdP rejecting the request is not the user changing their mind.

        Only one of the two is worth retrying, so they must not read the same.
        The IdP's own ``error_description`` is deliberately NOT shown; see
        ``test_the_idp_description_never_reaches_the_page``.
        """
        from deep_agent.aegra.mcp_oauth_handlers import handle_mcp_connect

        await handle_mcp_connect(USER_ID, MCP_NAME)
        refusal = route_client.get(
            "/mcp/oauth/callback",
            params={
                "error": "invalid_scope",
                "error_description": "requested scope is not permitted",
            },
        )
        cancelled = route_client.get(
            "/mcp/oauth/callback", params={"error": "access_denied"}
        )

        assert refusal.status_code == cancelled.status_code == 400
        assert "failed" in refusal.text.lower()
        assert "cancelled" not in refusal.text.lower()
        assert "cancelled" in cancelled.text.lower()
        assert refusal.text != cancelled.text
        assert await _stored_token(agent_name) is None

    async def test_the_idp_description_never_reaches_the_page(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        route_client: TestClient,
    ) -> None:
        """``error_description`` is attacker-controlled; keep it off the page.

        This route is unauthenticated and the BFF re-serves its body verbatim
        on the UI's own origin, so anything reflected here appears on two
        trusted hostnames. ``html.escape`` in ``_callback_html`` stops it being
        XSS, but an escaped sentence is still a phishing surface: an earlier
        version of this handler rendered "Your Red Hat session has expired.
        Call IT support on +1-555-0100 to restore access." verbatim.

        The value is still logged (``mcp_oauth_handlers.py``), where operators
        can diagnose and users cannot read it.
        """
        from deep_agent.aegra.mcp_oauth_handlers import handle_mcp_connect

        await handle_mcp_connect(USER_ID, MCP_NAME)

        for description in (
            "Your Red Hat session has expired. Call +1-555-0100 to restore access.",
            "<script>alert(1)</script>",
            "Visit https://evil.example.com to re-authenticate",
        ):
            resp = route_client.get(
                "/mcp/oauth/callback",
                params={"error": "invalid_request", "error_description": description},
            )
            assert resp.status_code == 400
            # Neither raw nor escaped: the text must not be on the page at all.
            assert description not in resp.text
            assert "555-0100" not in resp.text
            assert "evil.example.com" not in resp.text
            assert "script" not in resp.text.lower().replace("description", "")

        assert await _stored_token(agent_name) is None

    async def test_the_raw_error_code_also_stays_off_the_page(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        route_client: TestClient,
    ) -> None:
        """``error`` is attacker-controlled too, and used to be interpolated.

        The old message was ``f"Authorization failed: {detail or error}"``, so
        with no description the ``error`` value itself was reflected.
        """
        from deep_agent.aegra.mcp_oauth_handlers import handle_mcp_connect

        await handle_mcp_connect(USER_ID, MCP_NAME)
        resp = route_client.get(
            "/mcp/oauth/callback",
            params={"error": "Call +1-555-0100 immediately"},
        )

        assert resp.status_code == 400
        assert "555-0100" not in resp.text

    async def test_an_expired_state_key_is_rejected(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        route_client: TestClient,
    ) -> None:
        """OAuth state carries a 300s TTL; a late callback must not exchange.

        Without this the window between "user walks away" and "state expires"
        is untested, and that window is the CSRF protection.
        """
        resp = route_client.get(
            "/mcp/oauth/callback", params={"code": "c", "state": "expired-or-never-set"}
        )

        assert resp.status_code == 400
        assert "expired or invalid" in resp.text
        assert await _stored_token(agent_name) is None

    async def test_a_corrupt_state_payload_is_rejected(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        route_client: TestClient,
    ) -> None:
        """The state key holds JSON; a malformed or truncated value must 400.

        Redis is shared infrastructure, so a half-written or evicted-and-
        rewritten value is reachable without an attacker.
        """
        from deep_agent.aegra.redis import cache_set

        assert cache_set("mcp_oauth_state:broken-json", "{not json", 300)
        resp = route_client.get(
            "/mcp/oauth/callback", params={"code": "c", "state": "broken-json"}
        )
        assert resp.status_code == 400
        assert "Corrupt OAuth state" in resp.text

        # Valid JSON but missing the keys the handler needs.
        assert cache_set("mcp_oauth_state:missing-keys", '{"user_id": "u"}', 300)
        resp = route_client.get(
            "/mcp/oauth/callback", params={"code": "c", "state": "missing-keys"}
        )
        assert resp.status_code == 400
        assert "Corrupt OAuth state" in resp.text
        assert await _stored_token(agent_name) is None

    async def test_the_redirect_uri_mismatch_branch_is_unreachable(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        route_client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """FINDING: the redirect_uri mismatch guard can never fire.

        ``handle_mcp_oauth_callback`` compares::

            redirect_uri = settings.oauth_callback_url
            callback_uri = _callback_redirect_uri(request)
            if callback_uri != redirect_uri:   # "OAuth redirect URI mismatch"

        but ``_callback_redirect_uri`` ignores its ``request`` argument and
        returns ``settings.oauth_callback_url`` as well, so the two operands
        are always the same object. The branch is dead.

        It reads like the check that stops a code issued for one deployment
        being redeemed against another. It is not performing that check.

        Pinned rather than fixed: this is pre-existing production code and
        this ticket is verification only. The test proves the branch is
        currently unreachable, and **fails if someone makes it reachable**,
        at which point whoever did that should assert the real behaviour.
        """
        from deep_agent.aegra.mcp_oauth_handlers import (
            _callback_redirect_uri,
            handle_mcp_connect,
        )
        from deep_agent.src.settings import settings

        # Both operands come from the same source, whatever it is set to.
        monkeypatch.setattr(
            settings, "AGENT_PUBLIC_BASE_URL", "http://other.test.local:9999"
        )
        assert _callback_redirect_uri(None) == settings.oauth_callback_url  # type: ignore[arg-type]

        # And end to end: a callback still succeeds after the agent's own
        # public base URL changes between authorize and callback.
        url = (await handle_mcp_connect(USER_ID, MCP_NAME))["authorize_url"]
        redirect = httpx.get(url, follow_redirects=False)
        query = parse_qs(urlparse(redirect.headers["location"]).query)
        resp = route_client.get(
            "/mcp/oauth/callback",
            params={"code": query["code"][0], "state": query["state"][0]},
        )

        assert resp.status_code == 200, (
            "the redirect_uri guard now fires; it used to be unreachable. "
            "Update this test to assert the real mismatch behaviour."
        )

    async def test_an_unreachable_token_endpoint_reports_failure(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        route_client: TestClient,
        fake_auth: FakeAuthServer,
    ) -> None:
        """The IdP is down between authorize and exchange.

        Covers the broad `except Exception` around the token POST, which is
        the only thing standing between a network blip and a 500 on a
        browser-facing redirect target.
        """
        from deep_agent.aegra.mcp_oauth_handlers import handle_mcp_connect

        url = (await handle_mcp_connect(USER_ID, MCP_NAME))["authorize_url"]
        redirect = httpx.get(url, follow_redirects=False)
        query = parse_qs(urlparse(redirect.headers["location"]).query)

        fake_auth.stop()  # the IdP goes away before the exchange

        resp = route_client.get(
            "/mcp/oauth/callback",
            params={"code": query["code"][0], "state": query["state"][0]},
        )

        assert resp.status_code == 502
        assert "Authentication failed" in resp.text
        assert await _stored_token(agent_name) is None

    async def test_disconnect_clears_the_stored_token(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        route_client: TestClient,
    ) -> None:
        from deep_agent.aegra.mcp_oauth_handlers import handle_mcp_disconnect

        await _authorize_and_callback(route_client)
        assert await _stored_token(agent_name) is not None

        result = await handle_mcp_disconnect(USER_ID, MCP_NAME)

        assert result == {"mcp_name": MCP_NAME, "connected": False}
        assert await _stored_token(agent_name) is None

    async def test_after_disconnect_only_a_placeholder_tool_remains(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        route_client: TestClient,
    ) -> None:
        """Disconnect must put the user back to the pre-auth state."""
        from deep_agent.aegra.mcp import get_mcp_tools
        from deep_agent.aegra.mcp_oauth_handlers import handle_mcp_disconnect

        await _authorize_and_callback(route_client)
        await handle_mcp_disconnect(USER_ID, MCP_NAME)

        tools = await get_mcp_tools(server_names=[MCP_NAME], user_id=USER_ID)
        names = [t.name for t in tools]
        assert names and all(n.startswith("mcp__") for n in names), names

    async def test_a_token_the_server_no_longer_accepts_degrades_cleanly(
        self,
        live_services: None,
        oauth_config: Any,
        agent_name: str,
        fake_mcp: FakeMcpServer,
        route_client: TestClient,
    ) -> None:
        """The agent-side equivalent of revocation: the server says 401.

        Verified behaviour, not assumed: the agent does attempt the connection
        with the token it holds (the fake server records exactly one request
        carrying it), gets a 401, and then offers the auth placeholder so the
        user is prompted to reconnect. It does not silently drop the server,
        which is what ``sso`` mode does.
        """
        from deep_agent.aegra.mcp import get_mcp_tools

        await _authorize_and_callback(route_client)
        stored = await _stored_token(agent_name)
        assert stored is not None
        fake_mcp.reset()
        fake_mcp.require_bearer({"a-token-never-issued"})

        tools = await get_mcp_tools(server_names=[MCP_NAME], user_id=USER_ID)

        assert fake_mcp.seen_authorizations == {f"Bearer {stored.access_token}"}, (
            "the agent never tried to connect, so this test would not be "
            "exercising a rejected token at all"
        )
        assert [t.name for t in tools] == ["mcp__oauth_mcp"]


async def _force_stored_token_expiry(agent_name: str, user_id: str = USER_ID) -> None:
    """Age the stored access token so the next resolve must refresh it.

    Tokens live in **Redis**, not Postgres: only the DCR *client credentials*
    are in Postgres (``mcp_oauth_clients``). ``get_token`` reads the JSON
    payload at ``mcp_oauth_token:{agent}:{user}:{mcp}``
    (``mcp_token_store.py:123-124``), so expiring one means rewriting that
    payload's ``expires_at``.
    """
    import json
    from datetime import datetime, timedelta, timezone

    from deep_agent.aegra.mcp_token_store import McpTokenStore
    from deep_agent.aegra.redis import cache_get, cache_set_persistent

    key = McpTokenStore._token_key(agent_name, user_id, MCP_NAME)
    raw = cache_get(key)
    assert raw is not None, f"no stored token at {key}"

    payload = json.loads(raw)
    payload["expires_at"] = (
        datetime.now(timezone.utc) - timedelta(hours=1)
    ).isoformat()
    assert cache_set_persistent(key, json.dumps(payload))
