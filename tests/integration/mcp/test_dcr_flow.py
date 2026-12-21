"""TC-DCR-01 .. TC-DCR-04 — Dynamic Client Registration, end to end.

These are the only cases in the suite that exercise **real Postgres**. DCR
client credentials are stored there, not in Redis
(``mcp_token_store.py:186``), so a dict substitute would leave TC-DCR-02's
"credential retrieval" verifying nothing.

Two things the ticket asks for cannot be tested as written, and are handled
rather than faked:

* **"invalid software statement"** — the agent never sends
  ``software_statement`` (``mcp_oauth_handlers.py:88-95``), so there is no
  such request for a server to reject. Replaced by the two rejection shapes
  the code can actually produce.
* **"endpoint unreachable"** — only ``resp.is_success`` is checked
  (``mcp_oauth_handlers.py:99``), so a connect error escapes uncaught rather
  than becoming the 502 the non-success path raises. The test pins today's
  behaviour and the asymmetry is recorded in the runbook.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from starlette.testclient import TestClient

from tests.integration.mcp.fake_auth_server import FakeAuthServer
from tests.integration.mcp.fake_mcp_server import FakeMcpServer

pytestmark = pytest.mark.integration

MCP_NAME = "dcr-mcp"
USER_ID = "dcr-user-1"


@pytest.fixture()
def dcr_config(
    fake_mcp: FakeMcpServer, fake_auth: FakeAuthServer, mcp_config: Any
) -> Any:
    """Register the fake MCP as a dcr-mode server. Returns a reconfigure hook."""

    def _apply(**overrides: Any) -> None:
        entry: dict[str, Any] = {
            "url": fake_mcp.url,
            "transport": "streamable_http",
            "enabled": True,
            "auth": True,
            "auth_mode": "dcr",
            "ssl_verify": False,
            "timeout": 10,
            "oauth": fake_auth.oauth_config(scopes=["openid", "email"]),
        }
        entry.update(overrides)
        mcp_config({MCP_NAME: entry})

    _apply()
    return _apply


@pytest.fixture()
def callback_client() -> TestClient:
    """A TestClient over the real mcp_router, for GET /mcp/oauth/callback."""
    from deep_agent.aegra.mcp_routes import router

    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


@pytest.fixture()
def agent_name(unique_agent_name: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """Pin agent_deployment_id so Postgres rows are unique per test.

    It is a derived property: DEPLOYED_AGENT_ORG + DEPLOYED_AGENT_NAME when
    both are set, else DEPLOYED_AGENT_NAME (settings.py:351-361). Setting the
    underlying field is better than shadowing the property, because it keeps
    the real derivation under test.
    """
    from deep_agent.src.settings import settings

    monkeypatch.setattr(settings, "DEPLOYED_AGENT_ORG", None, raising=False)
    monkeypatch.setattr(settings, "DEPLOYED_AGENT_NAME", unique_agent_name)
    assert settings.agent_deployment_id == unique_agent_name
    return unique_agent_name


async def _connect(user_id: str = USER_ID) -> str:
    from deep_agent.aegra.mcp_oauth_handlers import handle_mcp_connect

    result = await handle_mcp_connect(user_id, MCP_NAME)
    return result["authorize_url"]


def _follow_authorize(authorize_url: str) -> tuple[str, str]:
    """Visit the IdP and pull the code and state out of the redirect."""
    resp = httpx.get(authorize_url, follow_redirects=False)
    assert resp.status_code == 302, resp.text
    query = parse_qs(urlparse(resp.headers["location"]).query)
    return query["code"][0], query["state"][0]


async def _store(agent_name: str) -> Any:
    from deep_agent.aegra.mcp_token_store import McpTokenStore
    from deep_agent.src.settings import settings

    return McpTokenStore(settings.database_uri)


class TestDcr01ClientRegistration:
    """TC-DCR-01: the agent registers itself with the authorization server."""

    async def test_connect_triggers_registration(
        self,
        live_services: None,
        dcr_config: Any,
        agent_name: str,
        fake_auth: FakeAuthServer,
    ) -> None:
        await _connect()
        assert len(fake_auth.registration_requests) == 1

    async def test_registration_metadata_is_well_formed(
        self,
        live_services: None,
        dcr_config: Any,
        agent_name: str,
        fake_auth: FakeAuthServer,
    ) -> None:
        await _connect()
        body = fake_auth.registration_requests[0]
        assert body["grant_types"] == ["authorization_code", "refresh_token"]
        assert body["response_types"] == ["code"]
        assert body["redirect_uris"] == [
            "http://agent.test.local:8000/mcp/oauth/callback"
        ]
        assert body["client_name"]

    async def test_the_authorize_url_carries_pkce_and_the_new_client_id(
        self,
        live_services: None,
        dcr_config: Any,
        agent_name: str,
        fake_auth: FakeAuthServer,
    ) -> None:
        url = await _connect()
        params = parse_qs(urlparse(url).query)
        assert params["code_challenge_method"] == ["S256"]
        assert params["code_challenge"][0]
        assert params["client_id"][0] in fake_auth.registered_clients
        assert params["response_type"] == ["code"]


class TestDcr02CredentialStorageAndReuse:
    """TC-DCR-02: credentials persist in Postgres and are reused, not re-made."""

    async def test_credentials_land_in_postgres(
        self,
        live_services: None,
        dcr_config: Any,
        agent_name: str,
        fake_auth: FakeAuthServer,
    ) -> None:
        await _connect()
        store = await _store(agent_name)
        client = await store.get_client(agent_name, MCP_NAME)

        assert client is not None, "DCR client was not persisted"
        assert client.client_id in fake_auth.registered_clients
        issued = fake_auth.registered_clients[client.client_id]
        assert client.client_secret == issued["client_secret"], (
            "the stored secret must survive the encrypt/decrypt round trip"
        )

    async def test_a_second_connect_reuses_the_stored_client(
        self,
        live_services: None,
        dcr_config: Any,
        agent_name: str,
        fake_auth: FakeAuthServer,
    ) -> None:
        """Re-registering on every connect would leak clients on the IdP."""
        first = parse_qs(urlparse(await _connect()).query)["client_id"][0]
        second = parse_qs(urlparse(await _connect()).query)["client_id"][0]

        assert first == second
        assert len(fake_auth.registration_requests) == 1, (
            "the agent re-registered instead of reading back the stored client"
        )

    async def test_the_secret_is_not_stored_in_plaintext(
        self,
        live_services: None,
        dcr_config: Any,
        agent_name: str,
        fake_auth: FakeAuthServer,
    ) -> None:
        """'Securely handled' in the ticket means encrypted at rest."""
        import psycopg

        from deep_agent.src.settings import settings

        await _connect()
        store = await _store(agent_name)
        client = await store.get_client(agent_name, MCP_NAME)
        assert client is not None

        with psycopg.connect(settings.database_uri) as conn:
            row = conn.execute(
                "SELECT client_secret FROM mcp_oauth_clients "
                "WHERE agent_name = %s AND mcp_name = %s",
                (agent_name, MCP_NAME),
            ).fetchone()

        assert row is not None
        assert row[0] != client.client_secret, "secret is stored in plaintext"


class TestDcr03AuthAndToolInvocation:
    """TC-DCR-03: a full handshake, then a tool call with the issued token."""

    async def test_end_to_end_handshake_then_tool_execution(
        self,
        live_services: None,
        dcr_config: Any,
        agent_name: str,
        fake_auth: FakeAuthServer,
        fake_mcp: FakeMcpServer,
        callback_client: TestClient,
    ) -> None:
        code, state = _follow_authorize(await _connect())
        resp = callback_client.get(
            "/mcp/oauth/callback", params={"code": code, "state": state}
        )
        assert resp.status_code == 200, resp.text

        stored_client = await (await _store(agent_name)).get_client(
            agent_name, MCP_NAME
        )
        assert stored_client is not None
        exchanges = [
            r
            for r in fake_auth.token_requests
            if r["grant_type"] == "authorization_code"
        ]
        assert len(exchanges) == 1
        assert exchanges[0]["client_id"] == stored_client.client_id
        assert exchanges[0]["client_secret"] == stored_client.client_secret

        from deep_agent.aegra.mcp import get_mcp_tools, set_mcp_auth_context

        tools = await get_mcp_tools(server_names=[MCP_NAME], user_id=USER_ID)
        assert sorted(t.name for t in tools) == ["add", "echo"]

        # Production sets this once per request in the graph factory
        # (graph.py:301) before the LLM may call any tool. The tool-call-time
        # interceptor reads it to pick the per-MCP bearer; without it, invoking
        # a tool raises NeedsAuthorization even though discovery succeeded.
        set_mcp_auth_context(None, None, USER_ID)

        echo = next(t for t in tools if t.name == "echo")
        assert "echo:dcr" in str(await echo.ainvoke({"text": "dcr"}))

    async def test_discovery_carries_the_token_the_idp_issued(
        self,
        live_services: None,
        dcr_config: Any,
        agent_name: str,
        fake_auth: FakeAuthServer,
        fake_mcp: FakeMcpServer,
        callback_client: TestClient,
    ) -> None:
        # Named for discovery on purpose: this exercises get_mcp_tools, not
        # a tool invocation. Invocation-time authorization for DCR is not
        # covered here; see the runbook.
        code, state = _follow_authorize(await _connect())
        callback_client.get(
            "/mcp/oauth/callback", params={"code": code, "state": state}
        )
        fake_mcp.reset()

        from deep_agent.aegra.mcp import get_mcp_tools

        await get_mcp_tools(server_names=[MCP_NAME], user_id=USER_ID)

        seen = fake_mcp.seen_authorizations
        assert seen, "no Authorization header reached the MCP server"
        token = next(iter(seen)).removeprefix("Bearer ")
        assert fake_auth.is_live(token), (
            "the MCP server was sent a token this authorization server "
            f"never issued: {token!r}"
        )

    async def test_an_authorized_tool_call_satisfies_a_server_demanding_the_token(
        self,
        live_services: None,
        dcr_config: Any,
        agent_name: str,
        fake_auth: FakeAuthServer,
        fake_mcp: FakeMcpServer,
        callback_client: TestClient,
    ) -> None:
        """AC5's word "authorized", proven at invocation time.

        Every other DCR test runs against an open auth gate
        (``fake_mcp_server.py`` defaults to ``requirement="none"``), so they
        would pass even if the tool call carried a stale token or none at all.
        Here the server rejects anything but the exact token the IdP issued,
        which makes the assertion about authorization rather than reachability.

        Discovery and invocation are genuinely different branches: discovery
        failures are swallowed under ``_mcp_tool_discovery`` while the
        tool-call path re-raises, so covering one does not cover the other.
        """
        from deep_agent.aegra.mcp import get_mcp_tools, set_mcp_auth_context
        from deep_agent.aegra.mcp_token_store import McpTokenStore
        from deep_agent.src.settings import settings

        code, state = _follow_authorize(await _connect())
        resp = callback_client.get(
            "/mcp/oauth/callback", params={"code": code, "state": state}
        )
        assert resp.status_code == 200, resp.text

        stored = await McpTokenStore(settings.database_uri).get_token(
            agent_name, USER_ID, MCP_NAME
        )
        assert stored is not None
        fake_mcp.require_bearer({stored.access_token})
        fake_mcp.reset()

        tools = await get_mcp_tools(server_names=[MCP_NAME], user_id=USER_ID)
        assert sorted(t.name for t in tools) == ["add", "echo"], (
            "discovery was refused, so the gate is rejecting the agent's token"
        )

        set_mcp_auth_context(None, None, USER_ID)
        add = next(t for t in tools if t.name == "add")
        result = await add.ainvoke({"a": 2, "b": 3})

        assert "5" in str(result)
        assert fake_mcp.seen_authorizations == {f"Bearer {stored.access_token}"}
        assert ("add", {"a": 2, "b": 3}) in fake_mcp.tool_calls

    async def test_a_tool_call_with_the_wrong_token_is_refused(
        self,
        live_services: None,
        dcr_config: Any,
        agent_name: str,
        fake_mcp: FakeMcpServer,
        callback_client: TestClient,
    ) -> None:
        """The negative half: the gate must really be able to say no.

        Without this, the test above could pass against a gate that accepts
        everything, which is exactly the flaw it exists to close.
        """
        from deep_agent.aegra.mcp import get_mcp_tools

        code, state = _follow_authorize(await _connect())
        callback_client.get(
            "/mcp/oauth/callback", params={"code": code, "state": state}
        )
        fake_mcp.require_bearer({"a-token-the-idp-never-issued"})

        tools = await get_mcp_tools(server_names=[MCP_NAME], user_id=USER_ID)

        assert [t.name for t in tools] == ["mcp__dcr_mcp_auth"], (
            "a refused token should fall back to the auth placeholder"
        )

    async def test_before_authorization_only_a_placeholder_tool_is_offered(
        self, live_services: None, dcr_config: Any, agent_name: str
    ) -> None:
        """Unauthenticated dcr servers get a placeholder, not real tools."""
        from deep_agent.aegra.mcp import get_mcp_tools

        tools = await get_mcp_tools(server_names=[MCP_NAME], user_id="never-authed")
        names = [t.name for t in tools]
        assert names, "expected an auth placeholder tool"
        assert all(n.startswith("mcp__") for n in names), names
        assert "echo" not in names


class TestDcr04FailureHandling:
    """TC-DCR-04: registration failures report clearly and do not crash."""

    async def test_rejected_registration_raises_502_with_the_server_reason(
        self,
        live_services: None,
        dcr_config: Any,
        agent_name: str,
        fake_auth: FakeAuthServer,
    ) -> None:
        fake_auth.failures.reject_registration = True

        with pytest.raises(HTTPException) as caught:
            await _connect()

        assert caught.value.status_code == 502
        assert "registration failed" in str(caught.value.detail).lower()
        assert "invalid_client_metadata" in str(caught.value.detail)

    async def test_a_response_without_client_id_raises_502(
        self,
        live_services: None,
        dcr_config: Any,
        agent_name: str,
        fake_auth: FakeAuthServer,
    ) -> None:
        fake_auth.failures.registration_omits_client_id = True

        with pytest.raises(HTTPException) as caught:
            await _connect()

        assert caught.value.status_code == 502
        assert "missing client_id" in str(caught.value.detail)

    async def test_nothing_is_persisted_when_registration_fails(
        self,
        live_services: None,
        dcr_config: Any,
        agent_name: str,
        fake_auth: FakeAuthServer,
    ) -> None:
        """A failed registration must not leave a half-written row behind."""
        fake_auth.failures.reject_registration = True
        with pytest.raises(HTTPException):
            await _connect()

        store = await _store(agent_name)
        assert await store.get_client(agent_name, MCP_NAME) is None

    async def test_an_unreachable_registration_endpoint_does_not_raise_502(
        self, live_services: None, dcr_config: Any, agent_name: str
    ) -> None:
        """Pins today's behaviour, which differs from the rejection path.

        Only ``resp.is_success`` is checked, so a transport error propagates as
        an httpx exception rather than the 502 ``HTTPException`` a rejection
        produces. Recorded in the runbook as an inconsistency, not fixed here:
        this ticket verifies, it does not repair.
        """
        from tests.integration.mcp.fake_auth_server import FakeAuthServer as _FAS

        dead = _FAS()  # constructed, never started: the port is closed
        dcr_config(
            oauth={
                "registration_endpoint": f"{dead.base_url}/register",
                "authorization_endpoint": f"{dead.base_url}/authorize",
                "token_endpoint": f"{dead.base_url}/token",
            }
        )

        # The transport error propagates raw rather than becoming the 502
        # HTTPException a rejection produces. If this ever raises
        # HTTPException instead, the inconsistency has been fixed and both
        # this test and the runbook finding should be updated.
        with pytest.raises(httpx.ConnectError, match="All connection attempts failed"):
            await _connect()
