"""The `/mcp/oauth/connections` contract, pinned agent-side.

This route is what template-ui polls to render the MCP settings page, and
until now **no agent test touched it**: `has_valid_token`
(`mcp_auth.py:121-136`) sat at 0% with the whole suite green. The only thing
pinning the response shape was the UI's live suite, which runs on one
developer's machine and in no CI job.

That is the shape of defect this ticket keeps finding: a field the UI depends
on, which the agent could rename with every test on both sides still passing.
Two reviewers flagged it independently.

What is asserted here is the **envelope and the field set**, not the values,
because the values come from whatever `mcp.json` the deployment carries.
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

USER_ID = "connections-user-1"

# The exact keys template-ui reads. `OAuthConnections.tsx` renders
# `display_name` (falling back to `mcp_name`), branches on `connected`, and
# shows `auth_mode` as a badge; `mcp-oauth-api.ts` declares `description`
# required. Adding a key here is fine; removing or renaming one is a
# breaking change for the UI and must fail this test.
_REQUIRED_ROW_KEYS = {
    "mcp_name",
    "auth_mode",
    "connected",
    "display_name",
    "description",
}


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


@pytest.fixture
def three_mode_config(
    fake_mcp: FakeMcpServer,
    fake_auth: FakeAuthServer,
    mcp_config: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One server per auth mode, including the sso one the route must hide."""
    monkeypatch.setenv("CONN_CLIENT_SECRET", "conn-secret")
    oauth = fake_auth.oauth_config(scopes=["openid"])
    oauth["client_id"] = "conn-oauth-client"
    oauth["client_secret_env"] = "CONN_CLIENT_SECRET"
    mcp_config(
        {
            "conn-oauth-mcp": {
                "url": fake_mcp.url,
                "transport": "streamable_http",
                "enabled": True,
                "auth": True,
                "auth_mode": "oauth",
                "display_name": "Conn OAuth",
                "description": "oauth service",
                "timeout": 10,
                "oauth": oauth,
            },
            "conn-dcr-mcp": {
                "url": fake_mcp.url,
                "transport": "streamable_http",
                "enabled": True,
                "auth": True,
                "auth_mode": "dcr",
                "display_name": "Conn DCR",
                "timeout": 10,
                "oauth": fake_auth.oauth_config(scopes=["openid"]),
            },
            "conn-sso-mcp": {
                "url": fake_mcp.url,
                "transport": "streamable_http",
                "enabled": True,
                "auth": True,
                "auth_mode": "sso",
                "display_name": "Conn SSO",
                "timeout": 10,
            },
        }
    )


class TestConnectionsContract:
    async def test_the_envelope_is_an_object_with_a_connections_list(
        self, live_services: None, three_mode_config: None, agent_name: str
    ) -> None:
        """The UI does `body.connections`, not `body` (`mcp-oauth-api.ts:45`)."""
        from deep_agent.aegra.mcp_oauth_handlers import handle_mcp_connections

        result = await handle_mcp_connections(USER_ID)

        assert isinstance(result, dict)
        assert "connections" in result
        assert isinstance(result["connections"], list)

    async def test_every_row_carries_exactly_the_keys_the_ui_reads(
        self, live_services: None, three_mode_config: None, agent_name: str
    ) -> None:
        from deep_agent.aegra.mcp_oauth_handlers import handle_mcp_connections

        rows = (await handle_mcp_connections(USER_ID))["connections"]

        assert rows, "no connections returned; the fixture config did not load"
        for row in rows:
            missing = _REQUIRED_ROW_KEYS - set(row)
            assert not missing, f"row {row.get('mcp_name')!r} is missing {missing}"

    async def test_display_name_and_description_are_strings_never_null(
        self, live_services: None, three_mode_config: None, agent_name: str
    ) -> None:
        """The UI falls back on falsy, but a null would break `.toLowerCase()`
        style use and is not what the handler promises."""
        from deep_agent.aegra.mcp_oauth_handlers import handle_mcp_connections

        for row in (await handle_mcp_connections(USER_ID))["connections"]:
            assert isinstance(row["display_name"], str)
            assert isinstance(row["description"], str)
            assert isinstance(row["connected"], bool)

    async def test_sso_servers_are_never_returned(
        self, live_services: None, three_mode_config: None, agent_name: str
    ) -> None:
        """The config has an sso server; this route must not expose it.

        `_interactive_oauth_servers` filters to `{oauth, dcr}`. The UI has no
        SSO surface because of this line, which is why the ticket's "all 3
        auth types in template-ui" is not achievable. Pinned here so the
        constraint is asserted on the side that owns it.
        """
        from deep_agent.aegra.mcp_oauth_handlers import handle_mcp_connections

        rows = (await handle_mcp_connections(USER_ID))["connections"]
        modes = {r["auth_mode"] for r in rows}

        assert modes <= {"oauth", "dcr"}, f"an unexpected auth_mode leaked: {modes}"
        assert "conn-sso-mcp" not in {r["mcp_name"] for r in rows}

    async def test_an_unauthenticated_user_sees_connected_false(
        self, live_services: None, three_mode_config: None, agent_name: str
    ) -> None:
        """Exercises `has_valid_token` (`mcp_auth.py:121-136`), 0% before this."""
        from deep_agent.aegra.mcp_oauth_handlers import handle_mcp_connections

        rows = (await handle_mcp_connections("never-authorized-user"))["connections"]

        assert rows
        assert all(r["connected"] is False for r in rows)

    async def test_the_http_route_rejects_an_unauthenticated_request(
        self,
        live_services: None,
        three_mode_config: None,
        agent_name: str,
        route_client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The auth gate the direct-handler tests bypass entirely.

        Every other test in this file calls `handle_mcp_connections()`, which
        never sees `_authenticated_user_id` (`mcp_routes.py:15-40`). Writing
        the first HTTP test surfaced this immediately: the route 401s. An
        auth regression here would leave all six handler tests green while
        the UI could not load the page.
        """
        from deep_agent.aegra import auth as agent_auth

        monkeypatch.setattr(agent_auth, "ENABLE_AUTH", True)

        resp = route_client.get("/mcp/oauth/connections")

        assert resp.status_code == 401
        assert "Authorization" in resp.text

    async def test_the_http_route_returns_the_same_contract(
        self,
        live_services: None,
        three_mode_config: None,
        agent_name: str,
        route_client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Through `GET /mcp/oauth/connections`, not the handler directly.

        This pins the HTTP path, the `JSONResponse` wrap and the serialised
        field names (`mcp_routes.py:112-119`). A path rename would keep the
        six handler tests green while the UI 404s.

        Auth is disabled the way a local dev agent disables it, which routes
        through the real `DEV_USER_ID` branch rather than skipping the gate.
        """
        from deep_agent.aegra import auth as agent_auth

        monkeypatch.setattr(agent_auth, "ENABLE_AUTH", False)
        monkeypatch.setattr(agent_auth, "ENVIRONMENT", "development")

        resp = route_client.get("/mcp/oauth/connections")

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert isinstance(body, dict)
        assert isinstance(body.get("connections"), list)
        assert body["connections"], "the route returned no rows"

        for row in body["connections"]:
            missing = _REQUIRED_ROW_KEYS - set(row)
            assert not missing, f"row {row.get('mcp_name')!r} is missing {missing}"
            assert row["auth_mode"] in {"oauth", "dcr"}

    async def test_the_auth_bypass_is_refused_in_production(
        self,
        live_services: None,
        three_mode_config: None,
        agent_name: str,
        route_client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """`ENABLE_AUTH=false` must not be honoured in production.

        `run_mcp_api_server.py` exists precisely to run these routes with auth
        off, so the guard that stops that reaching production is worth a test.
        """
        from deep_agent.aegra import auth as agent_auth

        monkeypatch.setattr(agent_auth, "ENABLE_AUTH", False)
        monkeypatch.setattr(agent_auth, "ENVIRONMENT", "production")

        resp = route_client.get("/mcp/oauth/connections")

        assert resp.status_code == 500
        assert "bypass" in resp.text.lower()

    async def test_connected_flips_to_true_after_a_real_authorization(
        self,
        live_services: None,
        three_mode_config: None,
        agent_name: str,
        route_client: TestClient,
    ) -> None:
        """The other half of `has_valid_token`, and the state the UI renders.

        Without this the route could hardcode `False` and every other
        assertion here would still pass.
        """
        from deep_agent.aegra.mcp_oauth_handlers import (
            handle_mcp_connect,
            handle_mcp_connections,
        )

        url = (await handle_mcp_connect(USER_ID, "conn-oauth-mcp"))["authorize_url"]
        redirect = httpx.get(url, follow_redirects=False)
        query = parse_qs(urlparse(redirect.headers["location"]).query)
        resp = route_client.get(
            "/mcp/oauth/callback",
            params={"code": query["code"][0], "state": query["state"][0]},
        )
        assert resp.status_code == 200, resp.text

        rows = {
            r["mcp_name"]: r
            for r in (await handle_mcp_connections(USER_ID))["connections"]
        }

        assert rows["conn-oauth-mcp"]["connected"] is True
        assert rows["conn-dcr-mcp"]["connected"] is False, (
            "authorizing one MCP must not mark the others connected"
        )


class TestStatusRoute:
    """`GET /mcp/{name}/status`, the other endpoint the UI polls.

    `InterruptBanner.tsx` reads `connected` from here to decide whether the
    Connect prompt in the chat flow can be dismissed. A round-3 reviewer
    flagged that nothing pinned it: `handle_mcp_status` had no integration
    test, so a rename of `connected` would leave every test on both sides
    green while the banner stuck forever.
    """

    async def test_an_unauthorized_user_is_reported_not_connected(
        self, live_services: None, three_mode_config: None, agent_name: str
    ) -> None:
        from deep_agent.aegra.mcp_oauth_handlers import handle_mcp_status

        result = await handle_mcp_status("never-authorized", "conn-oauth-mcp")

        assert result == {"mcp_name": "conn-oauth-mcp", "connected": False}

    async def test_status_flips_after_a_real_authorization(
        self,
        live_services: None,
        three_mode_config: None,
        agent_name: str,
        route_client: TestClient,
    ) -> None:
        """Without this the endpoint could hardcode False and still pass."""
        from deep_agent.aegra.mcp_oauth_handlers import (
            handle_mcp_connect,
            handle_mcp_status,
        )

        url = (await handle_mcp_connect(USER_ID, "conn-oauth-mcp"))["authorize_url"]
        redirect = httpx.get(url, follow_redirects=False)
        query = parse_qs(urlparse(redirect.headers["location"]).query)
        resp = route_client.get(
            "/mcp/oauth/callback",
            params={"code": query["code"][0], "state": query["state"][0]},
        )
        assert resp.status_code == 200, resp.text

        after = await handle_mcp_status(USER_ID, "conn-oauth-mcp")
        other = await handle_mcp_status(USER_ID, "conn-dcr-mcp")

        assert after["connected"] is True
        assert other["connected"] is False, (
            "authorizing one MCP must not mark another connected"
        )

    async def test_the_http_status_route_returns_the_same_two_keys(
        self,
        live_services: None,
        three_mode_config: None,
        agent_name: str,
        route_client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Over HTTP, which is how the UI reaches it."""
        from deep_agent.aegra import auth as agent_auth

        monkeypatch.setattr(agent_auth, "ENABLE_AUTH", False)
        monkeypatch.setattr(agent_auth, "ENVIRONMENT", "development")

        resp = route_client.get("/mcp/conn-oauth-mcp/status")

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert set(body) == {"mcp_name", "connected"}
        assert body["mcp_name"] == "conn-oauth-mcp"
        assert isinstance(body["connected"], bool)
