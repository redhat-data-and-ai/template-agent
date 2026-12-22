"""Self-checks for the RHITAIF-1478 harness.

These do not test the agent. They test the test harness, because every case in
this suite is only as trustworthy as the fixtures underneath it. Three things
have to hold:

* the fake MCP server speaks the protocol the agent's client actually uses
* the auth gate genuinely rejects, rather than being decorative
* global state does not leak from one test into the next

The contamination check is the important one. It is written as a deliberate
pair of tests that would pass individually and fail as a pair if the reset
fixture were removed.
"""

from __future__ import annotations

import pytest
from langchain_mcp_adapters.client import MultiServerMCPClient

from tests.integration.mcp.fake_auth_server import FakeAuthServer
from tests.integration.mcp.fake_mcp_server import FakeMcpServer

pytestmark = pytest.mark.integration


async def _tools_from(server: FakeMcpServer, token: str | None = None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    client = MultiServerMCPClient(
        {
            "fake": {
                "url": server.url,
                "transport": "streamable_http",
                "headers": headers,
            }
        }
    )
    return await client.get_tools()


class TestFakeMcpServer:
    """The server must answer the real client, not a simplified stand-in."""

    async def test_real_client_discovers_tools(self, fake_mcp: FakeMcpServer) -> None:
        tools = await _tools_from(fake_mcp)
        assert sorted(t.name for t in tools) == ["add", "echo"]

    async def test_tool_executes_and_returns_payload(
        self, fake_mcp: FakeMcpServer
    ) -> None:
        tools = await _tools_from(fake_mcp)
        echo = next(t for t in tools if t.name == "echo")
        result = await echo.ainvoke({"text": "hello"})
        assert "echo:hello" in str(result)
        assert ("echo", {"text": "hello"}) in fake_mcp.tool_calls

    async def test_authorization_header_arrives_verbatim(
        self, fake_mcp: FakeMcpServer
    ) -> None:
        """The mechanism behind TC-SSO-02."""
        await _tools_from(fake_mcp, token="abc-123")
        assert fake_mcp.last_authorization == "Bearer abc-123"

    async def test_request_count_collapses_the_307_pair(
        self, fake_mcp: FakeMcpServer
    ) -> None:
        """The client posts to /mcp/ and follows a 307, hitting us twice."""
        await _tools_from(fake_mcp)
        raw_hits = len(fake_mcp.requests)
        assert fake_mcp.request_count() < raw_hits, (
            "request_count must de-duplicate the redirect pair, "
            f"saw {fake_mcp.request_count()} vs {raw_hits} raw"
        )


class TestAuthGate:
    """A gate that never rejects would make every auth assertion meaningless."""

    async def test_missing_token_is_rejected(self, fake_mcp: FakeMcpServer) -> None:
        fake_mcp.require_bearer({"good-token"})
        # The client runs the handshake in a task group, so the 401 arrives
        # wrapped. Asserting on the inner status is what makes this a proof
        # that the gate rejected, rather than that anything at all went wrong.
        with pytest.raises(ExceptionGroup) as caught:
            await _tools_from(fake_mcp)
        assert "401 Unauthorized" in str(caught.value.exceptions[0])

    async def test_wrong_token_is_rejected(self, fake_mcp: FakeMcpServer) -> None:
        fake_mcp.require_bearer({"good-token"})
        with pytest.raises(ExceptionGroup) as caught:
            await _tools_from(fake_mcp, token="wrong-token")
        assert "401 Unauthorized" in str(caught.value.exceptions[0])

    async def test_correct_token_is_accepted(self, fake_mcp: FakeMcpServer) -> None:
        fake_mcp.require_bearer({"good-token"})
        tools = await _tools_from(fake_mcp, token="good-token")
        assert [t.name for t in tools]

    async def test_insufficient_scope_is_rejected(
        self, fake_mcp: FakeMcpServer
    ) -> None:
        fake_mcp.require_scope("tools:write", granted={"tok": {"tools:read"}})
        with pytest.raises(ExceptionGroup) as caught:
            await _tools_from(fake_mcp, token="tok")
        assert "401 Unauthorized" in str(caught.value.exceptions[0])

    async def test_sufficient_scope_is_accepted(self, fake_mcp: FakeMcpServer) -> None:
        fake_mcp.require_scope("tools:read", granted={"tok": {"tools:read"}})
        tools = await _tools_from(fake_mcp, token="tok")
        assert [t.name for t in tools]


class TestFakeAuthServer:
    """Registration, PKCE and the refresh grant, against the real request shapes."""

    async def test_dcr_registration_returns_a_client(
        self, fake_auth: FakeAuthServer
    ) -> None:
        import httpx

        async with httpx.AsyncClient() as client:
            resp = await client.post(
                fake_auth.registration_endpoint,
                json={
                    "client_name": "agent-mcp",
                    "redirect_uris": [
                        "http://agent.test.local:8000/mcp/oauth/callback"
                    ],
                    "grant_types": ["authorization_code", "refresh_token"],
                    "response_types": ["code"],
                },
            )
        assert resp.status_code == 201
        assert resp.json()["client_id"].startswith("dcr-client-")
        assert len(fake_auth.registration_requests) == 1

    async def test_registration_rejection_knob(self, fake_auth: FakeAuthServer) -> None:
        import httpx

        fake_auth.failures.reject_registration = True
        async with httpx.AsyncClient() as client:
            resp = await client.post(fake_auth.registration_endpoint, json={})
        assert resp.status_code == 400
        assert resp.json()["error"] == "invalid_client_metadata"

    async def test_pkce_rejects_a_mismatched_verifier(
        self, fake_auth: FakeAuthServer
    ) -> None:
        import httpx

        from tests.integration.mcp.fake_auth_server import _s256

        async with httpx.AsyncClient(follow_redirects=False) as client:
            resp = await client.get(
                fake_auth.authorization_endpoint,
                params={
                    "client_id": "c1",
                    "redirect_uri": "http://agent.test.local:8000/cb",
                    "code_challenge": _s256("the-real-verifier"),
                    "state": "s1",
                },
            )
            code = resp.headers["location"].split("code=")[1].split("&")[0]

            bad = await client.post(
                fake_auth.token_endpoint,
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": "http://agent.test.local:8000/cb",
                    "client_id": "c1",
                    "code_verifier": "the-wrong-verifier",
                },
            )
        assert bad.status_code == 400
        assert bad.json()["error"] == "invalid_grant"

    async def test_omit_scope_knob_drops_scope_from_the_response(
        self, fake_auth: FakeAuthServer
    ) -> None:
        """Drives the RFC 6749 section 5.1 case."""
        import httpx

        fake_auth.failures.omit_scope_in_response = True
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                fake_auth.token_endpoint,
                data={"grant_type": "client_credentials", "client_id": "c1"},
            )
        assert "scope" not in resp.json()
        assert resp.json()["access_token"].startswith("at-")


class TestGlobalStateIsolation:
    """Deliberate contamination pair: passes only because the reset runs.

    If ``reset_mcp_globals`` is removed, the second test sees the first test's
    poisoned breaker and cached tools.
    """

    async def test_a_poisons_every_global_it_can(self) -> None:
        from deep_agent.aegra import mcp, mcp_auth

        mcp._cached_tools["poison-user"] = ["stale-tool"]
        mcp._cached_tools_ts["poison-user"] = 1.0
        mcp._cached_connected_set["poison-user"] = {"ghost-server"}
        mcp._user_token_cache["poison-user"] = ("a", "b")
        mcp._SSO_TOKEN_URL = "http://poisoned.invalid/token"
        mcp._current_access_token.set("poison-token")
        mcp._current_user_id.set("poison-user")
        mcp_auth._default_resolver = object()  # type: ignore[assignment]

        assert mcp._cached_tools  # the poison is really there

    async def test_b_sees_none_of_it(self) -> None:
        from deep_agent.aegra import mcp, mcp_auth

        assert mcp._cached_tools == {}, "tool cache leaked across tests"
        assert mcp._cached_tools_ts == {}, "tool cache timestamps leaked"
        assert mcp._cached_connected_set == {}, "connected set leaked"
        assert mcp._user_token_cache == {}, "user token cache leaked"
        assert mcp._SSO_TOKEN_URL == "", "SSO token URL leaked"
        assert mcp._mcp_breaker is None, "circuit breaker leaked"
        assert mcp_auth._default_resolver is None, "resolver singleton leaked"
        # The contextvar assertions that used to sit here were deleted: they
        # could never fail. pytest-asyncio runs each test body inside
        # contextvars.copy_context() (plugin.py:563), so a .set() in test_a
        # never escapes its own context and test_b would pass with or without
        # the reset fixture. The reset at conftest.py:210-212 is still correct
        # for values set by *fixtures*, which do propagate; it just is not what
        # this pair proves.


class TestLiveServices:
    """The two real backends, so a skip is visible rather than silent."""

    def test_postgres_is_reachable_and_accepts_ddl(
        self, live_services: None, postgres_uri: str
    ) -> None:
        import psycopg

        with psycopg.connect(postgres_uri) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS _harness_probe (id int)")
            conn.execute("DROP TABLE _harness_probe")
            conn.commit()

    def test_redis_client_resolves_through_the_agent_module(
        self, live_services: None
    ) -> None:
        """Not just 'Redis is up': the agent's own accessor must find it.

        ``distributed_lock`` yields ``"no_redis"`` when this returns None, so
        every refresh test would run the degraded branch.
        """
        from deep_agent.aegra.redis import get_redis_client

        assert get_redis_client() is not None, (
            "the agent cannot see Redis, so distributed_lock would yield 'no_redis' "
            "and every token-refresh assertion would test the degraded path"
        )
