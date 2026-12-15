"""TC-SSO-01 .. TC-SSO-04 — the SSO MCP flow, end to end (RHITAIF-1478).

In ``sso`` mode the agent forwards the end user's own Bearer token to the MCP
server. There is no token store and no authorization server in this path, so
these cases exercise connection, discovery, propagation and expiry only.

What these tests pin, and why it matters for TC-SSO-04: ``sso`` mode never
raises ``NeedsAuthorization`` and never gets an auth placeholder tool, because
the placeholder is injected only for ``oauth`` and ``dcr``
(``mcp.py:965-982``). On an auth failure ``_connect_single_server`` logs and
contributes no tools (``mcp.py:745-763``), so the tool silently disappears
rather than prompting the user. These tests assert **today's** behaviour. The
absence of an SSO re-auth prompt is recorded in the runbook as a finding, not
silently treated as correct.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.integration.mcp.fake_mcp_server import FakeMcpServer

pytestmark = pytest.mark.integration

MCP_NAME = "sso-mcp"


@pytest.fixture()
def sso_servers(fake_mcp: FakeMcpServer, mcp_config: Any) -> None:
    """Register the fake MCP server in mcp.json as an sso-mode server."""
    mcp_config(
        {
            MCP_NAME: {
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


async def _tools(sso_token: str | None, user_id: str = "u-1") -> list[Any]:
    from deep_agent.aegra.mcp import get_mcp_tools

    return await get_mcp_tools(
        sso_token=sso_token, server_names=[MCP_NAME], user_id=user_id
    )


class TestSso01ConnectionAndDiscovery:
    """TC-SSO-01: initialization, connection, and tool schema discovery."""

    async def test_connects_and_discovers_both_tools(
        self, sso_servers: None, fake_mcp: FakeMcpServer, signed_jwt: Any
    ) -> None:
        tools = await _tools(signed_jwt())
        assert sorted(t.name for t in tools) == ["add", "echo"]

    async def test_discovered_schema_carries_the_declared_parameters(
        self, sso_servers: None, signed_jwt: Any
    ) -> None:
        """Discovery must bring the real input schema, not just a name."""
        tools = await _tools(signed_jwt())
        add = next(t for t in tools if t.name == "add")
        schema = add.args_schema
        properties = (
            schema.get("properties", {})
            if isinstance(schema, dict)
            else schema.model_json_schema().get("properties", {})
        )
        assert set(properties) == {"a", "b"}

    async def test_an_unreachable_server_yields_no_tools_without_raising(
        self, mcp_config: Any, signed_jwt: Any
    ) -> None:
        """Connection failures are logged, never raised (mcp.py:745-763)."""
        mcp_config(
            {
                MCP_NAME: {
                    # Port 1 is reserved and never listening.
                    "url": "http://127.0.0.1:1/mcp/",
                    "transport": "streamable_http",
                    "enabled": True,
                    "auth": True,
                    "auth_mode": "sso",
                    "timeout": 3,
                }
            }
        )
        assert await _tools(signed_jwt()) == []


class TestSso02TokenPropagation:
    """TC-SSO-02: the user's identity reaches the MCP server's headers."""

    async def test_the_users_bearer_reaches_the_server_verbatim(
        self, sso_servers: None, fake_mcp: FakeMcpServer, signed_jwt: Any
    ) -> None:
        token = signed_jwt()
        await _tools(token)
        assert fake_mcp.last_authorization == f"Bearer {token}"

    async def test_two_users_tokens_do_not_cross(
        self, sso_servers: None, fake_mcp: FakeMcpServer, signed_jwt: Any
    ) -> None:
        """Per-user caching must not serve user B with user A's credentials."""
        token_a = signed_jwt(subject="alice")
        token_b = signed_jwt(subject="bob")

        await _tools(token_a, user_id="alice")
        fake_mcp.reset()
        await _tools(token_b, user_id="bob")

        assert fake_mcp.seen_authorizations == {f"Bearer {token_b}"}

    async def test_a_server_demanding_a_bearer_rejects_a_tokenless_connect(
        self, sso_servers: None, fake_mcp: FakeMcpServer
    ) -> None:
        fake_mcp.require_bearer()
        assert await _tools(None) == []


class TestSso03ToolInvocation:
    """TC-SSO-03: execute a tool with SSO credentials and check the payload."""

    async def test_tool_executes_and_returns_the_expected_payload(
        self, sso_servers: None, fake_mcp: FakeMcpServer, signed_jwt: Any
    ) -> None:
        tools = await _tools(signed_jwt())
        echo = next(t for t in tools if t.name == "echo")
        result = await echo.ainvoke({"text": "ping"})
        assert "echo:ping" in str(result)

    async def test_arguments_arrive_at_the_server_unmangled(
        self, sso_servers: None, fake_mcp: FakeMcpServer, signed_jwt: Any
    ) -> None:
        tools = await _tools(signed_jwt())
        add = next(t for t in tools if t.name == "add")
        result = await add.ainvoke({"a": 17, "b": 25})
        assert ("add", {"a": 17, "b": 25}) in fake_mcp.tool_calls
        assert "42" in str(result)

    async def test_invocation_is_authorized_with_the_same_token(
        self, sso_servers: None, fake_mcp: FakeMcpServer, signed_jwt: Any
    ) -> None:
        """The tool call, not just discovery, must carry the credential."""
        token = signed_jwt()
        fake_mcp.require_bearer({token})
        tools = await _tools(token)
        echo = next(t for t in tools if t.name == "echo")
        assert "echo:ok" in str(await echo.ainvoke({"text": "ok"}))


class TestSso04SessionExpiryAndReauth:
    """TC-SSO-04: what actually happens when the SSO token stops working.

    These pin today's behaviour. See the module docstring: there is no SSO
    re-auth prompt, by design of the current code.
    """

    async def test_a_rejected_token_removes_the_tools_without_crashing(
        self, sso_servers: None, fake_mcp: FakeMcpServer, signed_jwt: Any
    ) -> None:
        fake_mcp.require_bearer({"only-this-token"})
        tools = await _tools(signed_jwt())
        assert tools == [], "an auth failure must degrade to no tools, not raise"

    async def test_no_auth_placeholder_tool_is_offered_for_sso(
        self, sso_servers: None, fake_mcp: FakeMcpServer, signed_jwt: Any
    ) -> None:
        """The documented asymmetry: placeholders exist only for oauth/dcr.

        If this ever starts failing, SSO has gained a re-auth path and the
        runbook's recorded gap is stale.
        """
        fake_mcp.require_bearer({"only-this-token"})
        tools = await _tools(signed_jwt())
        assert not [t for t in tools if t.name.startswith("mcp__")]

    async def test_a_failed_user_does_not_block_a_different_valid_user(
        self, sso_servers: None, fake_mcp: FakeMcpServer, signed_jwt: Any
    ) -> None:
        """A bad token for one user must not break a different user.

        Note this is cross-user, not recovery: the tool cache is keyed per
        user (``mcp._cached_tools``), so this does not show the *same*
        user's session recovering. That case is not covered.
        """
        good = signed_jwt()
        fake_mcp.require_bearer({good})

        assert await _tools(signed_jwt(subject="stale"), user_id="u-expired") == []
        recovered = await _tools(good, user_id="u-recovered")

        assert sorted(t.name for t in recovered) == ["add", "echo"]

    async def test_an_expired_jwt_is_still_forwarded_not_swallowed(
        self, sso_servers: None, fake_mcp: FakeMcpServer, signed_jwt: Any
    ) -> None:
        """get_mcp_tools forwards the caller's token as-is.

        Its docstring states the caller is responsible for refreshing. This
        test documents that contract: an already-expired JWT is handed to the
        MCP server rather than being refreshed or rejected locally, so the
        server is the component that decides.
        """
        expired = signed_jwt(expires_in=-3600)
        await _tools(expired)
        assert fake_mcp.last_authorization == f"Bearer {expired}"
