"""The post-authorization resume chain — the step TC-OAuth-01 stops short of.

The ticket's OAuth case ends at "token exchange". Production carries on, and
the continuation is where a known regression class lives:

1. An unauthenticated ``oauth``/``dcr`` server contributes an auth placeholder
   tool named ``mcp__<safe_name>`` instead of its real tools
   (``mcp.py:965-982``).
2. The model calls it. The stub raises ``NeedsAuthorization``
   (``mcp.py:602-606``), which is wrapped into a LangGraph interrupt so the UI
   can show a Connect button.
3. The user authorizes. The callback invalidates the MCP tool cache and the
   graph cache (``mcp_oauth_handlers.py:346-356``).
4. The graph cache key hashes ``[t.name for t in tools]``
   (``graph.py:461-474``). The placeholder's name has now disappeared from
   that list, so the key changes and the graph is rebuilt.
5. The interrupt resumes and replays the original call, against a graph whose
   tool list no longer contains ``mcp__<safe_name>``.

Scope note: this is inside the ticket by its own acceptance criteria,
"Successful and failed tool execution scenarios verified with appropriate
error handling and status updates in template-ui". A tool call failing
straight after a successful token exchange is that scenario.

These tests assert the *mechanism* at each link. They do not drive a live LLM.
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

MCP_NAME = "resume-mcp"
PLACEHOLDER = "mcp__resume_mcp_auth"
USER_ID = "resume-user-1"


@pytest.fixture()
def resume_config(
    fake_mcp: FakeMcpServer,
    fake_auth: FakeAuthServer,
    mcp_config: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RESUME_CLIENT_SECRET", "resume-secret")
    oauth = fake_auth.oauth_config(scopes=["openid"])
    oauth["client_id"] = "resume-client"
    oauth["client_secret_env"] = "RESUME_CLIENT_SECRET"
    mcp_config(
        {
            MCP_NAME: {
                "url": fake_mcp.url,
                "transport": "streamable_http",
                "enabled": True,
                "auth": True,
                "auth_mode": "oauth",
                "description": "Resume test services",
                "ssl_verify": False,
                "timeout": 10,
                "oauth": oauth,
            }
        }
    )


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


async def _tool_names(user_id: str = USER_ID) -> list[str]:
    from deep_agent.aegra.mcp import get_mcp_tools

    tools = await get_mcp_tools(server_names=[MCP_NAME], user_id=user_id)
    return [t.name for t in tools]


async def _authorize(route_client: TestClient, user_id: str = USER_ID) -> None:
    from deep_agent.aegra.mcp_oauth_handlers import handle_mcp_connect

    url = (await handle_mcp_connect(user_id, MCP_NAME))["authorize_url"]
    redirect = httpx.get(url, follow_redirects=False)
    query = parse_qs(urlparse(redirect.headers["location"]).query)
    resp = route_client.get(
        "/mcp/oauth/callback",
        params={"code": query["code"][0], "state": query["state"][0]},
    )
    assert resp.status_code == 200, resp.text


class TestStep1PlaceholderInjection:
    """Before authorization, the server offers a placeholder, not its tools."""

    async def test_placeholder_replaces_the_real_tools(
        self, live_services: None, resume_config: None, agent_name: str
    ) -> None:
        assert await _tool_names() == [PLACEHOLDER]

    async def test_the_placeholder_describes_the_service_to_the_model(
        self, live_services: None, resume_config: None, agent_name: str
    ) -> None:
        """The description is how the model knows to call it at all."""
        from deep_agent.aegra.mcp import get_mcp_tools

        tools = await get_mcp_tools(server_names=[MCP_NAME], user_id=USER_ID)
        assert "Resume test services" in tools[0].description


class TestStep2InterruptOnCall:
    """Calling the placeholder must raise, so the UI can prompt."""

    async def test_calling_the_placeholder_raises_needs_authorization(
        self, live_services: None, resume_config: None, agent_name: str
    ) -> None:
        from deep_agent.aegra.mcp import get_mcp_tools, set_mcp_auth_context
        from deep_agent.aegra.mcp_auth import NeedsAuthorization

        tools = await get_mcp_tools(server_names=[MCP_NAME], user_id=USER_ID)
        set_mcp_auth_context(None, None, USER_ID)

        with pytest.raises(NeedsAuthorization):
            await tools[0].coroutine(query="anything")

    async def test_the_error_names_the_mcp_so_the_ui_knows_what_to_connect(
        self, live_services: None, resume_config: None, agent_name: str
    ) -> None:
        from deep_agent.aegra.mcp import get_mcp_tools, set_mcp_auth_context
        from deep_agent.aegra.mcp_auth import NeedsAuthorization

        tools = await get_mcp_tools(server_names=[MCP_NAME], user_id=USER_ID)
        set_mcp_auth_context(None, None, USER_ID)

        with pytest.raises(NeedsAuthorization) as caught:
            await tools[0].coroutine(query="anything")
        assert MCP_NAME in str(caught.value)


class TestStep3CallbackInvalidatesCaches:
    """The callback must flush the stale tool list, or nothing else works."""

    async def test_the_cached_placeholder_list_is_dropped_after_authorizing(
        self,
        live_services: None,
        resume_config: None,
        agent_name: str,
        route_client: TestClient,
    ) -> None:
        from deep_agent.aegra import mcp

        assert await _tool_names() == [PLACEHOLDER]
        assert mcp._cached_tools, "precondition: the list should be cached"

        await _authorize(route_client)

        cached_names = [t.name for tools in mcp._cached_tools.values() for t in tools]
        assert PLACEHOLDER not in cached_names, (
            "the placeholder survived in the tool cache, so a rebuilt graph "
            "would still advertise a tool that no longer works"
        )


class TestStep4ToolSetChangesAcrossAuthorization:
    """The tool names before and after must differ; that is the cache key."""

    async def test_real_tools_replace_the_placeholder(
        self,
        live_services: None,
        resume_config: None,
        agent_name: str,
        route_client: TestClient,
    ) -> None:
        before = await _tool_names()
        await _authorize(route_client)
        after = await _tool_names()

        assert before == [PLACEHOLDER]
        assert sorted(after) == ["add", "echo"]

    async def test_the_graph_fingerprint_changes_with_the_tool_names(
        self,
        live_services: None,
        resume_config: None,
        agent_name: str,
        route_client: TestClient,
    ) -> None:
        """Pins the mechanism that forces the rebuild (graph.py:461-474).

        If tool names ever stop feeding the fingerprint, the graph would be
        reused after authorization and the user would keep seeing the
        placeholder. This test is the guard for that.
        """
        from deep_agent.aegra.graph import _graph_fingerprint

        before = await _tool_names()
        await _authorize(route_client)
        after = await _tool_names()

        common: dict[str, Any] = {
            "hitl_enabled": False,
            "hitl_mode": "",
            "hitl_exclude": [],
            "temperature": 0.0,
            "max_tokens": None,
            "mcp_names": [MCP_NAME],
            "resource_uris": None,
            "location": None,
            "compaction_threshold": None,
        }
        fp_before = _graph_fingerprint("m", "p", before, **common)
        fp_after = _graph_fingerprint("m", "p", after, **common)

        assert fp_before != fp_after, (
            "the graph cache key did not change when the tool set did, so the "
            "graph would not be rebuilt after authorization"
        )


class TestStep5TheReplayGap:
    """The *precondition* for the replay regression, not the replay itself.

    An earlier docstring claimed this was "demonstrated". It is not: nothing
    here creates a checkpoint or submits a resume command, so no interrupt is
    ever replayed. What these tests do prove is the condition that makes the
    replay fail, namely that the placeholder name is gone from the rebuilt
    graph. Driving an actual interrupt-resume cycle would need a live
    LangGraph checkpointer and is not covered.
    """

    async def test_the_placeholder_name_is_absent_after_authorization(
        self,
        live_services: None,
        resume_config: None,
        agent_name: str,
        route_client: TestClient,
    ) -> None:
        """A pending interrupt replays a call to a name that is now gone.

        This is the condition behind ``mcp__<server> is not a valid tool, try
        one of [...]`` (RHITAIF-1062). The resumed call carries the
        placeholder's name; the rebuilt graph only has ``add`` and ``echo``.
        """
        await _tool_names()  # placeholder era
        await _authorize(route_client)
        after = await _tool_names()

        assert PLACEHOLDER not in after
        assert sorted(after) == ["add", "echo"]

    async def test_the_real_tool_works_once_authorized(
        self,
        live_services: None,
        resume_config: None,
        agent_name: str,
        fake_mcp: FakeMcpServer,
        route_client: TestClient,
    ) -> None:
        """The happy path the user should reach after pressing Connect."""
        from deep_agent.aegra.mcp import get_mcp_tools, set_mcp_auth_context

        await _tool_names()
        await _authorize(route_client)

        tools = await get_mcp_tools(server_names=[MCP_NAME], user_id=USER_ID)
        set_mcp_auth_context(None, None, USER_ID)
        echo = next(t for t in tools if t.name == "echo")

        assert "echo:resumed" in str(await echo.ainvoke({"text": "resumed"}))
