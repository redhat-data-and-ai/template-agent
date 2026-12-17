"""Unit tests for MCP tool auth wrapping and error handling."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from deepagents import create_deep_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool as make_tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from deep_agent.aegra import mcp, mcp_auth
from deep_agent.aegra.mcp_auth import NeedsAuthorization
from deep_agent.aegra.mcp_tool_auth import (
    _fix_stringified_json_args,
    _wrap_single_tool,
    build_mcp_auth_resume_middleware,
    wrap_mcp_tools_for_auth,
)
from deep_agent.src.capability import resolve_capability_manifest


def test_auth_resume_respects_mcp_scope_and_explicit_tool_names(monkeypatch):
    oauth = {"enabled": True, "auth_mode": "oauth"}
    monkeypatch.setattr(
        mcp,
        "_get_server_configs",
        lambda: {"gitlab-mcp": oauth, "jira-mcp": oauth},
    )
    assert build_mcp_auth_resume_middleware(["gitlab-mcp"], []) is None
    assert (
        build_mcp_auth_resume_middleware(["gitlab-mcp"], ["mcp__jira_mcp_auth"]) is None
    )

    middleware = build_mcp_auth_resume_middleware(["gitlab-mcp"], ["mcp__gitlab_mcp"])
    assert middleware is not None
    assert set(middleware.tools_by_name) == {"mcp__gitlab_mcp", "mcp__gitlab_mcp_auth"}

    placeholder = mcp._create_auth_placeholder_tool("gitlab-mcp", oauth)
    tools, manifest = resolve_capability_manifest(
        ["mcp__gitlab_mcp"], [placeholder], ["gitlab-mcp"]
    )
    assert tools == [placeholder]
    assert manifest.allows("mcp__gitlab_mcp_auth")


def test_auth_placeholder_name_does_not_shadow_another_servers_legacy_name(monkeypatch):
    oauth = {"enabled": True, "auth_mode": "oauth"}
    monkeypatch.setattr(
        mcp, "_get_server_configs", lambda: {"gitlab": oauth, "gitlab_auth": oauth}
    )

    current = mcp._create_auth_placeholder_tool("gitlab", oauth)
    legacy_target = mcp._create_auth_placeholder_tool("gitlab_auth", oauth)
    assert current.name == "mcp__gitlab-auth"

    tools, _ = resolve_capability_manifest(
        ["mcp__gitlab_auth"], [current, legacy_target], ["gitlab", "gitlab_auth"]
    )
    assert tools == [legacy_target]


class _ToolCallingModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        available = {entry.name for entry in tools}
        assert all(
            call["name"] in available for call in self.responses[self.i].tool_calls
        )
        return self


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("server_names", "auth_name"),
    [
        (["gitlab-mcp"], "mcp__gitlab_mcp_auth"),
        (["gitlab-mcp"], "mcp__gitlab_mcp"),
        (["gitlab_auth", "gitlab"], "mcp__gitlab_auth"),
    ],
)
async def test_auth_resume_runs_real_tool_after_graph_rebuild(
    monkeypatch, server_names, auth_name
):
    server = server_names[0]
    server_cfg = {"enabled": True, "auth_mode": "oauth"}
    monkeypatch.setattr(
        mcp, "_get_server_configs", lambda: dict.fromkeys(server_names, server_cfg)
    )
    auth_required = NeedsAuthorization(server, f"/mcp/{server}/connect")
    resolver = MagicMock()
    resolver.connect_url.return_value = auth_required.connect_url
    resolver.resolve = AsyncMock(side_effect=auth_required)
    monkeypatch.setattr(mcp_auth, "get_mcp_credential_resolver", lambda: resolver)
    user_context = mcp._current_user_id.set("user-1")

    @make_tool
    async def gitlab_list_merge_requests(state: str) -> str:
        """List merge requests in the requested state."""
        return f"Merge requests with state {state}: !42"

    saver = InMemorySaver()
    config = {"configurable": {"thread_id": "mcp-auth-resume"}}
    auth_call = AIMessage(
        content="",
        tool_calls=[
            {
                "name": auth_name,
                "args": {"query": "list all open MRs"},
                "id": "auth-call",
            }
        ],
    )
    placeholder = mcp._create_auth_placeholder_tool(server, server_cfg)
    placeholder = placeholder.model_copy(update={"name": auth_name})
    before = create_deep_agent(
        _ToolCallingModel(responses=[auth_call]),
        tools=wrap_mcp_tools_for_auth([placeholder]),
        checkpointer=saver,
    )
    try:
        pending = await before.ainvoke(
            {"messages": [("user", "list all open MRs")]}, config
        )
        interrupt = pending["__interrupt__"][0]
        assert json.loads(interrupt.value)["type"] == "mcp_auth_required"

        # A click without a usable credential leaves the run waiting for auth.
        resolver.resolve.side_effect = None
        resolver.resolve.return_value = ""
        pending = await before.ainvoke(
            Command(resume={interrupt.id: "continue"}), config
        )
        assert pending["__interrupt__"]
        assert not any(isinstance(msg, ToolMessage) for msg in pending["messages"])

        resolver.resolve.return_value = "oauth-access-token"
        mcp_call = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "gitlab_list_merge_requests",
                    "args": {"state": "opened"},
                    "id": "mr-call",
                }
            ],
        )
        auth_resume = build_mcp_auth_resume_middleware(server_names, None)
        assert auth_resume is not None
        after = create_deep_agent(
            _ToolCallingModel(responses=[mcp_call, AIMessage(content="Open MR !42")]),
            tools=[gitlab_list_merge_requests],
            middleware=[auth_resume],
            checkpointer=saver,
        )
        result = await after.ainvoke(
            Command(resume={pending["__interrupt__"][0].id: "continue"}), config
        )
        auth_result, mcp_result = (
            msg for msg in result["messages"] if isinstance(msg, ToolMessage)
        )
        assert (auth_result.name, auth_result.tool_call_id, auth_result.status) == (
            auth_name,
            "auth-call",
            "success",
        )
        assert "Continue the user's original request" in auth_result.content
        assert f"Successfully connected to {server}." in auth_result.content
        assert (mcp_result.tool_call_id, mcp_result.status) == ("mr-call", "success")
        assert mcp_result.content == "Merge requests with state opened: !42"
    finally:
        mcp._current_user_id.reset(user_context)


def _make_mock_tool(*, name: str = "gitlab_list_issues", coroutine=None):
    """Build a mock tool with the same shape as a StructuredTool."""
    tool = MagicMock()
    tool.name = name
    tool.coroutine = coroutine
    tool.func = None
    tool.args = {}
    tool.ainvoke = AsyncMock(return_value="ok")
    return tool


class TestSafeAinvoke:
    @pytest.mark.asyncio
    async def test_passthrough_on_success(self):
        tool = _make_mock_tool()
        tool.ainvoke = AsyncMock(return_value="success result")
        wrapped = _wrap_single_tool(tool)

        result = await wrapped.ainvoke(
            {"id": "call_1", "name": "gitlab_list_issues", "args": {}}
        )
        assert result == "success result"

    @pytest.mark.asyncio
    async def test_catches_generic_exception(self):
        tool = _make_mock_tool()
        tool.ainvoke = AsyncMock(
            side_effect=RuntimeError("GitLab API error: 403 Forbidden")
        )

        wrapped = _wrap_single_tool(tool)

        result = await wrapped.ainvoke(
            {"id": "call_2", "name": "gitlab_list_issues", "args": {}}
        )
        assert isinstance(result, ToolMessage)
        assert result.status == "error"
        assert "403 Forbidden" in result.content
        assert "[TOOL_ERROR]" in result.content
        assert result.tool_call_id == "call_2"
        assert result.name == "gitlab_list_issues"

    @pytest.mark.asyncio
    async def test_catches_mcp_error(self):
        """McpError (transport/protocol failure) is caught like any other exception."""
        try:
            from mcp.shared.exceptions import McpError
            from mcp.types import ErrorData

            exc = McpError(ErrorData(code=-1, message="server returned error"))
        except ImportError:
            exc = Exception("server returned error")

        tool = _make_mock_tool()
        tool.ainvoke = AsyncMock(side_effect=exc)

        wrapped = _wrap_single_tool(tool)

        result = await wrapped.ainvoke(
            {"id": "call_3", "name": "gitlab_list_issues", "args": {}}
        )
        assert isinstance(result, ToolMessage)
        assert result.status == "error"
        assert "server returned error" in result.content

    @pytest.mark.asyncio
    async def test_extracts_tool_call_id_from_input(self):
        tool = _make_mock_tool()
        tool.ainvoke = AsyncMock(side_effect=ValueError("bad args"))

        wrapped = _wrap_single_tool(tool)

        result = await wrapped.ainvoke({"id": "tc_abc123"})
        assert isinstance(result, ToolMessage)
        assert result.tool_call_id == "tc_abc123"

    @pytest.mark.asyncio
    async def test_handles_non_dict_input(self):
        tool = _make_mock_tool()
        tool.ainvoke = AsyncMock(side_effect=ValueError("bad"))

        wrapped = _wrap_single_tool(tool)

        result = await wrapped.ainvoke("raw string input")
        assert isinstance(result, ToolMessage)
        assert result.tool_call_id == ""

    @pytest.mark.asyncio
    async def test_error_content_includes_tool_name(self):
        tool = _make_mock_tool(name="google_search_docs")
        tool.ainvoke = AsyncMock(side_effect=TimeoutError("timed out"))

        wrapped = _wrap_single_tool(tool)

        result = await wrapped.ainvoke({"id": "call_4"})
        assert isinstance(result, ToolMessage)
        assert "google_search_docs" in result.content

    @pytest.mark.asyncio
    async def test_reraises_graph_bubble_up(self):
        """GraphBubbleUp (including GraphInterrupt) must not be swallowed."""
        from langgraph.errors import GraphInterrupt

        tool = _make_mock_tool()
        tool.ainvoke = AsyncMock(side_effect=GraphInterrupt())

        wrapped = _wrap_single_tool(tool)

        with pytest.raises(GraphInterrupt):
            await wrapped.ainvoke({"id": "call_5"})


class TestWrappedCoroutineNeedsAuth:
    """Test that NeedsAuthorization in a wrapped coroutine triggers an interrupt."""

    @pytest.mark.asyncio
    async def test_needs_authorization_triggers_interrupt_async(self):
        from unittest.mock import patch as _patch

        from deep_agent.aegra.mcp_auth import NeedsAuthorization

        exc = NeedsAuthorization("gitlab-mcp", "/mcp/gitlab-mcp/connect")

        async def failing_coroutine(**kwargs):
            raise exc

        tool = _make_mock_tool(coroutine=failing_coroutine)
        tool.func = None
        # Force model_copy to fail so wrapped == tool (coroutine patched in place)
        tool.model_copy = MagicMock(side_effect=TypeError("no model_copy"))

        wrapped = _wrap_single_tool(tool)

        sentinel = RuntimeError("interrupt-called")
        with _patch("deep_agent.aegra.mcp_tool_auth.interrupt", side_effect=sentinel):
            with pytest.raises(RuntimeError, match="interrupt-called"):
                await wrapped.coroutine(query="test")

    @pytest.mark.asyncio
    async def test_needs_authorization_triggers_interrupt_sync(self):
        from unittest.mock import patch as _patch

        from deep_agent.aegra.mcp_auth import NeedsAuthorization

        exc = NeedsAuthorization("gitlab-mcp", "/mcp/gitlab-mcp/connect")

        def failing_func(**kwargs):
            raise exc

        tool = _make_mock_tool()
        tool.coroutine = None
        tool.func = failing_func
        # Force model_copy to fail so wrapped == tool (func patched in place)
        tool.model_copy = MagicMock(side_effect=TypeError("no model_copy"))

        wrapped = _wrap_single_tool(tool)

        sentinel = RuntimeError("interrupt-called")
        with _patch("deep_agent.aegra.mcp_tool_auth.interrupt", side_effect=sentinel):
            with pytest.raises(RuntimeError, match="interrupt-called"):
                wrapped.func(query="test")

    @pytest.mark.asyncio
    async def test_model_copy_fallback_patches_coroutine_directly(self):
        """When model_copy fails, the tool is patched directly."""

        async def ok_coroutine(**kwargs):
            return "result"

        tool = _make_mock_tool(coroutine=ok_coroutine)
        tool.func = None
        # Make model_copy raise so the fallback path is taken
        tool.model_copy = MagicMock(side_effect=TypeError("no model_copy"))

        wrapped = _wrap_single_tool(tool)
        assert wrapped is tool  # same object, patched in place
        assert wrapped.coroutine is not ok_coroutine  # replaced

    def test_model_copy_fallback_patches_func_directly(self):
        """When model_copy fails for a sync tool, func is patched directly."""

        def ok_func(**kwargs):
            return "result"

        tool = _make_mock_tool()
        tool.coroutine = None
        tool.func = ok_func
        tool.model_copy = MagicMock(side_effect=TypeError("no model_copy"))

        wrapped = _wrap_single_tool(tool)
        assert wrapped is tool  # same object, patched in place
        assert wrapped.func is not ok_func  # replaced


class TestFixStringifiedJsonArgs:
    """Test _fix_stringified_json_args edge cases."""

    def test_returns_kwargs_when_args_property_raises(self):
        """When getattr(tool, 'args') raises, kwargs are returned unchanged."""
        tool = MagicMock()
        type(tool).args = property(
            lambda self: (_ for _ in ()).throw(RuntimeError("boom"))
        )
        kwargs = {"query": "test"}
        result = _fix_stringified_json_args(tool, kwargs)
        assert result == kwargs


class TestWrapMcpToolsForAuth:
    def test_wraps_all_tools(self):
        tools = [_make_mock_tool(name=f"tool_{i}") for i in range(3)]
        original_ainvokes = [t.ainvoke for t in tools]
        wrapped = wrap_mcp_tools_for_auth(tools)
        assert len(wrapped) == 3
        for i, tool in enumerate(wrapped):
            assert tool.ainvoke is not original_ainvokes[i]

    def test_empty_list(self):
        assert wrap_mcp_tools_for_auth([]) == []
