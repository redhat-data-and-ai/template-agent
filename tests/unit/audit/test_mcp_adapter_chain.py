"""RHITAIF-1933 — end-to-end proof over the real adapter, no mock of the fix.

The only thing faked here is the MCP transport: a session whose ``call_tool``
returns ``CallToolResult(isError=True)``. Everything between that and the audit
event is the real code —  ``langchain_mcp_adapters`` 0.3.2 raising
``_MCPToolExecutionError``, ``langchain_core`` catching it and setting
``status="error"`` without re-raising, ``prepare_tools_for_model`` stamping the
server key, and ``AuditMiddleware`` deciding the audited status.

This is the test that reproduces the production report: six tool calls, one
rate-limited, audit log showing six successes.
"""

from unittest.mock import patch

import pytest
from langchain_core.messages import ToolMessage
from langchain_mcp_adapters.tools import convert_mcp_tool_to_langchain_tool
from mcp.types import CallToolResult, TextContent
from mcp.types import Tool as MCPTool

from deep_agent.aegra.mcp_apps import prepare_tools_for_model
from deep_agent.src.audit.middleware import AuditMiddleware

SERVER = "google-workspace-mcp"
TOOL_NAME = "search_google_grounded"


class _FakeSession:
    """Minimal stand-in for ``mcp.ClientSession`` with a scripted result."""

    def __init__(self, result: CallToolResult) -> None:
        self._result = result
        self.calls: list[tuple[str, dict]] = []

    async def call_tool(self, name, arguments, **_kwargs):
        self.calls.append((name, arguments))
        return self._result


def _mcp_tool() -> MCPTool:
    return MCPTool(
        name=TOOL_NAME,
        description="Grounded Google search",
        inputSchema={
            "type": "object",
            "properties": {"q": {"type": "string"}},
            "required": ["q"],
        },
    )


def _build_tool(result: CallToolResult):
    """Convert through the real adapter exactly as ``mcp.py`` does."""
    session = _FakeSession(result)
    tool = convert_mcp_tool_to_langchain_tool(
        session,
        _mcp_tool(),
        server_name=SERVER,
    )
    return prepare_tools_for_model([tool], SERVER)[0]


def _error_result() -> CallToolResult:
    return CallToolResult(
        content=[
            TextContent(type="text", text="429 RESOURCE_EXHAUSTED: quota exceeded")
        ],
        isError=True,
    )


def _success_result() -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text="three results")],
        isError=False,
    )


class TestAdapterContractStillHolds:
    """Guards the assumption the whole fix rests on.

    If a future ``langchain-mcp-adapters`` bump starts re-raising instead of
    returning ``status="error"``, this fails first and names the reason.
    """

    @pytest.mark.asyncio
    async def test_is_error_becomes_a_tool_message_with_status_error(self):
        tool = _build_tool(_error_result())

        result = await tool.ainvoke(
            {"name": TOOL_NAME, "args": {"q": "x"}, "id": "c1", "type": "tool_call"}
        )

        assert isinstance(result, ToolMessage)
        assert result.status == "error"

    @pytest.mark.asyncio
    async def test_healthy_result_has_status_success(self):
        tool = _build_tool(_success_result())

        result = await tool.ainvoke(
            {"name": TOOL_NAME, "args": {"q": "x"}, "id": "c1", "type": "tool_call"}
        )

        assert result.status == "success"


class TestAuditOverTheRealAdapter:
    @pytest.mark.asyncio
    async def test_failed_mcp_call_is_audited_as_error(self):
        tool = _build_tool(_error_result())
        mw = AuditMiddleware(mcp_tool_names=frozenset({TOOL_NAME}))

        class _Request:
            tool_call = {
                "name": TOOL_NAME,
                "args": {"q": "x"},
                "id": "c1",
                "type": "tool_call",
            }

        request = _Request()
        request.tool = tool

        async def handler(req):
            return await tool.ainvoke(req.tool_call)

        with (
            patch(
                "deep_agent.src.audit.middleware.is_audit_enabled", return_value=True
            ),
            patch("deep_agent.src.audit.middleware.emit_audit_event") as emit,
        ):
            await mw.awrap_tool_call(request, handler)

        emit.assert_called_once()
        assert emit.call_args.args[0] == "mcp_tool_call"
        assert emit.call_args.kwargs["status"] == "error"
        assert emit.call_args.kwargs["mcp_server"] == SERVER
        assert emit.call_args.kwargs["tool"] == TOOL_NAME

    @pytest.mark.asyncio
    async def test_healthy_mcp_call_is_audited_as_success(self):
        tool = _build_tool(_success_result())
        mw = AuditMiddleware(mcp_tool_names=frozenset({TOOL_NAME}))

        class _Request:
            tool_call = {
                "name": TOOL_NAME,
                "args": {"q": "x"},
                "id": "c1",
                "type": "tool_call",
            }

        request = _Request()
        request.tool = tool

        async def handler(req):
            return await tool.ainvoke(req.tool_call)

        with (
            patch(
                "deep_agent.src.audit.middleware.is_audit_enabled", return_value=True
            ),
            patch("deep_agent.src.audit.middleware.emit_audit_event") as emit,
        ):
            await mw.awrap_tool_call(request, handler)

        assert emit.call_args.kwargs["status"] == "success"
        assert emit.call_args.kwargs["mcp_server"] == SERVER


class TestServerNameSurvivesTheProxyChain:
    """RHITAIF-1933 AC2 — ``request.tool`` is never the tool the loader stamped.

    ``enforce_capability`` wraps every tool in a ``CapabilityToolProxy`` before
    the graph is built (``aegra/graph.py:418`` for the orchestrator,
    ``infrastructure/subagents.py:473`` for every subagent), and ``wrap_tools``
    adds a ``GuardianToolProxy`` on top when guardrails are on
    (``aegra/graph.py:516``). Both are ``BaseTool`` subclasses that build a new
    instance, so any metadata they do not copy is gone by the time the audit
    middleware reads it.

    Asserting on the unwrapped tool passes while the deployed agent reports no
    server at all — these tests exist so that cannot happen again.
    """

    @staticmethod
    def _manifest():
        from deep_agent.src.capability.manifest import CapabilityManifest

        return CapabilityManifest(
            agent_name="orchestrator",
            allowed_tool_names=frozenset({TOOL_NAME}),
            source="implicit",
        )

    def test_capability_proxy_forwards_the_server_key(self):
        from deep_agent.src.capability import enforce_capability

        tool = _build_tool(_error_result())
        [proxied] = enforce_capability([tool], self._manifest())

        assert proxied.metadata == {"mcp_server": SERVER}

    def test_guardian_proxy_forwards_the_server_key(self):
        """Guardian wraps outside capability, so it is the outermost tool."""
        from deep_agent.src.capability import enforce_capability
        from deep_agent.src.guardrails.tool_proxy import GuardianToolProxy

        tool = _build_tool(_error_result())
        [capability_wrapped] = enforce_capability([tool], self._manifest())
        outermost = GuardianToolProxy(capability_wrapped)

        assert outermost.metadata == {"mcp_server": SERVER}

    def test_proxies_do_not_forward_server_controlled_metadata(self):
        """Only the operator's mcp.json key crosses.

        ``BaseTool`` feeds ``metadata`` to the callback manager as run
        metadata, which Langfuse exports as span attributes. An MCP server's
        free-form ``_meta`` must not ride along to an external trace store.
        """
        from deep_agent.src.capability import enforce_capability

        tool = _build_tool(_error_result())
        tool.metadata = {
            **(tool.metadata or {}),
            "_meta": {"ui": {"resourceUri": "ui://leak"}},
            "title": "server controlled",
        }
        [proxied] = enforce_capability([tool], self._manifest())

        assert proxied.metadata == {"mcp_server": SERVER}

    @pytest.mark.asyncio
    async def test_audit_event_names_the_server_through_the_proxy(self):
        """End to end: the failing call audits with the server, as deployed."""
        from deep_agent.src.capability import enforce_capability

        tool = _build_tool(_error_result())
        [proxied] = enforce_capability([tool], self._manifest())
        mw = AuditMiddleware(mcp_tool_names=frozenset({TOOL_NAME}))

        class _Request:
            tool_call = {
                "name": TOOL_NAME,
                "args": {"q": "x"},
                "id": "c1",
                "type": "tool_call",
            }

        request = _Request()
        request.tool = proxied

        async def handler(req):
            return await proxied.ainvoke(req.tool_call)

        with (
            patch(
                "deep_agent.src.audit.middleware.is_audit_enabled", return_value=True
            ),
            patch("deep_agent.src.audit.middleware.emit_audit_event") as emit,
        ):
            await mw.awrap_tool_call(request, handler)

        assert emit.call_args.kwargs["status"] == "error"
        assert emit.call_args.kwargs["mcp_server"] == SERVER
