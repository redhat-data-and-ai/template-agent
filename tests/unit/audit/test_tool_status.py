"""A failed MCP tool call must be audited as ``status: "error"``.

``langchain_mcp_adapters`` defaults ``handle_tool_errors`` to ``True``
(``client.py:62``), so an MCP ``CallToolResult(isError=True)`` reaches the agent
as a ``ToolMessage`` with ``status="error"`` instead of a raised exception
(``langchain_core/tools/base.py:1251-1256``). Deriving the audit status purely
from "did the handler throw" therefore records every failed MCP tool call as a
success.

Every test here fails if ``_tool_result_status`` stops reading
``result.status`` — that is the point of the file.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from deep_agent.src.audit.middleware import AuditMiddleware

MCP_TOOLS = frozenset({"search_google_grounded"})


def _request(
    tool_name: str = "search_google_grounded", *, mcp_server: str | None = None
):
    """Build a ToolCallRequest stand-in for *tool_name*."""
    request = MagicMock()
    request.tool_call = {"name": tool_name, "args": {"q": "x"}, "id": "call-1"}
    request.tool = MagicMock()
    request.tool.metadata = {"mcp_server": mcp_server} if mcp_server else {}
    return request


def _error_message(content: str = "429 RESOURCE_EXHAUSTED: quota exceeded"):
    return ToolMessage(content=content, tool_call_id="call-1", status="error")


def _success_message(content: str = "ok"):
    return ToolMessage(content=content, tool_call_id="call-1", status="success")


class TestFailedToolCallIsAuditedAsError:
    """AC1 — both the sync and the async middleware paths."""

    def test_sync_error_tool_message_is_audited_as_error(self):
        mw = AuditMiddleware(mcp_tool_names=MCP_TOOLS)
        handler = MagicMock(return_value=_error_message())

        with (
            patch(
                "deep_agent.src.audit.middleware.is_audit_enabled", return_value=True
            ),
            patch("deep_agent.src.audit.middleware.emit_audit_event") as emit,
        ):
            mw.wrap_tool_call(_request(), handler)

        emit.assert_called_once()
        assert emit.call_args.args[0] == "mcp_tool_call"
        assert emit.call_args.kwargs["status"] == "error"

    @pytest.mark.asyncio
    async def test_async_error_tool_message_is_audited_as_error(self):
        mw = AuditMiddleware(mcp_tool_names=MCP_TOOLS)
        handler = AsyncMock(return_value=_error_message())

        with (
            patch(
                "deep_agent.src.audit.middleware.is_audit_enabled", return_value=True
            ),
            patch("deep_agent.src.audit.middleware.emit_audit_event") as emit,
        ):
            await mw.awrap_tool_call(_request(), handler)

        emit.assert_called_once()
        assert emit.call_args.kwargs["status"] == "error"

    def test_error_tool_message_with_empty_content_still_reports_error(self):
        mw = AuditMiddleware(mcp_tool_names=MCP_TOOLS)
        handler = MagicMock(return_value=_error_message(""))

        with (
            patch(
                "deep_agent.src.audit.middleware.is_audit_enabled", return_value=True
            ),
            patch("deep_agent.src.audit.middleware.emit_audit_event") as emit,
        ):
            mw.wrap_tool_call(_request(), handler)

        assert emit.call_args.kwargs["status"] == "error"

    def test_memory_write_error_is_also_audited_as_error(self):
        """The status check is not MCP-specific — every classified tool gets it."""
        mw = AuditMiddleware(mcp_tool_names=frozenset())
        request = MagicMock()
        request.tool_call = {
            "name": "write_file",
            "args": {"path": "/memories/x.md"},
            "id": "call-1",
        }
        request.tool = MagicMock()
        request.tool.metadata = {}
        handler = MagicMock(return_value=_error_message("disk full"))

        with (
            patch(
                "deep_agent.src.audit.middleware.is_audit_enabled", return_value=True
            ),
            patch("deep_agent.src.audit.middleware.emit_audit_event") as emit,
        ):
            mw.wrap_tool_call(request, handler)

        assert emit.call_args.args[0] == "memory_write"
        assert emit.call_args.kwargs["status"] == "error"


class TestRemoteErrorTextIsNotAudited:
    """The failure text is written by the MCP server; it must not be audited.

    ``_scrub_details`` redacts by key name, not by value, so an upstream URL,
    token or user record echoed back in a tool error would reach the audit
    stream verbatim. No acceptance criterion asks for the text.
    """

    def test_failed_call_audits_no_error_text(self):
        mw = AuditMiddleware(mcp_tool_names=MCP_TOOLS)
        secret = "GET https://api.example.com/me?access_token=ya29.SUPERSECRET"
        handler = MagicMock(return_value=_error_message(secret))

        with (
            patch(
                "deep_agent.src.audit.middleware.is_audit_enabled", return_value=True
            ),
            patch("deep_agent.src.audit.middleware.emit_audit_event") as emit,
        ):
            mw.wrap_tool_call(_request(), handler)

        assert emit.call_args.kwargs["status"] == "error"
        assert "error" not in emit.call_args.kwargs
        assert "SUPERSECRET" not in str(emit.call_args.kwargs)


class TestSuccessPathUnchanged:
    """Regression guard — the fix must not turn healthy calls into errors."""

    def test_sync_success_tool_message_is_audited_as_success(self):
        mw = AuditMiddleware(mcp_tool_names=MCP_TOOLS)
        handler = MagicMock(return_value=_success_message())

        with (
            patch(
                "deep_agent.src.audit.middleware.is_audit_enabled", return_value=True
            ),
            patch("deep_agent.src.audit.middleware.emit_audit_event") as emit,
        ):
            mw.wrap_tool_call(_request(), handler)

        assert emit.call_args.kwargs["status"] == "success"
        assert "error" not in emit.call_args.kwargs

    @pytest.mark.asyncio
    async def test_async_success_tool_message_is_audited_as_success(self):
        mw = AuditMiddleware(mcp_tool_names=MCP_TOOLS)
        handler = AsyncMock(return_value=_success_message())

        with (
            patch(
                "deep_agent.src.audit.middleware.is_audit_enabled", return_value=True
            ),
            patch("deep_agent.src.audit.middleware.emit_audit_event") as emit,
        ):
            await mw.awrap_tool_call(_request(), handler)

        assert emit.call_args.kwargs["status"] == "success"

    @pytest.mark.asyncio
    async def test_command_result_is_still_audited_as_success(self):
        """``task`` returns a Command, not a ToolMessage — behaviour unchanged."""
        mw = AuditMiddleware(mcp_tool_names=frozenset())
        request = MagicMock()
        request.tool_call = {
            "name": "task",
            "args": {"subagent": "researcher"},
            "id": "call-1",
        }
        request.tool = MagicMock()
        request.tool.metadata = {}
        handler = AsyncMock(return_value=Command(update={}))

        with (
            patch(
                "deep_agent.src.audit.middleware.is_audit_enabled", return_value=True
            ),
            patch("deep_agent.src.audit.middleware.emit_audit_event") as emit,
        ):
            await mw.awrap_tool_call(request, handler)

        assert emit.call_args.kwargs["status"] == "success"

    @pytest.mark.asyncio
    async def test_raised_exception_is_still_audited_as_error_and_reraised(self):
        mw = AuditMiddleware(mcp_tool_names=MCP_TOOLS)
        handler = AsyncMock(side_effect=RuntimeError("transport died"))
        request = _request()

        with (
            patch(
                "deep_agent.src.audit.middleware.is_audit_enabled", return_value=True
            ),
            patch("deep_agent.src.audit.middleware.emit_audit_event") as emit,
            pytest.raises(RuntimeError),
        ):
            await mw.awrap_tool_call(request, handler)

        assert emit.call_args.kwargs["status"] == "error"
        assert emit.call_args.kwargs["error"] == "transport died"


class TestServerNameInAuditEvent:
    """AC2 — a failing MCP server is identifiable without manual correlation."""

    @pytest.mark.asyncio
    async def test_mcp_event_includes_server_name(self):
        mw = AuditMiddleware(mcp_tool_names=MCP_TOOLS)
        handler = AsyncMock(return_value=_error_message())

        with (
            patch(
                "deep_agent.src.audit.middleware.is_audit_enabled", return_value=True
            ),
            patch("deep_agent.src.audit.middleware.emit_audit_event") as emit,
        ):
            await mw.awrap_tool_call(
                _request(mcp_server="google-workspace-mcp"), handler
            )

        assert emit.call_args.kwargs["mcp_server"] == "google-workspace-mcp"
        assert emit.call_args.kwargs["tool"] == "search_google_grounded"

    @pytest.mark.asyncio
    async def test_unstamped_tool_omits_server_name(self):
        mw = AuditMiddleware(mcp_tool_names=MCP_TOOLS)
        handler = AsyncMock(return_value=_success_message())

        with (
            patch(
                "deep_agent.src.audit.middleware.is_audit_enabled", return_value=True
            ),
            patch("deep_agent.src.audit.middleware.emit_audit_event") as emit,
        ):
            await mw.awrap_tool_call(_request(), handler)

        assert "mcp_server" not in emit.call_args.kwargs

    @pytest.mark.asyncio
    async def test_non_dict_tool_metadata_does_not_leak_into_the_event(self):
        """A bare MagicMock tool must not put a mock object in the audit JSON."""
        mw = AuditMiddleware(mcp_tool_names=MCP_TOOLS)
        request = MagicMock()
        request.tool_call = {"name": "search_google_grounded", "args": {}, "id": "1"}
        handler = AsyncMock(return_value=_success_message())

        with (
            patch(
                "deep_agent.src.audit.middleware.is_audit_enabled", return_value=True
            ),
            patch("deep_agent.src.audit.middleware.emit_audit_event") as emit,
        ):
            await mw.awrap_tool_call(request, handler)

        assert "mcp_server" not in emit.call_args.kwargs


class TestMcpToolCallMetric:
    """AC3 — a failing tool is alertable, not anecdotal."""

    @pytest.mark.asyncio
    async def test_metric_recorded_with_tool_server_and_status(self):
        mw = AuditMiddleware(mcp_tool_names=MCP_TOOLS)
        handler = AsyncMock(return_value=_error_message())

        with (
            patch(
                "deep_agent.src.audit.middleware.is_audit_enabled", return_value=True
            ),
            patch("deep_agent.src.audit.middleware.emit_audit_event"),
            patch("deep_agent.aegra.otel.record_mcp_tool_call") as record,
        ):
            await mw.awrap_tool_call(
                _request(mcp_server="google-workspace-mcp"), handler
            )

        record.assert_called_once_with(
            tool="search_google_grounded",
            mcp_server="google-workspace-mcp",
            status="error",
        )

    @pytest.mark.asyncio
    async def test_metric_recorded_on_success_too(self):
        mw = AuditMiddleware(mcp_tool_names=MCP_TOOLS)
        handler = AsyncMock(return_value=_success_message())

        with (
            patch(
                "deep_agent.src.audit.middleware.is_audit_enabled", return_value=True
            ),
            patch("deep_agent.src.audit.middleware.emit_audit_event"),
            patch("deep_agent.aegra.otel.record_mcp_tool_call") as record,
        ):
            await mw.awrap_tool_call(_request(), handler)

        assert record.call_args.kwargs["status"] == "success"

    @pytest.mark.asyncio
    async def test_metric_recorded_when_the_tool_raises(self):
        mw = AuditMiddleware(mcp_tool_names=MCP_TOOLS)
        handler = AsyncMock(side_effect=RuntimeError("transport died"))
        request = _request()

        with (
            patch(
                "deep_agent.src.audit.middleware.is_audit_enabled", return_value=True
            ),
            patch("deep_agent.src.audit.middleware.emit_audit_event"),
            patch("deep_agent.aegra.otel.record_mcp_tool_call") as record,
            pytest.raises(RuntimeError),
        ):
            await mw.awrap_tool_call(request, handler)

        assert record.call_args.kwargs["status"] == "error"

    @pytest.mark.asyncio
    async def test_no_metric_for_non_mcp_tools(self):
        mw = AuditMiddleware(mcp_tool_names=frozenset())
        request = MagicMock()
        request.tool_call = {
            "name": "write_file",
            "args": {"path": "/memories/x.md"},
            "id": "1",
        }
        request.tool = MagicMock()
        request.tool.metadata = {}
        handler = AsyncMock(return_value=_success_message())

        with (
            patch(
                "deep_agent.src.audit.middleware.is_audit_enabled", return_value=True
            ),
            patch("deep_agent.src.audit.middleware.emit_audit_event"),
            patch("deep_agent.aegra.otel.record_mcp_tool_call") as record,
        ):
            await mw.awrap_tool_call(request, handler)

        record.assert_not_called()
