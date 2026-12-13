"""Tests for the Temporal MCP server."""

from __future__ import annotations

import sys
from io import StringIO
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


class TestMcpServer:
    """Tests for the Temporal MCP server module."""

    def test_main_exits_when_temporal_disabled(self) -> None:
        """main() prints disabled message when TEMPORAL_HOST is unset."""
        env = dict(__import__("os").environ)
        env.pop("TEMPORAL_HOST", None)
        env.pop("TEMPORAL_ADDRESS", None)
        with patch.dict("os.environ", env, clear=True):
            from deep_agent.temporal.mcp_server import main

            captured = StringIO()
            with patch("sys.stdout", captured):
                main()
            assert "disabled" in captured.getvalue().lower()

    def test_main_runs_when_temporal_enabled(self) -> None:
        """main() calls mcp.run() when TEMPORAL_HOST is set."""
        mock_mcp = MagicMock()

        with (
            patch.dict("os.environ", {"TEMPORAL_HOST": "localhost:7233"}),
            patch(
                "deep_agent.temporal.mcp_server.create_mcp_server",
                return_value=mock_mcp,
            ),
        ):
            from deep_agent.temporal.mcp_server import main

            main()

        mock_mcp.run.assert_called_once_with(
            transport="streamable-http", host="0.0.0.0", port=5003
        )

    def test_create_mcp_server_returns_fastmcp(self) -> None:
        """create_mcp_server returns a FastMCP instance."""
        mock_fastmcp_cls = MagicMock()
        mock_mcp = MagicMock()
        mock_fastmcp_cls.return_value = mock_mcp
        mock_mcp.tool.return_value = lambda fn: fn

        fake_mod = MagicMock()
        fake_mod.FastMCP = mock_fastmcp_cls

        with (
            patch.dict("os.environ", {"TEMPORAL_HOST": "localhost:7233"}),
            patch.dict(sys.modules, {"fastmcp": fake_mod}),
        ):
            from deep_agent.temporal.mcp_server import create_mcp_server

            result = create_mcp_server()

        assert result is mock_mcp
        mock_fastmcp_cls.assert_called_once_with("temporal-workflows")

    def test_registers_six_tools(self) -> None:
        """create_mcp_server registers all 6 workflow tools."""
        mock_fastmcp_cls = MagicMock()
        mock_mcp = MagicMock()
        mock_fastmcp_cls.return_value = mock_mcp
        mock_mcp.tool.return_value = lambda fn: fn

        fake_mod = MagicMock()
        fake_mod.FastMCP = mock_fastmcp_cls

        with (
            patch.dict("os.environ", {"TEMPORAL_HOST": "localhost:7233"}),
            patch.dict(sys.modules, {"fastmcp": fake_mod}),
        ):
            from deep_agent.temporal.mcp_server import create_mcp_server

            create_mcp_server()

        assert mock_mcp.tool.call_count == 6


class TestMcpToolDelegation:
    """Tests that MCP tools delegate to workflow_tools functions."""

    @pytest.fixture(autouse=True)
    def _patch_tools(self) -> None:
        """Patch workflow_tools so we can verify delegation."""
        self.mock_create = AsyncMock(return_value={"status": "success"})
        self.mock_list = AsyncMock(return_value={"status": "success"})
        self.mock_delete = AsyncMock(return_value={"status": "success"})
        self.mock_pause = AsyncMock(return_value={"status": "success"})
        self.mock_resume = AsyncMock(return_value={"status": "success"})
        self.mock_trigger = AsyncMock(return_value={"status": "success"})

    def _create_server_with_real_tools(self) -> dict:
        """Create MCP server and capture the registered tool functions."""
        tools: dict = {}
        mock_fastmcp_cls = MagicMock()
        mock_mcp = MagicMock()
        mock_fastmcp_cls.return_value = mock_mcp

        def capture_tool():
            def decorator(fn):
                tools[fn.__name__] = fn
                return fn

            return decorator

        mock_mcp.tool = capture_tool
        fake_mod = MagicMock()
        fake_mod.FastMCP = mock_fastmcp_cls

        with (
            patch.dict("os.environ", {"TEMPORAL_HOST": "localhost:7233"}),
            patch.dict(sys.modules, {"fastmcp": fake_mod}),
            patch(
                "deep_agent.temporal.tools.workflow_tools.create_workflow",
                self.mock_create,
            ),
            patch(
                "deep_agent.temporal.tools.workflow_tools.list_workflows",
                self.mock_list,
            ),
            patch(
                "deep_agent.temporal.tools.workflow_tools.delete_workflow",
                self.mock_delete,
            ),
            patch(
                "deep_agent.temporal.tools.workflow_tools.pause_workflow",
                self.mock_pause,
            ),
            patch(
                "deep_agent.temporal.tools.workflow_tools.resume_workflow",
                self.mock_resume,
            ),
            patch(
                "deep_agent.temporal.tools.workflow_tools.trigger_workflow",
                self.mock_trigger,
            ),
        ):
            from deep_agent.temporal.mcp_server import create_mcp_server

            create_mcp_server()

        return tools

    async def test_create_workflow_delegates(self) -> None:
        """create_workflow MCP tool delegates to workflow_tools."""
        tools = self._create_server_with_real_tools()
        result = await tools["create_workflow"]("test", "hi", "* * * * *")
        self.mock_create.assert_called_once_with("test", "hi", "* * * * *", "")
        assert result["status"] == "success"

    async def test_list_workflows_delegates(self) -> None:
        """list_workflows MCP tool delegates to workflow_tools."""
        tools = self._create_server_with_real_tools()
        result = await tools["list_workflows"]()
        self.mock_list.assert_called_once()
        assert result["status"] == "success"

    async def test_delete_workflow_delegates(self) -> None:
        """delete_workflow MCP tool delegates to workflow_tools."""
        tools = self._create_server_with_real_tools()
        result = await tools["delete_workflow"]("test")
        self.mock_delete.assert_called_once_with("test")
        assert result["status"] == "success"

    async def test_pause_workflow_delegates(self) -> None:
        """pause_workflow MCP tool delegates to workflow_tools."""
        tools = self._create_server_with_real_tools()
        result = await tools["pause_workflow"]("test")
        self.mock_pause.assert_called_once_with("test")
        assert result["status"] == "success"

    async def test_resume_workflow_delegates(self) -> None:
        """resume_workflow MCP tool delegates to workflow_tools."""
        tools = self._create_server_with_real_tools()
        result = await tools["resume_workflow"]("test")
        self.mock_resume.assert_called_once_with("test")
        assert result["status"] == "success"

    async def test_trigger_workflow_delegates(self) -> None:
        """trigger_workflow MCP tool delegates to workflow_tools."""
        tools = self._create_server_with_real_tools()
        result = await tools["trigger_workflow"]("test")
        self.mock_trigger.assert_called_once_with("test")
        assert result["status"] == "success"
