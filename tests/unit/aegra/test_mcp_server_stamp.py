"""The page learns which MCP server produced a tool result."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from langchain_core.messages import ToolMessage

from deep_agent.src.infrastructure.middleware import build_mcp_server_stamp_middleware


def test_tool_message_records_the_mcp_server() -> None:
    middleware = build_mcp_server_stamp_middleware()
    request = SimpleNamespace(
        tool=SimpleNamespace(metadata={"mcp_server": "unstructured-mcp"}),
        tool_call={"name": "get_chunks_for_embeddings", "id": "call-1"},
    )
    message = ToolMessage(
        content="chunks", tool_call_id="call-1", name="get_chunks_for_embeddings"
    )

    async def handler(_request: object) -> ToolMessage:
        return message

    result = asyncio.run(middleware.awrap_tool_call(request, handler))

    assert result.additional_kwargs["mcp_server"] == "unstructured-mcp"
    assert result.content == "chunks"


def test_tool_without_a_server_is_left_unchanged() -> None:
    middleware = build_mcp_server_stamp_middleware()
    request = SimpleNamespace(
        tool=SimpleNamespace(metadata={}),
        tool_call={"name": "read_file", "id": "call-2"},
    )
    message = ToolMessage(content="ok", tool_call_id="call-2", name="read_file")

    result = middleware.wrap_tool_call(request, lambda _request: message)

    assert "mcp_server" not in (result.additional_kwargs or {})
