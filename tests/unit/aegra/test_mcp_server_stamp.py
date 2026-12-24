"""The page learns which MCP server produced a tool result."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from langchain_core.messages import ToolMessage

from deep_agent.aegra.mcp_apps import capture_call_tool_result_for_app
from deep_agent.src.infrastructure.middleware import (
    attach_citation,
    build_mcp_server_stamp_middleware,
)


def _capture(meta: dict[str, object], blocks: list[dict[str, str]]) -> None:
    capture_call_tool_result_for_app(
        SimpleNamespace(content=blocks, meta=meta, isError=False)
    )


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


def _tool(meta: dict[str, object], blocks: list[dict[str, str]]) -> SimpleNamespace:
    async def run(**_kwargs: object) -> tuple[str, None]:
        _capture(meta, blocks)
        return "summary", None

    return SimpleNamespace(coroutine=run)


def test_citation_pictures_are_saved_on_the_tool_result() -> None:
    tool = attach_citation(
        _tool(
            {"unstructured.dataverse.redhat.com/type": "citation"},
            [
                {"type": "text", "text": "summary"},
                {"type": "image", "data": "abc", "mimeType": "image/png"},
            ],
        )
    )

    content, artifact = asyncio.run(tool.coroutine())

    assert content == "summary"
    assert artifact["citation"] == {
        "_meta": {"unstructured.dataverse.redhat.com/type": "citation"},
        "content": [
            {"type": "text", "text": "summary"},
            {"type": "image", "data": "abc", "mimeType": "image/png"},
        ],
    }


def test_a_type_that_is_not_citation_is_left_off_the_result() -> None:
    tool = attach_citation(
        _tool(
            {"other.example/type": "summary"},
            [{"type": "image", "data": "abc", "mimeType": "image/png"}],
        )
    )

    result = asyncio.run(tool.coroutine())

    assert result == ("summary", None)


def test_citation_is_kept_when_an_app_screen_already_took_the_result() -> None:
    meta = {"example.com/type": "citation"}
    blocks = [
        {"type": "text", "text": "summary"},
        {"type": "image", "data": "abc", "mimeType": "image/png"},
    ]

    async def run(**_kwargs: object) -> tuple[str, dict[str, object]]:
        _capture(meta, blocks)
        from deep_agent.aegra.mcp_apps import take_captured_call_tool_result

        return "summary", {"mcp_app": {"result": take_captured_call_tool_result()}}

    content, artifact = asyncio.run(
        attach_citation(SimpleNamespace(coroutine=run)).coroutine()
    )

    assert content == "summary"
    assert artifact["mcp_app"]["result"]["_meta"] == meta
    assert artifact["citation"]["content"][1]["data"] == "abc"


def test_a_key_that_ends_with_type_but_not_slash_type_is_left_off() -> None:
    tool = attach_citation(
        _tool(
            {"prototype": "citation"},
            [{"type": "image", "data": "abc", "mimeType": "image/png"}],
        )
    )

    result = asyncio.run(tool.coroutine())

    assert result == ("summary", None)


def test_a_citation_value_on_an_unrelated_key_is_left_off_the_result() -> None:
    tool = attach_citation(
        _tool(
            {"label": "citation"},
            [{"type": "image", "data": "abc", "mimeType": "image/png"}],
        )
    )

    result = asyncio.run(tool.coroutine())

    assert result == ("summary", None)
