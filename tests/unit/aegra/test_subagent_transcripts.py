"""Saved subagent transcript shaping."""

from unittest.mock import AsyncMock, MagicMock, patch

import msgpack
import pytest
from fastapi import HTTPException

from deep_agent.aegra.subagent_transcripts import (
    _load_namespace_messages,
    _text_from_content,
    _thinking_from_content,
    get_subagent_transcripts,
    select_transcripts,
    transcript_from_messages,
)


def test_transcript_keeps_thought_answer_and_tool_result() -> None:
    built = transcript_from_messages(
        [
            {"type": "human", "content": "Get height and weight"},
            {
                "type": "ai",
                "id": "sub-1",
                "content": [
                    {"type": "text", "text": "Let me check", "thought": True},
                    {"type": "text", "text": "Top accounts"},
                ],
                "tool_calls": [
                    {"id": "inner-1", "name": "get_sql", "args": {"query": "orders"}}
                ],
            },
            {"type": "tool", "tool_call_id": "inner-1", "content": "rows"},
        ]
    )

    assert built is not None
    assert built["delegation"] == "Get height and weight"
    assert built["entries"] == [
        {
            "id": "sub-1",
            "thinking": "Let me check",
            "content": "Top accounts",
            "tool_calls": [
                {
                    "id": "inner-1",
                    "name": "get_sql",
                    "args": {"query": "orders"},
                    "content": "rows",
                }
            ],
        }
    ]


def test_select_transcripts_uses_the_delegation_list_for_each_launch() -> None:
    chosen = select_transcripts(
        {
            "tools:task-b|tools:inner": [
                {
                    "type": "ai",
                    "id": "only-tool",
                    "content": "",
                    "tool_calls": [{"id": "x", "name": "get_sql", "args": {}}],
                },
            ],
            "tools:task-b": [
                {"type": "human", "content": "Second question"},
                {"type": "ai", "id": "b", "content": "Second answer"},
            ],
            "tools:task-a": [
                {"type": "human", "content": "First question"},
                {"type": "ai", "id": "a", "content": "First answer"},
            ],
        }
    )

    assert [item["delegation"] for item in chosen] == [
        "First question",
        "Second question",
    ]
    assert chosen[0]["entries"][0]["content"] == "First answer"


def test_text_and_thinking_cover_the_other_content_shapes() -> None:
    assert (
        _text_from_content(["plain", {"type": "text", "text": " more"}]) == "plain more"
    )
    assert _text_from_content(None) == ""
    assert _text_from_content(7) == "7"
    assert _thinking_from_content("nope") == ""
    assert (
        _thinking_from_content(
            [
                "skip",
                {"type": "redacted_thinking", "thinking": "hidden"},
                {"type": "text", "text": "not a thought"},
                {"type": "reasoning", "reasoning": "because"},
            ]
        )
        == "because"
    )


def test_transcript_skips_junk_and_renames_a_task_launch() -> None:
    built = transcript_from_messages(
        [
            "not a message",
            {"type": "system", "content": "ignore"},
            {"type": "ai", "content": ""},
            {
                "type": "ai",
                "content": None,
                "tool_calls": [
                    "bad",
                    {"name": 1, "args": "nope"},
                    {
                        "id": "launch",
                        "name": "task",
                        "args": {"subagent_type": "analyst"},
                    },
                ],
            },
            {"type": "tool", "tool_call_id": None, "content": "orphan"},
        ]
    )

    assert built is not None
    assert built["delegation"] == ""
    assert built["entries"][0]["id"] == "m-0"
    assert built["entries"][0]["tool_calls"][1]["name"] == "analyst"
    assert transcript_from_messages([]) is None


def test_select_transcripts_prefers_the_list_that_starts_with_a_person() -> None:
    chosen = select_transcripts(
        {
            "tools:one|tools:inner": [
                {"type": "human", "content": "The question"},
                {"type": "ai", "id": "extra", "content": "nested extra"},
                {"type": "ai", "id": "short", "content": "inner only"},
            ],
            "tools:one": [
                {"type": "human", "content": "The question"},
                {"type": "ai", "id": "full", "content": "The answer"},
            ],
        }
    )

    assert chosen[0]["delegation"] == "The question"
    assert chosen[0]["entries"][0]["content"] == "The answer"


class _Cursor:
    def __init__(self, row: object) -> None:
        self._row = row

    async def fetchone(self) -> object:
        return self._row


class _Rows:
    def __init__(self, rows: list[tuple[object, object]]) -> None:
        self._rows = rows

    def __aiter__(self) -> "_Rows":
        self._index = 0
        return self

    async def __anext__(self) -> tuple[object, object]:
        if self._index >= len(self._rows):
            raise StopAsyncIteration
        row = self._rows[self._index]
        self._index += 1
        return row


class _Conn:
    def __init__(self, *, row: object = None, rows: list | None = None) -> None:
        self._row = row
        self._rows = rows or []
        self.calls: list[tuple[str, object]] = []

    async def __aenter__(self) -> "_Conn":
        return self

    async def __aexit__(self, *_args: object) -> bool:
        return False

    async def execute(self, sql: str, params: object = None) -> object:
        self.calls.append((sql, params))
        if "checkpoint_blobs" in sql:
            return _Rows(self._rows)
        return _Cursor(self._row)


def _connect_factory(connections: list[_Conn]):
    pending = list(connections)

    async def connect(_uri: str) -> _Conn:
        return pending.pop(0)

    return connect


@pytest.mark.asyncio
async def test_saved_transcripts_are_empty_without_a_database() -> None:
    request = MagicMock()
    with (
        patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
        patch("deep_agent.src.settings.settings") as settings,
    ):
        settings.database_uri = ""
        assert await get_subagent_transcripts("thread-1", request) == {
            "transcripts": []
        }
        assert await _load_namespace_messages("thread-1") == {}


@pytest.mark.asyncio
async def test_saved_transcripts_hide_a_missing_thread_and_a_bad_read() -> None:
    request = MagicMock()
    with (
        patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
        patch("deep_agent.src.settings.settings") as settings,
        patch("psycopg.AsyncConnection.connect", _connect_factory([_Conn(row=None)])),
    ):
        settings.database_uri = "postgresql://example"
        with pytest.raises(HTTPException) as missing:
            await get_subagent_transcripts("missing", request)
        assert missing.value.status_code == 404

    with (
        patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
        patch("deep_agent.src.settings.settings") as settings,
        patch("psycopg.AsyncConnection.connect", side_effect=RuntimeError("down")),
    ):
        settings.database_uri = "postgresql://example"
        with pytest.raises(HTTPException) as failed:
            await get_subagent_transcripts("thread-1", request)
        assert failed.value.status_code == 503


@pytest.mark.asyncio
async def test_saved_transcripts_read_one_conversation_from_the_database() -> None:
    request = MagicMock()
    message = {"type": "human", "content": "Score the accounts"}
    blob = msgpack.packb(
        [
            ["messages", 1, message],
            "skip",
            ["short"],
            [1, 2, "not-a-dict"],
        ]
    )
    nested = msgpack.packb(
        {"type": "ai", "id": "a", "content": msgpack.ExtType(1, b"not-msgpack")}
    )
    rows = [
        ("tools:task-a", blob),
        (None, b"x"),
        ("tools:bad", b"not-msgpack"),
        ("tools:nested", nested),
    ]
    ownership = _Conn(row=(1,))
    connect = _connect_factory([ownership, _Conn(rows=rows)])
    with (
        patch("deep_agent.aegra.auth.ENABLE_AUTH", True),
        patch(
            "deep_agent.aegra.auth_helpers.authenticated_user_id",
            new=AsyncMock(return_value="user-1"),
        ),
        patch("deep_agent.src.settings.settings") as settings,
        patch("psycopg.AsyncConnection.connect", connect),
    ):
        settings.database_uri = "postgresql://example"
        body = await get_subagent_transcripts("thread-1", request)

    assert body["transcripts"][0]["delegation"] == "Score the accounts"
    assert any(
        "user_id = %s" in sql and params == ("thread-1", "user-1")
        for sql, params in ownership.calls
    )
