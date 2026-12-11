"""Structured ``tool_call_*`` logs for every tool invocation.

Registered unconditionally at startup. Tool-call observability is an audit
concern, not a safety one, so it does not depend on ``guardrail.enabled`` —
previously these lines lived on the Granite Guardian callback and vanished
entirely whenever guardrails were off (RHITAIF-1933).

``on_tool_end`` receives the tool name as the ``name`` kwarg and the
``ToolMessage`` itself, so it logs both the name and the outcome rather than a
bare ``run_id``.

``on_tool_error`` does **not** get a name — langchain_core passes only
``tool_call_id`` to it (``langchain_core/tools/base.py:1132`` sync,
``:1262`` async) — so it logs no ``tool`` field. Correlate it with the
``tool_call_start`` line, which carries both the name and the same ``run_id``.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler

from deep_agent.utils.pylogger import get_python_logger

logger = get_python_logger()

_UNKNOWN_TOOL = "unknown"


def _tool_status(output: Any) -> str:
    """Return the ``ToolMessage`` status, defaulting to ``success``.

    A tool that returns a plain string or a ``Command`` has no status field;
    reaching ``on_tool_end`` at all means it did not raise.
    """
    status = getattr(output, "status", None)
    return status if isinstance(status, str) and status else "success"


class ToolCallLoggingCallbackHandler(AsyncCallbackHandler):
    """Emit one structured log line per tool start, end and error."""

    async def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Log the tool name and the argument keys it was called with."""
        logger.info(
            "tool_call_start",
            tool=(serialized or {}).get("name", _UNKNOWN_TOOL),
            run_id=str(run_id),
            input_keys=sorted((inputs or {}).keys()),
        )

    async def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Log the tool name and whether the call succeeded or failed."""
        logger.info(
            "tool_call_end",
            tool=kwargs.get("name") or _UNKNOWN_TOOL,
            status=_tool_status(output),
            run_id=str(run_id),
        )

    async def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Log a tool call that raised rather than returning a result.

        No ``tool`` field: langchain_core does not pass the name to this hook.
        Join on ``run_id`` against the ``tool_call_start`` line.
        """
        logger.warning(
            "tool_call_error",
            run_id=str(run_id),
            error=str(error),
            error_type=type(error).__name__,
        )
