"""RHITAIF-1933 — ``tool_call_*`` logs carry the tool name and the outcome.

Before this, ``on_tool_end`` logged a bare ``run_id``, so a reader could not
tell which tool ended or whether it worked, and the handler was only registered
when Granite Guardian was enabled. These tests pin both: the fields, and the
fact that the handler is a standalone audit concern that does not import or
depend on guardrails.
"""

from unittest.mock import patch
from uuid import uuid4

import pytest
from langchain_core.messages import ToolMessage

from deep_agent.src.audit.tool_callback import ToolCallLoggingCallbackHandler


@pytest.fixture
def handler():
    return ToolCallLoggingCallbackHandler()


class TestToolCallStart:
    @pytest.mark.asyncio
    async def test_logs_tool_name_and_input_keys(self, handler):
        run_id = uuid4()
        with patch("deep_agent.src.audit.tool_callback.logger") as log:
            await handler.on_tool_start(
                serialized={"name": "search_google_grounded"},
                input_str="",
                run_id=run_id,
                inputs={"q": "x", "limit": 3},
            )

        log.info.assert_called_once()
        assert log.info.call_args.args[0] == "tool_call_start"
        assert log.info.call_args.kwargs["tool"] == "search_google_grounded"
        assert log.info.call_args.kwargs["input_keys"] == ["limit", "q"]
        assert log.info.call_args.kwargs["run_id"] == str(run_id)

    @pytest.mark.asyncio
    async def test_missing_serialized_name_falls_back_to_unknown(self, handler):
        with patch("deep_agent.src.audit.tool_callback.logger") as log:
            await handler.on_tool_start(serialized={}, input_str="", run_id=uuid4())

        assert log.info.call_args.kwargs["tool"] == "unknown"


class TestToolCallEnd:
    """AC6 — ``on_tool_end`` logs tool name and status, not just ``run_id``."""

    @pytest.mark.asyncio
    async def test_logs_tool_name_from_the_name_kwarg(self, handler):
        with patch("deep_agent.src.audit.tool_callback.logger") as log:
            await handler.on_tool_end(
                output=ToolMessage(content="ok", tool_call_id="1", status="success"),
                run_id=uuid4(),
                name="search_google_grounded",
            )

        assert log.info.call_args.args[0] == "tool_call_end"
        assert log.info.call_args.kwargs["tool"] == "search_google_grounded"
        assert log.info.call_args.kwargs["status"] == "success"

    @pytest.mark.asyncio
    async def test_failed_tool_message_logs_status_error(self, handler):
        with patch("deep_agent.src.audit.tool_callback.logger") as log:
            await handler.on_tool_end(
                output=ToolMessage(content="429", tool_call_id="1", status="error"),
                run_id=uuid4(),
                name="search_google_grounded",
            )

        assert log.info.call_args.kwargs["status"] == "error"

    @pytest.mark.asyncio
    async def test_plain_string_output_defaults_to_success(self, handler):
        with patch("deep_agent.src.audit.tool_callback.logger") as log:
            await handler.on_tool_end(output="some text", run_id=uuid4(), name="ls")

        assert log.info.call_args.kwargs["status"] == "success"

    @pytest.mark.asyncio
    async def test_missing_name_kwarg_falls_back_to_unknown(self, handler):
        with patch("deep_agent.src.audit.tool_callback.logger") as log:
            await handler.on_tool_end(output="x", run_id=uuid4())

        assert log.info.call_args.kwargs["tool"] == "unknown"


class TestToolCallError:
    """Driven through a real tool, never by hand-fed kwargs.

    Hand-feeding ``name=`` here would assert a false premise: langchain_core
    passes the tool name to ``on_tool_end`` but **not** to ``on_tool_error``
    (``langchain_core/tools/base.py:1135``/``:1266`` vs ``:1132``/``:1262``).
    A test that supplies it itself passes while production logs the wrong
    thing.
    """

    @pytest.mark.asyncio
    async def test_logs_the_error_from_a_real_failing_tool(self, handler):
        from langchain_core.tools import StructuredTool

        async def boom(q: str) -> str:
            raise RuntimeError("transport died")

        tool = StructuredTool.from_function(
            coroutine=boom, name="search_google_grounded", description="d"
        )

        with patch("deep_agent.src.audit.tool_callback.logger") as log:
            with pytest.raises(RuntimeError):
                await tool.ainvoke(
                    {
                        "name": "search_google_grounded",
                        "args": {"q": "x"},
                        "id": "1",
                        "type": "tool_call",
                    },
                    config={"callbacks": [handler]},
                )

        log.warning.assert_called_once()
        assert log.warning.call_args.args[0] == "tool_call_error"
        assert log.warning.call_args.kwargs["error"] == "transport died"
        assert log.warning.call_args.kwargs["error_type"] == "RuntimeError"

    @pytest.mark.asyncio
    async def test_claims_no_tool_name_it_was_not_given(self, handler):
        """langchain_core sends no name here, so no ``tool`` field is logged.

        Logging ``tool="unknown"`` on every transport failure is worse than
        logging nothing: the operator joins on ``run_id`` against
        ``tool_call_start``, which does carry the name.
        """
        with patch("deep_agent.src.audit.tool_callback.logger") as log:
            await handler.on_tool_error(error=RuntimeError("x"), run_id=uuid4())

        assert "tool" not in log.warning.call_args.kwargs
        assert "run_id" in log.warning.call_args.kwargs


class TestHandlerIsIsolatedFromGuardrails:
    """Coupling guard only.

    AC5 is about *registration*, and the test that actually proves it is
    ``tests/unit/aegra/test_telemetry.py::TestSetupToolCallLogging``. These
    keep the module from drifting back into a guardrails dependency.
    """

    def test_handler_does_not_raise_errors_into_the_run(self, handler):
        """``raise_error`` stays false so a logging bug cannot kill a tool batch."""
        assert handler.raise_error is False

    def test_module_imports_nothing_from_guardrails(self):
        """A guardrails import here would re-couple the two concerns."""
        import ast
        from pathlib import Path

        import deep_agent.src.audit.tool_callback as module

        tree = ast.parse(Path(module.__file__).read_text())
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)

        assert not any("guardrails" in name for name in imported), imported

    @pytest.mark.asyncio
    async def test_callbacks_never_raise(self, handler):
        """A batch of parallel tools must not be cancelled by this handler."""
        await handler.on_tool_start(serialized=None, input_str="", run_id=uuid4())
        await handler.on_tool_end(output=None, run_id=uuid4())
        await handler.on_tool_error(error=RuntimeError("x"), run_id=uuid4())
