"""the caller-supplied trace header must never 500 a route."""

from __future__ import annotations

import pytest

from deep_agent.src.audit.context import clear_audit_context, get_audit_context
from deep_agent.temporal.identity.authorizer import _bind_caller, trace_id_from


class _Req:
    """Minimal stand-in for a Starlette Request."""

    def __init__(self, **headers: str) -> None:
        self.headers = headers


@pytest.fixture(autouse=True)
def _clean():
    clear_audit_context()
    yield
    clear_audit_context()


@pytest.mark.parametrize(
    "header",
    ["   ", "\t\n", "", "x" * 513],
    ids=["spaces", "whitespace", "empty", "too-long"],
)
def test_unusable_trace_header_does_not_raise(header):
    """bind_audit_context rejects these with ValueError; a 500 per request."""
    _bind_caller(_Req(**{"x-trace-id": header}), "alice")
    assert get_audit_context()["trace_id"] is None
    assert get_audit_context()["user"] == "alice"


def test_usable_trace_header_is_bound():
    _bind_caller(_Req(**{"x-trace-id": "  abc123  "}), "alice")
    assert get_audit_context()["trace_id"] == "abc123"


def test_falls_back_to_request_id_header():
    assert trace_id_from(_Req(**{"x-request-id": "rid-7"})) == "rid-7"


def test_trace_id_wins_over_request_id():
    assert trace_id_from(_Req(**{"x-trace-id": "tid", "x-request-id": "rid"})) == "tid"


@pytest.mark.parametrize("bad", ["   ", "", "x" * 513], ids=["spaces", "empty", "long"])
def test_an_unusable_trace_id_does_not_swallow_the_request_id(bad):
    """Each header is judged on its own.

    Chained with `or`, a blank X-Trace-ID counted as present and the
    perfectly good X-Request-ID behind it was never looked at.
    """
    req = _Req(**{"x-trace-id": bad, "x-request-id": "rid-7"})
    assert trace_id_from(req) == "rid-7"


def test_blank_username_does_not_raise():
    _bind_caller(_Req(**{"x-trace-id": "t"}), "   ")
    assert get_audit_context()["user"] is None


def test_an_over_long_username_is_truncated_not_raised():
    """Nothing upstream caps preferred_username.

    Without the bound, bind_audit_context raises and an authenticated
    request 500s on an audit-only line.
    """
    _bind_caller(_Req(**{"x-trace-id": "t"}), "u" * 600)
    assert get_audit_context()["user"] == "u" * 512


@pytest.mark.parametrize(
    ("candidates", "expected"),
    [
        (("alice",), "alice"),
        (("  alice  ",), "alice"),
        (("",), None),
        (("   ",), None),
        ((None,), None),
        (("u" * 600,), "u" * 512),
        # a blank first candidate must not hide a usable second one
        (("   ", "sub-abc"), "sub-abc"),
        ((None, "sub-abc"), "sub-abc"),
        (("", ""), None),
        (("alice", "sub-abc"), "alice"),
    ],
)
def test_audit_actor_normalises(candidates, expected):
    """Every trap that shipped as a real bug, in one place."""
    from deep_agent.src.audit.context import audit_actor

    assert audit_actor(*candidates) == expected


def test_audit_actor_output_is_always_bindable():
    """Whatever it returns must not make bind_audit_context raise."""
    from deep_agent.src.audit.context import audit_actor, bind_audit_context

    for raw in ["", "   ", None, "u" * 600, "alice", "\t\n"]:
        bind_audit_context(user=audit_actor(raw))


class TestActivityCorrelationOrder:
    """The SA token events fire inside run_identity.headers().__aenter__.

    If the activity binds the trace id after entering that context, the
    ticket's compliance events -- token acquired / refreshed / failed --
    carry no correlation id at all.
    """

    async def test_trace_is_bound_before_the_sa_token_is_acquired(self):
        from contextlib import asynccontextmanager
        from unittest.mock import MagicMock, patch

        from deep_agent.temporal import activities
        from deep_agent.temporal.identity.entities import Owner
        from deep_agent.temporal.models import RunAuth

        seen: dict[str, str | None] = {}

        @asynccontextmanager
        async def fake_headers(_owner, _sa):
            # stands in for broker.get_token(), which emits the audit events
            seen["at_token_time"] = get_audit_context()["trace_id"]
            yield {"Authorization": "Bearer x"}

        class FakeClient:
            def __init__(self, **_kw):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_a):
                return False

        fake_identity = MagicMock()
        fake_identity.run_identity.headers = fake_headers
        fake_identity.settings.agent_port = 5002

        info = MagicMock(workflow_id="wf-1", workflow_run_id="run-1", attempt=1)
        auth = RunAuth(
            owner=Owner(sub="s", email="a@b.c", preferred_username="a"),
            service_account="bot",
            schedule_id="sched-1",
        )

        with (
            patch.object(activities, "identity", fake_identity),
            patch.object(activities.httpx, "AsyncClient", FakeClient),
            patch.object(activities.activity, "info", return_value=info),
        ):
            async with activities._agent(auth):
                pass

        assert seen["at_token_time"] == "run-1"


class TestRejectedOperationsAreAudited:
    """A refused operation must leave a record, like every accepted one does."""

    def test_invalid_name_is_audited(self):
        from unittest.mock import patch

        import fastapi

        from deep_agent.aegra import workflow_routes as wr

        with (
            patch.object(wr, "emit_audit_event") as emit,
            pytest.raises(fastapi.HTTPException) as exc,
        ):
            wr._validate_name("bad name!!")

        assert exc.value.status_code == 400
        assert emit.call_args.args[0] == "temporal_workflow_rejected"
        assert emit.call_args.kwargs["reason"] == "invalid_name"
        assert emit.call_args.kwargs["outcome"] == "failure"
        assert emit.call_args.kwargs["workflow_name"] == "bad name!!"

    def test_overlong_name_is_truncated_before_it_is_logged(self):
        """The name is caller-supplied and this runs before authentication."""
        from unittest.mock import patch

        import fastapi

        from deep_agent.aegra import workflow_routes as wr

        with (
            patch.object(wr, "emit_audit_event") as emit,
            pytest.raises(fastapi.HTTPException),
        ):
            wr._validate_name("!" * 5000)

        logged = emit.call_args.kwargs["workflow_name"]
        assert logged.endswith("...truncated")
        assert len(logged) < 200

    def test_valid_name_emits_nothing(self):
        from unittest.mock import patch

        from deep_agent.aegra import workflow_routes as wr

        with patch.object(wr, "emit_audit_event") as emit:
            wr._validate_name("perfectly-fine_name1")
        assert emit.call_args_list == []


class TestRejectionCarriesTheCallersTrace:
    """A pre-auth rejection must be joinable to the rest of that request.

    The authorizer binds the caller's trace, but only once the caller is
    identified. Validation runs earlier, so the route has to bind it first
    or the emitter falls through to the OTel span id and the request ends
    up with two different trace ids.
    """

    async def test_invalid_name_event_uses_the_caller_header(self):
        from unittest.mock import patch

        import fastapi

        from deep_agent.aegra import workflow_routes as wr

        class Req:
            url = type("U", (), {"path": "/api/workflows/bad name!!/trigger"})()
            headers = {"x-trace-id": "caller-supplied-id"}

        req = Req()
        with (
            patch.object(wr, "_check_temporal", return_value=None),
            patch.object(wr, "emit_audit_event") as emit,
            pytest.raises(fastapi.HTTPException),
        ):
            await wr._require_manager(req, "bad name!!")

        # emitted through the real emitter path, so the context must already
        # hold the caller's id by the time the event is built
        assert emit.call_args.args[0] == "temporal_workflow_rejected"
        assert get_audit_context()["trace_id"] == "caller-supplied-id"


class TestExecutionEvents:
    """Correlation and the content rule on the execution path."""

    async def test_agent_client_forwards_trace_header(self):
        """The Temporal run id reaches the agent, so both sides' logs join."""
        from contextlib import asynccontextmanager
        from unittest.mock import MagicMock, patch

        from deep_agent.temporal import activities
        from deep_agent.temporal.identity.entities import Owner
        from deep_agent.temporal.models import RunAuth

        captured: dict = {}

        @asynccontextmanager
        async def fake_headers(_owner, _sa):
            yield {"Authorization": "Bearer x"}

        class FakeClient:
            def __init__(self, **kw):
                captured.update(kw)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_a):
                return False

        fake_identity = MagicMock()
        fake_identity.run_identity.headers = fake_headers
        fake_identity.settings.agent_port = 5002
        info = MagicMock(workflow_id="wf-1", workflow_run_id="run-1", attempt=1)
        auth = RunAuth(
            owner=Owner(sub="s", email="a@b.c", preferred_username="a"),
            service_account="bot",
            schedule_id="sched-1",
        )

        with (
            patch.object(activities, "identity", fake_identity),
            patch.object(activities.httpx, "AsyncClient", FakeClient),
            patch.object(activities.activity, "info", return_value=info),
        ):
            async with activities._agent(auth):
                pass

        assert captured["headers"]["X-Trace-ID"] == "run-1"
        assert captured["headers"]["Authorization"] == "Bearer x"

    async def test_terminal_status_logs_the_finish_event(self):
        from contextlib import asynccontextmanager
        from unittest.mock import AsyncMock, MagicMock, patch

        import httpx

        from deep_agent.temporal import activities
        from deep_agent.temporal.identity.entities import Owner
        from deep_agent.temporal.models import RunAuth, StatusUpdateInput

        client = MagicMock(spec=httpx.AsyncClient)
        client.patch = AsyncMock(
            return_value=httpx.Response(200, request=httpx.Request("PATCH", "http://x"))
        )

        @asynccontextmanager
        async def fake_agent(_auth, timeout=30):
            yield client

        auth = RunAuth(
            owner=Owner(sub="s", email="a@b.c", preferred_username="a"),
            service_account="bot",
            schedule_id="sched-1",
        )
        info = MagicMock(workflow_id="wf-1", workflow_run_id="run-1", attempt=1)

        with (
            patch.object(activities, "_agent", fake_agent),
            patch.object(activities.activity, "info", return_value=info),
            patch.object(activities, "logger") as log,
        ):
            await activities.update_thread_status(
                StatusUpdateInput(auth=auth, thread_id="t1", workflow_status="success")
            )

        assert log.info.call_args.args[0] == "workflow_execution_finished"
        assert log.info.call_args.kwargs["workflow_status"] == "success"
        assert log.info.call_args.kwargs["workflow_run_id"] == "run-1"

    async def test_start_event_logs_prompt_length_never_the_prompt(self):
        """Prompts are user free text; stdout is retained in the log index.

        The start event fires before the run is built, so the rest of the
        activity is allowed to fail here -- the log call has already
        happened by then.
        """
        from unittest.mock import MagicMock, patch

        from deep_agent.temporal import activities
        from deep_agent.temporal.identity.entities import Owner
        from deep_agent.temporal.models import AgentCall, RunAuth

        prompt = "Summarise Q3 revenue for ACME Corp and email jane@acme.example"
        call = AgentCall(
            agent="a",
            message=prompt,
            workflow_name="daily",
            auth=RunAuth(
                owner=Owner(sub="s", email="a@b.c", preferred_username="a"),
                service_account="bot",
                schedule_id="sched-1",
            ),
        )
        info = MagicMock(workflow_id="wf-1", workflow_run_id="run-1", attempt=1)

        with (
            patch.object(activities.activity, "info", return_value=info),
            patch.object(activities, "identity", MagicMock()),
            patch.object(activities, "logger") as log,
        ):
            try:
                await activities.run_agent_headless(call)
            except Exception:
                pass  # everything after the start event may fail; not our concern

        starts = [
            c
            for c in log.info.call_args_list
            if c.args and c.args[0] == "workflow_execution_started"
        ]
        assert starts, "no workflow_execution_started event was emitted"
        kwargs = starts[0].kwargs
        assert kwargs["prompt_len"] == len(prompt)
        assert kwargs["schedule_id"] == "sched-1"
        assert "ACME" not in str(starts[0])
