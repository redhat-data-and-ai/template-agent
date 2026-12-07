"""Unit tests for Temporal activities (in-process calls as owner + SA)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from temporalio.exceptions import ApplicationError

from deep_agent.temporal import activities
from deep_agent.temporal.identity import errors
from deep_agent.temporal.identity.entities import Owner
from deep_agent.temporal.identity.errors import AccessDenied
from deep_agent.temporal.models import (
    AgentCall,
    PollInput,
    ResultInput,
    RunAuth,
    StatusUpdateInput,
)

AUTH = RunAuth(
    owner=Owner(sub="alice-sub", email="alice@example.com", preferred_username="alice"),
    service_account="team-bot",
    schedule_id="sched-daily",
)


def _resp(status: int, body=None) -> httpx.Response:
    return httpx.Response(
        status,
        json=body if body is not None else {},
        request=httpx.Request("GET", "http://x"),
    )


@pytest.fixture()
def client():
    return MagicMock(spec=httpx.AsyncClient)


@pytest.fixture()
def agent(client):
    @asynccontextmanager
    async def fake_agent(_auth, timeout=30):
        yield client

    with patch.object(activities, "_agent", fake_agent):
        yield client


@pytest.fixture()
def activity_info():
    info = MagicMock(workflow_id="wf-1", workflow_run_id="run-1")
    with (
        patch.object(activities.activity, "info", return_value=info),
        patch.object(activities.activity, "logger"),
    ):
        yield info


class TestSubmit:
    async def test_creates_owner_thread_and_run(self, agent, activity_info):
        agent.post = AsyncMock(side_effect=[_resp(200), _resp(200, {"run_id": "r1"})])
        agent.get = AsyncMock(return_value=_resp(200, []))

        result = await activities.submit_agent_invoke(
            AgentCall(agent="a", message="hi", auth=AUTH)
        )

        assert result.run_id == "r1"
        thread_call = agent.post.await_args_list[0]
        assert thread_call.args[0] == "/threads"
        body = thread_call.kwargs["json"]
        assert body["if_exists"] == "do_nothing"
        assert body["thread_id"] == result.thread_id
        assert body["metadata"]["owner"] == "alice-sub"
        assert body["metadata"]["actor"] == "team-bot"
        assert body["metadata"]["source"] == "temporal_workflow"
        assert "workflow_name" not in body["metadata"]

    async def test_workflow_name_set_at_thread_creation(self, agent, activity_info):
        agent.post = AsyncMock(side_effect=[_resp(200), _resp(200, {"run_id": "r1"})])
        agent.get = AsyncMock(return_value=_resp(200, []))

        await activities.submit_agent_invoke(
            AgentCall(agent="a", message="hi", workflow_name="weekly-report", auth=AUTH)
        )

        thread_meta = agent.post.await_args_list[0].kwargs["json"]["metadata"]
        run_meta = agent.post.await_args_list[1].kwargs["json"]["metadata"]
        assert thread_meta["workflow_name"] == "weekly-report"
        assert run_meta["workflow_name"] == "weekly-report"
        agent.patch.assert_not_called()  # no separate metadata PATCH

    async def test_retry_reuses_existing_run(self, agent, activity_info):
        agent.post = AsyncMock(return_value=_resp(200))
        agent.get = AsyncMock(return_value=_resp(200, [{"run_id": "existing"}]))

        result = await activities.submit_agent_invoke(
            AgentCall(agent="a", message="hi", auth=AUTH)
        )

        assert result.run_id == "existing"
        assert agent.post.await_count == 1  # thread only, no second run

    async def test_failed_run_list_retries_without_new_run(self, agent, activity_info):
        """A lost creation response + failing list must not submit twice."""
        agent.post = AsyncMock(return_value=_resp(200))
        agent.get = AsyncMock(return_value=_resp(503))

        with pytest.raises(ApplicationError) as exc:
            await activities.submit_agent_invoke(
                AgentCall(agent="a", message="hi", auth=AUTH)
            )

        assert not exc.value.non_retryable  # Temporal retries the step
        assert agent.post.await_count == 1  # thread only, no run created

    async def test_forbidden_is_non_retryable(self, agent, activity_info):
        agent.post = AsyncMock(return_value=_resp(403))
        with pytest.raises(ApplicationError) as exc:
            await activities.submit_agent_invoke(
                AgentCall(agent="a", message="hi", auth=AUTH)
            )
        assert exc.value.non_retryable


class TestPollResultStatus:
    async def test_poll(self, agent):
        agent.get = AsyncMock(return_value=_resp(200, {"status": "success"}))
        result = await activities.poll_agent_status(
            PollInput(auth=AUTH, agent="a", thread_id="t", run_id="r")
        )
        assert result.status == "success"
        agent.get.assert_awaited_once_with("/threads/t/runs/r")

    async def test_result_last_ai_message(self, agent):
        state = {
            "values": {
                "messages": [
                    {"type": "human", "content": "q"},
                    {"type": "ai", "content": "answer"},
                ]
            }
        }
        agent.get = AsyncMock(return_value=_resp(200, state))
        result = await activities.get_agent_result(
            ResultInput(auth=AUTH, agent="a", thread_id="t")
        )
        assert result.output == "answer"

    async def test_result_http_error(self, agent):
        agent.get = AsyncMock(return_value=_resp(500))
        result = await activities.get_agent_result(
            ResultInput(auth=AUTH, agent="a", thread_id="t")
        )
        assert "HTTP 500" in result.error

    async def test_update_status(self, agent):
        agent.patch = AsyncMock(return_value=_resp(200))
        with patch.object(activities.activity, "logger"):
            await activities.update_thread_status(
                StatusUpdateInput(auth=AUTH, thread_id="t", workflow_status="success")
            )
        agent.patch.assert_awaited_once_with(
            "/threads/t", json={"metadata": {"workflow_status": "success"}}
        )


class TestAuthFailure:
    async def test_identity_error_pauses_schedule_and_fails_run(self):
        run_identity = MagicMock()

        @asynccontextmanager
        async def denied(_owner, _sa):
            raise AccessDenied("owner lost access")
            yield  # pragma: no cover

        run_identity.headers = denied
        container = MagicMock(run_identity=run_identity)
        pause = AsyncMock()
        with (
            patch.object(activities, "identity", container),
            patch.object(activities, "_pause_schedule", pause),
            pytest.raises(ApplicationError) as exc,
        ):
            await activities.poll_agent_status(
                PollInput(auth=AUTH, agent="a", thread_id="t", run_id="r")
            )

        assert exc.value.non_retryable
        assert exc.value.type == "AccessDenied"
        pause.assert_awaited_once()
        assert pause.await_args.args[0] == "sched-daily"


class TestHelpers:
    def test_loopback_url_uses_agent_port(self):
        container = MagicMock()
        container.settings.agent_port = 5099
        with patch.object(activities, "identity", container):
            assert activities._loopback_url() == "http://127.0.0.1:5099"

    async def test_pause_schedule_skips_without_id(self):
        get_client = AsyncMock()
        with patch("deep_agent.temporal.client.get_temporal_client", get_client):
            await activities._pause_schedule("", "reason")
        get_client.assert_not_awaited()

    async def test_pause_schedule_keeps_the_note(self):
        """Pauses via pause_workflow (keeps ``name | cron | created_by``)."""
        pause = AsyncMock(return_value={"status": "success"})
        with patch("deep_agent.temporal.tools.workflow_tools.pause_workflow", pause):
            await activities._pause_schedule("sched-daily", "AccessDenied: gone")
        pause.assert_awaited_once_with("sched-daily")

    async def test_pause_failure_is_logged_not_raised(self):
        with patch(
            "deep_agent.temporal.client.get_temporal_client",
            AsyncMock(side_effect=RuntimeError("down")),
        ):
            await activities._pause_schedule("sched-daily", "reason")  # no raise

    async def test_agent_client_targets_loopback_with_delegated_headers(self):
        @asynccontextmanager
        async def headers(_owner, _sa):
            yield {"x-delegation-ticket": "t", "Authorization": "Bearer sa"}

        container = MagicMock()
        container.settings.agent_port = 5002
        container.run_identity.headers = headers
        with patch.object(activities, "identity", container):
            async with activities._agent(AUTH) as client:
                assert str(client.base_url) == "http://127.0.0.1:5002"
                assert client.headers["x-delegation-ticket"] == "t"


class TestDirectInvokeBehaviour:
    """Behaviour first covered by #517's tests, on the per-owner path."""

    async def test_missing_run_id_is_a_clear_error(self, agent, activity_info):
        agent.post = AsyncMock(side_effect=[_resp(200), _resp(200, {})])
        agent.get = AsyncMock(return_value=_resp(200, []))
        with pytest.raises(ApplicationError, match="no run_id"):
            await activities.submit_agent_invoke(
                AgentCall(agent="a", message="hi", auth=AUTH)
            )

    @pytest.mark.parametrize(("status", "retryable"), [(500, True), (401, False)])
    async def test_poll_http_errors(self, agent, status, retryable):
        agent.get = AsyncMock(return_value=_resp(status))
        with pytest.raises(ApplicationError) as exc:
            await activities.poll_agent_status(
                PollInput(auth=AUTH, thread_id="t", run_id="r")
            )
        assert exc.value.non_retryable is (not retryable)

    async def test_result_without_ai_message_falls_back(self, agent):
        state = {"values": {"messages": [{"type": "human", "content": "q"}]}}
        agent.get = AsyncMock(return_value=_resp(200, state))
        result = await activities.get_agent_result(
            ResultInput(auth=AUTH, thread_id="t")
        )
        assert result.output == "Agent completed"


def _failing_identity(error: Exception) -> MagicMock:
    run_identity = MagicMock()

    @asynccontextmanager
    async def fail(_owner, _sa):
        raise error
        yield  # pragma: no cover

    run_identity.headers = fail
    return MagicMock(run_identity=run_identity)


class TestWhichFailuresPause:
    @pytest.mark.parametrize(
        "error",
        [
            errors.SchedulingDisabled("Scheduled runs are disabled: not configured"),
            errors.SSOUnavailable("SSO grant failed: ConnectTimeout"),
            errors.SSOUnavailable("SSO grant failed: HTTP 429"),
            errors.ServiceAccountChanged(),
            errors.DelegationUnavailable(),
            errors.VaultAccessDenied(),
        ],
        ids=lambda e: type(e).__name__,
    )
    async def test_temporary_failure_retries_without_pausing(self, error):
        pause = AsyncMock()
        with (
            patch.object(activities, "identity", _failing_identity(error)),
            patch.object(activities, "_pause_schedule", pause),
            pytest.raises(ApplicationError) as exc,
        ):
            await activities.poll_agent_status(
                PollInput(auth=AUTH, thread_id="t", run_id="r")
            )
        assert not exc.value.non_retryable  # Temporal retries it
        assert exc.value.type == type(error).__name__
        pause.assert_not_awaited()  # schedule stays active

    @pytest.mark.parametrize(
        "error",
        [
            errors.AccessDenied("Schedule owner 'alice' no longer has access"),
            errors.DeveloperAccessRequired(),
            errors.SALoginFailed("Service account is not registered"),
            errors.PersonalAccountRejected(),
        ],
        ids=lambda e: type(e).__name__,
    )
    async def test_permanent_failure_pauses_and_stops(self, error):
        pause = AsyncMock()
        with (
            patch.object(activities, "identity", _failing_identity(error)),
            patch.object(activities, "_pause_schedule", pause),
            pytest.raises(ApplicationError) as exc,
        ):
            await activities.poll_agent_status(
                PollInput(auth=AUTH, thread_id="t", run_id="r")
            )
        assert exc.value.non_retryable
        pause.assert_awaited_once()
