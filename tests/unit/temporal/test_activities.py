"""Unit tests for Temporal activities: owner + SA identity and thread status."""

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
from deep_agent.temporal.models import RunAuth, StatusUpdateInput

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


_STATUS = StatusUpdateInput(auth=AUTH, thread_id="t", workflow_status="success")


@pytest.fixture
def client():
    return MagicMock(spec=httpx.AsyncClient)


@pytest.fixture
def agent(client):
    @asynccontextmanager
    async def fake_agent(_auth, timeout=30):
        yield client

    with patch.object(activities, "_agent", fake_agent):
        yield client


@pytest.fixture
def activity_info():
    info = MagicMock(workflow_id="wf-1", workflow_run_id="run-1")
    with (
        patch.object(activities.activity, "info", return_value=info),
        patch.object(activities.activity, "logger"),
    ):
        yield info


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
            await activities.update_thread_status(_STATUS)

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
            await activities.update_thread_status(_STATUS)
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
            await activities.update_thread_status(_STATUS)
        assert exc.value.non_retryable
        pause.assert_awaited_once()


class TestUpdateThreadStatus:
    """Transient failures are retried by Temporal; other 4xx are dropped."""

    async def test_patches_workflow_status(self, agent):
        agent.patch = AsyncMock(return_value=_resp(200))
        with patch.object(activities.activity, "logger"):
            await activities.update_thread_status(_STATUS)
        agent.patch.assert_awaited_once_with(
            "/threads/t", json={"metadata": {"workflow_status": "success"}}
        )

    async def test_transport_error_is_retryable(self, agent):
        agent.patch = AsyncMock(side_effect=httpx.ConnectError("refused"))
        with (
            patch.object(activities.activity, "logger"),
            pytest.raises(ApplicationError) as err,
        ):
            await activities.update_thread_status(_STATUS)
        assert not err.value.non_retryable
        assert "ConnectError" in str(err.value)

    @pytest.mark.parametrize("status", [429, 500, 503])
    async def test_transient_status_is_retryable(self, agent, status):
        agent.patch = AsyncMock(return_value=_resp(status))
        with (
            patch.object(activities.activity, "logger"),
            pytest.raises(ApplicationError) as err,
        ):
            await activities.update_thread_status(_STATUS)
        assert not err.value.non_retryable
        assert str(status) in str(err.value)

    @pytest.mark.parametrize("status", [400, 403, 404])
    async def test_client_error_is_logged_and_dropped(self, agent, status):
        agent.patch = AsyncMock(return_value=_resp(status))
        # structlog, not activity.logger: the correlation fields are passed
        # as keywords so they survive into the JSON line.
        with patch.object(activities, "logger") as log:
            await activities.update_thread_status(_STATUS)
        log.warning.assert_called_once()
        assert log.warning.call_args.args[0] == "workflow_status_update_failed"
        assert log.warning.call_args.kwargs["status_code"] == status


class _Sessions:
    """Fake delegation sessions: numbered tickets, records revokes."""

    def __init__(self, token_exp: float | None = None, error=None):
        self.issued = 0
        self.revoked: list[str] = []
        self.token_exp = token_exp
        self.error = error

    @asynccontextmanager
    async def headers_with_expiry(self, _owner, _sa):
        if self.error:
            raise self.error
        self.issued += 1
        ticket = f"ticket-{self.issued}"
        try:
            yield (
                {"x-delegation-ticket": ticket, "Authorization": "Bearer opaque"},
                (self.token_exp if self.token_exp is not None else float("inf")),
            )
        finally:
            self.revoked.append(ticket)


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class TestRunTokens:
    """One long headless activity renews its delegation ticket."""

    @staticmethod
    def _tokens(sessions, clock):
        container = MagicMock(run_identity=sessions)
        patcher = patch.object(activities, "identity", container)
        patcher.start()
        return activities._RunTokens(AUTH, clock=clock), patcher

    async def test_reuses_ticket_while_fresh(self):
        sessions, clock = _Sessions(), _Clock()
        tokens, patcher = self._tokens(sessions, clock)
        try:
            first = await tokens.headers()
            clock.now = 100
            second = await tokens.headers()
        finally:
            patcher.stop()
        assert first == second
        assert sessions.issued == 1
        assert first["x-delegation-ticket"] == "ticket-1"

    async def test_renews_before_ticket_ttl_and_revokes_old(self):
        from deep_agent.temporal.identity.constants import (
            DELEGATION_TICKET_TTL_SECONDS,
        )

        sessions, clock = _Sessions(), _Clock()
        tokens, patcher = self._tokens(sessions, clock)
        try:
            await tokens.headers()
            clock.now = DELEGATION_TICKET_TTL_SECONDS - 30  # inside the margin
            renewed = await tokens.headers()
            await tokens.aclose()
        finally:
            patcher.stop()
        assert renewed["x-delegation-ticket"] == "ticket-2"
        assert sessions.revoked == ["ticket-1", "ticket-2"]

    async def test_renews_when_sa_token_is_about_to_expire(self):
        import time

        sessions, clock = _Sessions(token_exp=time.time() + 10), _Clock()
        tokens, patcher = self._tokens(sessions, clock)
        try:
            await tokens.headers()
            sessions.token_exp = time.time() + 600  # broker hands a fresh one
            renewed = await tokens.headers()
            again = await tokens.headers()
        finally:
            patcher.stop()
        assert renewed["x-delegation-ticket"] == "ticket-2"
        assert again["x-delegation-ticket"] == "ticket-2"  # fresh: kept

    async def test_aclose_without_use_does_nothing(self):
        sessions = _Sessions()
        tokens, patcher = self._tokens(sessions, _Clock())
        try:
            await tokens.aclose()
        finally:
            patcher.stop()
        assert sessions.issued == 0
        assert sessions.revoked == []

    async def test_identity_error_propagates(self):
        tokens, patcher = self._tokens(_Sessions(error=AccessDenied("gone")), _Clock())
        try:
            with pytest.raises(AccessDenied):
                await tokens.headers()
        finally:
            patcher.stop()
