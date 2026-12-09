"""Tests for the run_agent_headless Temporal activity."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from temporalio.exceptions import ApplicationError

from deep_agent.headless.client import LoopbackError
from deep_agent.headless.interrupts import StopReason
from deep_agent.headless.runner import RunResult
from deep_agent.temporal.activities import _resume_point, run_agent_headless
from deep_agent.temporal.identity import errors
from deep_agent.temporal.identity.constants import THREAD_SOURCE_SCHEDULE
from deep_agent.temporal.identity.entities import Owner
from deep_agent.temporal.models import AgentCall, RunAuth

AUTH = RunAuth(
    owner=Owner(sub="alice-sub", email="alice@example.com", preferred_username="alice"),
    service_account="team-bot",
    schedule_id="sched-daily",
)


class TestResumePoint:
    @pytest.mark.parametrize(
        ("details", "expected"),
        [
            (["t1", "r1"], ("t1", "r1", 0, None)),
            (["t1", "r1", 3, 1000.0], ("t1", "r1", 3, 1000.0)),
            (("t1", "r1", "x", "y"), ("t1", "r1", 0, None)),
            (["t1", "r1", -1], ("t1", "r1", 0, None)),
            ([], None),
            (["t1"], None),
            (["", "r1"], None),
            ([1, 2], None),
            (None, None),
        ],
    )
    def test_parse(self, details, expected):
        assert _resume_point(details) == expected


class TestRunAgentHeadless:
    @pytest.fixture(autouse=True)
    def _patch(self):
        self.runner = MagicMock(thread_id="")
        self.runner.run = AsyncMock(
            return_value=RunResult("t1", "r1", "success", output="done", approvals=2)
        )
        self.info = MagicMock(
            workflow_id="wf-id",
            workflow_run_id="wf-run",
            activity_id="3",
            heartbeat_details=[],
            attempt=1,
        )
        with (
            patch("deep_agent.temporal.activities.activity") as act,
            patch("deep_agent.temporal.activities._RunTokens") as tokens_cls,
            patch(
                "deep_agent.headless.runner.HeadlessRunner", return_value=self.runner
            ) as runner_cls,
            patch("deep_agent.headless.client.LoopbackClient") as client_cls,
        ):
            act.info.return_value = self.info
            client_cls.return_value.__aenter__ = AsyncMock(return_value=MagicMock())
            client_cls.return_value.__aexit__ = AsyncMock(return_value=False)
            tokens_cls.return_value.aclose = AsyncMock()
            self.tokens_cls = tokens_cls
            self.activity = act
            self.runner_cls = runner_cls
            self.client_cls = client_cls
            yield

    def _req(self):
        return self.runner.run.call_args.args[0]

    async def test_success(self):
        call = AgentCall(agent="a", message="hi", workflow_name="wf", auth=AUTH)
        resp = await run_agent_headless(call)
        assert resp.output == "done"
        assert resp.error is None
        assert resp.raw["thread_id"] == "t1"
        req = self._req()
        assert req.auto_approve is True
        # Labelled like any scheduled run: owned by the owner, SA as actor.
        assert req.metadata == {
            "user_identity": "alice",
            "owner": "alice-sub",
            "source": THREAD_SOURCE_SCHEDULE,
            "actor": "team-bot",
            "schedule_id": "sched-daily",
            "workflow_run_id": "wf-run",
            "workflow_name": "wf",
        }
        assert req.run_body["metadata"] == req.metadata
        assert "interactive" not in str(req.run_body)
        # Loopback calls go as owner + SA, and the ticket is revoked at the end.
        self.tokens_cls.assert_called_once_with(AUTH)
        assert self.client_cls.call_args.args[0] is self.tokens_cls.return_value
        self.tokens_cls.return_value.aclose.assert_awaited_once()
        assert self.runner.run.call_args.kwargs["resume_from"] is None

    async def test_idempotency_key_is_stable_per_activity(self):
        await run_agent_headless(AgentCall(auth=AUTH, agent="a", message="hi"))
        assert self._req().idempotency_key == "temporal:wf-id:wf-run:3"

    async def test_ticket_revoked_when_run_fails(self):
        self.runner.run.side_effect = LoopbackError(503, "down")
        call = AgentCall(auth=AUTH, agent="a", message="hi")
        with pytest.raises(ApplicationError):
            await run_agent_headless(call)
        self.tokens_cls.return_value.aclose.assert_awaited_once()

    async def test_permanent_identity_error_pauses_schedule(self):
        self.runner.run.side_effect = errors.AccessDenied("owner lost access")
        self.runner.thread_id = "t-new"
        call = AgentCall(auth=AUTH, agent="a", message="hi")
        with (
            patch("deep_agent.temporal.activities._pause_schedule") as pause,
            pytest.raises(ApplicationError) as exc,
        ):
            await run_agent_headless(call)
        assert exc.value.non_retryable
        assert exc.value.type == "AccessDenied"
        assert exc.value.details == ({"thread_id": "t-new"},)
        pause.assert_awaited_once()
        assert pause.await_args.args[0] == "sched-daily"

    async def test_temporary_identity_error_retries_without_pausing(self):
        self.runner.run.side_effect = errors.DelegationUnavailable()
        call = AgentCall(auth=AUTH, agent="a", message="hi")
        with (
            patch("deep_agent.temporal.activities._pause_schedule") as pause,
            pytest.raises(ApplicationError) as exc,
        ):
            await run_agent_headless(call)
        assert not exc.value.non_retryable
        pause.assert_not_awaited()

    async def test_resumes_from_old_heartbeat(self):
        self.info.heartbeat_details = ["t1", "r3"]  # older worker format
        await run_agent_headless(
            AgentCall(auth=AUTH, agent="a", message="hi", timeout=300)
        )
        resume = self.runner.run.call_args.kwargs["resume_from"]
        assert (resume.thread_id, resume.run_id, resume.approvals) == ("t1", "r3", 0)
        assert self._req().timeout_s == 300

    async def test_retry_keeps_approvals_and_remaining_time(self):
        with patch("deep_agent.temporal.activities.time") as clock:
            clock.time.return_value = 1100.0
            self.info.heartbeat_details = ["t1", "r3", 4, 1000.0]
            await run_agent_headless(
                AgentCall(auth=AUTH, agent="a", message="hi", timeout=300)
            )
            beat = self.runner_cls.call_args.kwargs["heartbeat"]
            beat("t1", "r4", 5)
        assert self.runner.run.call_args.kwargs["resume_from"].approvals == 4
        assert self._req().timeout_s == 200  # 100s of 300s already used
        # The first attempt's start time is carried forward unchanged.
        self.activity.heartbeat.assert_called_with("t1", "r4", 5, 1000.0)

    async def test_retry_without_heartbeat_counts_from_first_schedule(self):
        # The worker died before any heartbeat reached Temporal.
        from datetime import UTC, datetime

        self.info.attempt = 2
        self.info.scheduled_time = datetime.fromtimestamp(1000.0, tz=UTC)
        with patch("deep_agent.temporal.activities.time") as clock:
            clock.time.return_value = 1120.0
            await run_agent_headless(
                AgentCall(auth=AUTH, agent="a", message="hi", timeout=300)
            )
            self.runner_cls.call_args.kwargs["heartbeat"]("t1", "r1", 0)
        assert self.runner.run.call_args.kwargs["resume_from"] is None
        assert self._req().timeout_s == 180  # 120s of 300s already used
        self.activity.heartbeat.assert_called_with("t1", "r1", 0, 1000.0)

    async def test_old_heartbeat_on_retry_counts_from_first_schedule(self):
        from datetime import UTC, datetime

        self.info.attempt = 3
        self.info.scheduled_time = datetime.fromtimestamp(1000.0, tz=UTC)
        self.info.heartbeat_details = ["t1", "r3"]  # older worker: no start time
        with patch("deep_agent.temporal.activities.time") as clock:
            clock.time.return_value = 1050.0
            await run_agent_headless(
                AgentCall(auth=AUTH, agent="a", message="hi", timeout=300)
            )
        assert self._req().timeout_s == 250

    async def test_retry_after_timeout_gets_no_new_time(self):
        with patch("deep_agent.temporal.activities.time") as clock:
            clock.time.return_value = 2000.0
            self.info.heartbeat_details = ["t1", "r3", 0, 1000.0]
            await run_agent_headless(
                AgentCall(auth=AUTH, agent="a", message="hi", timeout=300)
            )
        assert self._req().timeout_s == 0  # checked once, never approved again

    async def test_heartbeat_wired(self):
        with patch("deep_agent.temporal.activities.time") as clock:
            clock.time.return_value = 1234.0
            await run_agent_headless(AgentCall(auth=AUTH, agent="a", message="hi"))
        beat = self.runner_cls.call_args.kwargs["heartbeat"]
        beat("t1", "r1", 0)
        self.activity.heartbeat.assert_called_with("t1", "r1", 0, 1234.0)

    async def test_policy_narrowed(self):
        with patch("deep_agent.src.settings.settings") as s:
            s.HEADLESS_APPROVE_MODE = "all"
            s.HEADLESS_APPROVE_TOOLS = ""
            s.HEADLESS_MAX_APPROVALS = 100
            s.HEADLESS_POLL_INTERVAL_SECONDS = 1.0
            await run_agent_headless(
                AgentCall(
                    auth=AUTH,
                    agent="a",
                    message="hi",
                    approve_policy={"mode": "allowlist", "tools": ["x"]},
                    max_approvals=5000,
                )
            )
        req = self._req()
        assert req.policy.mode == "allowlist"
        assert req.policy.tools == ["x"]
        assert req.max_approvals == 1000

    @pytest.mark.parametrize("flag", [True, False])
    async def test_auto_approve_flag_passed_to_runner(self, flag):
        await run_agent_headless(
            AgentCall(auth=AUTH, agent="a", message="hi", auto_approve=flag)
        )
        assert self._req().auto_approve is flag

    async def test_stopped_returns_error(self):
        self.runner.run.return_value = RunResult(
            "t1",
            "r1",
            "stopped",
            stop_reason=StopReason.MCP_AUTH_REQUIRED,
            detail="connect jira",
        )
        resp = await run_agent_headless(AgentCall(auth=AUTH, agent="a", message="hi"))
        assert resp.error == "Stopped (mcp_auth_required): connect jira"
        assert resp.raw["stop_reason"] == "mcp_auth_required"

    async def test_timeout_returns_error(self):
        self.runner.run.return_value = RunResult(
            "t1", "r1", "timeout", detail="run exceeded 10s"
        )
        resp = await run_agent_headless(AgentCall(auth=AUTH, agent="a", message="hi"))
        assert resp.error == "Agent run timeout: run exceeded 10s"

    @pytest.mark.parametrize(("status", "retryable"), [(401, False), (503, True)])
    async def test_loopback_error(self, status, retryable):
        self.runner.run.side_effect = LoopbackError(status, "x")
        call = AgentCall(auth=AUTH, agent="a", message="hi")
        with pytest.raises(ApplicationError) as exc:
            await run_agent_headless(call)
        assert exc.value.non_retryable is (not retryable)


class TestFailureCarriesThreadId:
    @pytest.fixture(autouse=True)
    def _patch(self):
        self.info = MagicMock(workflow_run_id="wf-run", heartbeat_details=[], attempt=1)
        with (
            patch("deep_agent.temporal.activities.activity") as act,
            patch("deep_agent.temporal.activities._RunTokens") as tokens_cls,
            patch("deep_agent.headless.runner.HeadlessRunner") as runner_cls,
            patch("deep_agent.headless.client.LoopbackClient") as client_cls,
        ):
            act.info.return_value = self.info
            client_cls.return_value.__aenter__ = AsyncMock(return_value=MagicMock())
            client_cls.return_value.__aexit__ = AsyncMock(return_value=False)
            runner_cls.return_value.thread_id = ""
            tokens_cls.return_value.aclose = AsyncMock()
            self.runner_cls = runner_cls
            yield

    def _runner_failing_after_heartbeat(
        self, thread_id: str | None, error: Exception | None = None
    ):
        async def run(req, resume_from=None):
            if thread_id:
                self.runner_cls.call_args.kwargs["heartbeat"](thread_id, "r1", 0)
            raise error or LoopbackError(403, "denied")

        self.runner_cls.return_value.run = run

    async def test_transport_failure_carries_thread_and_is_retryable(self):
        import httpx

        self._runner_failing_after_heartbeat(
            "t-live", httpx.ReadError("connection reset")
        )
        call = AgentCall(auth=AUTH, agent="a", message="hi")
        with pytest.raises(ApplicationError) as exc:
            await run_agent_headless(call)
        assert exc.value.details == ({"thread_id": "t-live"},)
        assert not exc.value.non_retryable
        assert "ReadError" in str(exc.value)

    async def test_error_details_include_thread_seen_in_heartbeat(self):
        self._runner_failing_after_heartbeat("t-live")
        call = AgentCall(auth=AUTH, agent="a", message="hi")
        with pytest.raises(ApplicationError) as exc:
            await run_agent_headless(call)
        assert exc.value.details == ({"thread_id": "t-live"},)
        assert exc.value.non_retryable

    async def test_start_failure_carries_new_thread(self):
        # The thread was created, then start_run was rejected: no heartbeat yet.
        async def run(req, resume_from=None):
            self.runner_cls.return_value.thread_id = "t-new"
            raise LoopbackError(400, "bad run body")

        self.runner_cls.return_value.run = run
        call = AgentCall(auth=AUTH, agent="a", message="hi")
        with pytest.raises(ApplicationError) as exc:
            await run_agent_headless(call)
        assert exc.value.details == ({"thread_id": "t-new"},)
        assert exc.value.non_retryable

    @pytest.mark.parametrize(
        "error", [ValueError("not json"), KeyError("access_token")]
    )
    async def test_malformed_response_carries_thread_and_is_retryable(self, error):
        self._runner_failing_after_heartbeat("t-live", error)
        call = AgentCall(auth=AUTH, agent="a", message="hi")
        with pytest.raises(ApplicationError) as exc:
            await run_agent_headless(call)
        assert exc.value.details == ({"thread_id": "t-live"},)
        assert not exc.value.non_retryable

    async def test_error_details_fall_back_to_resume_point(self):
        self.info.heartbeat_details = ["t-prev", "r0"]
        self._runner_failing_after_heartbeat(None)
        call = AgentCall(auth=AUTH, agent="a", message="hi")
        with pytest.raises(ApplicationError) as exc:
            await run_agent_headless(call)
        assert exc.value.details == ({"thread_id": "t-prev"},)
