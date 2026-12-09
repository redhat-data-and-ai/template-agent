"""Audit events for Temporal token acquisition and workflow operations.

Kept in its own file rather than extended onto the upstream test modules:
those are rewritten often, and a wholesale take-theirs during a merge has
twice silently dropped tests that lived in them.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from deep_agent.temporal.auth import TemporalAuthProvider


@pytest.fixture()
def _auth_env(monkeypatch):
    monkeypatch.setenv("AGENT_AUTH_ENABLED", "true")
    monkeypatch.setenv("AGENT_AUTH_GRANT_TYPE", "password")
    monkeypatch.setenv("SSO_TOKEN_URL", "https://sso.example/token")
    monkeypatch.setenv("SSO_CLIENT_ID", "test-client")
    monkeypatch.setenv("SSO_CLIENT_SECRET", "test-secret")
    monkeypatch.setenv("AGENT_AUTH_USERNAME", "sa-user")
    monkeypatch.setenv("AGENT_AUTH_PASSWORD", "sa-pass")
    monkeypatch.setenv("TEMPORAL_AUTH_ENABLED", "true")
    monkeypatch.setenv("TEMPORAL_AUTH_GRANT_TYPE", "client_credentials")


def _token_client(status: int = 200, body: dict | None = None) -> MagicMock:
    """Stand-in for ``httpx.AsyncClient`` used by the token grants."""
    resp = httpx.Response(
        status,
        json=body if body is not None else {"access_token": "at", "expires_in": 300},
        request=httpx.Request("POST", "https://sso.example/token"),
    )
    client = MagicMock()
    client.post = AsyncMock(return_value=resp)
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    return client


class TestAgentTokenEvents:
    """RHITAIF-2076 requires success, refresh and failure to be distinct."""

    async def test_first_acquisition_is_audited_as_acquired(self, _auth_env):
        auth = TemporalAuthProvider()
        with (
            patch(
                "deep_agent.temporal.auth.httpx.AsyncClient",
                return_value=_token_client(),
            ),
            patch("deep_agent.temporal.auth.emit_audit_event") as emit,
        ):
            await auth.agent_headers()

        assert emit.call_args.args[0] == "temporal_token_acquired"
        assert emit.call_args.kwargs["purpose"] == "agent"
        assert emit.call_args.kwargs["grant_type"] == "password"
        assert emit.call_args.kwargs["outcome"] == "success"
        assert emit.call_args.kwargs["expires_in"] == 300

    async def test_renewal_is_audited_as_refreshed_not_acquired(self, _auth_env):
        """A token already held means renewal; the two must be tellable apart."""
        auth = TemporalAuthProvider()
        with (
            patch(
                "deep_agent.temporal.auth.httpx.AsyncClient",
                return_value=_token_client(),
            ),
            patch("deep_agent.temporal.auth.emit_audit_event") as emit,
        ):
            await auth.agent_headers()
            auth._agent_expires_at = 0  # force the next call to renew
            await auth.agent_headers()

        events = [c.args[0] for c in emit.call_args_list]
        assert events == ["temporal_token_acquired", "temporal_token_refreshed"]

    async def test_failure_is_audited_and_still_raises(self, _auth_env):
        """raise_for_status() used to abort here with nothing recorded."""
        auth = TemporalAuthProvider()
        with (
            patch(
                "deep_agent.temporal.auth.httpx.AsyncClient",
                return_value=_token_client(401, {"error": "invalid_grant"}),
            ),
            patch("deep_agent.temporal.auth.emit_audit_event") as emit,
            pytest.raises(httpx.HTTPStatusError),
        ):
            await auth.agent_headers()

        assert emit.call_args.args[0] == "temporal_token_failed"
        assert emit.call_args.kwargs["outcome"] == "failure"
        assert emit.call_args.kwargs["status_code"] == 401
        assert emit.call_args.kwargs["error_type"] == "HTTPStatusError"
        assert emit.call_args.kwargs["purpose"] == "agent"

    async def test_failure_event_carries_no_response_body(self, _auth_env):
        """An auth error body can echo the submitted credentials back."""
        auth = TemporalAuthProvider()
        with (
            patch(
                "deep_agent.temporal.auth.httpx.AsyncClient",
                return_value=_token_client(401, {"password": "sa-pass"}),
            ),
            patch("deep_agent.temporal.auth.emit_audit_event") as emit,
            pytest.raises(httpx.HTTPStatusError),
        ):
            await auth.agent_headers()

        assert "sa-pass" not in str(emit.call_args)


class TestTemporalServerTokenEvents:
    async def test_acquisition_is_audited(self, _auth_env):
        auth = TemporalAuthProvider()
        with (
            patch(
                "deep_agent.temporal.auth.httpx.AsyncClient",
                return_value=_token_client(),
            ),
            patch("deep_agent.temporal.auth.emit_audit_event") as emit,
        ):
            await auth.temporal_metadata()

        assert emit.call_args.args[0] == "temporal_token_acquired"
        assert emit.call_args.kwargs["purpose"] == "temporal_server"
        assert emit.call_args.kwargs["grant_type"] == "client_credentials"

    async def test_failure_is_audited_against_the_server_credential(self, _auth_env):
        """Purpose is passed in, not derived: both grants are configurable."""
        auth = TemporalAuthProvider()
        with (
            patch(
                "deep_agent.temporal.auth.httpx.AsyncClient",
                return_value=_token_client(503),
            ),
            patch("deep_agent.temporal.auth.emit_audit_event") as emit,
            pytest.raises(httpx.HTTPStatusError),
        ):
            await auth.temporal_metadata()

        assert emit.call_args.args[0] == "temporal_token_failed"
        assert emit.call_args.kwargs["purpose"] == "temporal_server"
        assert emit.call_args.kwargs["status_code"] == 503

    async def test_non_http_failure_records_the_error_type(self, _auth_env):
        """A transport error has no status code but is still a failed grant."""
        auth = TemporalAuthProvider()
        client = MagicMock()
        client.post = AsyncMock(side_effect=httpx.ConnectError("refused"))
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch("deep_agent.temporal.auth.httpx.AsyncClient", return_value=client),
            patch("deep_agent.temporal.auth.emit_audit_event") as emit,
            pytest.raises(httpx.ConnectError),
        ):
            await auth.temporal_metadata()

        assert emit.call_args.kwargs["status_code"] is None
        assert emit.call_args.kwargs["error_type"] == "ConnectError"


class TestAuthzDeniedTruncation:
    def test_overlong_request_path_is_capped(self):
        """This denial fires before authentication, so the path is untrusted."""
        from deep_agent.temporal.identity import authorizer as az

        with patch.object(az, "emit_audit_event") as emit:
            az._audit_denied(
                "missing_bearer_token", path="/api/workflows/" + "x" * 5000
            )

        logged = emit.call_args.kwargs["path"]
        assert logged.endswith("...truncated")
        assert len(logged) < 300

    def test_normal_path_is_untouched(self):
        from deep_agent.temporal.identity import authorizer as az

        with patch.object(az, "emit_audit_event") as emit:
            az._audit_denied("missing_bearer_token", path="/api/workflows")
        assert emit.call_args.kwargs["path"] == "/api/workflows"


class TestWorkflowOperationEvents:
    """Single-schedule and bulk operations, success and failure."""

    @staticmethod
    def _wr():
        from deep_agent.aegra import workflow_routes

        return workflow_routes

    @pytest.mark.parametrize(
        ("status", "outcome"), [("success", "success"), ("error", "failure")]
    )
    def test_schedule_op_outcome_follows_the_tool_not_the_http_status(
        self, status, outcome
    ):
        """The outcome comes from the tool's dict, not from the HTTP status.

        The routes now raise 503 on that error; this covers the helper in
        isolation, so it reads the dict either way.
        """
        wr = self._wr()
        with patch.object(wr, "emit_audit_event") as emit:
            wr._audit_schedule_op(wr._WF_PAUSED, "daily", "sched-1", {"status": status})
        assert emit.call_args.args[0] == "temporal_workflow_paused"
        assert emit.call_args.kwargs["outcome"] == outcome
        assert emit.call_args.kwargs["schedule_id"] == "sched-1"

    @pytest.mark.parametrize(
        ("operation", "key", "count"),
        [
            ("pause_all", "paused", 3),
            ("resume_all", "resumed", 2),
            ("delete_all", "deleted", 5),
        ],
    )
    def test_bulk_reports_the_count_under_the_tools_own_key(
        self, operation, key, count
    ):
        """Each tool reports its count under a different key; none share one."""
        wr = self._wr()
        with patch.object(wr, "emit_audit_event") as emit:
            wr._audit_bulk(
                operation, key, {"status": "success", key: count, "errors": ["x"]}
            )
        assert emit.call_args.kwargs["operation"] == operation
        assert emit.call_args.kwargs["affected"] == count
        assert emit.call_args.kwargs["errors"] == 1

    def test_bulk_affected_is_none_when_the_key_is_wrong(self):
        """Guards the mismatch that made every bulk count null."""
        wr = self._wr()
        with patch.object(wr, "emit_audit_event") as emit:
            wr._audit_bulk("pause_all", "count", {"status": "success", "paused": 3})
        assert emit.call_args.kwargs["affected"] is None


class TestScheduleRouteEvents:
    """The three single-schedule routes and the update failure path."""

    @staticmethod
    def _owner():
        from deep_agent.temporal.identity.entities import Owner

        return Owner(sub="s-1", email="a@b.c", preferred_username="alice")

    @pytest.mark.parametrize(
        ("route", "tool", "event"),
        [
            ("trigger_workflow", "_trigger_wf", "temporal_workflow_triggered"),
            ("pause_workflow", "_pause_wf", "temporal_workflow_paused"),
            ("resume_workflow", "_resume_wf", "temporal_workflow_resumed"),
        ],
    )
    async def test_route_audits_its_operation(self, route, tool, event):
        from deep_agent.aegra import workflow_routes as wr

        with (
            patch.object(
                wr,
                "_require_manager",
                AsyncMock(return_value=(self._owner(), "sched-1")),
            ),
            patch.object(wr, tool, AsyncMock(return_value={"status": "success"})),
            patch.object(wr, "emit_audit_event") as emit,
        ):
            await getattr(wr, route)(None, "daily")

        assert emit.call_args.args[0] == event
        assert emit.call_args.kwargs["schedule_id"] == "sched-1"
        assert emit.call_args.kwargs["outcome"] == "success"

    async def _create_with_recount(self, recount, delete_result):
        """Drive create_workflow past a successful create to the quota recount."""
        from unittest.mock import MagicMock

        from deep_agent.aegra import workflow_routes as wr
        from deep_agent.temporal.identity.entities import Caller

        owner = self._owner()
        container = MagicMock()
        container.authorizer.authorize_schedule = AsyncMock(return_value=owner)
        container.authorizer.developer = AsyncMock(return_value=Caller(owner, None))
        repo = MagicMock()
        repo.store_consent = AsyncMock()

        request = MagicMock()
        request.headers = {"authorization": "Bearer t"}
        req = wr.CreateWorkflowRequest(
            name="new-wf", prompt="hello", cron="0 9 * * *", consent_accepted=True
        )
        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
            patch.object(wr, "identity", container),
            patch.object(wr, "PersonalizationRepository", return_value=repo),
            patch.object(
                wr, "settings", MagicMock(database_uri="postgresql://test/test")
            ),
            patch.object(wr, "temporal_config") as cfg,
            patch.object(
                wr,
                "_create_wf",
                AsyncMock(return_value={"status": "success", "id": "sched-new-wf"}),
            ),
            patch.object(wr, "count_user_workflows", AsyncMock(side_effect=recount)),
            patch.object(wr, "_delete_wf", AsyncMock(return_value=delete_result)),
            patch.object(wr, "_pause_wf", AsyncMock(return_value={"status": "ok"})),
            patch.object(wr, "emit_audit_event") as emit,
        ):
            cfg.enabled = True
            cfg.max_workflows_per_user = 2
            try:
                await wr.create_workflow(request, req)
                raised = None
            except Exception as exc:  # noqa: BLE001
                raised = exc
        return emit, raised

    async def test_a_create_rolled_back_for_quota_is_audited_as_failure(self):
        """The request did create a schedule before being refused.

        Auditing only the success path leaves this one silent: nothing in
        the trail would show that a schedule existed on the cluster.
        """
        emit, raised = await self._create_with_recount([1, 3], {"status": "success"})

        assert getattr(raised, "status_code", None) == 429
        kw = emit.call_args.kwargs
        assert emit.call_args.args[0] == "temporal_workflow_created"
        assert kw["outcome"] == "failure"
        assert kw["reason"] == "quota_exceeded_after_create"
        assert kw["used"] == 3
        assert kw["withdrawn"] is True
        # And nothing claimed success. Checking only the last call would
        # pass with the success emit sitting above the quota block, which
        # is the placement this resolution exists to get right.
        assert [
            c for c in emit.call_args_list if c.kwargs.get("outcome") == "success"
        ] == []

    async def test_a_failed_rollback_is_audited_as_not_withdrawn(self):
        """The delete failed, so the schedule is still on the cluster."""
        emit, raised = await self._create_with_recount(
            [1, 3], {"status": "error", "message": "no"}
        )

        assert getattr(raised, "status_code", None) == 429
        assert emit.call_args.kwargs["withdrawn"] is False

    async def test_a_create_within_quota_is_audited_as_success(self):
        """Guards the success emit sitting after the recount, not before."""
        emit, raised = await self._create_with_recount([1, 2], {"status": "success"})

        assert raised is None
        assert emit.call_args.args[0] == "temporal_workflow_created"
        assert emit.call_args.kwargs["outcome"] == "success"

    @pytest.mark.parametrize(
        ("route", "tool", "event"),
        [
            ("delete_workflow", "_delete_wf", "temporal_workflow_deleted"),
            ("trigger_workflow", "_trigger_wf", "temporal_workflow_triggered"),
            ("pause_workflow", "_pause_wf", "temporal_workflow_paused"),
            ("resume_workflow", "_resume_wf", "temporal_workflow_resumed"),
        ],
    )
    async def test_tool_error_is_audited_before_the_503(self, route, tool, event):
        """The tool reports failure in its dict; the route then raises 503.

        The audit event has to come first, or the refused operation leaves
        no trace at all. All four routes, because the audit-then-raise pair
        is hand-written four times and covering one of them lets the other
        three be reordered silently.
        """
        import fastapi

        from deep_agent.aegra import workflow_routes as wr

        with (
            patch.object(
                wr,
                "_require_manager",
                AsyncMock(return_value=(self._owner(), "sched-1")),
            ),
            patch.object(
                wr, tool, AsyncMock(return_value={"status": "error", "message": "no"})
            ),
            patch.object(wr, "emit_audit_event") as emit,
            pytest.raises(fastapi.HTTPException) as exc,
        ):
            await getattr(wr, route)(None, "daily")

        assert exc.value.status_code == 503
        assert emit.call_args.args[0] == event
        assert emit.call_args.kwargs["outcome"] == "failure"

    async def test_update_failure_is_audited_before_it_raises(self):
        import fastapi

        from deep_agent.aegra import workflow_routes as wr

        req = wr.UpdateWorkflowRequest(cron="0 9 * * *")
        with (
            patch.object(
                wr,
                "_require_manager",
                AsyncMock(return_value=(self._owner(), "sched-1")),
            ),
            patch.object(
                wr,
                "_update_wf",
                AsyncMock(return_value={"status": "error", "message": "bad"}),
            ),
            patch.object(wr, "emit_audit_event") as emit,
            pytest.raises(fastapi.HTTPException) as exc,
        ):
            await wr.update_workflow(None, "daily", req)

        assert exc.value.status_code == 400
        assert emit.call_args.args[0] == "temporal_workflow_updated"
        assert emit.call_args.kwargs["outcome"] == "failure"
        assert emit.call_args.kwargs["status_code"] == 400

    async def test_update_success_records_which_fields_changed_not_their_values(self):
        from deep_agent.aegra import workflow_routes as wr

        secret_prompt = "Summarise ACME revenue"
        req = wr.UpdateWorkflowRequest(cron="0 9 * * *", prompt=secret_prompt)
        with (
            patch.object(
                wr,
                "_require_manager",
                AsyncMock(return_value=(self._owner(), "sched-1")),
            ),
            patch.object(
                wr, "_update_wf", AsyncMock(return_value={"status": "success"})
            ),
            patch.object(wr, "emit_audit_event") as emit,
        ):
            await wr.update_workflow(None, "daily", req)

        kwargs = emit.call_args.kwargs
        assert kwargs["outcome"] == "success"
        assert "prompt" in kwargs["fields_changed"]
        assert kwargs["prompt_len"] == len(secret_prompt)
        assert "ACME" not in str(emit.call_args)


class TestHeadlessApprovalDecisions:
    """Unattended approvals have no other record.

    The decision is not a tool call, so AuditMiddleware never sees it, and
    nobody is at the keyboard to have clicked anything.
    """

    @staticmethod
    def _runner():
        from deep_agent.headless import runner as r

        return r

    def test_approval_is_audited_with_the_tool_names(self):
        r = self._runner()
        from deep_agent.headless.interrupts import Decision

        d = Decision(approve=True, action_count=2, tools=("write_file", "bash"))
        with patch.object(r, "emit_audit_event") as emit:
            r._audit_decision(d, "thread-1", "run-1", approvals=0)

        assert emit.call_args.args[0] == "temporal_headless_approval_decision"
        kw = emit.call_args.kwargs
        assert kw["approved"] is True
        assert kw["outcome"] == "success"
        assert kw["tools"] == ["bash", "write_file"]
        assert kw["thread_id"] == "thread-1"
        assert kw["run_id"] == "run-1"
        assert kw["action_count"] == 2

    def test_refusal_records_the_stop_reason(self):
        r = self._runner()
        from deep_agent.headless.interrupts import Decision, StopReason

        d = Decision(
            approve=False,
            stop_reason=StopReason.DISALLOWED_TOOL,
            tools=("rm_rf",),
            detail="not in policy",
        )
        with patch.object(r, "emit_audit_event") as emit:
            r._audit_decision(d, "thread-1", "run-1", approvals=3)

        kw = emit.call_args.kwargs
        assert kw["approved"] is False
        assert kw["outcome"] == "denied"
        assert kw["stop_reason"] == "disallowed_tool"
        assert kw["approvals_so_far"] == 3
        # _stop() never sets action_count, so it is omitted rather than 0
        assert "action_count" not in kw

    def test_tool_names_are_capped(self):
        """Deny-path names come from the interrupt payload, so model-generated.

        The emitter redacts by key name and never truncates a value, so a
        long or numerous name would reach the log index whole.
        """
        r = self._runner()
        from deep_agent.headless.interrupts import Decision

        d = Decision(
            approve=False,
            tools=tuple(f"tool_{i}_" + "x" * 500 for i in range(60)),
        )
        with patch.object(r, "emit_audit_event") as emit:
            r._audit_decision(d, "thread-1", "run-1", approvals=0)

        tools = emit.call_args.kwargs["tools"]
        assert len(tools) <= 21  # 20 names plus the "...N more" marker
        assert all(len(t) <= 70 for t in tools)
        assert tools[-1].endswith("more")

    async def test_decide_is_wired_to_the_audit_point(self):
        """Guards the wiring, not just the helper.

        The three tests above call _audit_decision directly, so deleting the
        call from _decide would leave them green. This one goes through
        _decide and fails if the audit point is unwired.
        """
        from unittest.mock import MagicMock as MM

        from deep_agent.headless.client import LoopbackClient
        from deep_agent.headless.runner import HeadlessRequest, HeadlessRunner

        r = self._runner()
        runner = HeadlessRunner(MM(spec=LoopbackClient))
        req = HeadlessRequest(run_body={}, auto_approve=False)

        with patch.object(r, "emit_audit_event") as emit:
            decision = await runner._decide(req, "thread-9", "run-9", approvals=0)

        assert decision.approve is False
        assert emit.call_count == 1
        assert emit.call_args.args[0] == "temporal_headless_approval_decision"
        assert emit.call_args.kwargs["stop_reason"] == "auto_approve_disabled"
        assert emit.call_args.kwargs["thread_id"] == "thread-9"

    def test_tool_arguments_are_never_logged(self):
        """The interrupt payload holds model-generated free text."""
        r = self._runner()
        from deep_agent.headless.interrupts import Decision

        d = Decision(
            approve=True,
            tools=("write_file",),
            resume={"args": {"path": "/etc/passwd", "content": "SECRET-PAYLOAD"}},
        )
        with patch.object(r, "emit_audit_event") as emit:
            r._audit_decision(d, "thread-1", "run-1", approvals=0)

        assert "SECRET-PAYLOAD" not in str(emit.call_args)
        assert "/etc/passwd" not in str(emit.call_args)


class TestConsentEvents:
    async def test_store_consent_emits_after_the_commit(self):
        """Storing the row is not the same as recording the event."""
        from deep_agent.src.personalization.repository import PersonalizationRepository

        order: list[str] = []
        conn = AsyncMock()
        conn.__aenter__ = AsyncMock(return_value=conn)
        conn.__aexit__ = AsyncMock(return_value=False)
        conn.commit = AsyncMock(side_effect=lambda: order.append("commit"))
        pool = AsyncMock(connection=MagicMock(return_value=conn))
        repo = PersonalizationRepository("postgresql://t:t@localhost/t")

        with (
            patch(
                "deep_agent.src.personalization.repository._get_pool",
                return_value=pool,
            ),
            patch.object(repo, "ensure_tables", AsyncMock()),
            patch("deep_agent.src.personalization.repository.emit_audit_event") as emit,
        ):
            emit.side_effect = lambda *_a, **_k: order.append("emit")
            await repo.store_consent("alice", "approved", scope="workflow")

        assert emit.call_args.args[0] == "consent_recorded"
        kw = emit.call_args.kwargs
        assert kw["consent_action"] == "approved"
        assert kw["scope"] == "workflow"
        # The actor is on the envelope, bound by the caller. Repeating it
        # here is what gave one person two different identifiers across
        # the trail -- a username on some events, a JWT sub on others.
        assert "consent_user" not in kw
        assert not any("user" in k for k in kw), kw
        # The test name claims an order, so assert it: emitting before the
        # commit would advertise a consent that was never stored.
        assert order == ["commit", "emit"]


class TestWorkerLifecycleEvents:
    """A worker going down stops every schedule for this agent."""

    async def test_stop_is_audited(self):
        import asyncio

        from deep_agent.temporal import worker as w

        async def _never():
            await asyncio.sleep(3600)

        task = asyncio.ensure_future(_never())
        with (
            patch.object(w, "_worker_task", task),
            patch.object(w, "emit_audit_event") as emit,
        ):
            await w.stop_worker()

        assert task.cancelled()
        assert emit.call_args.args[0] == "temporal_worker_stopped"
        assert emit.call_args.kwargs["reason"] == "shutdown"
        assert emit.call_args.kwargs["outcome"] == "success"

    async def test_already_finished_worker_is_still_audited(self):
        """The path a real pod shutdown actually takes.

        The runtime cancels the worker task before the lifespan hook runs,
        so by the time stop_worker() is reached the task is already done.
        Proven on a cluster: the event was missing entirely until this
        branch emitted.
        """
        import asyncio

        from deep_agent.temporal import worker as w

        done: asyncio.Future = asyncio.get_running_loop().create_future()
        done.set_result(None)

        with (
            patch.object(w, "_worker_task", done),
            patch.object(w, "emit_audit_event") as emit,
        ):
            await w.stop_worker()

        assert emit.call_args.args[0] == "temporal_worker_stopped"
        assert emit.call_args.kwargs["reason"] == "already_stopped"

    async def test_nothing_emitted_when_no_worker_is_running(self):
        from deep_agent.temporal import worker as w

        with (
            patch.object(w, "_worker_task", None),
            patch.object(w, "emit_audit_event") as emit,
        ):
            await w.stop_worker()
        assert emit.call_args_list == []

    async def _run_worker_with(self, aenter_exc, aexit_exc=None):
        """Drive _run_worker once with a Worker whose context may fail."""
        from unittest.mock import AsyncMock as AM
        from unittest.mock import MagicMock as MM

        from deep_agent.temporal import worker as w

        class _Worker:
            async def __aenter__(_self):
                if aenter_exc:
                    raise aenter_exc
                return _self

            async def __aexit__(_self, *_a):
                if aexit_exc:
                    raise aexit_exc  # the worker itself died
                return False

        # First call connects. KeyboardInterrupt from the periodic refresh
        # then breaks out of the inner loop; `except Exception` does not
        # catch it, so __aexit__ decides what the outer handler sees.
        #
        # A token-refresh failure cannot be used to reach connection_lost:
        # the loop wraps that call in its own try/except by design, so a
        # brief Keycloak blip does not stop a running worker.
        #
        # Three values because a successful connect resets `attempt` to 0,
        # so the retry budget is never reached and the loop would spin.
        client = AM(side_effect=[MM(), KeyboardInterrupt(), KeyboardInterrupt()])
        calls: list[tuple[str, str | None]] = []
        with (
            patch.object(w, "_TOKEN_REFRESH_INTERVAL_S", 0),
            patch.object(w, "agent_task_queue", lambda: "q"),
            patch.object(w, "get_temporal_client", client),
            patch.object(w, "Worker", lambda *a, **k: _Worker()),
            patch.object(
                w,
                "emit_audit_event",
                side_effect=lambda e, **kw: calls.append((e, kw.get("reason"))),
            ),
            patch.object(w, "_MAX_RETRIES", 1),
            patch.object(w, "_INITIAL_BACKOFF_S", 0),
        ):
            try:
                await w._run_worker()
            except KeyboardInterrupt:
                pass
        return calls

    async def test_a_worker_that_never_connects_reports_no_start(self):
        """Emitting before __aenter__ recorded a successful start for a
        worker that then failed to connect, and a connection_lost stop for
        a connection that never existed."""
        calls = await self._run_worker_with(RuntimeError("connection refused"))

        assert ("temporal_worker_started", None) not in calls
        assert ("temporal_worker_stopped", "connection_lost") not in calls
        assert ("temporal_worker_stopped", "gave_up") in calls

    async def test_a_dropped_connection_reports_a_stop(self):
        """A worker that connected and then dropped must bracket its start.

        Without this the trail shows repeated starts and no stops, so the
        downtime window is invisible.
        """
        calls = await self._run_worker_with(None, aexit_exc=RuntimeError("dropped"))

        assert ("temporal_worker_started", None) in calls
        assert ("temporal_worker_stopped", "connection_lost") in calls

    async def test_a_worker_that_connects_reports_the_start(self):
        calls = await self._run_worker_with(None)

        assert ("temporal_worker_started", None) in calls

    async def test_shutdown_sequence_stops_the_worker(self):
        """The signal handler sys.exit()s, so the lifespan hook never runs.

        Proven on a cluster: `temporal_worker_stopped` never appeared until
        the worker was registered as a shutdown step here. Without it the
        worker is killed with the process and nothing records that this
        agent stopped serving its schedules.
        """
        from deep_agent.aegra import shutdown as sd

        called: list[str] = []

        async def _fake_stop():
            called.append("stopped")

        from deep_agent.temporal.config import temporal_config

        with (
            patch.object(type(temporal_config), "enabled", property(lambda _s: True)),
            patch("deep_agent.temporal.worker.stop_worker", _fake_stop),
        ):
            result = await sd._stop_temporal_worker()

        assert called == ["stopped"]
        assert result == "stopped"

    async def test_shutdown_step_is_registered_before_the_datastores(self):
        """A running activity uses redis and postgres, so order matters.

        Parses the actual step list rather than grepping for the key: a
        text search passes even when the key is paired with the wrong
        callable, which would silently reintroduce the bug this closes.
        """
        import ast
        import inspect
        import textwrap

        from deep_agent.aegra import shutdown as sd

        tree = ast.parse(textwrap.dedent(inspect.getsource(sd.run_shutdown)))
        steps: list[tuple[str, str]] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.For) or not isinstance(node.iter, ast.List):
                continue
            for elt in node.iter.elts:
                if (
                    isinstance(elt, ast.Tuple)
                    and len(elt.elts) == 2
                    and isinstance(elt.elts[0], ast.Constant)
                    and isinstance(elt.elts[1], ast.Name)
                ):
                    steps.append((elt.elts[0].value, elt.elts[1].id))
            break

        assert steps, "could not parse the shutdown step list"
        keys = [k for k, _ in steps]
        assert "temporal_worker" in keys, keys
        # the key must be bound to the worker step, not merely present
        assert dict(steps)["temporal_worker"] == "_stop_temporal_worker"
        # and must run before the datastores a live activity depends on
        assert keys.index("temporal_worker") < keys.index("redis")
        assert keys.index("temporal_worker") < keys.index("postgres")
        # and before the drain, or it keeps taking work in a dying pod
        assert keys.index("temporal_worker") < keys.index("drain")

    async def test_a_hanging_worker_does_not_block_shutdown(self):
        """The rest of cleanup must still run, or SIGKILL beats it.

        The worker's own graceful shutdown can take 30s, and if its task
        re-enters the retry loop instead of exiting, awaiting it never
        returns -- either would eat the drain and the datastore closes.
        """
        import asyncio

        from deep_agent.aegra import shutdown as sd
        from deep_agent.temporal.config import temporal_config

        async def _hangs():
            await asyncio.sleep(3600)

        with (
            patch.object(type(temporal_config), "enabled", property(lambda _s: True)),
            patch("deep_agent.temporal.worker.stop_worker", _hangs),
            patch.object(sd, "SHUTDOWN_WORKER_TIMEOUT_SECONDS", 0.05),
        ):
            result = await asyncio.wait_for(sd._stop_temporal_worker(), timeout=5)

        assert "timeout" in result


class TestOneActorFieldEverywhere:
    """One person must appear under one identifier, in one place.

    Before this, the same user showed up as a username on consent events
    and as a JWT sub UUID on token and denial events, so an auditor could
    not search the trail for a person and get all of their actions.
    """

    def test_no_denial_call_site_passes_an_actor(self):
        """Checks the call sites, not the helper.

        Calling _audit_denied() directly proves nothing: a site that still
        passes sub= would leave such a test green.
        """
        import ast
        import inspect
        import textwrap

        from deep_agent.temporal.identity import authorizer as az

        tree = ast.parse(textwrap.dedent(inspect.getsource(az)))
        offenders = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "_audit_denied"
            ):
                for kw in node.keywords:
                    if kw.arg and ("sub" in kw.arg or "user" in kw.arg):
                        offenders.append((node.lineno, kw.arg))
        assert not offenders, f"actor repeated in denial details: {offenders}"

    def test_caller_is_bound_before_the_ldap_check(self):
        """A caller refused by LDAP is still a known caller.

        Binding after the check left `ldap_role_denied` with no actor,
        which is why it used to carry its own `sub` field.
        """
        import inspect

        from deep_agent.temporal.identity import authorizer as az

        src = inspect.getsource(az.CallerResolver.resolve)
        bind = src.find("_bind_caller(request, owner.ldap_uid")
        check = src.find("_resolve_ldap_role")
        assert bind != -1 and check != -1, src
        assert bind < check, "caller must be bound before the LDAP role check"

    async def test_every_activity_entry_point_binds_an_actor(self):
        """Guards the path the scheduled run actually takes.

        The test below drives _agent(), whose only caller is
        update_thread_status. run_agent_headless gets its token through
        _RunTokens instead, so it was left with no actor at all while that
        test stayed green.
        """
        import ast
        import inspect
        import textwrap

        from deep_agent.temporal import activities

        tree = ast.parse(textwrap.dedent(inspect.getsource(activities)))
        unbound = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.AsyncFunctionDef):
                continue
            is_activity = any(
                isinstance(d, ast.Attribute) and d.attr == "defn"
                for d in node.decorator_list
            )
            if not is_activity:
                continue
            # Either binds itself, or every emit it makes goes through
            # _agent(), which binds. Matching a bare "_agent" substring is
            # too loose -- it also matches _RunTokens' internals and let a
            # genuinely unbound activity through.
            binds = any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "bind_audit_context"
                for n in ast.walk(node)
            )
            via_agent = any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "_agent"
                for n in ast.walk(node)
            )
            if not binds and not via_agent:
                unbound.append(node.name)
        assert not unbound, f"activities with no actor bound: {unbound}"

    async def test_headless_run_binds_before_acquiring_the_token(self):
        """_RunTokens reaches broker.get_token, which emits token events."""
        import inspect

        from deep_agent.temporal import activities

        src = inspect.getsource(activities.run_agent_headless)
        bind = src.find("bind_audit_context(")
        tokens = src.find("_RunTokens(")
        assert bind != -1, "run_agent_headless does not bind an actor"
        assert tokens != -1, "shape changed; _RunTokens no longer used"
        assert bind < tokens, "actor must be bound before the token is acquired"

    async def test_worker_path_binds_the_owner_not_just_the_trace(self):
        """A scheduled run has no request, so nothing else supplies an actor."""
        from contextlib import asynccontextmanager
        from unittest.mock import MagicMock as MM

        from deep_agent.src.audit.context import get_audit_context
        from deep_agent.temporal import activities
        from deep_agent.temporal.identity.entities import Owner
        from deep_agent.temporal.models import RunAuth

        seen: dict[str, object] = {}

        @asynccontextmanager
        async def fake_headers(_owner, _sa):
            seen.update(get_audit_context())
            yield {"Authorization": "Bearer x"}

        class FakeClient:
            def __init__(self, **_kw):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_a):
                return False

        ident = MM()
        ident.run_identity.headers = fake_headers
        ident.settings.agent_port = 5002
        auth = RunAuth(
            owner=Owner(sub="s-1", email="a@b.c", preferred_username="alice"),
            service_account="bot",
            schedule_id="sched-1",
        )
        info = MM(workflow_id="wf-1", workflow_run_id="run-1", attempt=1)

        with (
            patch.object(activities, "identity", ident),
            patch.object(activities.httpx, "AsyncClient", FakeClient),
            patch.object(activities.activity, "info", return_value=info),
        ):
            async with activities._agent(auth):
                pass

        # bound by the time the broker's token events fire
        assert seen["user"] == "alice"
        assert seen["trace_id"] == "run-1"


class TestNotificationEvents:
    """
    A notification is sent by the system, but it is sent on behalf of the
    person who owns the schedule. That owner rides on NotificationInput, so
    these events carry both an actor and the run's trace id.
    """

    @staticmethod
    def _inp(**kw):
        from deep_agent.temporal.identity.entities import Owner
        from deep_agent.temporal.models import NotificationInput, RunAuth

        base = dict(
            auth=RunAuth(
                owner=Owner(sub="s-1", email="a@b.c", preferred_username="alice"),
                service_account="bot",
                schedule_id="sched-1",
            ),
            workflow_name="daily",
            status="failed",
            thread_id="t-1",
            # Set, not defaulted: this is the message body the redaction
            # test claims is never logged. Left empty the assertion is
            # vacuous and passes even if the body is added to the event.
            error_message="SECRET-BODY: connection to db-prod refused",
            notification_config={
                "channels": ["email"],
                "on_failure": True,
                "email_recipients": "a@x.com, b@x.com",
            },
        )
        base.update(kw)
        return NotificationInput(**base)

    async def _run(self, sent: bool):
        from unittest.mock import MagicMock as MM

        from temporalio.exceptions import ApplicationError

        from deep_agent.temporal import activities

        info = MM(workflow_id="wf-1", workflow_run_id="run-1", attempt=1)
        with (
            patch.object(activities.activity, "info", return_value=info),
            patch.object(activities, "emit_audit_event") as emit,
            patch.dict(activities.os.environ, {"SMTP_HOST": "smtp.example"}),
            patch(
                "deep_agent.temporal.notifications.send_workflow_notification",
                return_value=sent,
            ),
        ):
            if sent:
                await activities.send_notification(self._inp())
            else:
                # A failed send raises non-retryably. Asserted rather than
                # merely tolerated: the audit event has to be emitted before
                # that raise, and dropping the raise should fail a test too.
                with pytest.raises(ApplicationError):
                    await activities.send_notification(self._inp())
        return emit

    async def test_a_sent_notification_is_audited(self):
        emit = await self._run(sent=True)
        assert emit.call_args.args[0] == "temporal_notification_sent"
        kw = emit.call_args.kwargs
        assert kw["outcome"] == "success"
        assert kw["channel"] == "email"
        assert kw["recipient_count"] == 2
        # the run id, not the thread id -- binding inp.thread_id instead
        # would otherwise pass every test in this class
        from deep_agent.src.audit.context import get_audit_context

        ctx = get_audit_context()
        assert ctx["trace_id"] == "run-1"
        # the schedule owner, carried from the workflow -- not recovered by
        # joining to other events, which is not reliable
        assert ctx["user"] == "alice"

    async def test_a_failed_send_is_audited_as_failure(self):
        emit = await self._run(sent=False)
        assert emit.call_args.args[0] == "temporal_notification_failed"
        assert emit.call_args.kwargs["outcome"] == "failure"

    async def test_recipient_addresses_are_never_logged(self):
        """A count, never the addresses, and never the message body."""
        emit = await self._run(sent=True)
        blob = str(emit.call_args)
        assert "a@x.com" not in blob
        assert "b@x.com" not in blob
        assert "SECRET-BODY" not in blob
        assert "db-prod" not in blob

    async def test_config_gating_skip_emits_nothing(self):
        """The common case: completed, with on_success off."""
        from unittest.mock import MagicMock as MM

        from deep_agent.temporal import activities

        info = MM(workflow_id="wf-1", workflow_run_id="run-1", attempt=1)
        with (
            patch.object(activities.activity, "info", return_value=info),
            patch.object(activities, "emit_audit_event") as emit,
            patch.dict(activities.os.environ, {"SMTP_HOST": "smtp.example"}),
        ):
            await activities.send_notification(
                self._inp(
                    status="completed",
                    notification_config={
                        "channels": ["email"],
                        "on_success": False,
                        "email_recipients": "a@x.com",
                    },
                )
            )
        assert emit.call_args_list == []

    async def test_no_recipients_is_audited_as_a_failure(self):
        """A workflow asked to notify and nothing went out.

        The notifier calls this a skip, but by this point the config has
        asked for an email: silence here hides a misconfigured agent.
        """
        from unittest.mock import MagicMock as MM

        from temporalio.exceptions import ApplicationError

        from deep_agent.temporal import activities

        info = MM(workflow_id="wf-1", workflow_run_id="run-1", attempt=1)
        with (
            patch.object(activities.activity, "info", return_value=info),
            patch.object(activities, "emit_audit_event") as emit,
            patch.dict(activities.os.environ, {"SMTP_TO": ""}),
            patch(
                "deep_agent.temporal.notifications.send_workflow_notification",
                return_value=False,
            ) as send,
            pytest.raises(ApplicationError),
        ):
            await activities.send_notification(
                self._inp(
                    notification_config={
                        "channels": ["email"],
                        "on_failure": True,
                        "email_recipients": "",
                    }
                )
            )
        assert emit.call_args.args[0] == "temporal_notification_failed"
        assert emit.call_args.kwargs["recipient_count"] == 0
        send.assert_called_once()  # behaviour unchanged: the notifier still runs

    async def test_recipient_count_includes_the_smtp_to_fallback(self):
        """The notifier falls back to SMTP_TO when the blueprint has none."""
        from unittest.mock import MagicMock as MM

        from deep_agent.temporal import activities

        info = MM(workflow_id="wf-1", workflow_run_id="run-1", attempt=1)
        with (
            patch.object(activities.activity, "info", return_value=info),
            patch.object(activities, "emit_audit_event") as emit,
            patch.dict(
                activities.os.environ,
                {"SMTP_HOST": "smtp.example", "SMTP_TO": "x@y.com,z@y.com,w@y.com"},
            ),
            patch(
                "deep_agent.temporal.notifications.send_workflow_notification",
                return_value=True,
            ),
        ):
            await activities.send_notification(
                self._inp(
                    notification_config={
                        "channels": ["email"],
                        "on_failure": True,
                        "email_recipients": "",
                    }
                )
            )
        assert emit.call_args.kwargs["recipient_count"] == 3

    async def test_a_skipped_notification_emits_nothing(self):
        """Only real send attempts belong in the trail."""
        from unittest.mock import MagicMock as MM

        from deep_agent.temporal import activities

        info = MM(workflow_id="wf-1", workflow_run_id="run-1", attempt=1)
        with (
            patch.object(activities.activity, "info", return_value=info),
            patch.object(activities, "emit_audit_event") as emit,
        ):
            await activities.send_notification(
                self._inp(notification_config={"channels": []})
            )
        assert emit.call_args_list == []

    async def test_the_workflow_passes_the_owner_to_the_notification(self):
        """Guards the producer, not just the consumer.

        The tests above build NotificationInput directly, so the workflow
        quietly dropping `auth` would leave them all green and every
        notification event would lose its actor.

        Asserts the value, not the keyword: `auth=None` is the regression
        worth catching and a presence check passes it.
        """
        from unittest.mock import AsyncMock, patch

        from deep_agent.temporal.identity.entities import Owner
        from deep_agent.temporal.models import RunAuth
        from deep_agent.temporal.workflow import BlueprintWorkflow

        owner = Owner(
            sub="sub-1",
            email="owner@example.com",
            preferred_username="owner-uid",
            name="Owner",
        )
        wf = BlueprintWorkflow()
        wf._auth = RunAuth(owner=owner, service_account="sa-1", schedule_id="sched-1")
        wf._notification_config = {"channels": ["email"]}

        with (
            patch("deep_agent.temporal.workflow.workflow.patched", return_value=True),
            patch(
                "deep_agent.temporal.workflow.workflow.execute_activity",
                new_callable=AsyncMock,
            ) as spy,
        ):
            await wf._notify()

        # _notify swallows every exception, so a broken setup looks exactly
        # like a pass. Prove the call happened before inspecting it.
        assert spy.await_count == 1, "_notify never reached execute_activity"
        sent = spy.await_args.args[1]
        assert sent.auth is wf._auth, f"owner not carried: auth={sent.auth!r}"
        assert sent.auth.owner.ldap_uid == "owner-uid"
