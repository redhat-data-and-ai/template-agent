"""Tests for POST /invoke."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from deep_agent.aegra import invoke_routes
from deep_agent.aegra.invoke_routes import _without_end_frames
from deep_agent.headless.client import LoopbackError
from deep_agent.headless.runner import RunEvent, RunResult

M = "deep_agent.aegra.invoke_routes"


class FakeRunner:
    def __init__(self, events, start_error=None):
        self.events = events
        self.start_error = start_error
        self.req = None

    async def start(self, req):
        self.req = req
        if self.start_error:
            raise self.start_error
        return "t1", "r1"

    async def drive(self, req, thread_id, run_id):
        for event in self.events:
            yield event


class FakeClient:
    def __init__(self, *_a, **_k):
        self.closed = False
        self.cancelled: list[str] = []
        self.patched: list[dict] = []

    async def aclose(self):
        self.closed = True

    async def cancel_run(self, thread_id, run_id):
        self.cancelled.append(run_id)

    async def patch_thread_metadata(self, thread_id, metadata):
        self.patched.append(metadata)

    async def stream_run(self, thread_id, run_id):
        yield f'event: values\ndata: {{"run": "{run_id}"}}\n\n'.encode()
        yield b"event: end\ndata: null\n\n"


@pytest.fixture()
def env():
    from aegra_api.main import agent_protocol_exception_handler
    from fastapi import HTTPException

    app = FastAPI()
    # Same error handler the real Aegra app uses, so error bodies match prod.
    app.add_exception_handler(HTTPException, agent_protocol_exception_handler)
    app.include_router(invoke_routes.router)
    repo = MagicMock()
    repo.get_consent_status = AsyncMock(return_value=SimpleNamespace(action="approved"))
    repo.store_consent = AsyncMock()
    result = RunResult("t1", "r2", "success", output="ok", approvals=1)
    decision = MagicMock(action_count=2, tools=("a", "b"))
    runner = FakeRunner(
        [
            RunEvent("run_started", "r1"),
            RunEvent("approved", "r2", decision=decision),
            RunEvent("run_started", "r2"),
            RunEvent("finished", "r2", result=result),
        ]
    )
    with (
        patch(f"{M}.settings") as s,
        patch(f"{M}.authenticated_user_id", new=AsyncMock(return_value="sub-1")),
        patch(f"{M}.check_ldap_role", new=AsyncMock(return_value="alice")),
        patch("deep_agent.aegra.personalization_routes._get_repo", return_value=repo),
        patch(f"{M}.LoopbackClient", FakeClient),
        patch(f"{M}.HeadlessRunner", side_effect=lambda *a, **k: runner),
        patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
        patch(f"{M}.agent_policy") as policy,
    ):
        from deep_agent.headless.policy import ApprovePolicy

        policy.return_value = ApprovePolicy()
        s.HEADLESS_INVOKE_ENABLED = True
        s.HEADLESS_TIMEOUT_SECONDS = 300
        s.HEADLESS_POLL_INTERVAL_SECONDS = 1.0
        s.HEADLESS_MAX_APPROVALS = 100
        yield SimpleNamespace(
            client=TestClient(app), settings=s, repo=repo, runner=runner
        )


class TestGuards:
    def test_disabled_is_404(self, env):
        env.settings.HEADLESS_INVOKE_ENABLED = False
        assert env.client.post("/invoke", json={"message": "hi"}).status_code == 404

    def test_requires_message_or_input(self, env):
        assert env.client.post("/invoke", json={}).status_code == 400

    def test_max_approvals_bounds(self, env):
        r = env.client.post("/invoke", json={"message": "hi", "max_approvals": 0})
        assert r.status_code == 422


class TestConsent:
    def test_missing_consent_403(self, env):
        env.repo.get_consent_status.return_value = None
        r = env.client.post("/invoke", json={"message": "hi"})
        assert r.status_code == 403
        body = r.json()
        assert body["details"] == {"error": "consent_required"}
        assert "consent_accepted" in body["message"]

    def test_revoked_consent_403(self, env):
        env.repo.get_consent_status.return_value = SimpleNamespace(action="revoked")
        assert env.client.post("/invoke", json={"message": "hi"}).status_code == 403

    def test_consent_accepted_is_recorded_for_token_identity(self, env):
        env.repo.get_consent_status.return_value = None
        r = env.client.post(
            "/invoke",
            json={"message": "hi", "async": True, "consent_accepted": True},
            headers={"X-User-ID": "mallory"},
        )
        assert r.status_code == 200
        env.repo.store_consent.assert_awaited_once_with("alice", "approved")

    def test_db_error_503(self, env):
        env.repo.get_consent_status.side_effect = RuntimeError("db down")
        assert env.client.post("/invoke", json={"message": "hi"}).status_code == 503


class TestAsync:
    def test_returns_ids_and_builds_request(self, env):
        r = env.client.post(
            "/invoke",
            json={
                "message": "hi",
                "async": True,
                "auto_approve": True,
                "metadata": {"source": "spoofed", "ticket": "X-1"},
                "approve_policy": {"mode": "allowlist", "tools": ["a"]},
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["thread_id"] == "t1"
        assert body["run_id"] == "r1"
        assert body["status"] == "pending"
        assert r.headers["x-thread-id"] == "t1"
        req = env.runner.req
        assert req.auto_approve is True
        assert req.policy.mode == "allowlist"
        assert req.metadata == {
            "source": "webhook",
            "owner": "sub-1",
            "user_identity": "alice",
        }
        assert req.run_body["metadata"]["source"] == "webhook"
        assert req.run_body["metadata"]["ticket"] == "X-1"

    def test_auto_approve_defaults_off(self, env):
        env.client.post("/invoke", json={"message": "hi", "async": True})
        assert env.runner.req.auto_approve is False

    @pytest.mark.parametrize(
        ("status", "expected"), [(404, 404), (409, 409), (500, 502)]
    )
    def test_start_errors_mapped(self, env, status, expected):
        env.runner.start_error = LoopbackError(status, "x")
        r = env.client.post("/invoke", json={"message": "hi", "async": True})
        assert r.status_code == expected


class TestSync:
    def test_streams_runs_and_headless_frames(self, env):
        r = env.client.post("/invoke", json={"message": "hi", "auto_approve": True})
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        text = r.text
        assert "event: end" not in text
        assert text.count("event: values") == 2
        frames = [f for f in text.split("\n\n") if f.startswith("event: headless")]
        payloads = [json.loads(f.split("data: ", 1)[1]) for f in frames]
        assert payloads[0] == {
            "type": "approved",
            "run_id": "r2",
            "actions": 2,
            "tools": ["a", "b"],
        }
        assert payloads[1]["type"] == "finished"
        assert payloads[1]["output"] == "ok"


class TestEndFrameFilter:
    async def test_split_across_chunks(self):
        async def chunks():
            yield b"event: values\nda"
            yield b"ta: 1\n\nevent: e"
            yield b"nd\ndata: null\n\nevent: values\ndata: 2\n\n"

        out = b"".join([c async for c in _without_end_frames(chunks())])
        assert out == b"event: values\ndata: 1\n\nevent: values\ndata: 2\n\n"


class TestInvokeCoverage:
    def test_token_source_uses_caller_token_when_auth_on(self):
        from deep_agent.aegra.invoke_routes import _token_source
        from deep_agent.headless.client import CallerToken

        request = MagicMock()
        request.headers = {
            "authorization": "Bearer abc.def.ghi",
            "x-user-refresh-token": "rt",
        }
        with patch("deep_agent.aegra.auth.ENABLE_AUTH", True):
            source = _token_source(request)
        assert isinstance(source, CallerToken)
        assert source._access == "abc.def.ghi"
        assert source._refresh == "rt"

    def test_unexpected_start_error_closes_client(self, env):
        closed: list[bool] = []

        class TrackingClient(FakeClient):
            async def aclose(self):
                closed.append(True)

        env.runner.start_error = RuntimeError("boom")
        with patch(f"{M}.LoopbackClient", TrackingClient):
            client = TestClient(env.client.app, raise_server_exceptions=False)
            r = client.post("/invoke", json={"message": "hi", "async": True})
        assert r.status_code == 500
        assert closed == [True]

    async def test_background_failure_is_logged_and_client_closed(self):
        from deep_agent.aegra.invoke_routes import _background_tasks, _start_background

        class Boom:
            async def drive(self, req, thread_id, run_id):
                raise RuntimeError("crash")
                yield  # pragma: no cover

        client = FakeClient()
        resp = _start_background(Boom(), client, MagicMock(), "t1", "r1")
        assert resp.status_code == 200
        await asyncio.gather(*list(_background_tasks))
        assert client.closed

    async def test_stream_skips_runs_after_deadline_and_reports_errors(self):
        from deep_agent.aegra.invoke_routes import _stream

        class Runner:
            async def drive(self, req, thread_id, run_id):
                yield RunEvent("run_started", "r1")
                raise LoopbackError(503, "agent down")

        client = FakeClient()
        req = MagicMock(timeout_s=0)
        out = b"".join([c async for c in _stream(Runner(), client, req, "t1", "r1")])
        assert b"event: values" not in out  # deadline already passed: not streamed
        assert b"event: error" in out and b"agent down" in out
        await asyncio.gather(*list(invoke_routes._background_tasks))
        assert client.cancelled == ["r1"]
        assert client.patched == [{"headless_status": "cancelled:stream_error"}]
        assert client.closed

    async def test_stream_timeout_hands_back_to_runner(self):
        from deep_agent.aegra.invoke_routes import _stream

        class SlowClient(FakeClient):
            async def stream_run(self, thread_id, run_id):
                yield b"event: values\ndata: 1\n\n"
                await asyncio.sleep(10)
                yield b"never"

        result = RunResult("t1", "r1", "timeout", detail="run exceeded 1s")

        class Runner:
            async def drive(self, req, thread_id, run_id):
                yield RunEvent("run_started", "r1")
                yield RunEvent("finished", "r1", result=result)

        req = MagicMock(timeout_s=0.2)
        out = b"".join(
            [c async for c in _stream(Runner(), SlowClient(), req, "t1", "r1")]
        )
        assert b"event: values" in out
        assert b"never" not in out
        assert b'"status": "timeout"' in out

    async def test_end_frame_filter_flushes_trailing_partial_frame(self):
        async def chunks():
            yield b"event: values\ndata: 1\n\nevent: values\ndata: tail"

        out = b"".join([c async for c in _without_end_frames(chunks())])
        assert out.endswith(b"event: values\ndata: tail")


class TestSyncAbandon:
    """Sync /invoke must not leave a run behind when the stream ends early."""

    @staticmethod
    def _runner():
        result = RunResult("t1", "r2", "success", output="ok")

        class Runner:
            def __init__(self):
                self.closed = False

            async def drive(self, req, thread_id, run_id):
                try:
                    yield RunEvent("run_started", "r1")
                    yield RunEvent("run_started", "r2")
                    yield RunEvent("finished", "r2", result=result)
                finally:
                    self.closed = True

        return Runner()

    async def test_client_disconnect_cancels_current_run_and_records(self):
        from deep_agent.aegra.invoke_routes import _stream

        runner, client = self._runner(), FakeClient()
        gen = _stream(runner, client, MagicMock(timeout_s=60), "t1", "r1")
        first = await gen.__anext__()
        assert b"event: values" in first
        await gen.aclose()  # caller hung up mid-run
        await asyncio.gather(*list(invoke_routes._background_tasks))
        assert client.cancelled == ["r1"]
        assert client.patched == [{"headless_status": "cancelled:client_disconnected"}]
        assert client.closed
        assert runner.closed

    async def test_finished_run_is_not_cancelled(self):
        from deep_agent.aegra.invoke_routes import _stream

        client = FakeClient()
        out = b"".join(
            [
                c
                async for c in _stream(
                    self._runner(), client, MagicMock(timeout_s=60), "t1", "r1"
                )
            ]
        )
        assert b'"type": "finished"' in out
        assert client.cancelled == []
        assert client.patched == []
        assert client.closed

    async def test_abandon_failure_still_closes_client(self):
        from deep_agent.aegra.invoke_routes import _abandon

        class Broken(FakeClient):
            async def cancel_run(self, thread_id, run_id):
                raise RuntimeError("agent gone")

        async def events():
            yield None

        client = Broken()
        await _abandon(events(), client, "t1", "r1", "client_disconnected")
        assert client.closed
