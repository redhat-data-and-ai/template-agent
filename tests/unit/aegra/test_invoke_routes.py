"""Tests for POST /invoke."""

import asyncio
import contextlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from deep_agent.aegra import invoke_routes
from deep_agent.aegra.invoke_routes import _DriveState, _without_end_frames
from deep_agent.headless.client import LoopbackError
from deep_agent.headless.runner import RunEvent, RunResult

M = "deep_agent.aegra.invoke_routes"


class _NoResume:
    """No resume was in flight when the stream was abandoned."""

    async def in_flight_resume(self):
        return ""


class FakeRunner(_NoResume):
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
        self.latest: dict | None = None  # newest run on the thread
        self.state: dict = {}  # thread state returned by get_state

    async def get_state(self, thread_id):
        return self.state

    async def latest_run(self, thread_id):
        return self.latest

    async def aclose(self):
        self.closed = True

    async def cancel_run(self, thread_id, run_id):
        self.cancelled.append(run_id)
        return True

    async def patch_thread_metadata(self, thread_id, metadata):
        self.patched.append(metadata)

    async def stream_run(self, thread_id, run_id):
        yield f'event: values\ndata: {{"run": "{run_id}"}}\n\n'.encode()
        yield b"event: end\ndata: null\n\n"


@pytest.fixture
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
            app=app, client=TestClient(app), settings=s, repo=repo, runner=runner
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

    @pytest.mark.parametrize("thread_id", ["x/runs", "../assistants", "..", "."])
    def test_thread_id_outside_one_path_segment_is_422(self, env, thread_id):
        # ASGI decodes %2F before routing, so encoding alone cannot confine it.
        r = env.client.post("/invoke", json={"message": "hi", "thread_id": thread_id})
        assert r.status_code == 422
        assert env.runner.req is None  # no thread or run was started

    @pytest.mark.parametrize(
        "metadata",
        [{"nested": {"a": 1}}, {"bad key!": "x"}, {"long": "x" * 513}],
    )
    def test_metadata_aegra_rejects_is_422_before_thread(self, env, metadata):
        r = env.client.post(
            "/invoke", json={"message": "hi", "async": True, "metadata": metadata}
        )
        assert r.status_code == 422
        assert r.json()["message"].startswith("Invalid request:")
        assert env.runner.req is None  # no thread or run was started

    def test_empty_input_uses_message(self, env):
        r = env.client.post(
            "/invoke", json={"message": "hi", "input": {}, "async": True}
        )
        assert r.status_code == 200
        assert env.runner.req.run_body["input"] == {
            "messages": [{"role": "human", "content": "hi"}]
        }

    async def test_cancel_during_start_closes_client(self, env):
        env.runner.start_error = asyncio.CancelledError()
        clients: list[FakeClient] = []

        def make_client(*_a, **_k):
            clients.append(FakeClient())
            return clients[-1]

        body = invoke_routes.InvokeBody(message="hi")
        request = MagicMock()
        with (
            patch(f"{M}.LoopbackClient", side_effect=make_client),
            pytest.raises(asyncio.CancelledError),
        ):
            await invoke_routes.invoke(body, request)
        assert clients[0].closed

    def test_flat_metadata_is_passed_to_run(self, env):
        r = env.client.post(
            "/invoke",
            json={"message": "hi", "async": True, "metadata": {"ticket": "T-1"}},
        )
        assert r.status_code == 200
        run_metadata = env.runner.req.run_body["metadata"]
        assert run_metadata["ticket"] == "T-1"
        assert run_metadata["source"] == "webhook"

    @pytest.mark.parametrize(
        "error", [jwt.ExpiredSignatureError("expired"), jwt.InvalidTokenError("bad")]
    )
    def test_bad_token_is_401_not_500(self, env, error):
        from deep_agent.aegra import auth_helpers

        with (
            patch(f"{M}.check_ldap_role", new=auth_helpers.check_ldap_role),
            patch(f"{M}.authenticated_user_id", new=auth_helpers.authenticated_user_id),
            patch("deep_agent.aegra.auth.ENABLE_AUTH", True),
            patch("deep_agent.aegra.auth._decode_token", side_effect=error),
        ):
            r = env.client.post(
                "/invoke",
                json={"message": "hi"},
                headers={"Authorization": "Bearer x.y.z"},
            )
        assert r.status_code == 401
        env.repo.get_consent_status.assert_not_called()

    def test_expired_request_rechecks_ldap_after_pending_recovery(self, env):
        from deep_agent.aegra import auth_helpers

        def decode(access):
            if access == "expired":
                raise jwt.ExpiredSignatureError("expired")
            assert access == "renewed"
            return {"sub": "alice-sub", "preferred_username": "alice"}

        with (
            patch(f"{M}.check_ldap_role", new=auth_helpers.check_ldap_role),
            patch(f"{M}.authenticated_user_id", new=auth_helpers.authenticated_user_id),
            patch("deep_agent.aegra.auth.ENABLE_AUTH", True),
            patch("deep_agent.aegra.auth._decode_token", side_effect=decode),
            patch.object(
                invoke_routes.CallerToken,
                "recover_pending",
                new=AsyncMock(return_value={"Authorization": "Bearer renewed"}),
            ),
            patch(
                "deep_agent.src.ldap.resolve_user_role",
                new=AsyncMock(return_value="denied"),
            ) as ldap,
        ):
            response = env.client.post(
                "/invoke",
                json={"message": "hi"},
                headers={
                    "Authorization": "Bearer expired",
                    "X-User-Refresh-Token": "rt1",
                },
            )

        assert response.status_code == 403
        ldap.assert_awaited_once_with("alice")
        env.repo.get_consent_status.assert_not_called()

    @pytest.mark.parametrize("status_code", [401, 503])
    def test_pending_recovery_error_retains_http_status(self, env, status_code):
        from deep_agent.aegra import auth_helpers

        with (
            patch(f"{M}.check_ldap_role", new=auth_helpers.check_ldap_role),
            patch("deep_agent.aegra.auth.ENABLE_AUTH", True),
            patch(
                "deep_agent.aegra.auth._decode_token",
                side_effect=jwt.ExpiredSignatureError,
            ),
            patch.object(
                invoke_routes.CallerToken,
                "recover_pending",
                new=AsyncMock(
                    side_effect=LoopbackError(status_code, "cannot recover token")
                ),
            ),
        ):
            response = env.client.post(
                "/invoke",
                json={"message": "hi"},
                headers={
                    "Authorization": "Bearer expired",
                    "X-User-Refresh-Token": "rt1",
                },
            )

        assert response.status_code == status_code
        env.repo.get_consent_status.assert_not_called()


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
    def test_default_stream_has_only_run_frames(self, env):
        # Like a plain run's stream: run events, then one end frame.
        r = env.client.post("/invoke", json={"message": "hi", "auto_approve": True})
        assert r.status_code == 200
        text = r.text
        assert "event: headless" not in text
        assert text.count("event: values") == 2
        assert text.count("event: end") == 1
        assert text.rstrip().endswith("event: end\ndata: null")

    def test_streams_runs_and_headless_frames(self, env):
        r = env.client.post(
            "/invoke",
            json={"message": "hi", "auto_approve": True, "headless_events": True},
        )
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        text = r.text
        # One end frame, the last run's, after the result.
        assert text.count("event: end") == 1
        assert text.rstrip().endswith("event: end\ndata: null")
        assert text.index("event: end") > text.rindex("event: headless")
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
        assert [p["type"] for p in payloads] == ["approved", "finished"]


class TestInvokeRequestOptions:
    """Request options: run settings, ``command`` resumes and async URLs."""

    def test_defaults_to_updates_stream(self, env):
        env.client.post("/invoke", json={"message": "hi", "async": True})
        body = env.runner.req.run_body
        assert body["stream_mode"] == "updates"
        assert body["assistant_id"] == "agent"

    def test_caller_run_options_are_honoured(self, env):
        env.client.post(
            "/invoke",
            json={
                "message": "hi",
                "async": True,
                "stream_mode": "values",
                "assistant_id": "other",
                "config": {"tags": ["t"], "configurable": {"user_id": "spoofed"}},
            },
        )
        body = env.runner.req.run_body
        assert body["stream_mode"] == "values"
        assert body["assistant_id"] == "other"
        assert body["config"]["tags"] == ["t"]
        assert body["config"]["configurable"]["user_id"] == "alice"

    def test_async_poll_url_is_the_run(self, env):
        r = env.client.post("/invoke", json={"message": "hi", "async": True})
        body = r.json()
        assert body["poll_url"] == "/threads/t1/runs/r1"
        assert "run_url" not in body
        assert body["status_url"] == "/threads/t1"
        assert body["result_url"] == "/threads/t1/state"

    def test_empty_body_names_all_fields(self, env):
        r = env.client.post("/invoke", json={})
        assert r.status_code == 400
        assert r.json()["message"] == (
            "Send a message or input to start a run, or a thread_id and "
            "command to resume a paused one."
        )

    def test_command_needs_thread_id(self, env):
        r = env.client.post("/invoke", json={"command": {"resume": "ok"}})
        assert r.status_code == 400
        assert "thread_id is required" in r.json()["message"]
        assert env.runner.req is None

    @pytest.mark.parametrize(
        "extra", [{"message": "hi"}, {"message": ""}, {"input": {}}]
    )
    def test_command_and_message_together_rejected(self, env, extra):
        r = env.client.post(
            "/invoke",
            json={"thread_id": "t1", "command": {"resume": "ok"}, **extra},
        )
        assert r.status_code == 400
        assert r.json()["message"].startswith("Send either a command")
        assert env.runner.req is None

    def test_empty_stream_mode_list_is_kept(self, env):
        env.client.post("/invoke", json={"message": "hi", "stream_mode": []})
        assert env.runner.req.run_body["stream_mode"] == []

    @pytest.mark.parametrize("configurable", [[1], "x", 3])
    def test_non_mapping_configurable_rejected(self, env, configurable):
        r = env.client.post(
            "/invoke",
            json={"message": "hi", "config": {"configurable": configurable}},
        )
        assert r.status_code == 422
        assert "config.configurable" in r.json()["message"]
        assert env.runner.req is None

    @staticmethod
    def _pending(*ids):
        return {"interrupts": [{"id": i, "value": {}} for i in ids]}

    def _resume(self, env, resume, pending):
        with patch(f"{M}.LoopbackClient") as client_cls:
            client = FakeClient()
            client.state = pending
            client_cls.return_value = client
            r = env.client.post(
                "/invoke",
                json={
                    "thread_id": "t1",
                    "command": {"resume": resume},
                    "async": True,
                    "auto_approve": True,
                },
            )
        assert r.status_code == 200
        return env.runner.req

    def test_resume_starts_run_with_command(self, env):
        req = self._resume(env, {"i1": {"type": "approve"}}, self._pending("i1"))
        assert req.thread_id == "t1"
        assert req.run_body["command"] == {"resume": {"i1": {"type": "approve"}}}
        assert "input" not in req.run_body
        assert req.auto_approve is True
        # A resume keeps Aegra's stream default.
        assert "stream_mode" not in req.run_body

    def test_unkeyed_resume_is_keyed_by_single_pending_interrupt(self, env):
        decision = {"decisions": [{"type": "approve"}]}
        req = self._resume(env, decision, self._pending("i1"))
        assert req.run_body["command"] == {"resume": {"i1": decision}}

    def test_unkeyed_resume_left_alone_when_several_pending(self, env):
        decision = {"decisions": [{"type": "approve"}]}
        req = self._resume(env, decision, self._pending("i1", "i2"))
        assert req.run_body["command"] == {"resume": decision}

    def test_stale_interrupt_id_is_not_retargeted(self, env):
        # Keyed by an interrupt that is no longer pending: left as sent so the
        # resume guard answers 409, not re-wrapped under the pending one.
        stale = "a" * 32
        resume = {stale: {"type": "approve"}}
        req = self._resume(env, resume, self._pending("b" * 32))
        assert req.run_body["command"] == {"resume": resume}

    def test_command_without_resume_is_passed_through(self, env):
        # e.g. a goto/update-only command: nothing to key, sent as is.
        with patch(f"{M}.LoopbackClient") as client_cls:
            client = FakeClient()
            client.state = self._pending("i1")
            client_cls.return_value = client
            r = env.client.post(
                "/invoke",
                json={
                    "thread_id": "t1",
                    "command": {"goto": "agent"},
                    "async": True,
                },
            )
        assert r.status_code == 200
        assert env.runner.req.run_body["command"] == {"goto": "agent"}

    def test_resume_without_pending_interrupt_is_passed_through(self, env):
        req = self._resume(env, "ok", {})
        assert req.run_body["command"] == {"resume": "ok"}


_ROUTE_PROBE = """
import json
from fastapi.testclient import TestClient
from deep_agent.aegra.http_app import app
r = TestClient(app).post("/invoke", json={})
print("PROBE" + json.dumps({"in_docs": "/invoke" in app.openapi()["paths"],
                            "status": r.status_code, "body": r.json()}))
"""


class TestRouteRegistration:
    """The real app registers /invoke only when HEADLESS_INVOKE_ENABLED is on."""

    @staticmethod
    def _probe(enabled: bool) -> dict:
        import os
        import subprocess
        import sys

        # A fresh interpreter: http_app reads the flag once, at import.
        env = {**os.environ, "HEADLESS_INVOKE_ENABLED": str(enabled).lower()}
        out = subprocess.run(
            [sys.executable, "-c", _ROUTE_PROBE],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        ).stdout
        line = next(ln for ln in out.splitlines() if ln.startswith("PROBE"))
        return json.loads(line[len("PROBE") :])

    def test_disabled_route_is_not_registered(self):
        probe = self._probe(False)
        assert probe["in_docs"] is False
        # A plain "no such route" 404, which proxies treat as "not available".
        assert probe["status"] == 404
        assert probe["body"] == {"detail": "Not Found"}

    def test_enabled_route_is_registered(self):
        probe = self._probe(True)
        assert probe["in_docs"] is True
        assert probe["status"] != 404  # reached the handler (rejected later)


class TestAsgiDisconnect:
    """The real StreamingResponse path: the server reports http.disconnect."""

    async def test_disconnect_cancels_run_and_closes_client(self, env):
        async def blocking_drive(req, thread_id, run_id):
            yield RunEvent("run_started", "r1")
            await asyncio.sleep(10)  # still running when the caller leaves
            yield RunEvent("finished", "r1")  # pragma: no cover

        env.runner.drive = blocking_drive
        client = FakeClient()
        body = json.dumps({"message": "hi"}).encode()
        first_chunk_sent = asyncio.Event()
        sent: list[dict] = []
        received = 0

        async def receive():
            nonlocal received
            received += 1
            if received == 1:
                return {"type": "http.request", "body": body, "more_body": False}
            await first_chunk_sent.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
            if message["type"] == "http.response.body" and message.get("body"):
                first_chunk_sent.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/invoke",
            "raw_path": b"/invoke",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", b"application/json"), (b"host", b"test")],
            "client": ("127.0.0.1", 1234),
            "server": ("test", 80),
        }
        with patch(f"{M}.LoopbackClient", return_value=client):
            await asyncio.wait_for(env.app(scope, receive, send), timeout=5)
            await asyncio.gather(*list(invoke_routes._background_tasks))

        assert sent[0]["status"] == 200
        assert any(b"event: values" in m.get("body", b"") for m in sent)
        assert client.cancelled == ["r1"]
        assert client.patched == [
            {
                "headless_status": "cancelled:client_disconnected",
                "headless_run_id": "r1",
            }
        ]
        assert client.closed


class TestUnreadStream:
    """The caller leaves before the server reads the body: no run left behind."""

    async def test_disconnect_before_body_cancels_run(self, env):
        drive_started = []

        async def drive(req, thread_id, run_id):
            drive_started.append(True)  # pragma: no cover
            yield RunEvent("run_started", "r1")  # pragma: no cover

        env.runner.drive = drive
        client = FakeClient()
        body = json.dumps({"message": "hi"}).encode()

        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message):
            if message["type"] == "http.response.start":
                raise OSError("client gone")  # dropped before the body

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/invoke",
            "raw_path": b"/invoke",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", b"application/json"), (b"host", b"test")],
            "client": ("127.0.0.1", 1234),
            "server": ("test", 80),
        }
        with patch(f"{M}.LoopbackClient", return_value=client):
            with contextlib.suppress(Exception):
                await env.app(scope, receive, send)
            await asyncio.gather(*list(invoke_routes._background_tasks))

        assert drive_started == []  # the stream never started
        assert client.cancelled == ["r1"]
        assert client.patched == [
            {
                "headless_status": "cancelled:client_disconnected",
                "headless_run_id": "r1",
            }
        ]
        assert client.closed


class TestEndFrameFilter:
    async def test_split_across_chunks(self):
        async def chunks():
            yield b"event: values\nda"
            yield b"ta: 1\n\nevent: e"
            yield b"nd\ndata: null\n\nevent: values\ndata: 2\n\n"

        out = b"".join([c async for c in _without_end_frames(chunks())])
        assert out == b"event: values\ndata: 1\n\nevent: values\ndata: 2\n\n"

    async def test_crlf_heartbeat_before_end_is_its_own_frame(self):
        # Aegra sends ": heartbeat\r\n\r\n"; the end frame after it is LF-only.
        async def chunks():
            yield b"event: values\ndata: 1\n\n: heartbeat\r\n\r\nevent: end\ndata: null\n\n"

        out = b"".join([c async for c in _without_end_frames(chunks())])
        assert out == b"event: values\ndata: 1\n\n: heartbeat\r\n\r\n"

    async def test_crlf_delimiter_split_across_chunks(self):
        async def chunks():
            yield b": heartbeat\r\n\r"
            yield b"\nevent: end\ndata: null\n\nevent: values\ndata: 2\n\n"

        out = b"".join([c async for c in _without_end_frames(chunks())])
        assert out == b": heartbeat\r\n\r\nevent: values\ndata: 2\n\n"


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

    async def test_background_failure_is_recorded_and_client_closed(self):
        from deep_agent.aegra.invoke_routes import _background_tasks, _start_background

        class Boom:
            async def drive(self, req, thread_id, run_id):
                raise LoopbackError(503, "state unavailable")
                yield  # pragma: no cover

        client = FakeClient()
        resp = _start_background(Boom(), client, MagicMock(), "t1", "r1")
        assert resp.status_code == 200
        await asyncio.gather(*list(_background_tasks))
        assert client.patched == [
            {
                "headless_status": "failed:background_error",
                "headless_run_id": "r1",
                "headless_error": "HTTP 503: state unavailable",
            }
        ]
        assert client.closed

    async def test_background_failure_record_error_still_closes_client(self):
        from deep_agent.aegra.invoke_routes import _background_tasks, _start_background

        class Boom:
            async def drive(self, req, thread_id, run_id):
                raise RuntimeError("crash")
                yield  # pragma: no cover

        client = FakeClient()
        client.patch_thread_metadata = AsyncMock(side_effect=RuntimeError("down"))
        _start_background(Boom(), client, MagicMock(), "t1", "r1")
        await asyncio.gather(*list(_background_tasks))
        client.patch_thread_metadata.assert_awaited_once_with(
            "t1",
            {
                "headless_status": "failed:background_error",
                "headless_run_id": "r1",
                "headless_error": "crash",
            },
        )
        assert client.closed

    async def test_stream_skips_runs_after_deadline_and_reports_errors(self):
        from deep_agent.aegra.invoke_routes import _stream

        class Runner(_NoResume):
            async def drive(self, req, thread_id, run_id):
                yield RunEvent("run_started", "r1")
                raise LoopbackError(503, "agent down")

        client = FakeClient()
        req = MagicMock(timeout_s=0)
        out = b"".join([c async for c in _stream(Runner(), client, req, "t1", "r1")])
        assert b"event: values" not in out  # deadline already passed: not streamed
        assert b"event: error" in out
        assert b"agent down" in out
        await asyncio.gather(*list(invoke_routes._background_tasks))
        assert client.cancelled == ["r1"]
        assert client.patched == [
            {"headless_status": "cancelled:stream_error", "headless_run_id": "r1"}
        ]
        assert client.closed

    async def test_stream_timeout_hands_back_to_runner(self):
        from deep_agent.aegra.invoke_routes import _stream

        class SlowClient(FakeClient):
            async def stream_run(self, thread_id, run_id):
                yield b"event: values\ndata: 1\n\n"
                await asyncio.sleep(10)
                # A complete frame: without the deadline it would be relayed.
                yield b"event: values\ndata: never\n\n"

        result = RunResult("t1", "r1", "timeout", detail="run exceeded 1s")

        class Runner(_NoResume):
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
        # The run's own end never came: a stand-in closes the stream.
        assert out.rstrip().endswith(b'event: end\ndata: {"status": "timeout"}')

    async def test_deadline_while_consumer_is_slow_does_not_cancel_it(self):
        """A slow consumer (Starlette sending to a slow client) is never
        cancelled by the deadline, and still gets every frame."""
        from deep_agent.aegra.invoke_routes import _stream

        class FastClient(FakeClient):
            async def stream_run(self, thread_id, run_id):
                for i in range(3):
                    yield f"event: values\ndata: {i}\n\n".encode()

        result = RunResult("t1", "r1", "timeout", detail="run exceeded 0.1s")

        class Runner(_NoResume):
            async def drive(self, req, thread_id, run_id):
                yield RunEvent("run_started", "r1")
                yield RunEvent("finished", "r1", result=result)

        out = []
        async for chunk in _stream(
            Runner(), FastClient(), MagicMock(timeout_s=0.1), "t1", "r1"
        ):
            out.append(chunk)
            await asyncio.sleep(0.15)  # slow consumer; old code: CancelledError
        joined = b"".join(out)
        assert b"data: 2" in joined
        assert b'"status": "timeout"' in joined

    async def test_runner_keeps_deadline_while_consumer_stalls(self):
        """The runner must reach its deadline handling even when nobody is
        reading the response (a client that stopped draining its socket)."""
        from deep_agent.aegra.invoke_routes import _stream

        class SlowClient(FakeClient):
            async def stream_run(self, thread_id, run_id):
                yield b"event: values\ndata: 1\n\n"
                await asyncio.sleep(10)
                yield b"event: values\ndata: never\n\n"  # pragma: no cover

        result = RunResult("t1", "r1", "timeout", detail="run exceeded 0.1s")
        reached = asyncio.Event()

        class Runner(_NoResume):
            async def drive(self, req, thread_id, run_id):
                yield RunEvent("run_started", "r1")
                reached.set()  # the runner got control back at the deadline
                yield RunEvent("finished", "r1", result=result)

        client = SlowClient()
        gen = _stream(Runner(), client, MagicMock(timeout_s=0.1), "t1", "r1")
        assert b"data: 1" in await gen.__anext__()
        # Consumer stalls (send blocked) well past the deadline.
        await asyncio.wait_for(reached.wait(), timeout=1)
        rest = b"".join([c async for c in gen])
        assert b'"status": "timeout"' in rest
        assert client.cancelled == []
        assert client.closed

    async def test_abandon_skips_run_the_driver_finished(self):
        from deep_agent.aegra.invoke_routes import _abandon

        client = FakeClient()
        driver, runner, _, _, state, reason = _abandon_args(client, "r1")
        driver.cancel()
        state.finished = True  # finished while the disconnect was handled
        await _abandon(driver, runner, client, "t1", state, reason)
        assert client.cancelled == []
        assert client.patched == []
        assert client.closed

    async def test_until_deadline_closes_source(self):
        from deep_agent.aegra.invoke_routes import _until_deadline

        closed = []

        async def chunks():
            try:
                yield b"a"
                await asyncio.sleep(10)
                yield b"b"
            finally:
                closed.append(True)

        loop = asyncio.get_running_loop()
        out = [c async for c in _until_deadline(chunks(), loop.time() + 0.1)]
        assert out == [b"a"]
        assert closed == [True]

    async def test_end_frame_filter_drops_trailing_partial_frame(self):
        async def chunks():
            yield b"event: values\ndata: 1\n\nevent: values\ndata: tail"

        out = b"".join([c async for c in _without_end_frames(chunks())])
        assert out == b"event: values\ndata: 1\n\n"

    async def test_finished_event_after_partial_frame_is_its_own_frame(self):
        from deep_agent.aegra.invoke_routes import _stream

        result = RunResult("t1", "r1", "success", output="ok")

        class Runner(_NoResume):
            async def drive(self, req, thread_id, run_id):
                yield RunEvent("run_started", "r1")
                yield RunEvent("finished", "r1", result=result)

        class PartialStreamClient(FakeClient):
            async def stream_run(self, thread_id, run_id):
                yield b"event: values\ndata: 1\n\nevent: values\ndata: cut"

        out = b"".join(
            [
                c
                async for c in _stream(
                    Runner(),
                    PartialStreamClient(),
                    MagicMock(timeout_s=60),
                    "t1",
                    "r1",
                    state=_DriveState("r1", headless_events=True),
                )
            ]
        )
        frames = [f for f in out.split(b"\n\n") if f]
        assert frames[0] == b"event: values\ndata: 1"
        assert frames[1].startswith(b"event: headless\ndata: ")
        assert b'"type": "finished"' in frames[1]
        assert b"cut" not in out


def _abandon_args(client, run_id):
    from deep_agent.aegra.invoke_routes import _DriveState

    driver = asyncio.ensure_future(asyncio.sleep(10))
    return (
        driver,
        _NoResume(),
        client,
        "t1",
        _DriveState(run_id),
        "client_disconnected",
    )


class TestSyncAbandon:
    """Sync /invoke must not leave a run behind when the stream ends early."""

    @staticmethod
    def _runner(block=True):
        result = RunResult("t1", "r2", "success", output="ok")

        class Runner(_NoResume):
            def __init__(self):
                self.closed = False

            async def drive(self, req, thread_id, run_id):
                try:
                    yield RunEvent("run_started", "r1")
                    if block:  # still running when the caller hangs up
                        await asyncio.sleep(10)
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
        assert client.patched == [
            {
                "headless_status": "cancelled:client_disconnected",
                "headless_run_id": "r1",
            }
        ]
        assert client.closed
        assert runner.closed

    async def test_disconnect_after_approval_cancels_resumed_run(self):
        from deep_agent.aegra.invoke_routes import _stream

        class Runner(_NoResume):
            async def drive(self, req, thread_id, run_id):
                decision = MagicMock(action_count=1, tools=("write_file",))
                yield RunEvent("approved", "r2", decision=decision)
                yield RunEvent("run_started", "r2")  # pragma: no cover

        client = FakeClient()
        gen = _stream(
            Runner(),
            client,
            MagicMock(timeout_s=60),
            "t1",
            "r1",
            state=_DriveState("r1", headless_events=True),
        )
        first = await gen.__anext__()
        assert b'"type": "approved"' in first
        await gen.aclose()  # caller hung up between approval and run_started
        await asyncio.gather(*list(invoke_routes._background_tasks))
        assert client.cancelled == ["r2"]

    async def test_cleanup_skips_status_when_newer_run_exists(self):
        from deep_agent.aegra.invoke_routes import _stream

        client = FakeClient()
        client.latest = {"run_id": "r-newer"}  # a later /invoke already ran
        gen = _stream(self._runner(), client, MagicMock(timeout_s=60), "t1", "r1")
        await gen.__anext__()
        await gen.aclose()
        await asyncio.gather(*list(invoke_routes._background_tasks))
        assert client.cancelled == ["r1"]
        assert client.patched == []  # the newer run's status is left alone
        assert client.closed

    async def test_cleanup_writes_when_run_is_still_newest(self):
        from deep_agent.aegra.invoke_routes import _stream

        client = FakeClient()
        client.latest = {"run_id": "r1"}
        gen = _stream(self._runner(), client, MagicMock(timeout_s=60), "t1", "r1")
        await gen.__anext__()
        await gen.aclose()
        await asyncio.gather(*list(invoke_routes._background_tasks))
        assert client.patched == [
            {
                "headless_status": "cancelled:client_disconnected",
                "headless_run_id": "r1",
            }
        ]

    async def test_loopback_transport_error_is_a_stream_error(self):
        import httpx

        from deep_agent.aegra.invoke_routes import _stream

        class BrokenStreamClient(FakeClient):
            async def stream_run(self, thread_id, run_id):
                yield b"event: values\ndata: 1\n\n"
                raise httpx.ReadError("connection reset")

        client = BrokenStreamClient()
        out = b"".join(
            [
                c
                async for c in _stream(
                    self._runner(), client, MagicMock(timeout_s=60), "t1", "r1"
                )
            ]
        )
        await asyncio.gather(*list(invoke_routes._background_tasks))
        assert b"event: error" in out
        assert b"Agent stream failed: ReadError" in out
        assert client.cancelled == ["r1"]
        assert client.patched == [
            {"headless_status": "cancelled:stream_error", "headless_run_id": "r1"}
        ]

    async def test_unexpected_runner_error_is_a_stream_error(self):
        from deep_agent.aegra.invoke_routes import _stream

        class Runner(_NoResume):
            async def drive(self, req, thread_id, run_id):
                yield RunEvent("run_started", "r1")
                raise RuntimeError("bug")

        client = FakeClient()
        out = b"".join(
            [
                c
                async for c in _stream(
                    Runner(), client, MagicMock(timeout_s=60), "t1", "r1"
                )
            ]
        )
        await asyncio.gather(*list(invoke_routes._background_tasks))
        assert b"Agent stream failed: RuntimeError" in out
        assert client.cancelled == ["r1"]
        assert client.patched == [
            {"headless_status": "cancelled:stream_error", "headless_run_id": "r1"}
        ]

    async def test_finished_run_is_not_cancelled(self):
        from deep_agent.aegra.invoke_routes import _stream

        client = FakeClient()
        out = b"".join(
            [
                c
                async for c in _stream(
                    self._runner(block=False),
                    client,
                    MagicMock(timeout_s=60),
                    "t1",
                    "r1",
                    state=_DriveState("r1", headless_events=True),
                )
            ]
        )
        assert b'"type": "finished"' in out
        assert client.cancelled == []
        assert client.patched == []
        assert client.closed

    async def test_abandon_cancels_resume_started_during_disconnect(self):
        from deep_agent.aegra.invoke_routes import _abandon

        client = FakeClient()
        # The approval's resume (r2) started while the stream still had r1.
        client.latest = {"run_id": "r2", "config": {"tags": ["headless_resume_of:r1"]}}
        await _abandon(*_abandon_args(client, "r1"))
        assert client.cancelled == ["r2"]
        assert client.patched == [
            {
                "headless_status": "cancelled:client_disconnected",
                "headless_run_id": "r2",
            }
        ]

    async def test_abandon_cancels_run_from_in_flight_resume(self):
        """The resume POST answered after the disconnect: cancel that run,
        even though the thread doesn't list it yet when abandon starts."""
        from deep_agent.aegra.invoke_routes import _abandon

        class Resuming:
            async def in_flight_resume(self):
                client.latest = {"run_id": "r2"}  # created server-side late
                return "r2"

        client = FakeClient()
        driver, _, _, _, state, reason = _abandon_args(client, "r1")
        await _abandon(driver, Resuming(), client, "t1", state, reason)
        assert client.cancelled == ["r2"]
        assert client.patched == [
            {
                "headless_status": "cancelled:client_disconnected",
                "headless_run_id": "r2",
            }
        ]

    async def test_abandon_looks_up_resumed_run_after_timeout(self, monkeypatch):
        monkeypatch.setattr(invoke_routes, "_RESUME_SETTLE_TIMEOUT_S", 0)
        resume_pending = asyncio.Event()
        runner = MagicMock(in_flight_resume=AsyncMock(side_effect=resume_pending.wait))
        client = FakeClient()
        client.latest = {"run_id": "r2", "config": {"tags": ["headless_resume_of:r1"]}}
        driver, _, _, thread_id, state, reason = _abandon_args(client, "r1")
        await invoke_routes._abandon(driver, runner, client, thread_id, state, reason)

        runner.in_flight_resume.assert_awaited_once()
        assert client.cancelled == ["r2"]
        assert client.closed

    async def test_disconnect_mid_resume_cancels_run_created_later(self):
        """Real runner: the caller leaves while the approval's resume POST is
        in flight, and the agent creates the resumed run only afterwards."""
        from deep_agent.aegra.invoke_routes import _stream
        from deep_agent.headless.runner import HeadlessRequest, HeadlessRunner

        interrupt = {
            "tasks": [
                {
                    "interrupts": [
                        {
                            "id": "a" * 32,
                            "value": {
                                "action_requests": [{"name": "ls", "args": {}}],
                                "review_configs": [
                                    {
                                        "action_name": "ls",
                                        "allowed_decisions": ["approve"],
                                    }
                                ],
                            },
                        }
                    ]
                }
            ]
        }

        class Agent(FakeClient):
            def __init__(self):
                super().__init__()
                self.latest = {"run_id": "r1"}
                self.resume_sent = asyncio.Event()
                self.release = asyncio.Event()

            async def get_run(self, thread_id, run_id):
                return {"run_id": run_id, "status": "interrupted"}

            async def get_state(self, thread_id):
                return interrupt

            async def start_run(self, thread_id, body):
                self.resume_sent.set()
                await self.release.wait()
                self.latest = {"run_id": "r2"}  # created only now
                return {"run_id": "r2"}

        client = Agent()
        req = HeadlessRequest(run_body={"input": {}}, auto_approve=True, timeout_s=60)
        runner = HeadlessRunner(client, poll_interval=0.01)
        gen = _stream(runner, client, req, "t1", "r1")
        assert b"event: values" in await gen.__anext__()
        await asyncio.wait_for(client.resume_sent.wait(), timeout=2)
        await gen.aclose()  # caller hung up mid-resume
        client.release.set()  # the agent finishes creating r2
        await asyncio.gather(*list(invoke_routes._background_tasks))
        assert client.cancelled == ["r2"]
        assert client.patched == [
            {
                "headless_status": "cancelled:client_disconnected",
                "headless_run_id": "r2",
            }
        ]
        assert client.closed

    async def test_abandon_leaves_unrelated_newer_run_alone(self):
        from deep_agent.aegra.invoke_routes import _abandon

        client = FakeClient()
        client.latest = {"run_id": "r9"}  # someone else's run, no resume tag
        await _abandon(*_abandon_args(client, "r1"))
        assert client.cancelled == ["r1"]
        assert client.patched == []  # the newer run's status wins

    async def test_abandon_records_failed_cancel(self):
        from deep_agent.aegra.invoke_routes import _abandon

        class Refused(FakeClient):
            async def cancel_run(self, thread_id, run_id):
                return False  # agent returned an error (e.g. 503)

        client = Refused()
        await _abandon(*_abandon_args(client, "r1"))
        assert client.patched == [
            {
                "headless_status": "cancel_failed:client_disconnected",
                "headless_run_id": "r1",
            }
        ]

    async def test_abandon_failure_still_closes_client(self):
        from deep_agent.aegra.invoke_routes import _abandon

        class Broken(FakeClient):
            async def cancel_run(self, thread_id, run_id):
                raise RuntimeError("agent gone")

        client = Broken()
        await _abandon(*_abandon_args(client, "r1"))
        assert client.closed
