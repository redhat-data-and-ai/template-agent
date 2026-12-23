"""Tests for HeadlessRunner against a fake loopback client."""

import asyncio
from typing import Any

import pytest

from deep_agent.headless.client import LoopbackError
from deep_agent.headless.interrupts import StopReason
from deep_agent.headless.policy import ApprovePolicy
from deep_agent.headless.runner import (
    HeadlessRequest,
    HeadlessRunner,
    ResumePoint,
    build_run_body,
    extract_output,
    resumed_from,
)

ID_A = "a" * 32


def _interrupt_state(*names: str, iid: str = ID_A) -> dict:
    return {
        "interrupts": [
            {
                "id": iid,
                "value": {"action_requests": [{"name": n} for n in names]},
            }
        ]
    }


DONE_STATE = {"values": {"messages": [{"type": "ai", "content": "final answer"}]}}


class FakeClient:
    """Scripted loopback client: run statuses and states per run id."""

    def __init__(self, statuses: dict[str, list[str]], states: dict[str, dict]):
        self.statuses = statuses
        self.states = states
        self.current = "r1"
        self.started: list[dict] = []
        self.patched: list[dict] = []
        self.cancelled: list[str] = []
        self.resume_error: LoopbackError | None = None
        self.latest: str | None = None
        self.run_tags: dict[str, list] = {}  # run_id -> config.tags
        self.next_runs = iter(["r2", "r3", "r4", "r5"])

    async def create_thread(self, metadata, *, thread_id=None):
        self.thread_metadata = metadata
        self.created_thread_id = thread_id
        return {"thread_id": thread_id or "t1"}

    async def get_thread(self, thread_id):
        if thread_id != "t1":
            raise LoopbackError(404, "not found")
        return {"thread_id": thread_id}

    async def start_run(self, thread_id, body):
        self.started.append(body)
        if "command" not in body:
            return {"run_id": "r1"}
        if self.resume_error:
            raise self.resume_error
        self.current = next(self.next_runs)
        self.run_tags[self.current] = body.get("config", {}).get("tags", [])
        return {"run_id": self.current}

    async def get_run(self, thread_id, run_id):
        seq = self.statuses[run_id]
        return {
            "run_id": run_id,
            "status": seq.pop(0) if len(seq) > 1 else seq[0],
            "config": {"tags": self.run_tags.get(run_id, [])},
        }

    async def get_state(self, thread_id):
        return self.states[self.current]

    async def latest_run(self, thread_id):
        run_id = self.latest or self.current
        return {"run_id": run_id, "config": {"tags": self.run_tags.get(run_id, [])}}

    async def cancel_run(self, thread_id, run_id):
        self.cancelled.append(run_id)
        return True

    async def patch_thread_metadata(self, thread_id, metadata):
        self.patched.append(metadata)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


def _runner(client: Any, clock: Clock | None = None, beats: list | None = None):
    clock = clock or Clock()
    return HeadlessRunner(
        client,
        poll_interval=1.0,
        clock=clock,
        sleep=clock.sleep,
        heartbeat=(lambda t, r, a: beats.append((t, r, a)))
        if beats is not None
        else None,
    )


def _req(**kw) -> HeadlessRequest:
    return HeadlessRequest(run_body=build_run_body(message="hi"), **kw)


class TestBuildRunBody:
    def test_strips_interactive(self):
        body = build_run_body(
            message="hi", configurable={"interactive": True, "user_id": "u"}
        )
        assert body["config"]["configurable"] == {"user_id": "u"}
        assert body["input"]["messages"][0]["content"] == "hi"

    def test_input_passthrough(self):
        body = build_run_body(input_={"messages": []}, run_metadata={"a": 1})
        assert body["input"] == {"messages": []}
        assert body["metadata"] == {"a": 1}
        assert "config" not in body
        assert "stream_mode" not in body

    def test_command_replaces_input(self):
        body = build_run_body(command={"resume": {"i1": {"type": "approve"}}})
        assert body["command"] == {"resume": {"i1": {"type": "approve"}}}
        assert "input" not in body

    def test_assistant_id_and_stream_mode(self):
        body = build_run_body(message="hi", assistant_id="other", stream_mode="values")
        assert body["assistant_id"] == "other"
        assert body["stream_mode"] == "values"

    def test_empty_stream_mode_list_is_kept(self):
        body = build_run_body(message="hi", stream_mode=[])
        assert body["stream_mode"] == []

    def test_config_merged_and_configurable_wins(self):
        body = build_run_body(
            message="hi",
            config={
                "tags": ["t"],
                "configurable": {"user_id": "spoofed", "interactive": True, "k": 1},
            },
            configurable={"user_id": "u"},
        )
        assert body["config"] == {
            "tags": ["t"],
            "configurable": {"user_id": "u", "k": 1},
        }


class TestExtractOutput:
    def test_list_content(self):
        state = {
            "values": {
                "messages": [
                    {"type": "ai", "content": [{"type": "text", "text": "x"}]},
                    {"type": "tool", "content": "ignored"},
                ]
            }
        }
        assert extract_output(state) == "x"

    def test_skips_empty_ai(self):
        state = {
            "values": {
                "messages": [
                    {"type": "ai", "content": "real"},
                    {"type": "ai", "content": "  "},
                ]
            }
        }
        assert extract_output(state) == "real"


class TestRun:
    async def test_success_without_interrupts(self):
        client = FakeClient({"r1": ["running", "success"]}, {"r1": DONE_STATE})
        beats: list = []
        result = await _runner(client, beats=beats).run(_req(metadata={"m": 1}))
        assert result.status == "success"
        assert result.output == "final answer"
        assert client.thread_metadata == {"m": 1}
        assert beats
        assert beats[0] == ("t1", "r1", 0)
        assert client.patched[-1] == {
            "headless_status": "success",
            "headless_run_id": "r1",
            "headless_approvals": 0,
        }

    async def test_auto_approves_then_succeeds(self):
        client = FakeClient(
            {"r1": ["interrupted"], "r2": ["success"]},
            {"r1": _interrupt_state("t1", "t2"), "r2": DONE_STATE},
        )
        result = await _runner(client).run(_req())
        assert result.status == "success"
        assert result.approvals == 1
        resume = client.started[1]["command"]["resume"]
        assert resume == {ID_A: {"decisions": [{"type": "approve"}] * 2}}

    async def test_auto_approve_off_stops(self):
        client = FakeClient({"r1": ["interrupted"]}, {"r1": _interrupt_state("t")})
        result = await _runner(client).run(_req(auto_approve=False))
        assert result.status == "stopped"
        assert result.stop_reason is StopReason.AUTO_APPROVE_DISABLED
        assert client.patched[-1]["headless_status"] == "stopped:auto_approve_disabled"

    async def test_disallowed_tool_stops(self):
        client = FakeClient({"r1": ["interrupted"]}, {"r1": _interrupt_state("rm")})
        result = await _runner(client).run(
            _req(policy=ApprovePolicy(mode="allowlist", tools=["ls"]))
        )
        assert result.stop_reason is StopReason.DISALLOWED_TOOL
        assert len(client.started) == 1

    async def test_max_approvals(self):
        client = FakeClient(
            {"r1": ["interrupted"], "r2": ["interrupted"]},
            {"r1": _interrupt_state("t"), "r2": _interrupt_state("t", iid="b" * 32)},
        )
        result = await _runner(client).run(_req(max_approvals=1))
        assert result.stop_reason is StopReason.MAX_APPROVALS_EXCEEDED
        assert result.approvals == 1

    async def test_pause_seen_after_deadline_is_not_approved(self):
        # The poll that reports the pause returns after the timeout.
        clock = Clock()
        client = FakeClient({"r1": ["interrupted"]}, {"r1": _interrupt_state("t")})
        get_run = client.get_run

        async def slow_get_run(thread_id, run_id):
            clock.now += 10
            return await get_run(thread_id, run_id)

        client.get_run = slow_get_run
        result = await _runner(client, clock=clock).run(_req(timeout_s=5))
        assert result.status == "timeout"
        assert result.approvals == 0
        assert [b for b in client.started if "command" in b] == []  # no resume
        assert client.cancelled == []  # paused, nothing running to cancel

    async def test_timeout_cancels(self):
        client = FakeClient({"r1": ["running"]}, {})
        result = await _runner(client).run(_req(timeout_s=5))
        assert result.status == "timeout"
        assert client.cancelled == ["r1"]

    async def test_poll_sleep_stops_at_deadline(self):
        clock = Clock()
        client = FakeClient({"r1": ["running"]}, {})
        runner = HeadlessRunner(
            client, poll_interval=30.0, clock=clock, sleep=clock.sleep
        )
        result = await runner.run(_req(timeout_s=5))
        assert result.status == "timeout"
        assert clock.now == 5.0  # one capped sleep, not a full 30s poll

    async def test_zero_timeout_checks_once_and_never_approves(self):
        # A Temporal retry past its deadline: look at the run, don't approve.
        client = FakeClient({"r1": ["interrupted"]}, {"r1": _interrupt_state("t")})
        client.latest = "r1"
        result = await _runner(client).run(
            _req(timeout_s=0), resume_from=ResumePoint("t1", "r1")
        )
        assert result.status == "timeout"
        assert [b for b in client.started if "command" in b] == []

    async def test_error_status(self):
        client = FakeClient({"r1": ["error"]}, {})
        result = await _runner(client).run(_req())
        assert result.status == "error"
        assert "error" in result.detail

    async def test_poll_retries_5xx(self):
        client = FakeClient({"r1": ["success"]}, {"r1": DONE_STATE})
        calls = {"n": 0}
        orig = client.get_run

        async def flaky(thread_id, run_id):
            calls["n"] += 1
            if calls["n"] == 1:
                raise LoopbackError(503, "busy")
            return await orig(thread_id, run_id)

        client.get_run = flaky
        assert (await _runner(client).run(_req())).status == "success"

    async def test_poll_4xx_raises(self):
        client = FakeClient({}, {})

        async def denied(thread_id, run_id):
            raise LoopbackError(403, "no")

        client.get_run = denied
        runner = _runner(client)
        request = _req()
        with pytest.raises(LoopbackError):
            await runner.run(request)

    async def test_existing_thread_must_exist(self):
        client = FakeClient({}, {})
        runner = _runner(client)
        request = _req(thread_id="other")
        with pytest.raises(LoopbackError) as exc:
            await runner.run(request)
        assert exc.value.status_code == 404


class TestIdempotency:
    async def test_409_follows_newer_run(self):
        client = FakeClient(
            {"r1": ["interrupted"], "r9": ["success"]},
            {"r1": _interrupt_state("t"), "r9": DONE_STATE},
        )
        client.resume_error = LoopbackError(409, "no longer pending")
        client.latest = "r9"
        client.run_tags["r9"] = ["headless_resume_of:r1"]  # our earlier resume
        result = await _runner(client).run(_req())
        assert result.run_id == "r9"
        assert result.approvals == 1

    async def test_409_unrelated_newer_run_is_not_adopted(self):
        # e.g. a chat message on the same thread started r9; it is not ours.
        client = FakeClient(
            {"r1": ["interrupted"], "r9": ["success"]},
            {"r1": _interrupt_state("t"), "r9": DONE_STATE},
        )
        client.resume_error = LoopbackError(409, "active run")
        client.latest = "r9"
        client.run_tags["r9"] = ["headless_resume_of:r0"]
        runner = _runner(client)
        request = _req()
        with pytest.raises(LoopbackError) as exc:
            await runner.run(request)
        assert exc.value.status_code == 409

    async def test_resume_body_is_tagged_with_paused_run(self):
        client = FakeClient(
            {"r1": ["interrupted"], "r2": ["success"]},
            {"r1": _interrupt_state("t"), "r2": DONE_STATE},
        )
        await _runner(client).run(_req())
        resume_body = client.started[1]
        assert resume_body["config"] == {"tags": ["headless_resume_of:r1"]}
        assert resume_body["assistant_id"] == "agent"
        assert "stream_mode" not in resume_body

    async def test_resume_keeps_assistant_and_stream_mode(self):
        client = FakeClient(
            {"r1": ["interrupted"], "r2": ["success"]},
            {"r1": _interrupt_state("t"), "r2": DONE_STATE},
        )
        body = build_run_body(message="hi", assistant_id="other", stream_mode="updates")
        await _runner(client).run(HeadlessRequest(run_body=body))
        resume_body = client.started[1]
        assert resume_body["assistant_id"] == "other"
        assert resume_body["stream_mode"] == "updates"

    async def test_resume_keeps_empty_stream_mode_list(self):
        client = FakeClient(
            {"r1": ["interrupted"], "r2": ["success"]},
            {"r1": _interrupt_state("t"), "r2": DONE_STATE},
        )
        body = build_run_body(message="hi", stream_mode=[])
        await _runner(client).run(HeadlessRequest(run_body=body))
        assert client.started[1]["stream_mode"] == []

    async def test_409_same_run_raises(self):
        client = FakeClient({"r1": ["interrupted"]}, {"r1": _interrupt_state("t")})
        client.resume_error = LoopbackError(409, "active run")
        runner = _runner(client)
        request = _req()
        with pytest.raises(LoopbackError):
            await runner.run(request)

    async def test_resume_from_follows_own_resume(self):
        client = FakeClient({"r7": ["success"]}, {"r1": DONE_STATE})
        client.latest = "r7"
        client.run_tags["r7"] = ["headless_resume_of:r1"]
        result = await _runner(client).run(_req(), resume_from=ResumePoint("t1", "r1"))
        assert result.run_id == "r7"
        assert client.started == []
        # r7 exists because the previous attempt approved r1's pause.
        assert result.approvals == 1

    async def test_resume_chain_counts_every_unrecorded_approval(self):
        # Heartbeat said r1 / 0 approvals, but r2 (resume of r1) and r3
        # (resume of r2) exist: two approvals were spent before the crash.
        client = FakeClient(
            {"r2": ["success"], "r3": ["interrupted"]}, {"r1": _interrupt_state("t1")}
        )
        client.latest = "r3"
        client.run_tags["r2"] = ["headless_resume_of:r1"]
        client.run_tags["r3"] = ["headless_resume_of:r2"]
        result = await _runner(client).run(
            _req(max_approvals=2), resume_from=ResumePoint("t1", "r1", approvals=0)
        )
        assert result.run_id == "r3"
        assert result.status == "stopped"
        assert result.stop_reason.value == "max_approvals_exceeded"
        assert result.approvals == 2

    async def test_resume_chain_not_reaching_heartbeat_run_is_ignored(self):
        # r3 resumed r2, but r2 is someone else's run (no tag back to r1).
        client = FakeClient(
            {"r1": ["success"], "r2": ["success"], "r3": ["running"]},
            {"r1": DONE_STATE},
        )
        client.latest = "r3"
        client.run_tags["r3"] = ["headless_resume_of:r2"]
        result = await _runner(client).run(_req(), resume_from=ResumePoint("t1", "r1"))
        assert result.run_id == "r1"
        assert result.approvals == 0

    async def test_recovery_time_counts_against_the_deadline(self):
        # The recovery lookup takes 4s of a 5s budget: at most 1s is left.
        clock = Clock()
        client = FakeClient({"r1": ["running"]}, {})
        client.latest = "r1"
        latest_run = client.latest_run

        calls = []

        async def slow_latest_run(thread_id):
            if not calls:  # only the recovery lookup is slow
                clock.now += 4
            calls.append(thread_id)
            return await latest_run(thread_id)

        client.latest_run = slow_latest_run
        result = await _runner(client, clock=clock).run(
            _req(timeout_s=5), resume_from=ResumePoint("t1", "r1")
        )
        assert result.status == "timeout"
        assert clock.now == 5.0  # not 4 + 5

    async def test_adopted_resume_counts_toward_cap(self):
        # Heartbeat said r1 with 0 approvals, but r2 (its resume) exists, so
        # one approval was already spent: with max_approvals=1, r2's own
        # pause must not be approved.
        client = FakeClient({"r2": ["interrupted"]}, {"r1": _interrupt_state("t1")})
        client.latest = "r2"
        client.run_tags["r2"] = ["headless_resume_of:r1"]
        result = await _runner(client).run(
            _req(max_approvals=1), resume_from=ResumePoint("t1", "r1", approvals=0)
        )
        assert result.status == "stopped"
        assert result.stop_reason.value == "max_approvals_exceeded"
        assert result.approvals == 1

    async def test_resume_from_ignores_unrelated_newest_run(self):
        client = FakeClient({"r1": ["success"], "r7": ["running"]}, {"r1": DONE_STATE})
        client.latest = "r7"  # someone else's run, no resume tag
        result = await _runner(client).run(_req(), resume_from=ResumePoint("t1", "r1"))
        assert result.run_id == "r1"

    async def test_resume_keeps_approvals_already_spent(self):
        # 2 of 3 approvals were used before the worker restarted.
        client = FakeClient(
            {"r1": ["interrupted"], "r2": ["success"]},
            {"r1": _interrupt_state("t1"), "r2": DONE_STATE},
        )
        client.latest = "r1"
        beats: list = []
        result = await _runner(client, beats=beats).run(
            _req(max_approvals=3), resume_from=ResumePoint("t1", "r1", approvals=2)
        )
        assert result.status == "success"
        assert result.approvals == 3
        assert beats[0] == ("t1", "r1", 2)

    async def test_resume_at_cap_stops_instead_of_approving(self):
        client = FakeClient({"r1": ["interrupted"]}, {"r1": _interrupt_state("t1")})
        client.latest = "r1"
        result = await _runner(client).run(
            _req(max_approvals=2), resume_from=ResumePoint("t1", "r1", approvals=2)
        )
        assert result.status == "stopped"
        assert result.stop_reason.value == "max_approvals_exceeded"
        assert result.approvals == 2

    async def test_resume_without_run_id_raises(self):
        client = FakeClient({"r1": ["interrupted"]}, {"r1": _interrupt_state("t")})

        async def no_id(thread_id, body):
            return {} if "command" in body else {"run_id": "r1"}

        client.start_run = no_id
        runner = _runner(client)
        request = _req()
        with pytest.raises(LoopbackError) as exc:
            await runner.run(request)
        assert exc.value.status_code == 502


class TestDriveEvents:
    async def test_event_sequence(self):
        client = FakeClient(
            {"r1": ["interrupted"], "r2": ["success"]},
            {"r1": _interrupt_state("t"), "r2": DONE_STATE},
        )
        runner = _runner(client)
        thread_id, run_id = await runner.start(_req())
        kinds = [
            (e.kind, e.run_id) async for e in runner.drive(_req(), thread_id, run_id)
        ]
        assert kinds == [
            ("run_started", "r1"),
            ("approved", "r2"),
            ("run_started", "r2"),
            ("finished", "r2"),
        ]


class TestRunnerCoverage:
    async def test_existing_thread_is_reused(self):
        client = FakeClient({"r1": ["success"]}, {"r1": DONE_STATE})
        result = await _runner(client).run(_req(thread_id="t1"))
        assert result.thread_id == "t1"
        assert not hasattr(client, "thread_metadata")  # no new thread created

    async def test_missing_thread_id_raises(self):
        client = FakeClient({}, {})

        async def no_thread(metadata, **_kw):
            return {}

        client.create_thread = no_thread
        runner = _runner(client)
        request = _req()
        with pytest.raises(LoopbackError) as exc:
            await runner.run(request)
        assert exc.value.status_code == 502

    async def test_missing_run_id_on_start_raises(self):
        client = FakeClient({}, {})

        async def no_run(thread_id, body):
            return {}

        client.start_run = no_run
        runner = _runner(client)
        request = _req()
        with pytest.raises(LoopbackError) as exc:
            await runner.run(request)
        assert exc.value.status_code == 502

    async def test_resume_non_409_error_propagates(self):
        client = FakeClient({"r1": ["interrupted"]}, {"r1": _interrupt_state("t")})
        client.resume_error = LoopbackError(500, "boom")
        runner = _runner(client)
        request = _req()
        with pytest.raises(LoopbackError) as exc:
            await runner.run(request)
        assert exc.value.status_code == 500

    async def test_poll_retries_transport_error(self):
        import httpx

        client = FakeClient({"r1": ["success"]}, {"r1": DONE_STATE})
        orig = client.get_run
        calls = {"n": 0}

        async def flaky(thread_id, run_id):
            calls["n"] += 1
            if calls["n"] == 1:
                raise httpx.ConnectError("reset")
            return await orig(thread_id, run_id)

        client.get_run = flaky
        assert (await _runner(client).run(_req())).status == "success"

    async def test_record_failure_does_not_lose_result(self):
        client = FakeClient({"r1": ["success"]}, {"r1": DONE_STATE})

        async def broken(thread_id, metadata):
            raise LoopbackError(500, "db down")

        client.patch_thread_metadata = broken
        result = await _runner(client).run(_req())
        assert result.status == "success"
        assert result.output == "final answer"


class TestResumedFrom:
    @pytest.mark.parametrize(
        ("run", "expected"),
        [
            ({"config": {"tags": ["x", "headless_resume_of:r1"]}}, "r1"),
            ({"config": {"tags": ["x"]}}, ""),
            ({"config": {"tags": [1, None]}}, ""),
            ({"config": None}, ""),
            ({}, ""),
            (None, ""),
        ],
    )
    def test_parse(self, run, expected):
        assert resumed_from(run) == expected


class TestIdempotentStart:
    """A retry that never heartbeated must not start a second run."""

    @staticmethod
    def _fresh_client():
        client = FakeClient({"r1": ["success"]}, {"r1": DONE_STATE})

        async def no_runs(thread_id):
            return None

        client.latest_run = no_runs
        return client

    async def test_same_key_gives_same_thread(self):
        a, b, c = self._fresh_client(), self._fresh_client(), self._fresh_client()
        await _runner(a).start(_req(idempotency_key="k1"))
        await _runner(b).start(_req(idempotency_key="k1"))
        await _runner(c).start(_req(idempotency_key="k2"))
        assert a.created_thread_id == b.created_thread_id
        assert a.created_thread_id not in (None, c.created_thread_id)

    async def test_existing_run_on_thread_is_reused(self):
        client = FakeClient({"r5": ["success"]}, {"r5": DONE_STATE})
        client.latest = client.current = "r5"  # started by the attempt that died
        result = await _runner(client).run(_req(idempotency_key="k1"))
        assert result.run_id == "r5"
        assert client.started == []  # start_run never called again

    async def test_no_run_yet_starts_one(self):
        client = self._fresh_client()
        result = await _runner(client).run(_req(idempotency_key="k1"))
        assert result.run_id == "r1"
        assert len(client.started) == 1

    async def test_without_key_server_picks_thread(self):
        client = FakeClient({"r1": ["success"]}, {"r1": DONE_STATE})
        await _runner(client).run(_req())
        assert client.created_thread_id is None


class TestInFlightResume:
    """drive() cancelled while the resume POST is in flight (caller left)."""

    @staticmethod
    def _slow_resume_client():
        class SlowResume(FakeClient):
            def __init__(self):
                super().__init__(
                    {"r1": ["interrupted"], "r2": ["running"]},
                    {"r1": _interrupt_state("t"), "r2": DONE_STATE},
                )
                self.resume_sent = asyncio.Event()
                self.release = asyncio.Event()

            async def start_run(self, thread_id, body):
                if "command" in body:
                    self.resume_sent.set()
                    await self.release.wait()  # agent still handling it
                return await super().start_run(thread_id, body)

        return SlowResume()

    async def _cancel_mid_resume(self, client):
        runner = _runner(client)
        events = runner.drive(_req(), "t1", "r1")

        async def consume():
            async for _ in events:
                pass

        task = asyncio.create_task(consume())
        await client.resume_sent.wait()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return runner

    async def test_reports_run_created_after_cancel(self):
        client = self._slow_resume_client()
        runner = await self._cancel_mid_resume(client)
        assert client.current == "r1"  # not created yet when drive stopped
        client.release.set()  # the agent finishes the resume afterwards
        assert await runner.in_flight_resume() == "r2"
        assert await runner.in_flight_resume() == ""  # reported once

    async def test_failed_resume_reports_nothing(self):
        client = self._slow_resume_client()
        client.resume_error = LoopbackError(409, "active run exists")
        runner = await self._cancel_mid_resume(client)
        client.release.set()
        assert await runner.in_flight_resume() == ""

    async def test_slow_resume_times_out(self):
        client = self._slow_resume_client()
        runner = await self._cancel_mid_resume(client)
        deadline = asyncio.timeout(0.05)
        with pytest.raises(TimeoutError):
            async with deadline:
                await runner.in_flight_resume()

    async def test_nothing_in_flight(self):
        client = FakeClient({"r1": ["success"]}, {"r1": DONE_STATE})
        runner = _runner(client)
        await runner.run(_req())
        assert await runner.in_flight_resume() == ""


def _chain_client(statuses: dict, states: dict) -> FakeClient:
    """r3 resumes r2, which resumes r1 (two approvals already made)."""
    client = FakeClient(
        {"r1": ["interrupted"], "r2": ["interrupted"], **statuses}, states
    )
    client.run_tags = {
        "r2": ["headless_resume_of:r1"],
        "r3": ["headless_resume_of:r2"],
    }
    client.latest = client.current = "r3"
    return client


class TestReusedRunApprovals:
    """start() reusing a resumed run counts the approvals already made."""

    async def test_reuse_counts_resume_depth(self):
        client = _chain_client(
            {"r3": ["interrupted"]}, {"r3": _interrupt_state("tool")}
        )
        result = await _runner(client).run(_req(idempotency_key="k1", max_approvals=2))
        assert result.stop_reason == StopReason.MAX_APPROVALS_EXCEEDED
        assert result.approvals == 2
        assert client.started == []  # no resume past the limit

    async def test_reuse_under_limit_keeps_approving(self):
        client = _chain_client(
            {"r3": ["interrupted"], "r4": ["success"]},
            {"r3": _interrupt_state("tool"), "r4": DONE_STATE},
        )
        client.next_runs = iter(["r4"])
        result = await _runner(client).run(_req(idempotency_key="k1", max_approvals=3))
        assert result.status == "success"
        assert result.approvals == 3

    async def test_missing_parent_stops_the_walk(self):
        client = _chain_client(
            {"r3": ["interrupted"]}, {"r3": _interrupt_state("tool")}
        )
        get_run = client.get_run

        async def r1_gone(thread_id, run_id):
            if run_id == "r1":
                raise LoopbackError(404, "gone")
            return await get_run(thread_id, run_id)

        client.get_run = r1_gone
        runner = _runner(client)
        await runner.start(_req(idempotency_key="k1"))
        assert runner._reused_approvals == 2  # hops counted, not the lookup


class TestRecoveryKeepalive:
    """Recovery walks heartbeat so a long chain doesn't time the activity out."""

    async def test_resume_depth_beats_before_any_resume_point(self):
        client = _chain_client({"r3": ["success"]}, {"r3": DONE_STATE})
        beats: list = []
        runner = _runner(client, beats=beats)
        await runner.start(_req(idempotency_key="k1"))
        assert beats
        assert all(b == ("", "", 0) for b in beats)

    async def test_follow_resumes_repeats_last_point(self):
        client = _chain_client({"r3": ["success"]}, {"r3": DONE_STATE})
        client.latest = "r3"
        beats: list = []
        await _runner(client, beats=beats).run(
            _req(), resume_from=ResumePoint("t1", "r1", approvals=0)
        )
        assert beats[0] == ("t1", "r1", 0)  # keep-alive before first poll


class TestRecordNewerRun:
    """_record must not overwrite a newer run's status on the thread."""

    async def test_skips_when_newer_run_exists(self):
        client = FakeClient({"r1": ["success"]}, {"r1": DONE_STATE})
        client.latest = "r9"  # e.g. a user resumed the thread meanwhile
        result = await _runner(client).run(_req())
        assert result.status == "success"
        assert client.patched == []

    async def test_records_when_lookup_fails(self):
        client = FakeClient({"r1": ["success"]}, {"r1": DONE_STATE})

        async def broken(thread_id):
            raise LoopbackError(503, "down")

        client.latest_run = broken
        await _runner(client).run(_req())
        assert client.patched
        assert client.patched[-1]["headless_run_id"] == "r1"
