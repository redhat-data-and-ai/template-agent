"""Unit tests for bulk workflow operations (pause-all, resume-all, delete-all).

Bulk ops act only on the caller's own schedules and delegate to the
single-workflow functions (pause_workflow, resume_workflow, delete_workflow).
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from deep_agent.temporal.identity.entities import AgentNamespace, Owner
from deep_agent.temporal.tools.workflow_tools import (
    _owned_schedule_ids,
    delete_all_workflows,
    pause_all_workflows,
    resume_all_workflows,
)

ALICE = Owner(sub="alice-sub", preferred_username="alice")
SALES_MEMO = {"agent": "sales-agent", "org": "", "owner": "alice-sub"}


@pytest.fixture(autouse=True)
def sales_agent():
    """Every test runs as ``sales-agent`` (no org)."""
    container = MagicMock()
    container.settings.namespace = AgentNamespace(agent="sales-agent")
    with patch("deep_agent.temporal.tools.workflow_tools.identity", container):
        yield


def sid(name: str, user: str = "alice") -> str:
    return f"sched-:sales-agent:{user}:{name}"


def _make_sched(sched_id: str, created_by: str = "alice", memo=None):
    sched = MagicMock()
    sched.id = sched_id
    sched.memo = AsyncMock(return_value=SALES_MEMO if memo is None else memo)
    sched.schedule.state.note = f"{sched_id} | * * * * * | {created_by}"
    return sched


def _make_client(schedules: list):
    mock_client = AsyncMock()
    mock_iter = AsyncMock()
    mock_iter.__aiter__ = lambda self: self
    mock_iter.__anext__ = AsyncMock(side_effect=[*schedules, StopAsyncIteration])
    mock_client.list_schedules = AsyncMock(return_value=mock_iter)
    return mock_client


class TestOwnedScheduleIds:
    @pytest.mark.asyncio
    async def test_returns_only_callers_sched_prefixed_ids(self):
        mine1 = _make_sched(sid("wf1"), "alice")
        mine2 = _make_sched(sid("wf2"), "alice")
        theirs = _make_sched(sid("wf3", "bob"), "bob")
        no_memo = _make_sched(sid("wf4"), "alice", {})
        other = _make_sched("other-wf", "alice")
        client = _make_client([mine1, theirs, mine2, no_memo, other])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            ids = await _owned_schedule_ids(ALICE)

        assert ids == [sid("wf1"), sid("wf2")]

    @pytest.mark.asyncio
    async def test_skips_other_agents_schedules(self):
        mine = _make_sched(sid("wf1"), "alice")
        other_agent = _make_sched(
            "sched-:hr-agent:alice:wf2", "alice", {"agent": "hr-agent", "org": ""}
        )
        wrong_memo = _make_sched(sid("wf3"), "alice", {"agent": "hr-agent", "org": ""})
        client = _make_client([mine, other_agent, wrong_memo])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            assert await _owned_schedule_ids(ALICE) == [sid("wf1")]

    @pytest.mark.asyncio
    async def test_empty_namespace(self):
        client = _make_client([])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            names = await _owned_schedule_ids(ALICE)

        assert names == []

    @pytest.mark.asyncio
    async def test_reassigned_username_cannot_touch_old_owners_schedules(self):
        """Same username "alice", different ``sub``: the stored owner decides."""
        old = _make_sched(sid("wf1"), "alice", {**SALES_MEMO, "owner": "old-sub"})
        client = _make_client([old])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            assert await _owned_schedule_ids(ALICE) == []

    @pytest.mark.asyncio
    async def test_empty_user_matches_nothing(self):
        legacy = _make_sched("sched-legacy", "")
        client = _make_client([legacy])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            assert await _owned_schedule_ids(Owner(sub="")) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("op", "single"),
        [
            (pause_all_workflows, "pause_workflow"),
            (resume_all_workflows, "resume_workflow"),
            (delete_all_workflows, "delete_workflow"),
        ],
    )
    async def test_bulk_ops_are_scoped_to_caller(self, op, single):
        with (
            patch(
                "deep_agent.temporal.tools.workflow_tools._owned_schedule_ids",
                new_callable=AsyncMock,
                return_value=["sched-wf1"],
            ) as owned,
            patch(
                f"deep_agent.temporal.tools.workflow_tools.{single}",
                new_callable=AsyncMock,
                return_value={"status": "success", "message": "ok"},
            ),
        ):
            await op("alice")

        owned.assert_awaited_once_with("alice")


class TestPauseAll:
    @pytest.mark.asyncio
    async def test_pauses_all_workflows(self):
        with (
            patch(
                "deep_agent.temporal.tools.workflow_tools._owned_schedule_ids",
                new_callable=AsyncMock,
                return_value=["sched-wf1", "sched-wf2"],
            ),
            patch(
                "deep_agent.temporal.tools.workflow_tools.pause_workflow",
                new_callable=AsyncMock,
                return_value={"status": "success", "message": "paused"},
            ) as mock_pause,
        ):
            result = await pause_all_workflows(ALICE)

        assert result["status"] == "success"
        assert result["paused"] == 2
        assert mock_pause.await_count == 2
        mock_pause.assert_any_await("sched-wf1")
        mock_pause.assert_any_await("sched-wf2")

    @pytest.mark.asyncio
    async def test_collects_errors(self):
        with (
            patch(
                "deep_agent.temporal.tools.workflow_tools._owned_schedule_ids",
                new_callable=AsyncMock,
                return_value=["sched-wf1", "sched-wf2"],
            ),
            patch(
                "deep_agent.temporal.tools.workflow_tools.pause_workflow",
                new_callable=AsyncMock,
                side_effect=[
                    {"status": "error", "message": "not found"},
                    {"status": "success", "message": "paused"},
                ],
            ),
        ):
            result = await pause_all_workflows(ALICE)

        assert result["paused"] == 1
        assert len(result["errors"]) == 1

    @pytest.mark.asyncio
    async def test_empty_namespace(self):
        with patch(
            "deep_agent.temporal.tools.workflow_tools._owned_schedule_ids",
            new_callable=AsyncMock,
            return_value=[],
        ):
            result = await pause_all_workflows(ALICE)

        assert result["paused"] == 0

    @pytest.mark.asyncio
    async def test_temporal_connection_failure(self):
        with patch(
            "deep_agent.temporal.tools.workflow_tools._owned_schedule_ids",
            new_callable=AsyncMock,
            side_effect=Exception("connection failed"),
        ):
            result = await pause_all_workflows(ALICE)

        assert result["status"] == "error"


class TestResumeAll:
    @pytest.mark.asyncio
    async def test_resumes_all_workflows(self):
        with (
            patch(
                "deep_agent.temporal.tools.workflow_tools._owned_schedule_ids",
                new_callable=AsyncMock,
                return_value=["sched-wf1", "sched-wf2"],
            ),
            patch(
                "deep_agent.temporal.tools.workflow_tools.resume_workflow",
                new_callable=AsyncMock,
                return_value={"status": "success", "message": "resumed"},
            ) as mock_resume,
        ):
            result = await resume_all_workflows(ALICE)

        assert result["status"] == "success"
        assert result["resumed"] == 2
        assert mock_resume.await_count == 2

    @pytest.mark.asyncio
    async def test_collects_errors(self):
        with (
            patch(
                "deep_agent.temporal.tools.workflow_tools._owned_schedule_ids",
                new_callable=AsyncMock,
                return_value=["sched-wf1", "sched-wf2"],
            ),
            patch(
                "deep_agent.temporal.tools.workflow_tools.resume_workflow",
                new_callable=AsyncMock,
                side_effect=[
                    {"status": "error", "message": "failed"},
                    {"status": "success", "message": "resumed"},
                ],
            ),
        ):
            result = await resume_all_workflows(ALICE)

        assert result["resumed"] == 1
        assert len(result["errors"]) == 1

    @pytest.mark.asyncio
    async def test_temporal_connection_failure(self):
        with patch(
            "deep_agent.temporal.tools.workflow_tools._owned_schedule_ids",
            new_callable=AsyncMock,
            side_effect=Exception("connection failed"),
        ):
            result = await resume_all_workflows(ALICE)

        assert result["status"] == "error"


class TestDeleteAll:
    @pytest.mark.asyncio
    async def test_deletes_all_workflows(self):
        with (
            patch(
                "deep_agent.temporal.tools.workflow_tools._owned_schedule_ids",
                new_callable=AsyncMock,
                return_value=["sched-wf1", "sched-wf2"],
            ),
            patch(
                "deep_agent.temporal.tools.workflow_tools.delete_workflow",
                new_callable=AsyncMock,
                return_value={"status": "success", "message": "deleted"},
            ) as mock_delete,
        ):
            result = await delete_all_workflows(ALICE)

        assert result["status"] == "success"
        assert result["deleted"] == 2
        assert mock_delete.await_count == 2

    @pytest.mark.asyncio
    async def test_failure_first_continues_to_second(self):
        with (
            patch(
                "deep_agent.temporal.tools.workflow_tools._owned_schedule_ids",
                new_callable=AsyncMock,
                return_value=["sched-wf1", "sched-wf2"],
            ),
            patch(
                "deep_agent.temporal.tools.workflow_tools.delete_workflow",
                new_callable=AsyncMock,
                side_effect=[
                    {"status": "error", "message": "not found"},
                    {"status": "success", "message": "deleted"},
                ],
            ) as mock_delete,
        ):
            result = await delete_all_workflows(ALICE)

        assert result["deleted"] == 1
        assert len(result["errors"]) == 1
        assert mock_delete.await_count == 2

    @pytest.mark.asyncio
    async def test_empty_namespace(self):
        with patch(
            "deep_agent.temporal.tools.workflow_tools._owned_schedule_ids",
            new_callable=AsyncMock,
            return_value=[],
        ):
            result = await delete_all_workflows(ALICE)

        assert result["deleted"] == 0

    @pytest.mark.asyncio
    async def test_temporal_connection_failure(self):
        with patch(
            "deep_agent.temporal.tools.workflow_tools._owned_schedule_ids",
            new_callable=AsyncMock,
            side_effect=Exception("connection failed"),
        ):
            result = await delete_all_workflows(ALICE)

        assert result["status"] == "error"
