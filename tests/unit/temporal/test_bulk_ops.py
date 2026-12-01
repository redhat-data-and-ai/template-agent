"""Unit tests for bulk workflow operations (pause-all, resume-all, delete-all)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from deep_agent.temporal.tools.workflow_tools import (
    delete_all_workflows,
    pause_all_workflows,
    resume_all_workflows,
)


def _make_sched(sched_id: str, paused: bool = False):
    sched = MagicMock()
    sched.id = sched_id
    sched.schedule.state.paused = paused
    return sched


def _make_client_with_updater(schedules: list):
    """Create a mock client whose handle.update() invokes the updater callback."""
    mock_client = AsyncMock()
    mock_iter = AsyncMock()
    mock_iter.__aiter__ = lambda self: self
    mock_iter.__anext__ = AsyncMock(side_effect=[*schedules, StopAsyncIteration])
    mock_client.list_schedules = AsyncMock(return_value=mock_iter)

    handles: dict[str, AsyncMock] = {}

    def get_handle(sid: str) -> AsyncMock:
        if sid not in handles:
            sched_obj = next((s for s in schedules if s.id == sid), None)
            handle = AsyncMock()

            async def do_update(updater_fn):
                inp = MagicMock()
                inp.description.schedule.state.paused = (
                    sched_obj.schedule.state.paused if sched_obj else False
                )
                result = await updater_fn(inp)
                if sched_obj:
                    sched_obj.schedule.state.paused = (
                        inp.description.schedule.state.paused
                    )
                return result

            handle.update = AsyncMock(side_effect=do_update)
            handle.delete = AsyncMock()
            handles[sid] = handle
        return handles[sid]

    mock_client.get_schedule_handle = MagicMock(side_effect=get_handle)
    return mock_client


class TestPauseAll:
    @pytest.mark.asyncio
    async def test_pauses_active_workflows(self):
        s1 = _make_sched("sched-wf1", paused=False)
        s2 = _make_sched("sched-wf2", paused=False)
        client = _make_client_with_updater([s1, s2])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            result = await pause_all_workflows()

        assert result["status"] == "success"
        assert result["paused"] == 2
        assert result["skipped"] == 0
        assert s1.schedule.state.paused is True
        assert s2.schedule.state.paused is True

    @pytest.mark.asyncio
    async def test_skips_already_paused(self):
        s1 = _make_sched("sched-wf1", paused=True)
        s2 = _make_sched("sched-wf2", paused=False)
        client = _make_client_with_updater([s1, s2])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            result = await pause_all_workflows()

        assert result["paused"] == 1
        assert result["skipped"] == 1

    @pytest.mark.asyncio
    async def test_skips_non_sched_prefix(self):
        s1 = _make_sched("other-wf", paused=False)
        client = _make_client_with_updater([s1])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            result = await pause_all_workflows()

        assert result["paused"] == 0

    @pytest.mark.asyncio
    async def test_returns_error_on_temporal_failure(self):
        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            side_effect=Exception("connection failed"),
        ):
            result = await pause_all_workflows()

        assert result["status"] == "error"

    @pytest.mark.asyncio
    async def test_continues_on_individual_failure(self):
        s1 = _make_sched("sched-wf1", paused=False)
        s2 = _make_sched("sched-wf2", paused=False)
        client = _make_client_with_updater([s1, s2])
        # Make first handle fail
        failing_handle = AsyncMock()
        failing_handle.update = AsyncMock(side_effect=Exception("update failed"))
        ok_handle = client.get_schedule_handle("sched-wf2")
        client.get_schedule_handle = MagicMock(side_effect=[failing_handle, ok_handle])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            result = await pause_all_workflows()

        assert result["paused"] == 1
        assert len(result["errors"]) == 1


class TestResumeAll:
    @pytest.mark.asyncio
    async def test_resumes_paused_workflows(self):
        s1 = _make_sched("sched-wf1", paused=True)
        s2 = _make_sched("sched-wf2", paused=True)
        client = _make_client_with_updater([s1, s2])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            result = await resume_all_workflows()

        assert result["status"] == "success"
        assert result["resumed"] == 2
        assert result["skipped"] == 0
        assert s1.schedule.state.paused is False
        assert s2.schedule.state.paused is False

    @pytest.mark.asyncio
    async def test_skips_already_active(self):
        s1 = _make_sched("sched-wf1", paused=False)
        s2 = _make_sched("sched-wf2", paused=True)
        client = _make_client_with_updater([s1, s2])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            result = await resume_all_workflows()

        assert result["resumed"] == 1
        assert result["skipped"] == 1

    @pytest.mark.asyncio
    async def test_returns_error_on_temporal_failure(self):
        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            side_effect=Exception("connection failed"),
        ):
            result = await resume_all_workflows()

        assert result["status"] == "error"


class TestDeleteAll:
    @pytest.mark.asyncio
    async def test_deletes_all_sched_workflows(self):
        s1 = _make_sched("sched-wf1")
        s2 = _make_sched("sched-wf2")
        s3 = _make_sched("other-wf")
        client = _make_client_with_updater([s1, s2, s3])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            result = await delete_all_workflows()

        assert result["status"] == "success"
        assert result["deleted"] == 2

    @pytest.mark.asyncio
    async def test_empty_namespace(self):
        client = _make_client_with_updater([])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            result = await delete_all_workflows()

        assert result["deleted"] == 0

    @pytest.mark.asyncio
    async def test_partial_failure_continues(self):
        """Failure on first delete must not prevent second from succeeding."""
        s1 = _make_sched("sched-wf1")
        s2 = _make_sched("sched-wf2")
        client = _make_client_with_updater([s1, s2])

        fail_handle = AsyncMock()
        fail_handle.delete = AsyncMock(side_effect=Exception("not found"))
        ok_handle = AsyncMock()
        ok_handle.delete = AsyncMock()
        client.get_schedule_handle = MagicMock(side_effect=[fail_handle, ok_handle])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            result = await delete_all_workflows()

        assert result["deleted"] == 1
        assert len(result["errors"]) == 1
        ok_handle.delete.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_returns_error_on_temporal_failure(self):
        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            side_effect=Exception("connection failed"),
        ):
            result = await delete_all_workflows()

        assert result["status"] == "error"
