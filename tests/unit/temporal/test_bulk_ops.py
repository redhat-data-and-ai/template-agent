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


def _make_client(schedules: list):
    mock_client = AsyncMock()
    mock_iter = AsyncMock()
    mock_iter.__aiter__ = lambda self: self
    mock_iter.__anext__ = AsyncMock(side_effect=[*schedules, StopAsyncIteration])
    mock_client.list_schedules = AsyncMock(return_value=mock_iter)
    mock_handle = AsyncMock()
    mock_handle.update = AsyncMock()
    mock_handle.delete = AsyncMock()
    mock_client.get_schedule_handle = MagicMock(return_value=mock_handle)
    return mock_client, mock_handle


class TestPauseAll:
    @pytest.mark.asyncio
    async def test_pauses_active_workflows(self):
        s1 = _make_sched("sched-wf1", paused=False)
        s2 = _make_sched("sched-wf2", paused=False)
        client, handle = _make_client([s1, s2])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            result = await pause_all_workflows()

        assert result["status"] == "success"
        assert result["paused"] == 2
        assert len(result["errors"]) == 0

    @pytest.mark.asyncio
    async def test_skips_already_paused(self):
        s1 = _make_sched("sched-wf1", paused=True)
        s2 = _make_sched("sched-wf2", paused=False)
        client, handle = _make_client([s1, s2])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            result = await pause_all_workflows()

        assert result["paused"] == 1

    @pytest.mark.asyncio
    async def test_skips_non_sched_prefix(self):
        s1 = _make_sched("other-wf", paused=False)
        client, handle = _make_client([s1])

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


class TestResumeAll:
    @pytest.mark.asyncio
    async def test_resumes_paused_workflows(self):
        s1 = _make_sched("sched-wf1", paused=True)
        s2 = _make_sched("sched-wf2", paused=True)
        client, handle = _make_client([s1, s2])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            result = await resume_all_workflows()

        assert result["status"] == "success"
        assert result["resumed"] == 2

    @pytest.mark.asyncio
    async def test_skips_already_active(self):
        s1 = _make_sched("sched-wf1", paused=False)
        s2 = _make_sched("sched-wf2", paused=True)
        client, handle = _make_client([s1, s2])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            result = await resume_all_workflows()

        assert result["resumed"] == 1


class TestDeleteAll:
    @pytest.mark.asyncio
    async def test_deletes_all_sched_workflows(self):
        s1 = _make_sched("sched-wf1")
        s2 = _make_sched("sched-wf2")
        s3 = _make_sched("other-wf")
        client, handle = _make_client([s1, s2, s3])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            result = await delete_all_workflows()

        assert result["status"] == "success"
        assert result["deleted"] == 2

    @pytest.mark.asyncio
    async def test_empty_namespace(self):
        client, handle = _make_client([])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            result = await delete_all_workflows()

        assert result["deleted"] == 0

    @pytest.mark.asyncio
    async def test_partial_failure(self):
        s1 = _make_sched("sched-wf1")
        s2 = _make_sched("sched-wf2")
        client, _ = _make_client([s1, s2])

        mock_handle_ok = AsyncMock()
        mock_handle_ok.delete = AsyncMock()
        mock_handle_fail = AsyncMock()
        mock_handle_fail.delete = AsyncMock(side_effect=Exception("not found"))

        client.get_schedule_handle = MagicMock(
            side_effect=[mock_handle_ok, mock_handle_fail]
        )

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            result = await delete_all_workflows()

        assert result["deleted"] == 1
        assert len(result["errors"]) == 1

    @pytest.mark.asyncio
    async def test_returns_error_on_temporal_failure(self):
        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            side_effect=Exception("connection failed"),
        ):
            result = await delete_all_workflows()

        assert result["status"] == "error"
