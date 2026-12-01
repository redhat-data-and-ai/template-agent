"""Unit tests for bulk workflow operations (pause-all, resume-all, delete-all).

Bulk ops delegate to the single-workflow functions (pause_workflow,
resume_workflow, delete_workflow) — no duplicated Temporal logic.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from deep_agent.temporal.tools.workflow_tools import (
    _list_schedule_ids,
    delete_all_workflows,
    pause_all_workflows,
    resume_all_workflows,
)


def _make_sched(sched_id: str):
    sched = MagicMock()
    sched.id = sched_id
    return sched


def _make_client(schedules: list):
    mock_client = AsyncMock()
    mock_iter = AsyncMock()
    mock_iter.__aiter__ = lambda self: self
    mock_iter.__anext__ = AsyncMock(side_effect=[*schedules, StopAsyncIteration])
    mock_client.list_schedules = AsyncMock(return_value=mock_iter)
    return mock_client


class TestListScheduleIds:
    @pytest.mark.asyncio
    async def test_returns_sched_prefixed_ids(self):
        s1 = _make_sched("sched-wf1")
        s2 = _make_sched("sched-wf2")
        s3 = _make_sched("other-wf")
        client = _make_client([s1, s2, s3])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            ids = await _list_schedule_ids()

        assert ids == ["sched-wf1", "sched-wf2"]

    @pytest.mark.asyncio
    async def test_empty_namespace(self):
        client = _make_client([])

        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            names = await _list_schedule_ids()

        assert names == []


class TestPauseAll:
    @pytest.mark.asyncio
    async def test_pauses_all_workflows(self):
        with (
            patch(
                "deep_agent.temporal.tools.workflow_tools._list_schedule_ids",
                new_callable=AsyncMock,
                return_value=["sched-wf1", "sched-wf2"],
            ),
            patch(
                "deep_agent.temporal.tools.workflow_tools.pause_workflow",
                new_callable=AsyncMock,
                return_value={"status": "success", "message": "paused"},
            ) as mock_pause,
        ):
            result = await pause_all_workflows()

        assert result["status"] == "success"
        assert result["paused"] == 2
        assert mock_pause.await_count == 2
        mock_pause.assert_any_await("sched-wf1")
        mock_pause.assert_any_await("sched-wf2")

    @pytest.mark.asyncio
    async def test_collects_errors(self):
        with (
            patch(
                "deep_agent.temporal.tools.workflow_tools._list_schedule_ids",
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
            result = await pause_all_workflows()

        assert result["paused"] == 1
        assert len(result["errors"]) == 1

    @pytest.mark.asyncio
    async def test_empty_namespace(self):
        with patch(
            "deep_agent.temporal.tools.workflow_tools._list_schedule_ids",
            new_callable=AsyncMock,
            return_value=[],
        ):
            result = await pause_all_workflows()

        assert result["paused"] == 0

    @pytest.mark.asyncio
    async def test_temporal_connection_failure(self):
        with patch(
            "deep_agent.temporal.tools.workflow_tools._list_schedule_ids",
            new_callable=AsyncMock,
            side_effect=Exception("connection failed"),
        ):
            result = await pause_all_workflows()

        assert result["status"] == "error"


class TestResumeAll:
    @pytest.mark.asyncio
    async def test_resumes_all_workflows(self):
        with (
            patch(
                "deep_agent.temporal.tools.workflow_tools._list_schedule_ids",
                new_callable=AsyncMock,
                return_value=["sched-wf1", "sched-wf2"],
            ),
            patch(
                "deep_agent.temporal.tools.workflow_tools.resume_workflow",
                new_callable=AsyncMock,
                return_value={"status": "success", "message": "resumed"},
            ) as mock_resume,
        ):
            result = await resume_all_workflows()

        assert result["status"] == "success"
        assert result["resumed"] == 2
        assert mock_resume.await_count == 2

    @pytest.mark.asyncio
    async def test_collects_errors(self):
        with (
            patch(
                "deep_agent.temporal.tools.workflow_tools._list_schedule_ids",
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
            result = await resume_all_workflows()

        assert result["resumed"] == 1
        assert len(result["errors"]) == 1

    @pytest.mark.asyncio
    async def test_temporal_connection_failure(self):
        with patch(
            "deep_agent.temporal.tools.workflow_tools._list_schedule_ids",
            new_callable=AsyncMock,
            side_effect=Exception("connection failed"),
        ):
            result = await resume_all_workflows()

        assert result["status"] == "error"


class TestDeleteAll:
    @pytest.mark.asyncio
    async def test_deletes_all_workflows(self):
        with (
            patch(
                "deep_agent.temporal.tools.workflow_tools._list_schedule_ids",
                new_callable=AsyncMock,
                return_value=["sched-wf1", "sched-wf2"],
            ),
            patch(
                "deep_agent.temporal.tools.workflow_tools.delete_workflow",
                new_callable=AsyncMock,
                return_value={"status": "success", "message": "deleted"},
            ) as mock_delete,
        ):
            result = await delete_all_workflows()

        assert result["status"] == "success"
        assert result["deleted"] == 2
        assert mock_delete.await_count == 2

    @pytest.mark.asyncio
    async def test_failure_first_continues_to_second(self):
        with (
            patch(
                "deep_agent.temporal.tools.workflow_tools._list_schedule_ids",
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
            result = await delete_all_workflows()

        assert result["deleted"] == 1
        assert len(result["errors"]) == 1
        assert mock_delete.await_count == 2

    @pytest.mark.asyncio
    async def test_empty_namespace(self):
        with patch(
            "deep_agent.temporal.tools.workflow_tools._list_schedule_ids",
            new_callable=AsyncMock,
            return_value=[],
        ):
            result = await delete_all_workflows()

        assert result["deleted"] == 0

    @pytest.mark.asyncio
    async def test_temporal_connection_failure(self):
        with patch(
            "deep_agent.temporal.tools.workflow_tools._list_schedule_ids",
            new_callable=AsyncMock,
            side_effect=Exception("connection failed"),
        ):
            result = await delete_all_workflows()

        assert result["status"] == "error"
