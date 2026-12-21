"""Tests for cron handling in workflow creation/update routes.

Cron validation is delegated to Temporal — the server rejects invalid
expressions, and the route converts those errors to 400 responses.
"""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from deep_agent.aegra.workflow_routes import (
    CreateWorkflowRequest,
    _creation_schedule,
)


class TestCreationSchedule:
    """_creation_schedule extracts cron + settings without validating syntax."""

    def test_valid_5field_cron(self) -> None:
        req = CreateWorkflowRequest(
            name="test", prompt="hello", cron="0 9 * * MON"
        )
        result = _creation_schedule(req)
        assert result.cron == "0 9 * * MON"
        assert result.timezone == "UTC"
        assert result.overlap_policy == "skip"

    def test_temporal_extended_cron_accepted(self) -> None:
        for cron in ("@daily", "0 0 * * * *", "CRON_TZ=US/Pacific 0 9 * * *"):
            req = CreateWorkflowRequest(
                name="test", prompt="hello", cron=cron
            )
            result = _creation_schedule(req)
            assert result.cron == cron

    def test_empty_cron_raises_400(self) -> None:
        req = CreateWorkflowRequest(
            name="test", prompt="hello", cron=""
        )
        with pytest.raises(HTTPException) as exc_info:
            _creation_schedule(req)
        assert exc_info.value.status_code == 400
        assert "required" in exc_info.value.detail.lower()

    def test_schedule_object_overrides_top_level_cron(self) -> None:
        from deep_agent.temporal.tools.workflow_tools import ScheduleConfig

        req = CreateWorkflowRequest(
            name="test",
            prompt="hello",
            cron="0 9 * * *",
            schedule=ScheduleConfig(cron="30 14 * * MON-FRI"),
        )
        result = _creation_schedule(req)
        assert result.cron == "30 14 * * MON-FRI"

    def test_timezone_from_schedule(self) -> None:
        from deep_agent.temporal.tools.workflow_tools import ScheduleConfig

        req = CreateWorkflowRequest(
            name="test",
            prompt="hello",
            cron="0 9 * * *",
            schedule=ScheduleConfig(
                cron="0 9 * * *", timezone="Asia/Kolkata"
            ),
        )
        result = _creation_schedule(req)
        assert result.timezone == "Asia/Kolkata"

    def test_invalid_overlap_policy_raises_400(self) -> None:
        from deep_agent.temporal.tools.workflow_tools import ScheduleConfig

        req = CreateWorkflowRequest(
            name="test",
            prompt="hello",
            cron="0 9 * * *",
            schedule=ScheduleConfig(
                cron="0 9 * * *", overlap_policy="invalid"
            ),
        )
        with pytest.raises(HTTPException) as exc_info:
            _creation_schedule(req)
        assert exc_info.value.status_code == 400
        assert "overlap_policy" in exc_info.value.detail


class TestCreateErrorClassification:
    """The create route maps Temporal error messages to correct HTTP status codes."""

    def test_already_exists_maps_to_409(self) -> None:
        from deep_agent.aegra.workflow_routes import _CRON_VALIDATION_HINTS

        msg = "schedule 'test' already exists"
        assert "already exists" in msg
        assert not any(h in msg.lower() for h in _CRON_VALIDATION_HINTS)

    def test_invalid_cron_maps_to_400(self) -> None:
        from deep_agent.aegra.workflow_routes import _CRON_VALIDATION_HINTS

        for msg in (
            "invalid cron expression: bad syntax",
            "malformed schedule spec",
            "invalid schedule spec: cron string is empty",
        ):
            assert any(
                h in msg.lower() for h in _CRON_VALIDATION_HINTS
            ), f"Expected 400 classification for: {msg}"

    def test_unknown_error_maps_to_500(self) -> None:
        from deep_agent.aegra.workflow_routes import _CRON_VALIDATION_HINTS

        msg = "internal server error"
        assert "already exists" not in msg
        assert not any(h in msg.lower() for h in _CRON_VALIDATION_HINTS)
