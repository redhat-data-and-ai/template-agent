"""Unit tests for blueprint schema validation in workflow_routes.py."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException

from deep_agent.aegra.workflow_routes import (
    CreateWorkflowRequest,
    NotificationConfig,
    ScheduleConfig,
    create_workflow,
)


class TestCreateWorkflowValidation:
    def _make_request(self):
        from unittest.mock import MagicMock

        request = MagicMock()
        request.headers = {"authorization": "Bearer token"}
        return request

    @pytest.mark.asyncio
    async def test_rejects_empty_cron(self):
        request = self._make_request()
        req = CreateWorkflowRequest(name="test", prompt="hello", cron="")

        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
            patch("deep_agent.aegra.workflow_routes.temporal_config") as cfg,
            patch(
                "deep_agent.aegra.workflow_routes.memory_user_id",
                new_callable=AsyncMock,
                return_value="test-user",
            ),
            pytest.raises(HTTPException) as exc,
        ):
            cfg.enabled = True
            cfg.max_workflows_per_user = 0
            await create_workflow(request, req)

        assert exc.value.status_code == 400
        assert "cron" in exc.value.detail.lower()

    @pytest.mark.asyncio
    async def test_accepts_cron_from_schedule(self):
        request = self._make_request()
        req = CreateWorkflowRequest(
            name="test",
            prompt="hello",
            cron="",
            schedule=ScheduleConfig(cron="0 9 * * MON"),
        )

        mock_create = AsyncMock(return_value={"status": "success", "id": "sched-test"})

        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
            patch("deep_agent.aegra.workflow_routes.temporal_config") as cfg,
            patch(
                "deep_agent.aegra.workflow_routes.memory_user_id",
                new_callable=AsyncMock,
                return_value="test-user",
            ),
            patch(
                "deep_agent.aegra.workflow_routes._create_wf",
                mock_create,
            ),
        ):
            cfg.enabled = True
            cfg.max_workflows_per_user = 0
            result = await create_workflow(request, req)

        assert result["status"] == "success"
        mock_create.assert_awaited_once()
        assert mock_create.call_args[0][2] == "0 9 * * MON"

    @pytest.mark.asyncio
    async def test_rejects_invalid_overlap_policy(self):
        request = self._make_request()
        req = CreateWorkflowRequest(
            name="test",
            prompt="hello",
            cron="0 9 * * *",
            schedule=ScheduleConfig(cron="0 9 * * *", overlap_policy="invalid"),
        )

        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
            patch("deep_agent.aegra.workflow_routes.temporal_config") as cfg,
            patch(
                "deep_agent.aegra.workflow_routes.memory_user_id",
                new_callable=AsyncMock,
                return_value="test-user",
            ),
            pytest.raises(HTTPException) as exc,
        ):
            cfg.enabled = True
            cfg.max_workflows_per_user = 0
            await create_workflow(request, req)

        assert exc.value.status_code == 400
        assert "overlap_policy" in exc.value.detail

    @pytest.mark.asyncio
    async def test_passes_all_fields_to_create(self):
        request = self._make_request()
        req = CreateWorkflowRequest(
            name="full-test",
            prompt="hello",
            description="A test workflow",
            cron="0 9 * * MON",
            schedule=ScheduleConfig(
                cron="0 9 * * MON",
                timezone="America/New_York",
                overlap_policy="cancel",
            ),
            notification=NotificationConfig(
                on_failure=True,
                channels=["email"],
                email_recipients="team@test.com",
            ),
            timeout_minutes=60,
            retries=5,
        )

        captured_kwargs: dict = {}

        async def capture_create(*args, **kwargs):
            captured_kwargs.update(kwargs)
            return {"status": "success", "id": "sched-full-test"}

        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
            patch("deep_agent.aegra.workflow_routes.temporal_config") as cfg,
            patch(
                "deep_agent.aegra.workflow_routes.memory_user_id",
                new_callable=AsyncMock,
                return_value="test-user",
            ),
            patch(
                "deep_agent.aegra.workflow_routes._create_wf",
                side_effect=capture_create,
            ),
        ):
            cfg.enabled = True
            cfg.max_workflows_per_user = 0
            await create_workflow(request, req)

        assert captured_kwargs["description"] == "A test workflow"
        assert captured_kwargs["timezone"] == "America/New_York"
        assert captured_kwargs["overlap_policy"] == "cancel"
        assert captured_kwargs["notification"]["on_failure"] is True
        assert captured_kwargs["notification"]["channels"] == ["email"]


class TestScheduleConfig:
    def test_defaults(self):
        config = ScheduleConfig(cron="0 9 * * *")
        assert config.timezone == "UTC"
        assert config.overlap_policy == "skip"
        assert config.paused is False


class TestNotificationConfig:
    def test_defaults(self):
        config = NotificationConfig()
        assert config.on_success is False
        assert config.on_failure is True
        assert config.on_timeout is True
        assert config.channels == []
        assert config.email_recipients == ""
        assert config.slack_webhook == ""
