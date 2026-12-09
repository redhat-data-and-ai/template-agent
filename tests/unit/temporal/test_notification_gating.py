"""Tests for notification gating logic in activities and workflow."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from deep_agent.temporal.activities import send_notification
from deep_agent.temporal.models import NotificationInput


def _inp(**overrides) -> NotificationInput:
    defaults = {
        "workflow_name": "test-wf",
        "status": "failed",
        "thread_id": "t-1",
        "error_message": "some error",
        "agent_org": "acme",
        "agent_name": "bot",
        "notification_config": {
            "channels": ["email"],
            "on_success": True,
            "on_failure": True,
            "on_timeout": True,
            "email_recipients": "user@test.com",
        },
    }
    defaults.update(overrides)
    return NotificationInput(**defaults)


class TestEmailEnabledGate:
    @pytest.mark.asyncio
    async def test_skips_when_email_not_in_channels(self):
        inp = _inp(notification_config={"channels": [], "on_failure": True})
        with patch(
            "deep_agent.temporal.notifications.send_workflow_notification"
        ) as mock_send:
            await send_notification(inp)
            mock_send.assert_not_called()

    @pytest.mark.asyncio
    async def test_skips_when_channels_missing(self):
        inp = _inp(notification_config={"on_failure": True})
        with patch(
            "deep_agent.temporal.notifications.send_workflow_notification"
        ) as mock_send:
            await send_notification(inp)
            mock_send.assert_not_called()

    @pytest.mark.asyncio
    async def test_skips_when_in_app_only(self):
        inp = _inp(notification_config={"channels": ["in_app"], "on_failure": True})
        with patch(
            "deep_agent.temporal.notifications.send_workflow_notification"
        ) as mock_send:
            await send_notification(inp)
            mock_send.assert_not_called()

    @pytest.mark.asyncio
    async def test_sends_when_email_in_channels(self):
        inp = _inp(
            status="failed",
            notification_config={
                "channels": ["email"],
                "on_failure": True,
                "email_recipients": "user@test.com",
            },
        )
        with patch(
            "deep_agent.temporal.notifications.send_workflow_notification",
            return_value=True,
        ) as mock_send:
            await send_notification(inp)
            mock_send.assert_called_once()


class TestStatusGate:
    @pytest.mark.asyncio
    async def test_skips_success_when_on_success_false(self):
        inp = _inp(
            status="completed",
            notification_config={
                "channels": ["email"],
                "on_success": False,
                "email_recipients": "u@t.com",
            },
        )
        with patch(
            "deep_agent.temporal.notifications.send_workflow_notification"
        ) as mock_send:
            await send_notification(inp)
            mock_send.assert_not_called()

    @pytest.mark.asyncio
    async def test_sends_on_failure_by_default(self):
        inp = _inp(
            status="failed",
            notification_config={
                "channels": ["email"],
                "email_recipients": "u@t.com",
            },
        )
        with patch(
            "deep_agent.temporal.notifications.send_workflow_notification",
            return_value=True,
        ) as mock_send:
            await send_notification(inp)
            mock_send.assert_called_once()

    @pytest.mark.asyncio
    async def test_sends_on_rejected(self):
        inp = _inp(
            status="rejected",
            notification_config={
                "channels": ["email"],
                "on_failure": True,
                "email_recipients": "u@t.com",
            },
        )
        with patch(
            "deep_agent.temporal.notifications.send_workflow_notification",
            return_value=True,
        ) as mock_send:
            await send_notification(inp)
            mock_send.assert_called_once()

    @pytest.mark.asyncio
    async def test_sends_on_timeout(self):
        inp = _inp(
            status="timed_out",
            notification_config={
                "channels": ["email"],
                "on_timeout": True,
                "email_recipients": "u@t.com",
            },
        )
        with patch(
            "deep_agent.temporal.notifications.send_workflow_notification",
            return_value=True,
        ) as mock_send:
            await send_notification(inp)
            mock_send.assert_called_once()

    @pytest.mark.asyncio
    async def test_skips_timeout_when_disabled(self):
        inp = _inp(
            status="timed_out",
            notification_config={
                "channels": ["email"],
                "on_timeout": False,
                "email_recipients": "u@t.com",
            },
        )
        with patch(
            "deep_agent.temporal.notifications.send_workflow_notification"
        ) as mock_send:
            await send_notification(inp)
            mock_send.assert_not_called()


class TestNotificationSendResult:
    @pytest.mark.asyncio
    async def test_raises_on_send_failure(self):
        inp = _inp(
            status="failed",
            notification_config={
                "channels": ["email"],
                "on_failure": True,
                "email_recipients": "u@t.com",
            },
        )
        with patch(
            "deep_agent.temporal.notifications.send_workflow_notification",
            return_value=False,
        ):
            from temporalio.exceptions import ApplicationError

            with pytest.raises(ApplicationError, match="Email notification failed"):
                await send_notification(inp)

    @pytest.mark.asyncio
    async def test_succeeds_on_send_success(self):
        inp = _inp(
            status="failed",
            notification_config={
                "channels": ["email"],
                "on_failure": True,
                "email_recipients": "u@t.com",
            },
        )
        with patch(
            "deep_agent.temporal.notifications.send_workflow_notification",
            return_value=True,
        ):
            await send_notification(inp)
