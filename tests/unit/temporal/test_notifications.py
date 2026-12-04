"""Tests for the Temporal notification sender."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from deep_agent.temporal.notifications import send_workflow_notification

_SMTP_ENV = {
    "SMTP_HOST": "smtp.example.com",
    "SMTP_PORT": "25",
    "SMTP_FROM": "from@example.com",
    "SMTP_TO": "to@example.com",
}


class TestSendWorkflowNotification:
    """Tests for send_workflow_notification."""

    def test_skip_when_smtp_not_configured(self) -> None:
        """Skip silently when SMTP_HOST is not set."""
        result = send_workflow_notification(workflow_name="test", status="success")
        assert result is False

    def test_skip_when_no_recipients(self) -> None:
        """Skip when recipients is empty."""
        env = {**_SMTP_ENV, "SMTP_TO": ""}
        with patch.dict("os.environ", env, clear=False):
            result = send_workflow_notification(
                workflow_name="test", status="success", smtp_to=""
            )
        assert result is False

    @patch("deep_agent.temporal.notifications.smtplib.SMTP")
    def test_send_success(self, mock_smtp_cls: MagicMock) -> None:
        """Send email successfully."""
        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp_cls.return_value = mock_smtp

        with patch.dict("os.environ", _SMTP_ENV, clear=False):
            result = send_workflow_notification(
                workflow_name="weekly-report", status="success"
            )
        assert result is True
        mock_smtp.sendmail.assert_called_once()

    @patch("deep_agent.temporal.notifications.smtplib.SMTP")
    def test_send_with_error_message(self, mock_smtp_cls: MagicMock) -> None:
        """Include error message in email body."""
        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp_cls.return_value = mock_smtp

        with patch.dict("os.environ", _SMTP_ENV, clear=False):
            result = send_workflow_notification(
                workflow_name="failing-job",
                status="failed",
                error_message="Connection refused",
            )
        assert result is True
        args = mock_smtp.sendmail.call_args[0]
        assert "Connection refused" in args[2]

    @patch("deep_agent.temporal.notifications.smtplib.SMTP_SSL")
    def test_ssl_on_port_465(self, mock_ssl_cls: MagicMock) -> None:
        """Use SMTP_SSL for port 465 with TLS."""
        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_ssl_cls.return_value = mock_smtp

        env = {**_SMTP_ENV, "SMTP_PORT": "465", "SMTP_USE_TLS": "true"}
        with patch.dict("os.environ", env, clear=False):
            result = send_workflow_notification(workflow_name="test", status="success")
        assert result is True
        mock_ssl_cls.assert_called_once_with("smtp.example.com", 465, timeout=15)

    @patch("deep_agent.temporal.notifications.smtplib.SMTP")
    def test_smtp_failure_returns_false(self, mock_smtp_cls: MagicMock) -> None:
        """Return False on SMTP failure, never raise."""
        mock_smtp_cls.side_effect = ConnectionRefusedError("Connection refused")

        with patch.dict("os.environ", _SMTP_ENV, clear=False):
            result = send_workflow_notification(workflow_name="test", status="success")
        assert result is False

    @patch("deep_agent.temporal.notifications.smtplib.SMTP")
    def test_multiple_recipients(self, mock_smtp_cls: MagicMock) -> None:
        """Send to multiple comma-separated recipients."""
        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp_cls.return_value = mock_smtp

        with patch.dict("os.environ", _SMTP_ENV, clear=False):
            send_workflow_notification(
                workflow_name="test",
                status="success",
                smtp_to="a@example.com, b@example.com",
            )
        args = mock_smtp.sendmail.call_args[0]
        assert args[1] == ["a@example.com", "b@example.com"]

    @patch("deep_agent.temporal.notifications.smtplib.SMTP")
    def test_html_escape(self, mock_smtp_cls: MagicMock) -> None:
        """Verify HTML injection is prevented."""
        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp_cls.return_value = mock_smtp

        with patch.dict("os.environ", _SMTP_ENV, clear=False):
            send_workflow_notification(
                workflow_name='<script>alert("xss")</script>',
                status="failed",
                error_message='<img src=x onerror="alert(1)">',
            )
        args = mock_smtp.sendmail.call_args[0]
        body = args[2]
        # HTML part should have escaped tags
        assert "&lt;script&gt;" in body
        # HTML part should NOT have raw script tags (check after the HTML boundary)
        html_start = body.find("text/html")
        html_part = body[html_start:] if html_start > 0 else ""
        assert "<script>" not in html_part

    def test_no_smtp_host_skips(self) -> None:
        """Return False when SMTP_HOST is not configured."""
        result = send_workflow_notification(workflow_name="test", status="success")
        assert result is False

    @patch("deep_agent.temporal.notifications.smtplib.SMTP")
    def test_output_preview_in_body(self, mock_smtp_cls: MagicMock) -> None:
        """Output preview appears in the email body."""
        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp_cls.return_value = mock_smtp

        with patch.dict("os.environ", _SMTP_ENV, clear=False):
            send_workflow_notification(
                workflow_name="test",
                status="success",
                output_preview="Here is the analysis result",
            )
        args = mock_smtp.sendmail.call_args[0]
        assert "Here is the analysis result" in args[2]

    @patch("deep_agent.temporal.notifications.smtplib.SMTP")
    def test_starttls_on_port_587(self, mock_smtp_cls: MagicMock) -> None:
        """Use STARTTLS for non-465 TLS ports."""
        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp_cls.return_value = mock_smtp

        env = {**_SMTP_ENV, "SMTP_PORT": "587", "SMTP_USE_TLS": "true"}
        with patch.dict("os.environ", env, clear=False):
            result = send_workflow_notification(workflow_name="test", status="success")
        assert result is True
        mock_smtp.starttls.assert_called_once()

    @patch("deep_agent.temporal.notifications.smtplib.SMTP")
    def test_login_with_credentials(self, mock_smtp_cls: MagicMock) -> None:
        """Login is called when SMTP_USER and SMTP_PASSWORD are set."""
        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp_cls.return_value = mock_smtp

        env = {**_SMTP_ENV, "SMTP_USER": "user@example.com", "SMTP_PASSWORD": "pass123"}
        with patch.dict("os.environ", env, clear=False):
            send_workflow_notification(workflow_name="test", status="success")
        mock_smtp.login.assert_called_once_with("user@example.com", "pass123")

    def test_empty_recipients_after_split(self) -> None:
        """Skip when recipients string is only commas/spaces."""
        env = {**_SMTP_ENV, "SMTP_TO": " , , "}
        with patch.dict("os.environ", env, clear=False):
            result = send_workflow_notification(workflow_name="test", status="success")
        assert result is False

    @patch("deep_agent.temporal.notifications.smtplib.SMTP")
    def test_thread_id_and_run_id_in_body(self, mock_smtp_cls: MagicMock) -> None:
        """Thread ID and Run ID appear in the email body."""
        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp_cls.return_value = mock_smtp

        with patch.dict("os.environ", _SMTP_ENV, clear=False):
            send_workflow_notification(
                workflow_name="test",
                status="success",
                thread_id="thread-abc",
                run_id="run-123",
            )
        args = mock_smtp.sendmail.call_args[0]
        body = args[2]
        assert "thread-abc" in body
        assert "run-123" in body


class TestSendNotificationActivity:
    """Test the send_notification Temporal activity."""

    async def test_calls_notification_in_thread(self) -> None:
        """Activity calls send_workflow_notification via asyncio.to_thread."""
        from deep_agent.temporal.activities import send_notification
        from deep_agent.temporal.models import NotificationInput

        mock_send = MagicMock(return_value=True)
        with (
            patch("deep_agent.temporal.activities.activity"),
            patch(
                "deep_agent.temporal.notifications.send_workflow_notification",
                mock_send,
            ),
        ):
            inp = NotificationInput(
                workflow_name="test",
                status="success",
                thread_id="t1",
                run_id="r1",
                notification_config={"email": {"recipients": "a@b.com"}},
            )
            await send_notification(inp)
            mock_send.assert_called_once()
            assert mock_send.call_args[1]["smtp_to"] == "a@b.com"

    async def test_empty_config(self) -> None:
        """Activity handles None notification_config."""
        from deep_agent.temporal.activities import send_notification
        from deep_agent.temporal.models import NotificationInput

        mock_send = MagicMock(return_value=False)
        with (
            patch("deep_agent.temporal.activities.activity"),
            patch(
                "deep_agent.temporal.notifications.send_workflow_notification",
                mock_send,
            ),
        ):
            inp = NotificationInput(workflow_name="test", status="failed")
            await send_notification(inp)
            mock_send.assert_called_once()

    def test_config_error_returns_false(self) -> None:
        """Return False when SMTP_PORT is not a valid int."""
        env = {"SMTP_HOST": "h", "SMTP_FROM": "f", "SMTP_TO": "t", "SMTP_PORT": "abc"}
        with patch.dict("os.environ", env, clear=False):
            result = send_workflow_notification(workflow_name="test", status="success")
        assert result is False
