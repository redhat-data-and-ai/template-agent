"""Tests for the Temporal notification sender."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from deep_agent.temporal.notifications import send_workflow_notification


class TestSendWorkflowNotification:
    """Tests for send_workflow_notification."""

    def test_skip_when_smtp_not_configured(self) -> None:
        """Skip silently when SMTP_HOST is not set."""
        result = send_workflow_notification(workflow_name="test", status="success")
        assert result is False

    def test_skip_when_no_recipients(self) -> None:
        """Skip when recipients is empty."""
        result = send_workflow_notification(
            workflow_name="test",
            status="success",
            smtp_host="smtp.example.com",
            smtp_from="from@example.com",
            smtp_to="",
        )
        assert result is False

    @patch("deep_agent.temporal.notifications.smtplib.SMTP")
    def test_send_success(self, mock_smtp_cls: MagicMock) -> None:
        """Send email successfully."""
        mock_smtp = MagicMock()
        mock_smtp_cls.return_value = mock_smtp

        result = send_workflow_notification(
            workflow_name="weekly-report",
            status="success",
            smtp_host="smtp.example.com",
            smtp_port=25,
            smtp_from="from@example.com",
            smtp_to="to@example.com",
        )
        assert result is True
        mock_smtp.sendmail.assert_called_once()
        mock_smtp.quit.assert_called_once()

    @patch("deep_agent.temporal.notifications.smtplib.SMTP")
    def test_send_with_error_message(self, mock_smtp_cls: MagicMock) -> None:
        """Include error message in email body."""
        mock_smtp = MagicMock()
        mock_smtp_cls.return_value = mock_smtp

        result = send_workflow_notification(
            workflow_name="failing-job",
            status="failed",
            error_message="Connection refused",
            smtp_host="smtp.example.com",
            smtp_from="from@example.com",
            smtp_to="to@example.com",
        )
        assert result is True
        args = mock_smtp.sendmail.call_args[0]
        assert "Connection refused" in args[2]

    @patch("deep_agent.temporal.notifications.smtplib.SMTP_SSL")
    def test_ssl_on_port_465(self, mock_ssl_cls: MagicMock) -> None:
        """Use SMTP_SSL for port 465 with TLS."""
        mock_smtp = MagicMock()
        mock_ssl_cls.return_value = mock_smtp

        result = send_workflow_notification(
            workflow_name="test",
            status="success",
            smtp_host="smtp.gmail.com",
            smtp_port=465,
            smtp_from="from@gmail.com",
            smtp_to="to@gmail.com",
            smtp_use_tls=True,
        )
        assert result is True
        mock_ssl_cls.assert_called_once_with("smtp.gmail.com", 465, timeout=15)

    @patch("deep_agent.temporal.notifications.smtplib.SMTP")
    def test_smtp_failure_returns_false(self, mock_smtp_cls: MagicMock) -> None:
        """Return False on SMTP failure, never raise."""
        mock_smtp_cls.side_effect = ConnectionRefusedError("Connection refused")

        result = send_workflow_notification(
            workflow_name="test",
            status="success",
            smtp_host="bad-host",
            smtp_from="from@example.com",
            smtp_to="to@example.com",
        )
        assert result is False

    @patch("deep_agent.temporal.notifications.smtplib.SMTP")
    def test_multiple_recipients(self, mock_smtp_cls: MagicMock) -> None:
        """Send to multiple comma-separated recipients."""
        mock_smtp = MagicMock()
        mock_smtp_cls.return_value = mock_smtp

        send_workflow_notification(
            workflow_name="test",
            status="success",
            smtp_host="smtp.example.com",
            smtp_from="from@example.com",
            smtp_to="a@example.com, b@example.com",
        )
        args = mock_smtp.sendmail.call_args[0]
        assert args[1] == ["a@example.com", "b@example.com"]
