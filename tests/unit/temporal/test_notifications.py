"""Unit tests for workflow email notifications."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from deep_agent.temporal.notifications import send_workflow_notification


@pytest.fixture(autouse=True)
def _smtp_env(monkeypatch):
    """Set required SMTP env vars for every test."""
    monkeypatch.setenv("SMTP_HOST", "smtp.test.com")
    monkeypatch.setenv("SMTP_PORT", "25")
    monkeypatch.setenv("SMTP_FROM", "noreply@test.com")
    monkeypatch.setenv("SMTP_USE_TLS", "false")


class TestSendNotification:
    def test_sends_email_on_success(self, monkeypatch):
        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp.sendmail = MagicMock(return_value={})

        with patch(
            "deep_agent.temporal.notifications.smtplib.SMTP", return_value=mock_smtp
        ):
            result = send_workflow_notification(
                workflow_name="test-wf",
                status="completed",
                thread_id="t-123",
                smtp_to="user@test.com",
            )

        assert result is True
        mock_smtp.sendmail.assert_called_once()
        args = mock_smtp.sendmail.call_args
        assert args[0][0] == "noreply@test.com"
        assert args[0][1] == ["user@test.com"]
        assert "Completed Successfully" in args[0][2]

    def test_sends_email_on_failure_with_error(self):
        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp.sendmail = MagicMock(return_value={})

        with patch(
            "deep_agent.temporal.notifications.smtplib.SMTP", return_value=mock_smtp
        ):
            result = send_workflow_notification(
                workflow_name="test-wf",
                status="failed",
                error_message="Activity failed: timeout",
                smtp_to="user@test.com",
            )

        assert result is True
        body = mock_smtp.sendmail.call_args[0][2]
        assert "Failed" in body
        assert "Activity failed: timeout" in body

    def test_sends_email_on_timeout(self):
        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp.sendmail = MagicMock(return_value={})

        with patch(
            "deep_agent.temporal.notifications.smtplib.SMTP", return_value=mock_smtp
        ):
            result = send_workflow_notification(
                workflow_name="test-wf",
                status="timed_out",
                smtp_to="user@test.com",
            )

        assert result is True
        body = mock_smtp.sendmail.call_args[0][2]
        assert "Timed Out" in body

    def test_skips_when_smtp_not_configured(self, monkeypatch):
        monkeypatch.delenv("SMTP_HOST")
        result = send_workflow_notification(
            workflow_name="test-wf", status="completed", smtp_to="user@test.com"
        )
        assert result is False

    def test_skips_when_no_recipients(self):
        result = send_workflow_notification(
            workflow_name="test-wf", status="completed", smtp_to=""
        )
        assert result is False

    def test_skips_when_no_sender(self, monkeypatch):
        monkeypatch.delenv("SMTP_FROM")
        result = send_workflow_notification(
            workflow_name="test-wf", status="completed", smtp_to="user@test.com"
        )
        assert result is False

    def test_smtp_failure_returns_false(self):
        with patch(
            "deep_agent.temporal.notifications.smtplib.SMTP",
            side_effect=ConnectionRefusedError("refused"),
        ):
            result = send_workflow_notification(
                workflow_name="test-wf", status="completed", smtp_to="user@test.com"
            )
        assert result is False

    def test_multiple_recipients(self):
        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp.sendmail = MagicMock(return_value={})

        with patch(
            "deep_agent.temporal.notifications.smtplib.SMTP", return_value=mock_smtp
        ):
            result = send_workflow_notification(
                workflow_name="test-wf",
                status="completed",
                smtp_to="a@test.com, b@test.com, c@test.com",
            )

        assert result is True
        recipients = mock_smtp.sendmail.call_args[0][1]
        assert recipients == ["a@test.com", "b@test.com", "c@test.com"]

    def test_html_escapes_user_input(self):
        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp.sendmail = MagicMock(return_value={})

        with patch(
            "deep_agent.temporal.notifications.smtplib.SMTP", return_value=mock_smtp
        ):
            send_workflow_notification(
                workflow_name='<script>alert("xss")</script>',
                status="failed",
                error_message='<img src=x onerror="alert(1)">',
                smtp_to="user@test.com",
            )

        raw = mock_smtp.sendmail.call_args[0][2]
        from email import message_from_string

        msg = message_from_string(raw)
        html_part = None
        for part in msg.walk():
            if part.get_content_type() == "text/html":
                html_part = part.get_payload(decode=True).decode()
                break
        assert html_part is not None
        assert "<script>" not in html_part
        assert "&lt;script&gt;" in html_part

    def test_includes_agent_info(self):
        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp.sendmail = MagicMock(return_value={})

        with patch(
            "deep_agent.temporal.notifications.smtplib.SMTP", return_value=mock_smtp
        ):
            send_workflow_notification(
                workflow_name="daily-report",
                status="completed",
                agent_org="acme",
                agent_name="bot",
                smtp_to="user@test.com",
            )

        body = mock_smtp.sendmail.call_args[0][2]
        assert "acme/bot" in body

    def test_tls_starttls(self, monkeypatch):
        monkeypatch.setenv("SMTP_USE_TLS", "true")
        monkeypatch.setenv("SMTP_PORT", "587")

        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp.sendmail = MagicMock(return_value={})

        with patch(
            "deep_agent.temporal.notifications.smtplib.SMTP", return_value=mock_smtp
        ):
            result = send_workflow_notification(
                workflow_name="test-wf", status="completed", smtp_to="user@test.com"
            )

        assert result is True
        mock_smtp.starttls.assert_called_once()

    def test_smtp_auth_when_credentials_set(self, monkeypatch):
        monkeypatch.setenv("SMTP_USER", "smtpuser")
        monkeypatch.setenv("SMTP_PASSWORD", "smtppass")
        monkeypatch.setenv("SMTP_USE_TLS", "true")

        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp.sendmail = MagicMock(return_value={})

        with patch(
            "deep_agent.temporal.notifications.smtplib.SMTP", return_value=mock_smtp
        ):
            send_workflow_notification(
                workflow_name="test-wf", status="completed", smtp_to="user@test.com"
            )

        mock_smtp.login.assert_called_once_with("smtpuser", "smtppass")

    def test_smtp_login_refused_without_tls(self, monkeypatch):
        monkeypatch.setenv("SMTP_USER", "smtpuser")
        monkeypatch.setenv("SMTP_PASSWORD", "smtppass")
        monkeypatch.setenv("SMTP_USE_TLS", "false")

        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)

        with patch(
            "deep_agent.temporal.notifications.smtplib.SMTP", return_value=mock_smtp
        ):
            result = send_workflow_notification(
                workflow_name="test-wf", status="completed", smtp_to="user@test.com"
            )
        assert result is False
        mock_smtp.login.assert_not_called()
        mock_smtp.sendmail.assert_not_called()

    def test_invalid_port_returns_false(self, monkeypatch):
        monkeypatch.setenv("SMTP_PORT", "not-a-number")
        result = send_workflow_notification(
            workflow_name="test-wf", status="completed", smtp_to="user@test.com"
        )
        assert result is False

    def test_subject_contains_status(self):
        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp.sendmail = MagicMock(return_value={})

        with patch(
            "deep_agent.temporal.notifications.smtplib.SMTP", return_value=mock_smtp
        ):
            send_workflow_notification(
                workflow_name="test-wf", status="failed", smtp_to="user@test.com"
            )

        raw = mock_smtp.sendmail.call_args[0][2]
        assert "Failed" in raw
        assert "test-wf" in raw

    def test_uses_env_smtp_to_as_fallback(self, monkeypatch):
        monkeypatch.setenv("SMTP_TO", "default@test.com")

        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp.sendmail = MagicMock(return_value={})

        with patch(
            "deep_agent.temporal.notifications.smtplib.SMTP", return_value=mock_smtp
        ):
            result = send_workflow_notification(
                workflow_name="test-wf", status="completed", smtp_to=""
            )

        assert result is True
        recipients = mock_smtp.sendmail.call_args[0][1]
        assert recipients == ["default@test.com"]

    def test_domain_allowlist_blocks_external(self, monkeypatch):
        monkeypatch.setenv("SMTP_ALLOWED_DOMAINS", "acme.com,ibm.com")

        result = send_workflow_notification(
            workflow_name="test-wf",
            status="completed",
            smtp_to="attacker@evil.com",
        )
        assert result is False

    def test_domain_allowlist_allows_internal(self, monkeypatch):
        monkeypatch.setenv("SMTP_ALLOWED_DOMAINS", "acme.com")

        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp.sendmail = MagicMock(return_value={})

        with patch(
            "deep_agent.temporal.notifications.smtplib.SMTP", return_value=mock_smtp
        ):
            result = send_workflow_notification(
                workflow_name="test-wf",
                status="completed",
                smtp_to="user@acme.com",
            )

        assert result is True
        recipients = mock_smtp.sendmail.call_args[0][1]
        assert recipients == ["user@acme.com"]

    def test_domain_allowlist_filters_mixed(self, monkeypatch):
        monkeypatch.setenv("SMTP_ALLOWED_DOMAINS", "acme.com")

        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp.sendmail = MagicMock(return_value={})

        with patch(
            "deep_agent.temporal.notifications.smtplib.SMTP", return_value=mock_smtp
        ):
            result = send_workflow_notification(
                workflow_name="test-wf",
                status="completed",
                smtp_to="good@acme.com, bad@evil.com",
            )

        assert result is True
        recipients = mock_smtp.sendmail.call_args[0][1]
        assert recipients == ["good@acme.com"]

    def test_partial_refusal_returns_false(self):
        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp.sendmail = MagicMock(return_value={"bad@test.com": (550, "rejected")})

        with patch(
            "deep_agent.temporal.notifications.smtplib.SMTP", return_value=mock_smtp
        ):
            result = send_workflow_notification(
                workflow_name="test-wf",
                status="completed",
                smtp_to="good@test.com, bad@test.com",
            )

        assert result is False


class TestEmailThreadLink:
    """Thread link in notification email strips proxy path."""

    @staticmethod
    def _parse_mime_parts(raw: str) -> tuple[str, str]:
        """Return (plain_text, html) bodies from a raw MIME message."""
        import email

        msg = email.message_from_string(raw)
        plain = html = ""
        for part in msg.walk():
            ct = part.get_content_type()
            payload = part.get_payload(decode=True)
            if payload is None:
                continue
            decoded = payload.decode()
            if ct == "text/plain":
                plain = decoded
            elif ct == "text/html":
                html = decoded
        return plain, html

    def _send_and_get_parts(self, monkeypatch, base_url):
        monkeypatch.setenv("AGENT_PUBLIC_BASE_URL", base_url)
        mock_smtp = MagicMock()
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)
        mock_smtp.sendmail = MagicMock(return_value={})

        with patch(
            "deep_agent.temporal.notifications.smtplib.SMTP", return_value=mock_smtp
        ):
            send_workflow_notification(
                workflow_name="wf",
                status="completed",
                smtp_to="user@test.com",
                thread_id="abc-123",
            )
        raw = mock_smtp.sendmail.call_args[0][2]
        return self._parse_mime_parts(raw)

    def test_strips_proxy_suffix(self, monkeypatch):
        plain, html = self._send_and_get_parts(
            monkeypatch,
            "https://app.example.com/preprod/org/agent/api/proxy/agent",
        )
        expected = "https://app.example.com/preprod/org/agent/chat/abc-123"
        assert f"View thread: {expected}\n" in plain
        assert f'href="{expected}"' in html
        assert "/api/proxy/agent/chat/" not in plain
        assert "/api/proxy/agent/chat/" not in html

    def test_no_strip_when_clean_url(self, monkeypatch):
        plain, html = self._send_and_get_parts(
            monkeypatch, "https://app.example.com/preprod/org/agent"
        )
        expected = "https://app.example.com/preprod/org/agent/chat/abc-123"
        assert f"View thread: {expected}\n" in plain
        assert f'href="{expected}"' in html

    def test_localhost_url(self, monkeypatch):
        plain, html = self._send_and_get_parts(monkeypatch, "http://localhost:8080")
        expected = "http://localhost:8080/chat/abc-123"
        assert f"View thread: {expected}\n" in plain
        assert f'href="{expected}"' in html

    def test_trailing_slash_stripped(self, monkeypatch):
        plain, html = self._send_and_get_parts(
            monkeypatch,
            "https://app.example.com/preprod/org/agent/api/proxy/agent/",
        )
        expected = "https://app.example.com/preprod/org/agent/chat/abc-123"
        assert f"View thread: {expected}\n" in plain
        assert f'href="{expected}"' in html
