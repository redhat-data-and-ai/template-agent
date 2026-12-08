"""Workflow notification sender — SMTP email for workflow status changes.

Sends email when workflow completes, fails, or times out.
SMTP host, port and from address come from env vars only
(SMTP_HOST, SMTP_PORT, SMTP_FROM, SMTP_TO).
Internal SMTP relays typically need no auth. For external SMTP,
set SMTP_USER and SMTP_PASSWORD.
The blueprint controls only on_success, on_failure and recipients.
"""

from __future__ import annotations

import html
import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import structlog

logger = structlog.get_logger()


def _env(name: str, default: str = "") -> str:
    """Read SMTP setting from env at call time (not import time)."""
    return os.environ.get(name, default)


def send_workflow_notification(
    workflow_name: str,
    status: str,
    thread_id: str = "",
    run_id: str = "",
    error_message: str = "",
    output_preview: str = "",
    smtp_to: str = "",
) -> bool:
    """Send email notification for workflow status change.

    SMTP config comes from env vars only (security: blueprint cannot
    control outbound host/port). Recipients can be overridden per-workflow.
    Returns True if sent, False if skipped or failed.
    """
    try:
        host = _env("SMTP_HOST")
        port = int(_env("SMTP_PORT", "25"))
        sender = _env("SMTP_FROM")
        recipients = smtp_to or _env("SMTP_TO")
        user = _env("SMTP_USER")
        password = _env("SMTP_PASSWORD")
        use_tls = _env("SMTP_USE_TLS").lower() in ("true", "1")
    except (ValueError, TypeError) as exc:
        logger.warning("notification_config_error", error=str(exc))
        return False

    if not host or not sender or not recipients:
        logger.info(
            "notification_skipped",
            reason="SMTP not configured",
            workflow_name=workflow_name,
        )
        return False

    recipient_list = [r.strip() for r in recipients.split(",") if r.strip()]
    if not recipient_list:
        return False

    status_label = {
        "success": "Completed Successfully",
        "completed": "Completed Successfully",
        "failed": "Failed",
        "timed_out": "Timed Out",
        "started": "Started",
    }.get(status, status.title())

    subject = f"[Temporal] Workflow {workflow_name} - {status_label}"

    text_body = f"Workflow: {workflow_name}\nStatus: {status_label}\n"
    if thread_id:
        text_body += f"Thread ID: {thread_id}\n"
    if run_id:
        text_body += f"Run ID: {run_id}\n"
    if error_message:
        text_body += f"\nError: {error_message}\n"
    if output_preview:
        text_body += f"\nOutput:\n{output_preview[:500]}\n"
    text_body += "\n---\nAI Factory - Temporal Workflow Notifications"

    esc_name = html.escape(workflow_name)
    esc_status = html.escape(status_label)
    esc_thread = html.escape(thread_id)
    esc_run = html.escape(run_id)
    esc_error = html.escape(error_message)
    esc_output = html.escape(output_preview[:500])

    html_body = f"""<html><body style="font-family:sans-serif;color:#333;">
<h2>Workflow {esc_status}</h2>
<p><strong>{esc_name}</strong></p>
<table><tr><td>Status</td><td><strong>{esc_status}</strong></td></tr>
{"<tr><td>Thread</td><td><code>" + esc_thread + "</code></td></tr>" if thread_id else ""}
{"<tr><td>Run</td><td><code>" + esc_run + "</code></td></tr>" if run_id else ""}
</table>
{"<p style='color:red;'>Error: " + esc_error + "</p>" if error_message else ""}
{"<pre>" + esc_output + "</pre>" if output_preview else ""}
<hr/><small>AI Factory - Temporal Workflow Notifications</small>
</body></html>"""

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = ", ".join(recipient_list)
    msg.attach(MIMEText(text_body, "plain"))
    msg.attach(MIMEText(html_body, "html"))

    try:
        with (
            smtplib.SMTP_SSL(host, port, timeout=15)
            if use_tls and port == 465
            else smtplib.SMTP(host, port, timeout=15)
        ) as smtp:
            if use_tls and port != 465:
                smtp.starttls()
            if user and password:
                smtp.login(user, password)
            refused = smtp.sendmail(sender, recipient_list, msg.as_string())

        if refused:
            logger.warning(
                "notification_partially_refused",
                workflow_name=workflow_name,
                refused=list(refused.keys()),
            )

        logger.info(
            "notification_sent",
            workflow_name=workflow_name,
            status=status,
            recipients=recipient_list,
        )
        return True
    except Exception as exc:
        logger.warning(
            "notification_send_failed",
            workflow_name=workflow_name,
            status=status,
            smtp_host=host,
            error=str(exc),
        )
        return False
