"""Workflow notification sender — SMTP email for workflow status changes.

Sends email when workflow completes, fails, or times out.
Configured via env vars (SMTP_HOST, SMTP_PORT, SMTP_FROM, SMTP_TO)
or per-workflow notification config in the blueprint.
"""

from __future__ import annotations

import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import structlog

logger = structlog.get_logger()

SMTP_HOST = os.environ.get("SMTP_HOST", "")
SMTP_PORT = int(os.environ.get("SMTP_PORT", "25"))
SMTP_FROM = os.environ.get("SMTP_FROM", "")
SMTP_TO = os.environ.get("SMTP_TO", "")
SMTP_USER = os.environ.get("SMTP_USER", "")
SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD", "")
SMTP_USE_TLS = os.environ.get("SMTP_USE_TLS", "false").lower() in ("true", "1")


def send_workflow_notification(
    workflow_name: str,
    status: str,
    thread_id: str = "",
    run_id: str = "",
    error_message: str = "",
    output_preview: str = "",
    smtp_host: str = "",
    smtp_port: int = 0,
    smtp_from: str = "",
    smtp_to: str = "",
    smtp_user: str = "",
    smtp_password: str = "",
    smtp_use_tls: bool = False,
) -> bool:
    """Send email notification for workflow status change.

    Uses per-workflow config if provided, falls back to env vars.
    Returns True if sent, False if skipped or failed.
    """
    host = smtp_host or SMTP_HOST
    port = smtp_port or SMTP_PORT
    sender = smtp_from or SMTP_FROM
    recipients = smtp_to or SMTP_TO
    user = smtp_user or SMTP_USER
    password = smtp_password or SMTP_PASSWORD
    use_tls = smtp_use_tls or SMTP_USE_TLS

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

    html_body = f"""<html><body style="font-family:sans-serif;color:#333;">
<h2>Workflow {status_label}</h2>
<p><strong>{workflow_name}</strong></p>
<table><tr><td>Status</td><td><strong>{status_label}</strong></td></tr>
{"<tr><td>Thread</td><td><code>" + thread_id + "</code></td></tr>" if thread_id else ""}
{"<tr><td>Run</td><td><code>" + run_id + "</code></td></tr>" if run_id else ""}
</table>
{"<p style='color:red;'>Error: " + error_message + "</p>" if error_message else ""}
{"<pre>" + output_preview[:500] + "</pre>" if output_preview else ""}
<hr/><small>AI Factory - Temporal Workflow Notifications</small>
</body></html>"""

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = ", ".join(recipient_list)
    msg.attach(MIMEText(text_body, "plain"))
    msg.attach(MIMEText(html_body, "html"))

    try:
        smtp: smtplib.SMTP
        if use_tls and port == 465:
            smtp = smtplib.SMTP_SSL(host, port, timeout=15)
        else:
            smtp = smtplib.SMTP(host, port, timeout=15)
            if use_tls:
                smtp.starttls()

        if user and password:
            smtp.login(user, password)

        smtp.sendmail(sender, recipient_list, msg.as_string())
        smtp.quit()

        logger.info(
            "notification_sent",
            workflow_name=workflow_name,
            status=status,
            recipients=recipient_list,
        )
        return True
    except Exception:
        logger.warning(
            "notification_send_failed",
            workflow_name=workflow_name,
            status=status,
            smtp_host=host,
        )
        return False
