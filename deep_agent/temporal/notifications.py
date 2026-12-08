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
import ssl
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
    error_message: str = "",
    smtp_to: str = "",
    agent_org: str = "",
    agent_name: str = "",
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

    allowed_domains = _env("SMTP_ALLOWED_DOMAINS", "").strip()
    if allowed_domains:
        domain_set = {
            d.strip().lower() for d in allowed_domains.split(",") if d.strip()
        }
        blocked = [
            r for r in recipient_list if r.split("@")[-1].lower() not in domain_set
        ]
        if blocked:
            logger.warning(
                "notification_recipients_blocked",
                workflow_name=workflow_name,
                blocked=blocked,
                allowed_domains=list(domain_set),
            )
            recipient_list = [r for r in recipient_list if r not in blocked]
            if not recipient_list:
                return False

    status_label = {
        "success": "Completed Successfully",
        "completed": "Completed Successfully",
        "failed": "Failed",
        "timed_out": "Timed Out",
        "rejected": "Rejected",
        "started": "Started",
    }.get(status, status.title())

    status_emoji = {
        "success": "✅",
        "completed": "✅",
        "failed": "❌",
        "timed_out": "⏰",
        "rejected": "🚫",
    }.get(status, "ℹ️")

    subject = f"{status_emoji} [Temporal] Workflow {workflow_name} - {status_label}"

    agent_ui_base = _env("AGENT_PUBLIC_BASE_URL", "")

    agent_ui = ""
    if agent_ui_base and thread_id:
        agent_ui = f"{agent_ui_base.rstrip('/')}/chat/{thread_id}"

    text_body = f"Workflow: {workflow_name}\nStatus: {status_label}\n"
    agent_display = f"{agent_org}/{agent_name}" if agent_org else agent_name
    if agent_display:
        text_body += f"Agent: {agent_display}\n"
    if thread_id:
        text_body += f"Thread ID: {thread_id}\n"
    if error_message:
        text_body += f"\nError: {error_message}\n"
    if agent_ui:
        text_body += f"\nView thread: {agent_ui}\n"
    text_body += "\n---\nAI Factory - Temporal Workflow Notifications"

    esc_name = html.escape(workflow_name)
    esc_status = html.escape(status_label)
    esc_thread = html.escape(thread_id)
    esc_error = html.escape(error_message)
    esc_agent = html.escape(f"{agent_org}/{agent_name}" if agent_org else agent_name)

    status_color = {
        "failed": "#d32f2f",
        "timed_out": "#f57c00",
        "rejected": "#d32f2f",
    }.get(status, "#2e7d32")

    html_body = f"""<html><body style="font-family:sans-serif;color:#333;max-width:600px;">
<div style="background:{status_color};color:white;padding:12px 16px;border-radius:8px 8px 0 0;">
<h2 style="margin:0;">{status_emoji} Workflow {esc_status}</h2>
</div>
<div style="border:1px solid #ddd;border-top:none;padding:16px;border-radius:0 0 8px 8px;">
<p style="font-size:18px;font-weight:bold;margin:4px 0;">{esc_name}</p>
<table style="border-collapse:collapse;width:100%;margin:12px 0;">
<tr><td style="padding:6px 12px;color:#666;">Status</td><td style="padding:6px 12px;font-weight:bold;">{esc_status}</td></tr>
{"<tr><td style='padding:6px 12px;color:#666;'>Agent</td><td style='padding:6px 12px;'>" + esc_agent + "</td></tr>" if esc_agent else ""}
{"<tr><td style='padding:6px 12px;color:#666;'>Thread</td><td style='padding:6px 12px;'><code>" + esc_thread + "</code></td></tr>" if thread_id else ""}
</table>
{"<div style='background:#ffebee;border-left:4px solid #d32f2f;padding:12px;margin:12px 0;border-radius:4px;'><strong>Error:</strong> " + esc_error + "</div>" if error_message else ""}
{"<p>&#128172; <a href='" + html.escape(agent_ui) + "' style='color:#1976d2;'>View conversation thread</a></p>" if agent_ui else ""}
</div>
<hr style="border:none;border-top:1px solid #eee;margin:16px 0;"/>
<small style="color:#999;">AI Factory - Temporal Workflow Notifications</small>
</body></html>"""

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = ", ".join(recipient_list)
    msg.attach(MIMEText(text_body, "plain"))
    msg.attach(MIMEText(html_body, "html"))

    try:
        tls_ctx = ssl.create_default_context() if use_tls else None
        with (
            smtplib.SMTP_SSL(host, port, timeout=15, context=tls_ctx)
            if use_tls and port == 465
            else smtplib.SMTP(host, port, timeout=15)
        ) as smtp:
            if use_tls and port != 465:
                smtp.starttls(context=tls_ctx)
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
