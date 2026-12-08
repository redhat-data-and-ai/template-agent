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
    schedule_id: str = "",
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

    action_text = {
        "failed": (
            "Recommended actions:\n"
            "1. Check the agent logs for the thread ID above\n"
            "2. Review the error message for root cause\n"
            "3. If SA credentials expired, rotate them in the Workflows UI\n"
            "4. If the schedule was auto-paused, resume it after fixing the issue"
        ),
        "timed_out": (
            "Recommended actions:\n"
            "1. Increase timeout_minutes in the workflow settings\n"
            "2. Check if the agent is stuck on an MCP tool that needs browser login\n"
            "3. Review the thread in the UI for the last agent response"
        ),
        "rejected": (
            "The workflow was rejected during an approval gate.\n"
            "Review the rejection reason and re-submit if appropriate."
        ),
    }.get(status, "")

    subject = f"{status_emoji} [Temporal] Workflow {workflow_name} - {status_label}"

    temporal_ui = _env("TEMPORAL_WEB_URL", "")
    agent_ui = _env("AGENT_UI_URL", "")

    text_body = f"Workflow: {workflow_name}\nStatus: {status_label}\n"
    if schedule_id:
        text_body += f"Schedule: {schedule_id}\n"
    if agent_org and agent_name:
        text_body += f"Agent: {agent_org}/{agent_name}\n"
    if thread_id:
        text_body += f"Thread ID: {thread_id}\n"
    if run_id:
        text_body += f"Run ID: {run_id}\n"
    if error_message:
        text_body += f"\nError: {error_message}\n"
    if output_preview:
        text_body += f"\nOutput:\n{output_preview[:500]}\n"
    if action_text:
        text_body += f"\n{action_text}\n"
    if temporal_ui:
        text_body += f"\nTemporal UI: {temporal_ui}\n"
    if agent_ui:
        text_body += f"Agent UI: {agent_ui}\n"
    text_body += "\n---\nAI Factory - Temporal Workflow Notifications"

    esc_name = html.escape(workflow_name)
    esc_status = html.escape(status_label)
    esc_thread = html.escape(thread_id)
    esc_run = html.escape(run_id)
    esc_error = html.escape(error_message)
    esc_output = html.escape(output_preview[:500])
    esc_schedule = html.escape(schedule_id)
    esc_agent = html.escape(f"{agent_org}/{agent_name}" if agent_org else agent_name)
    esc_action = html.escape(action_text).replace("\n", "<br/>")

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
{"<tr><td style='padding:6px 12px;color:#666;'>Schedule</td><td style='padding:6px 12px;'><code>" + esc_schedule + "</code></td></tr>" if schedule_id else ""}
{"<tr><td style='padding:6px 12px;color:#666;'>Thread</td><td style='padding:6px 12px;'><code>" + esc_thread + "</code></td></tr>" if thread_id else ""}
{"<tr><td style='padding:6px 12px;color:#666;'>Run</td><td style='padding:6px 12px;'><code>" + esc_run + "</code></td></tr>" if run_id else ""}
</table>
{"<div style='background:#ffebee;border-left:4px solid #d32f2f;padding:12px;margin:12px 0;border-radius:4px;'><strong>Error:</strong> " + esc_error + "</div>" if error_message else ""}
{"<div style='background:#f5f5f5;padding:12px;margin:12px 0;border-radius:4px;'><strong>Output:</strong><pre style='margin:8px 0;white-space:pre-wrap;'>" + esc_output + "</pre></div>" if output_preview else ""}
{"<div style='background:#fff3e0;border-left:4px solid #f57c00;padding:12px;margin:12px 0;border-radius:4px;'><strong>What to do:</strong><br/>" + esc_action + "</div>" if action_text else ""}
{"<p><a href='" + html.escape(temporal_ui) + "'>View in Temporal UI</a></p>" if temporal_ui else ""}
{"<p><a href='" + html.escape(agent_ui) + "'>View in Agent UI</a></p>" if agent_ui else ""}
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
