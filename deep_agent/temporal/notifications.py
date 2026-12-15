"""Workflow notification sender — SMTP email for workflow status changes.

Sends email when workflow completes, fails, or times out.
SMTP host, port and from address come from env vars only
(SMTP_HOST, SMTP_PORT, SMTP_FROM, SMTP_TO).
Internal SMTP relays typically need no auth. For external SMTP,
set SMTP_USER and SMTP_PASSWORD.
The blueprint controls only on_success, on_failure and recipients.
HTML body rendered from a Jinja2 template at templates/notification_email.html.
"""

from __future__ import annotations

import os
import smtplib
import ssl
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import structlog
from jinja2 import Environment, FileSystemLoader

logger = structlog.get_logger()

_TEMPLATE_DIR = Path(__file__).parent / "templates"
_jinja_env = Environment(
    loader=FileSystemLoader(str(_TEMPLATE_DIR)),
    autoescape=True,
)

_STATUS_LABELS = {
    "completed": "Completed Successfully",
    "failed": "Failed",
    "timed_out": "Timed Out",
    "rejected": "Rejected",
    "started": "Started",
}

_STATUS_EMOJIS = {
    "completed": "✅",
    "failed": "❌",
    "timed_out": "⏰",
    "rejected": "🚫",
}

_STATUS_COLORS = {
    "failed": "#d32f2f",
    "timed_out": "#f57c00",
    "rejected": "#d32f2f",
}


def _env(name: str, default: str = "") -> str:
    """Read SMTP setting from env at call time (not import time)."""
    return os.environ.get(name, default)


def _notification_recipients(recipients: str, workflow_name: str) -> list[str]:
    recipient_list = [
        r.strip() for r in recipients.split(",") if r.strip() and "@" in r.strip()
    ]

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
            )
            recipient_list = [r for r in recipient_list if r not in blocked]
    return recipient_list


def _notification_message(
    workflow_name: str,
    status: str,
    thread_id: str,
    error_message: str,
    agent_org: str,
    agent_name: str,
) -> MIMEMultipart:
    status_label = _STATUS_LABELS.get(status, status.title())
    status_emoji = _STATUS_EMOJIS.get(status, "ℹ️")
    status_color = _STATUS_COLORS.get(status, "#2e7d32")
    agent_display = f"{agent_org}/{agent_name}" if agent_org else agent_name

    agent_ui_base = _env("AGENT_PUBLIC_BASE_URL", "").rstrip("/")
    _proxy_suffix = "/api/proxy/agent"
    if agent_ui_base.endswith(_proxy_suffix):
        stripped = agent_ui_base[: -len(_proxy_suffix)]
        if "/" in stripped.split("//", 1)[-1]:
            agent_ui_base = stripped
    agent_ui = ""
    if agent_ui_base and thread_id:
        agent_ui = f"{agent_ui_base}/chat/{thread_id}"

    subject = f"{status_emoji} [Temporal] Workflow {workflow_name} - {status_label}"

    text_body = f"Workflow: {workflow_name}\nStatus: {status_label}\n"
    if agent_display:
        text_body += f"Agent: {agent_display}\n"
    if thread_id:
        text_body += f"Thread ID: {thread_id}\n"
    if error_message:
        text_body += f"\nError: {error_message}\n"
    if agent_ui:
        text_body += f"\nView thread: {agent_ui}\n"
    text_body += "\n---\nAI Factory - Temporal Workflow Notifications"

    template = _jinja_env.get_template("notification_email.html")
    html_body = template.render(
        workflow_name=workflow_name,
        status_label=status_label,
        status_emoji=status_emoji,
        status_color=status_color,
        agent_display=agent_display,
        thread_id=thread_id,
        error_message=error_message,
        agent_ui=agent_ui,
    )

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg.attach(MIMEText(text_body, "plain"))
    msg.attach(MIMEText(html_body, "html"))
    return msg


def _send_smtp(
    host: str,
    port: int,
    use_tls: bool,
    user: str,
    password: str,
    recipient_list: list[str],
    msg: MIMEMultipart,
) -> dict[str, tuple[int, bytes]]:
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
        return smtp.sendmail(msg["From"], recipient_list, msg.as_string())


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

    recipient_list = _notification_recipients(recipients, workflow_name)
    if not recipient_list:
        return False

    if user and password and not use_tls:
        logger.warning("notification_login_without_tls")
        return False

    msg = _notification_message(
        workflow_name, status, thread_id, error_message, agent_org, agent_name
    )
    msg["From"] = sender
    msg["To"] = ", ".join(recipient_list)

    try:
        refused = _send_smtp(host, port, use_tls, user, password, recipient_list, msg)
        if refused:
            logger.warning(
                "notification_partially_refused",
                workflow_name=workflow_name,
            )
            return False

        logger.info(
            "notification_sent",
            workflow_name=workflow_name,
            status=status,
        )
        return True
    except Exception as exc:
        logger.warning(
            "notification_send_failed",
            workflow_name=workflow_name,
            status=status,
            smtp_host=host,
            error_type=type(exc).__name__,
            error=str(exc),
        )
        return False
