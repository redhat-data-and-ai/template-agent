"""Temporal configuration — reads from environment variables."""

from __future__ import annotations

import os
import re


def _slugify(value: str) -> str:
    """Convert a string to a DNS-safe slug (lowercase, alphanumeric + hyphens)."""
    slug = re.sub(r"[^a-z0-9-]", "-", value.lower())
    slug = re.sub(r"-+", "-", slug).strip("-")
    return slug


class TemporalConfig:
    """Read Temporal settings from env vars. Worker is disabled when TEMPORAL_HOST is not set."""

    @property
    def agent_name(self) -> str:
        """Agent name from platform deployment metadata."""
        return os.environ.get("DEPLOYED_AGENT_NAME", "local-agent")

    @property
    def agent_org(self) -> str:
        """Agent organization from platform deployment metadata."""
        return os.environ.get("DEPLOYED_AGENT_ORG", "")

    @property
    def agent_env(self) -> str:
        """Agent environment from platform deployment metadata."""
        return os.environ.get("DEPLOYED_AGENT_ENV", "preprod")

    @property
    def host(self) -> str:
        """Temporal Server gRPC endpoint."""
        return os.environ.get("TEMPORAL_HOST", os.environ.get("TEMPORAL_ADDRESS", ""))

    @property
    def namespace(self) -> str:
        """Temporal namespace scoped to this agent.

        Defaults to ``{org}-{agent}`` (e.g. ``aurora-local-agent``).
        Override with ``TEMPORAL_NAMESPACE`` for custom naming.
        """
        explicit = os.environ.get("TEMPORAL_NAMESPACE", "")
        if explicit:
            return explicit
        return f"{self.agent_org}-{self.agent_name}"

    @property
    def task_queue(self) -> str:
        """Task queue the Worker polls. Defaults to {org}--{agent}-tq for isolation.

        Uses '--' between org and agent to avoid collisions when names contain
        hyphens (e.g., aurora/hr-bot → aurora--hr-bot-tq vs aurora-hr/bot →
        aurora-hr--bot-tq).
        """
        explicit = os.environ.get("TEMPORAL_TASK_QUEUE")
        if explicit:
            return explicit
        org = _slugify(self.agent_org)
        name = _slugify(self.agent_name)
        return f"{org}--{name}-tq"

    @property
    def enabled(self) -> bool:
        """True when FEATURE_ENABLE_TEMPORAL_SUPPORT=true and TEMPORAL_HOST is set."""
        flag = os.environ.get("FEATURE_ENABLE_TEMPORAL_SUPPORT", "false").lower() in (
            "true",
            "1",
        )
        return flag and bool(self.host)

    @property
    def sa_username(self) -> str:
        """Service account username for headless invocation."""
        return os.environ.get("AGENT_AUTH_USERNAME", "")

    @property
    def ssl_verify(self) -> bool:
        """Whether to verify SSL certificates on outbound HTTP calls."""
        return os.environ.get("AGENT_SSL_VERIFY", "true").lower() not in ("false", "0")

    @property
    def tls_enabled(self) -> bool:
        """Whether to use TLS for Temporal gRPC. Defaults to False for dev server."""
        return os.environ.get("TEMPORAL_TLS", "false").lower() in ("true", "1")

    @property
    def max_workflows_per_user(self) -> int:
        """Max workflow schedules a single user can create. 0 = unlimited."""
        try:
            value = int(os.environ.get("MAX_WORKFLOWS_PER_USER", "2"))
        except ValueError:
            return 2
        return max(value, 0)

    @property
    def agent_port(self) -> str:
        """Agent HTTP port for direct invocation."""
        return os.environ.get("AGENT_PORT", "5002")

    @property
    def agent_base_url(self) -> str:
        """Agent HTTP base URL for direct invocation (same pod)."""
        return f"http://localhost:{self.agent_port}"


temporal_config = TemporalConfig()
