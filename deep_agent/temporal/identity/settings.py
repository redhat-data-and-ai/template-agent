"""Identity settings, taken from the template's settings and SSO config."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from deep_agent.temporal.identity.constants import DEFAULT_AGENT_NAME, SSO_TOKEN_PATH
from deep_agent.temporal.identity.entities import AgentNamespace


@dataclass(frozen=True)
class IdentitySettings:
    """Resolved identity settings."""

    sso_token_url: str
    sso_client_id: str
    sso_client_secret: str
    vault_path: Path
    vault_token: str
    encryption_key: str
    encryption_key_previous: str
    namespace: AgentNamespace
    agent_port: int

    @classmethod
    def load(cls) -> IdentitySettings:
        """Read from ``deep_agent.src.settings`` and ``auth.py`` (same SSO realm)."""
        from deep_agent.aegra import auth
        from deep_agent.src.settings import settings as app

        issuer = auth.SSO_ISSUER_URL.rstrip("/")
        return cls(
            sso_token_url=f"{issuer}{SSO_TOKEN_PATH}" if issuer else "",
            sso_client_id=auth.SSO_CLIENT_ID,
            sso_client_secret=auth.SSO_CLIENT_SECRET,
            vault_path=Path(app.SCHEDULE_VAULT_PATH),
            vault_token=app.SCHEDULE_VAULT_TOKEN or "",
            encryption_key=(app.SA_CREDENTIAL_ENCRYPTION_KEY or "").strip(),
            encryption_key_previous=(
                app.SA_CREDENTIAL_ENCRYPTION_KEY_PREVIOUS or ""
            ).strip(),
            namespace=AgentNamespace(
                agent=app.DEPLOYED_AGENT_NAME or DEFAULT_AGENT_NAME,
                org=app.DEPLOYED_AGENT_ORG.strip(),
            ),
            agent_port=app.AGENT_PORT,
        )
