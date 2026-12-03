"""Identity settings, taken from the template's settings and SSO config."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from deep_agent.src.ldap.prompt_config import ROLE_HIERARCHY
from deep_agent.temporal.identity.constants import DEFAULT_AGENT_NAME, SSO_TOKEN_PATH
from deep_agent.temporal.identity.entities import AgentNamespace, RolePolicy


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


def parse_roles(raw: str, setting: str) -> frozenset[str]:
    """Comma-separated role names → set. Raises ``ValueError`` on unknown names."""
    roles = frozenset(r.strip().lower() for r in raw.split(",") if r.strip())
    if not roles:
        raise ValueError(f"{setting} must list at least one role")
    unknown = roles - set(ROLE_HIERARCHY)
    if unknown:
        raise ValueError(
            f"{setting} has unknown role(s) {sorted(unknown)}; "
            f"valid roles: {sorted(ROLE_HIERARCHY)}"
        )
    return roles


@lru_cache(maxsize=1)
def role_policy() -> RolePolicy:
    """Developer and admin roles from settings, validated once."""
    from deep_agent.src.settings import settings as app

    developers = parse_roles(app.SCHEDULE_DEVELOPER_ROLES, "SCHEDULE_DEVELOPER_ROLES")
    admins = parse_roles(app.SCHEDULE_ADMIN_ROLES, "SCHEDULE_ADMIN_ROLES")
    if not admins <= developers:
        raise ValueError(
            "SCHEDULE_ADMIN_ROLES must be a subset of SCHEDULE_DEVELOPER_ROLES "
            f"(not developers: {sorted(admins - developers)})"
        )
    return RolePolicy(developer_roles=developers, admin_roles=admins)
