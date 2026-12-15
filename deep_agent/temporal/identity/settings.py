"""Identity settings, taken from the template's settings and SSO config."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from deep_agent.src.ldap.prompt_config import ROLE_HIERARCHY
from deep_agent.temporal.identity.constants import (
    DEFAULT_AGENT_NAME,
    LOCAL_VAULT_DEFAULT_PATH,
    SSO_TOKEN_URL_ENV,
    VAULT_BACKEND_HASHICORP,
    VAULT_BACKEND_LOCAL,
)
from deep_agent.temporal.identity.entities import AgentNamespace, RolePolicy
from deep_agent.temporal.identity.hashicorp_vault import VaultConfig


@dataclass(frozen=True)
class IdentitySettings:
    """Resolved identity settings."""

    sso_issuer_url: str
    sso_client_id: str
    sso_client_secret: str = field(repr=False)
    vault_path: Path
    vault_token: str = field(repr=False)
    encryption_key: str = field(repr=False)
    encryption_key_previous: str = field(repr=False)
    namespace: AgentNamespace
    agent_port: int
    sso_token_url: str = ""  # optional override; empty → OIDC discovery
    vault_backend: str = VAULT_BACKEND_LOCAL
    vault_config: VaultConfig | None = None

    @classmethod
    def load(cls) -> IdentitySettings:
        """Read from ``deep_agent.src.settings`` and ``auth.py`` (same SSO realm)."""
        from deep_agent.aegra import auth
        from deep_agent.src.settings import settings as app

        namespace = AgentNamespace(
            agent=app.DEPLOYED_AGENT_NAME.strip() or DEFAULT_AGENT_NAME,
            org=app.DEPLOYED_AGENT_ORG,
        )
        backend = app.SCHEDULE_VAULT_BACKEND.strip().lower()
        if backend not in (VAULT_BACKEND_LOCAL, VAULT_BACKEND_HASHICORP):
            raise ValueError(
                f"SCHEDULE_VAULT_BACKEND must be '{VAULT_BACKEND_LOCAL}' or "
                f"'{VAULT_BACKEND_HASHICORP}', got {backend!r}"
            )
        if backend == VAULT_BACKEND_HASHICORP and not app.DEPLOYED_AGENT_NAME.strip():
            # Without it every agent falls back to the same default name and
            # they would all read each other's service accounts.
            raise ValueError(
                "DEPLOYED_AGENT_NAME must be set when SCHEDULE_VAULT_BACKEND="
                f"{VAULT_BACKEND_HASHICORP}, so service accounts are isolated per agent"
            )
        return cls(
            sso_issuer_url=auth.SSO_ISSUER_URL,
            sso_token_url=os.environ.get(SSO_TOKEN_URL_ENV, "").strip(),
            sso_client_id=auth.SSO_CLIENT_ID,
            sso_client_secret=auth.SSO_CLIENT_SECRET,
            vault_path=Path(
                app.SCHEDULE_VAULT_PATH.strip() or LOCAL_VAULT_DEFAULT_PATH
            ),
            vault_token=app.SCHEDULE_VAULT_TOKEN or "",
            encryption_key=(app.SA_CREDENTIAL_ENCRYPTION_KEY or "").strip(),
            encryption_key_previous=(
                app.SA_CREDENTIAL_ENCRYPTION_KEY_PREVIOUS or ""
            ).strip(),
            namespace=namespace,
            agent_port=app.AGENT_PORT,
            vault_backend=backend,
            vault_config=(
                vault_config(app, namespace)
                if backend == VAULT_BACKEND_HASHICORP
                else None
            ),
        )


def vault_config(app: Any, namespace: AgentNamespace) -> VaultConfig:
    """Build the HashiCorp Vault config from the app's ``SCHEDULE_VAULT_*`` values.

    ``SCHEDULE_VAULT_PATH`` and ``SCHEDULE_VAULT_TOKEN`` are shared with the
    local backend: here they are the path inside the KV mount and the AppRole
    secret_id (or a static token).
    """
    return VaultConfig(
        addr=app.SCHEDULE_VAULT_ADDR.strip(),
        mount=app.SCHEDULE_VAULT_KV_MOUNT.strip().strip("/"),
        prefix=_vault_prefix(app, namespace),
        token=(app.SCHEDULE_VAULT_TOKEN or "").strip(),
        k8s_role=app.SCHEDULE_VAULT_K8S_ROLE.strip(),
        k8s_auth_mount=app.SCHEDULE_VAULT_K8S_AUTH_MOUNT.strip().strip("/"),
        approle_role_id=app.SCHEDULE_VAULT_ROLE_ID.strip(),
        approle_mount=app.SCHEDULE_VAULT_APPROLE_MOUNT.strip().strip("/"),
        namespace=app.SCHEDULE_VAULT_NAMESPACE.strip(),
        tls_verify=app.SCHEDULE_VAULT_TLS_VERIFY,
    )


def _vault_prefix(app: Any, namespace: AgentNamespace) -> str:
    """``<SCHEDULE_VAULT_PATH>/<org|_>/<agent>``, else ``<org|_>/<agent>/sa``.

    The org and agent are always part of the prefix, so service accounts are
    isolated per org, agent and owner (the owner's ``sub`` is the next path
    segment) even when several agents share one ``SCHEDULE_VAULT_PATH``.

    Raises:
        ValueError: ``SCHEDULE_VAULT_PATH`` still looks like a local folder
            (left over from the local backend), so nothing is written to an
            unintended Vault path.
    """
    path = app.SCHEDULE_VAULT_PATH.strip()
    if path.startswith(("/", ".", "~")):
        raise ValueError(
            f"SCHEDULE_VAULT_PATH={path!r} looks like a local folder; with "
            "SCHEDULE_VAULT_BACKEND=hashicorp it must be the path inside the KV "
            "mount, e.g. 'team/sa'"
        )
    scope = "/".join(namespace.storage_parts)
    base = path.strip("/")
    return f"{base}/{scope}" if base else f"{scope}/sa"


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
    """Developer roles from settings, validated once."""
    from deep_agent.src.settings import settings as app

    developers = parse_roles(app.SCHEDULE_DEVELOPER_ROLES, "SCHEDULE_DEVELOPER_ROLES")
    return RolePolicy(developer_roles=developers)
