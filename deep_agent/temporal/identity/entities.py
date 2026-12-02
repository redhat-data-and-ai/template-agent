"""Identity entities. Secret fields use ``repr=False`` so they never get logged."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from deep_agent.temporal.identity.constants import (
    DEVELOPER_ROLES,
    SCHEDULE_ADMIN_ROLES,
)


@dataclass(frozen=True)
class AgentNamespace:
    """The agent this pod serves. ``org`` is optional."""

    agent: str
    org: str = ""

    @property
    def path_parts(self) -> tuple[str, ...]:
        """``(org, agent)``, or ``(agent,)`` when there is no org."""
        return (self.org, self.agent) if self.org else (self.agent,)


@dataclass(frozen=True)
class Owner:
    """The user who created a schedule. Built from a validated JWT only."""

    sub: str
    email: str = ""
    preferred_username: str = ""
    name: str = ""

    @classmethod
    def from_claims(cls, claims: dict[str, Any]) -> Owner:
        """Build from validated JWT claims."""
        return cls(
            sub=str(claims["sub"]),
            email=str(claims.get("email", "")),
            preferred_username=str(claims.get("preferred_username", "")),
            name=str(claims.get("name", "")),
        )

    def as_claims(self) -> dict[str, str]:
        """Claims-shaped dict, for auth.py helpers."""
        return asdict(self)

    @property
    def vault_user(self) -> str:
        """This user's vault folder name."""
        return self.preferred_username

    @property
    def ldap_uid(self) -> str:
        """ID used for LDAP role lookup."""
        return self.preferred_username or self.sub

    @property
    def email_local_part(self) -> str:
        """``jdoe`` for ``jdoe@example.com``. Used as a thread label."""
        return self.email.split("@", 1)[0] if self.email else self.ldap_uid


@dataclass(frozen=True)
class SACredentials:
    """Plaintext SA login. Exists only in memory, inside the broker."""

    username: str
    password: str = field(repr=False)

    @classmethod
    def from_json(cls, raw: str) -> SACredentials:
        """Parse ``{"username": ..., "password": ...}``."""
        data = json.loads(raw)
        return cls(username=data["username"], password=data["password"])

    def to_json(self) -> str:
        """Serialize for encryption."""
        return json.dumps({"username": self.username, "password": self.password})


@dataclass(frozen=True)
class TokenBundle:
    """SA tokens issued by the broker."""

    access_token: str = field(repr=False)
    refresh_token: str = field(repr=False)
    expires_at: float
    refresh_expires_at: float = 0.0

    @classmethod
    def from_sso_response(cls, data: dict[str, Any], default_ttl: int) -> TokenBundle:
        """Build from an OIDC token response."""
        now = time.time()
        refresh_ttl = data.get("refresh_expires_in")
        return cls(
            access_token=data["access_token"],
            refresh_token=data.get("refresh_token", ""),
            expires_at=now + data.get("expires_in", default_ttl),
            refresh_expires_at=now + refresh_ttl if refresh_ttl else 0.0,
        )

    def expires_within(self, seconds: int) -> bool:
        """True if the access token expires within ``seconds``."""
        return time.time() >= self.expires_at - seconds

    def can_refresh(self, skew_seconds: int) -> bool:
        """True if the refresh token exists and is not about to expire."""
        if not self.refresh_token:
            return False
        if not self.refresh_expires_at:
            return True
        return time.time() < self.refresh_expires_at - skew_seconds


@dataclass(frozen=True)
class ServiceAccountRecord:
    """One vault entry. The folder it lives in identifies the owner."""

    sa_name: str
    ciphertext: str = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Stored as ``{"ciphertext": ...}``; the file name is ``sa_name``."""
        return {"ciphertext": self.ciphertext}

    @classmethod
    def from_dict(cls, sa_name: str, data: dict[str, Any]) -> ServiceAccountRecord:
        """Deserialize from storage."""
        return cls(sa_name=sa_name, ciphertext=data["ciphertext"])


@dataclass(frozen=True)
class Caller:
    """An authenticated HTTP caller and their LDAP role."""

    owner: Owner
    ldap_role: str | None

    @property
    def is_developer(self) -> bool:
        """Owners, admins or builders. ``None`` (auth disabled) is allowed."""
        return self.ldap_role is None or self.ldap_role in DEVELOPER_ROLES

    @property
    def is_schedule_admin(self) -> bool:
        """Owners or admins: may manage other users' schedules."""
        return self.ldap_role in SCHEDULE_ADMIN_ROLES


@dataclass(frozen=True)
class RunReference:
    """One scheduled execution. Used for thread ID and metadata."""

    schedule_id: str
    workflow_id: str
    workflow_run_id: str
    step_id: str
