"""Identity entities. Secret fields use ``repr=False`` so they never get logged."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from deep_agent.temporal.identity.constants import ID_SEPARATOR, NO_ORG_DIR


@dataclass(frozen=True)
class AgentNamespace:
    """The agent this pod serves. ``org`` is optional.

    Both are stored trimmed and lowercase, so the vault path, schedule IDs,
    schedule memo and task queue all match however the deployment spells them.
    """

    agent: str
    org: str = ""

    def __post_init__(self) -> None:
        """Normalize to trimmed lowercase; reject ``:``.

        ``:`` separates the parts of schedule IDs and task queue names, so
        ``acme:sales`` / ``reports`` and ``acme`` / ``sales:reports`` would
        share a queue. Raises ``ValueError``, which turns scheduling off (503)
        and stops the Worker from starting.
        """
        agent = self.agent.strip().lower()
        org = self.org.strip().lower()
        for label, value in (("agent name", agent), ("org", org)):
            if ID_SEPARATOR in value:
                raise ValueError(f"The {label} must not contain '{ID_SEPARATOR}'")
            if "/" in value or "\\" in value:
                raise ValueError(f"The {label} must not contain path separators")
            if "#" in value or "?" in value:
                raise ValueError(f"The {label} must not contain URL delimiters")
            if value in (".", ".."):
                raise ValueError(f"The {label} must not be '{value}'")
        if org == NO_ORG_DIR:
            raise ValueError(f"The org must not be the reserved value '{NO_ORG_DIR}'")
        object.__setattr__(self, "agent", agent)
        object.__setattr__(self, "org", org)

    @property
    def path_parts(self) -> tuple[str, ...]:
        """``(org, agent)``, or ``(agent,)`` when there is no org."""
        return (self.org, self.agent) if self.org else (self.agent,)

    @property
    def storage_parts(self) -> tuple[str, str]:
        """``(org, agent)`` for storage paths; ``_`` stands in for no org."""
        return (self.org or NO_ORG_DIR, self.agent)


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
        """This user's vault folder: their permanent ID (``sub``)."""
        return self.sub.strip()

    @property
    def ldap_uid(self) -> str:
        """``preferred_username``, else ``sub``. LDAP lookups and thread labels."""
        return self.preferred_username or self.sub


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
    """One vault entry. Its folder is the owner's ``sub``; it holds ciphertext only."""

    sa_name: str
    ciphertext: str = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Stored as ``{"ciphertext": ...}``; the file name is ``sa_name``."""
        return {"ciphertext": self.ciphertext}

    @classmethod
    def from_dict(cls, sa_name: str, data: dict[str, Any]) -> ServiceAccountRecord:
        """Deserialize from storage."""
        ct = data["ciphertext"]
        if not isinstance(ct, str):
            raise ValueError("ciphertext must be a string")
        return cls(sa_name=sa_name, ciphertext=ct)


@dataclass(frozen=True)
class RolePolicy:
    """Which LDAP roles are developers (may add SAs and schedule workflows)."""

    developer_roles: frozenset[str]

    def is_developer(self, role: str | None) -> bool:
        """``None`` (auth disabled, local dev) is allowed."""
        return role is None or role in self.developer_roles


def _configured_policy() -> RolePolicy:
    """Role policy from settings; invalid settings disable scheduling (503)."""
    from deep_agent.temporal.identity.errors import SchedulingDisabled
    from deep_agent.temporal.identity.settings import role_policy

    try:
        return role_policy()
    except ValueError as exc:
        raise SchedulingDisabled(f"Scheduled runs are disabled: {exc}") from None


@dataclass(frozen=True)
class Caller:
    """An authenticated HTTP caller and their LDAP role."""

    owner: Owner
    ldap_role: str | None
    policy: RolePolicy = field(default_factory=_configured_policy, repr=False)

    @property
    def is_developer(self) -> bool:
        """Role is in ``SCHEDULE_DEVELOPER_ROLES`` (or auth is disabled)."""
        return self.policy.is_developer(self.ldap_role)


@dataclass(frozen=True)
class RunReference:
    """One scheduled execution. Used for thread ID and metadata."""

    schedule_id: str
    workflow_id: str
    workflow_run_id: str
    step_id: str
