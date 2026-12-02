"""Per-user store for SA ciphertext.

``LocalVault`` is a token-protected folder; implement ``SecretStore`` to swap
in a real Vault. Layout (org folder only when set)::

    <root>/.token.sha256
    <root>/[<org>/]<agent>/<preferred_username>/<sa_name>.json

Users only see their own folder. Two users sharing an SA each have an entry.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
from abc import ABC, abstractmethod
from pathlib import Path

from deep_agent.temporal.identity.constants import (
    SA_NAME_PATTERN,
    VAULT_DIR_MODE,
    VAULT_FILE_MODE,
    VAULT_RECORD_SUFFIX,
    VAULT_TOKEN_HASH_FILE,
    VAULT_USER_PATTERN,
)
from deep_agent.temporal.identity.entities import AgentNamespace, ServiceAccountRecord
from deep_agent.temporal.identity.errors import (
    InvalidServiceAccountName,
    InvalidVaultUser,
    VaultAccessDenied,
)

_SA_NAME_RE = re.compile(SA_NAME_PATTERN)
_USER_RE = re.compile(VAULT_USER_PATTERN)


def validate_sa_name(sa_name: str) -> str:
    """Reject SA names that are not path-safe."""
    if not _SA_NAME_RE.match(sa_name or ""):
        raise InvalidServiceAccountName()
    return sa_name


def validate_user(user: str) -> str:
    """Reject usernames that are not path-safe (``..``, ``/``)."""
    if not _USER_RE.match(user or ""):
        raise InvalidVaultUser()
    return user


class SecretStore(ABC):
    """Per-user SA ciphertext store."""

    @abstractmethod
    def read(self, user: str, sa_name: str) -> ServiceAccountRecord | None:
        """The record, or ``None``."""

    @abstractmethod
    def write(self, user: str, record: ServiceAccountRecord) -> None:
        """Create or replace a record."""

    @abstractmethod
    def delete(self, user: str, sa_name: str) -> bool:
        """Delete a record. ``True`` if it existed."""

    @abstractmethod
    def records(self, user: str) -> list[ServiceAccountRecord]:
        """All records for the user."""

    @abstractmethod
    def users(self) -> list[str]:
        """Every user with a folder under this agent."""


class LocalVault(SecretStore):
    """Folder store for one agent. Every call checks the vault token."""

    def __init__(self, root: Path, token: str, namespace: AgentNamespace) -> None:
        """Bind to the agent's folder."""
        self._root = root
        self._token = token
        self._agent_dir = root.joinpath(
            *(validate_user(p) for p in namespace.path_parts)
        )

    @classmethod
    def initialize(cls, root: Path, token: str) -> None:
        """One-time setup: create the folder and save the token hash."""
        if not token:
            raise ValueError("Vault token must not be empty")
        root.mkdir(mode=VAULT_DIR_MODE, parents=True, exist_ok=True)
        hash_file = root / VAULT_TOKEN_HASH_FILE
        hash_file.write_text(_sha256(token))
        hash_file.chmod(VAULT_FILE_MODE)

    # ── SecretStore ──────────────────────────────────────────────────────────

    def read(self, user: str, sa_name: str) -> ServiceAccountRecord | None:
        """Read one record."""
        self._authorize()
        path = self._path(user, sa_name)
        if not path.exists():
            return None
        return ServiceAccountRecord.from_dict(sa_name, json.loads(path.read_text()))

    def write(self, user: str, record: ServiceAccountRecord) -> None:
        """Write atomically, owner-only permissions."""
        self._authorize()
        path = self._path(user, record.sa_name)
        path.parent.mkdir(mode=VAULT_DIR_MODE, parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, VAULT_FILE_MODE)
        with os.fdopen(fd, "w") as fh:
            json.dump(record.to_dict(), fh)
        tmp.replace(path)

    def delete(self, user: str, sa_name: str) -> bool:
        """Delete one record."""
        self._authorize()
        path = self._path(user, sa_name)
        if not path.exists():
            return False
        path.unlink()
        return True

    def records(self, user: str) -> list[ServiceAccountRecord]:
        """List the user's records."""
        self._authorize()
        user_dir = self._user_dir(user)
        if not user_dir.exists():
            return []
        return [
            ServiceAccountRecord.from_dict(p.stem, json.loads(p.read_text()))
            for p in sorted(user_dir.glob(f"*{VAULT_RECORD_SUFFIX}"))
        ]

    def users(self) -> list[str]:
        """User folders under this agent."""
        self._authorize()
        if not self._agent_dir.exists():
            return []
        return sorted(p.name for p in self._agent_dir.iterdir() if p.is_dir())

    # ── internals ────────────────────────────────────────────────────────────

    def _authorize(self) -> None:
        hash_file = self._root / VAULT_TOKEN_HASH_FILE
        if not self._token or not hash_file.exists():
            raise VaultAccessDenied()
        if not hmac.compare_digest(hash_file.read_text().strip(), _sha256(self._token)):
            raise VaultAccessDenied()

    def _user_dir(self, user: str) -> Path:
        return self._agent_dir / validate_user(user)

    def _path(self, user: str, sa_name: str) -> Path:
        return (
            self._user_dir(user) / f"{validate_sa_name(sa_name)}{VAULT_RECORD_SUFFIX}"
        )


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()
