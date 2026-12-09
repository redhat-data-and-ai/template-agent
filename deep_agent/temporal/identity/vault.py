"""Per-user store for SA ciphertext.

``LocalVault`` is a token-protected folder; implement ``SecretStore`` to swap
in a real Vault. Layout (``_`` in place of the org when there is none)::

    <root>/.token.sha256
    <root>/<org|_>/<agent>/<owner sub>/<sa_name>.json

The folder is the owner's permanent ID (``sub``), so a renamed or reused
username never reaches someone else's entries. Two users sharing an SA each
have their own entry.
"""

from __future__ import annotations

import fcntl
import hashlib
import hmac
import json
import os
import re
import secrets
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import structlog

from deep_agent.temporal.identity.constants import (
    NO_ORG_DIR,
    SA_NAME_PATTERN,
    VAULT_DIR_MODE,
    VAULT_FILE_MODE,
    VAULT_LOCK_FILE,
    VAULT_RECORD_SUFFIX,
    VAULT_TOKEN_HASH_FILE,
    VAULT_USER_PATTERN,
)
from deep_agent.temporal.identity.entities import AgentNamespace, ServiceAccountRecord
from deep_agent.temporal.identity.errors import (
    InvalidServiceAccountName,
    InvalidVaultUser,
    StoredRecordInvalid,
    VaultAccessDenied,
)

logger = structlog.get_logger()

_SA_NAME_RE = re.compile(SA_NAME_PATTERN)
_USER_RE = re.compile(VAULT_USER_PATTERN)


def validate_sa_name(sa_name: str) -> str:
    """Reject SA names that are not path-safe."""
    if not _SA_NAME_RE.fullmatch(sa_name or ""):
        raise InvalidServiceAccountName()
    return sa_name


def validate_user(user: str) -> str:
    """Reject usernames that are not path-safe (``..``, ``/``)."""
    if not _USER_RE.fullmatch(user or ""):
        raise InvalidVaultUser()
    return user


def is_valid_sa_name(sa_name: str) -> bool:
    """Whether a stored key is a name this app could have written."""
    return bool(_SA_NAME_RE.fullmatch(sa_name or ""))


def is_valid_user(user: str) -> bool:
    """Whether a stored folder is a user this app could have written."""
    return bool(_USER_RE.fullmatch(user or ""))


class SecretStore(ABC):
    """Per-user SA ciphertext store."""

    @abstractmethod
    def read(self, user: str, sa_name: str) -> ServiceAccountRecord | None:
        """The record, or ``None``."""

    @abstractmethod
    def write(self, user: str, record: ServiceAccountRecord) -> None:
        """Create or replace a record."""

    @abstractmethod
    def create(self, user: str, record: ServiceAccountRecord) -> bool:
        """Write only if absent, atomically. ``False`` if it already exists."""

    @abstractmethod
    def replace(
        self, user: str, record: ServiceAccountRecord, expected: str | None = None
    ) -> bool:
        """Overwrite only if present and unchanged, atomically.

        With ``expected``, the stored ciphertext must still equal it.
        Returns ``False`` if the entry is gone or changed.
        """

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
        org, agent = namespace.storage_parts
        if org != NO_ORG_DIR:
            validate_user(org)
        self._agent_dir = root / org / validate_user(agent)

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
        return _parse(self._path(user, sa_name), sa_name)

    def write(self, user: str, record: ServiceAccountRecord) -> None:
        """Create or replace atomically, owner-only permissions."""
        self._authorize()
        path = self._path(user, record.sa_name)
        self._write_tmp(path, record).replace(path)

    def create(self, user: str, record: ServiceAccountRecord) -> bool:
        """Write only if absent: hard-link the temp file, which fails if it exists."""
        self._authorize()
        path = self._path(user, record.sa_name)
        tmp = self._write_tmp(path, record)
        try:
            os.link(tmp, path)
        except FileExistsError:
            return False
        finally:
            tmp.unlink(missing_ok=True)
        return True

    def replace(
        self, user: str, record: ServiceAccountRecord, expected: str | None = None
    ) -> bool:
        """Overwrite only if present (and matching ``expected``), under the user lock."""
        self._authorize()
        path = self._path(user, record.sa_name)
        if not path.parent.exists():
            return False  # no folder → nothing to replace (and don't create one)
        with self._user_lock(user):
            current = _parse(path, record.sa_name)
            if current is None:
                return False
            if expected is not None and current.ciphertext != expected:
                return False  # changed since it was read: keep the newer entry
            self._write_tmp(path, record).replace(path)
        return True

    def delete(self, user: str, sa_name: str) -> bool:
        """Delete one record."""
        self._authorize()
        path = self._path(user, sa_name)
        if not path.parent.exists():
            return False
        with self._user_lock(user):
            try:
                path.unlink()
            except FileNotFoundError:
                return False
        return True

    def records(self, user: str) -> list[ServiceAccountRecord]:
        """List the user's records."""
        self._authorize()
        user_dir = self._user_dir(user)
        if not user_dir.exists():
            return []
        records = []
        for path in sorted(user_dir.glob(f"*{VAULT_RECORD_SUFFIX}")):
            try:
                record = _parse(path, validate_sa_name(path.stem))
            except (StoredRecordInvalid, InvalidServiceAccountName):
                logger.warning("sa_record_invalid", user=user)
                continue
            if record is not None:  # deleted while listing
                records.append(record)
        return records

    def users(self) -> list[str]:
        """User folders under this agent."""
        self._authorize()
        if not self._agent_dir.exists():
            return []
        return sorted(
            p.name
            for p in self._agent_dir.iterdir()
            if p.is_dir() and is_valid_user(p.name)
        )

    # ── internals ────────────────────────────────────────────────────────────

    def _authorize(self) -> None:
        hash_file = self._root / VAULT_TOKEN_HASH_FILE
        if not self._token or not hash_file.exists():
            raise VaultAccessDenied()
        if not hmac.compare_digest(hash_file.read_text().strip(), _sha256(self._token)):
            raise VaultAccessDenied()

    @staticmethod
    def _write_tmp(path: Path, record: ServiceAccountRecord) -> Path:
        """Write to a unique temp file next to ``path`` (owner-only)."""
        path.parent.mkdir(mode=VAULT_DIR_MODE, parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, VAULT_FILE_MODE)
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump(record.to_dict(), fh)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        return tmp

    @contextmanager
    def _user_lock(self, user: str) -> Iterator[None]:
        """Exclusive per-user lock (``flock``) on an existing user folder."""
        user_dir = self._user_dir(user)
        fd = os.open(
            user_dir / VAULT_LOCK_FILE, os.O_CREAT | os.O_RDWR, VAULT_FILE_MODE
        )
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _user_dir(self, user: str) -> Path:
        return self._agent_dir / validate_user(user)

    def _path(self, user: str, sa_name: str) -> Path:
        return (
            self._user_dir(user) / f"{validate_sa_name(sa_name)}{VAULT_RECORD_SUFFIX}"
        )


def _parse(path: Path, sa_name: str) -> ServiceAccountRecord | None:
    """Load one record file; ``None`` if missing, 503 if corrupted."""
    try:
        return ServiceAccountRecord.from_dict(sa_name, json.loads(path.read_text()))
    except FileNotFoundError:
        return None
    except (ValueError, KeyError, TypeError, AttributeError):
        raise StoredRecordInvalid() from None


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()
