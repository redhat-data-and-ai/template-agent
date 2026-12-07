"""Delegation tickets in Redis, shared by every process and pod.

The Worker stores a prepared user context and gets a random, short-lived
ticket; ``auth.py`` swaps the ticket back for the context. The ticket can't be
guessed, so only code that stored the context can hand it over.

Redis holds:
- key ``sched_delegation:<sha256(ticket)>``: the raw ticket is never stored, so
  listing keys gives nothing usable;
- value: the user JSON encrypted with ``encrypt_secret`` (it contains the
  service account's tokens), as MCP tokens are.

Imports from ``deep_agent.aegra`` are lazy: ``auth.py`` imports this module.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
from collections.abc import Callable
from typing import Any

import structlog

from deep_agent.temporal.identity.constants import (
    DELEGATION_KEY_PREFIX,
    DELEGATION_TICKET_BYTES,
    DELEGATION_TICKET_TTL_SECONDS,
)
from deep_agent.temporal.identity.errors import DelegationUnavailable

logger = structlog.get_logger()

_INVALID = "Invalid or expired delegation ticket"


def _key(ticket: str) -> str:
    return DELEGATION_KEY_PREFIX + hashlib.sha256(ticket.encode()).hexdigest()


class DelegationStore:
    """Ticket → prepared Aegra user, in Redis. Async: Redis calls run in a thread."""

    def __init__(
        self,
        ttl_seconds: int = DELEGATION_TICKET_TTL_SECONDS,
        *,
        cache_set: Callable[[str, str, int], bool] | None = None,
        cache_get: Callable[[str], str | None] | None = None,
        cache_delete: Callable[[str], bool] | None = None,
        encrypt: Callable[[str], str | None] | None = None,
        decrypt: Callable[[str], str | None] | None = None,
    ) -> None:
        """Defaults are the app's Redis helpers and ``mcp_crypto``."""
        self._ttl = ttl_seconds
        self._set = cache_set
        self._get = cache_get
        self._delete = cache_delete
        self._encrypt = encrypt
        self._decrypt = decrypt

    async def issue(self, user: dict[str, Any]) -> str:
        """Store ``user`` and return a new ticket.

        Raises:
            DelegationUnavailable: Redis is down or the encryption key is not
                set (HTTP 503, so the run is retried and the schedule is
                not paused).
        """
        try:
            value = self._encryptor()(json.dumps(user))
        except Exception as exc:
            raise DelegationUnavailable(
                "Scheduled runs can't hand off the user: encryption key "
                f"(MCP_TOKEN_ENCRYPTION_KEY) is not usable ({type(exc).__name__})"
            ) from None
        if not value:
            raise DelegationUnavailable()
        ticket = secrets.token_urlsafe(DELEGATION_TICKET_BYTES)
        stored = await asyncio.to_thread(self._setter(), _key(ticket), value, self._ttl)
        if not stored:
            raise DelegationUnavailable()
        return ticket

    async def resolve(self, ticket: str) -> dict[str, Any]:
        """The user for ``ticket``. Raises ``PermissionError`` if invalid.

        Fails closed: Redis down, unknown, expired or undecryptable → rejected.
        """
        raw = await asyncio.to_thread(self._getter(), _key(ticket))
        if not raw:
            raise PermissionError(_INVALID)
        try:
            plaintext = self._decryptor()(raw)
            user = json.loads(plaintext) if plaintext else None
        except Exception:
            user = None
        if not isinstance(user, dict):
            raise PermissionError(_INVALID)
        return user

    async def revoke(self, ticket: str) -> None:
        """Delete the ticket. Never raises: if Redis is down, the TTL expires it."""
        try:
            deleted = await asyncio.to_thread(self._deleter(), _key(ticket))
        except Exception:
            deleted = False
        if not deleted:
            logger.warning("delegation_revoke_failed", expires_in=self._ttl)

    # ── defaults, imported lazily ────────────────────────────────────────────

    def _setter(self) -> Callable[[str, str, int], bool]:
        if self._set is None:
            from deep_agent.aegra.redis import cache_set

            return cache_set
        return self._set

    def _getter(self) -> Callable[[str], str | None]:
        if self._get is None:
            from deep_agent.aegra.redis import cache_get

            return cache_get
        return self._get

    def _deleter(self) -> Callable[[str], bool]:
        if self._delete is None:
            from deep_agent.aegra.redis import cache_delete

            return cache_delete
        return self._delete

    def _encryptor(self) -> Callable[[str], str | None]:
        if self._encrypt is None:
            from deep_agent.aegra.mcp_crypto import encrypt_secret

            return encrypt_secret
        return self._encrypt

    def _decryptor(self) -> Callable[[str], str | None]:
        if self._decrypt is None:
            from deep_agent.aegra.mcp_crypto import decrypt_secret

            return decrypt_secret
        return self._decrypt


delegation_store = DelegationStore()
