"""In-memory delegation tickets.

The Worker stores a prepared user context and gets a random, short-lived
ticket; ``auth.py`` swaps the ticket back for the context. Tickets exist only
in this process, so nothing from the network can create one.

No imports from ``deep_agent.aegra``: ``auth.py`` imports this module.
"""

from __future__ import annotations

import secrets
import time
from dataclasses import dataclass, field
from typing import Any

from deep_agent.temporal.identity.constants import (
    DELEGATION_TICKET_BYTES,
    DELEGATION_TICKET_TTL_SECONDS,
)


@dataclass(frozen=True)
class _Grant:
    user: dict[str, Any] = field(repr=False)
    expires_at: float


class DelegationRegistry:
    """Ticket → prepared Aegra user, in process memory."""

    def __init__(self, ttl_seconds: int = DELEGATION_TICKET_TTL_SECONDS) -> None:
        """Empty registry."""
        self._ttl = ttl_seconds
        self._grants: dict[str, _Grant] = {}

    def issue(self, user: dict[str, Any]) -> str:
        """Store the user and return a new ticket."""
        self._evict_expired()
        ticket = secrets.token_urlsafe(DELEGATION_TICKET_BYTES)
        self._grants[ticket] = _Grant(
            user=dict(user), expires_at=time.time() + self._ttl
        )
        return ticket

    def resolve(self, ticket: str) -> dict[str, Any]:
        """Copy of the user for ``ticket``. Raises ``PermissionError`` if invalid."""
        grant = self._grants.get(ticket)
        if grant is None or time.time() >= grant.expires_at:
            self._grants.pop(ticket, None)
            raise PermissionError("Invalid or expired delegation ticket")
        return dict(grant.user)

    def revoke(self, ticket: str) -> None:
        """Invalidate the ticket."""
        self._grants.pop(ticket, None)

    def _evict_expired(self) -> None:
        now = time.time()
        for ticket in [t for t, g in self._grants.items() if now >= g.expires_at]:
            del self._grants[ticket]


delegation_registry = DelegationRegistry()
