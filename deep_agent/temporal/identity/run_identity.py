"""Run-time identity for scheduled runs.

Owner: thread ownership and LDAP check. SA: access token for MCP, model
calls and personalization.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from deep_agent.temporal.identity.broker import CredentialBroker
from deep_agent.temporal.identity.constants import (
    DELEGATION_HEADER,
    ROLE_DENIED,
    THREAD_SOURCE_SCHEDULE,
)
from deep_agent.temporal.identity.delegation import DelegationStore
from deep_agent.temporal.identity.entities import (
    Caller,
    Owner,
    RunReference,
    TokenBundle,
)
from deep_agent.temporal.identity.errors import AccessDenied, DeveloperAccessRequired

_THREAD_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "template-agent:scheduled-run")


class ScheduledRunIdentity:
    """Builds the owner + SA context and per-activity auth headers."""

    def __init__(self, broker: CredentialBroker, store: DelegationStore) -> None:
        """Inject the broker and the ticket store."""
        self._broker = broker
        self._store = store

    @asynccontextmanager
    async def headers(
        self, owner: Owner, sa_name: str
    ) -> AsyncIterator[dict[str, str]]:
        """Headers for calls to this pod's Aegra. The ticket is revoked on exit."""
        async with self.headers_with_expiry(owner, sa_name) as (headers, _):
            yield headers

    @asynccontextmanager
    async def headers_with_expiry(
        self, owner: Owner, sa_name: str
    ) -> AsyncIterator[tuple[dict[str, str], float]]:
        """Issue a delegation ticket and return the broker's token expiry."""
        token = await self._broker.get_token(owner, sa_name)
        user = await self.build_user(owner, sa_name, token)
        ticket = await self._store.issue(user)
        try:
            yield (
                {
                    DELEGATION_HEADER: ticket,
                    "Authorization": f"Bearer {token.access_token}",
                    "Content-Type": "application/json",
                },
                token.expires_at,
            )
        finally:
            await self._store.revoke(ticket)

    @staticmethod
    async def build_user(
        owner: Owner, sa_name: str, token: TokenBundle
    ) -> dict[str, Any]:
        """Aegra user: identity and LDAP from the owner, token from the SA."""
        from deep_agent.aegra.auth import _make_user, _resolve_ldap_role

        claims = owner.as_claims()
        role = await _resolve_ldap_role(claims)
        if role == ROLE_DENIED:
            raise AccessDenied(
                f"Schedule owner '{owner.ldap_uid}' no longer has access"
            )
        if not Caller(owner=owner, ldap_role=role).is_developer:
            raise DeveloperAccessRequired(
                f"Schedule owner '{owner.ldap_uid}' is no longer a developer"
            )
        user = _make_user(claims, token.access_token, token.refresh_token)
        user["ldap_role"] = role
        user["actor"] = sa_name
        return user

    @staticmethod
    def thread_id(run: RunReference) -> str:
        """Same ID for the same run and step, so retries reuse the thread."""
        return str(
            uuid.uuid5(_THREAD_ID_NAMESPACE, f"{run.workflow_run_id}:{run.step_id}")
        )

    @staticmethod
    def thread_metadata(
        owner: Owner, sa_name: str, run: RunReference, workflow_name: str = ""
    ) -> dict[str, str]:
        """Thread labels. Visibility comes from ``user_id``, not these."""
        metadata = {
            "user_identity": owner.ldap_uid,
            "owner": owner.sub,
            "source": THREAD_SOURCE_SCHEDULE,
            "actor": sa_name,
            "schedule_id": run.schedule_id,
            "workflow_run_id": run.workflow_run_id,
        }
        if workflow_name:
            metadata["workflow_name"] = workflow_name  # sidebar grouping
        return metadata
