"""Checks that an account is a service account.

LDAP decides. Only when LDAP cannot answer (not configured, bind or search
failure, or no entry) does the SSO token's surname claim decide instead.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import structlog

from deep_agent.temporal.identity.constants import SA_SURNAME_CLAIMS, SA_TOKEN_SURNAME
from deep_agent.temporal.identity.errors import PersonalAccountRejected

logger = structlog.get_logger()

# uid -> True/False from LDAP, or None when LDAP cannot answer.
LdapLookup = Callable[[str], Awaitable[bool | None]]


class ServiceAccountVerifier:
    """Rejects personal accounts."""

    def __init__(self, ldap_lookup: LdapLookup) -> None:
        """Inject the LDAP lookup (``ldap.service.is_service_account``)."""
        self._ldap_lookup = ldap_lookup

    async def verify(self, sa_claims: dict[str, Any]) -> None:
        """Raise :class:`PersonalAccountRejected` unless it is a service account."""
        uid = str(sa_claims.get("preferred_username", "")).strip()
        verdict = await self._ldap_lookup(uid) if uid else None
        if verdict is None:
            verdict = self._token_says_service_account(sa_claims)
            logger.info("sa_check_token_fallback", uid=uid, service_account=verdict)
        if not verdict:
            raise PersonalAccountRejected()

    @staticmethod
    def _token_says_service_account(claims: dict[str, Any]) -> bool:
        """``sn`` or ``family_name`` is "service account"."""
        return any(
            str(claims.get(name, "")).strip().casefold() == SA_TOKEN_SURNAME
            for name in SA_SURNAME_CLAIMS
        )
