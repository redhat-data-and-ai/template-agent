"""Checks that an account is a service account.

LDAP decides. The SSO token's surname claim is used only when LDAP is down
(bind or search failure). If the LDAP check is not configured, registration
is refused.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import structlog

from deep_agent.src.ldap.service import ServiceAccountCheck
from deep_agent.temporal.identity.constants import SA_SURNAME_CLAIMS, SA_TOKEN_SURNAME
from deep_agent.temporal.identity.errors import (
    PersonalAccountRejected,
    SchedulingDisabled,
)

logger = structlog.get_logger()

# uid -> LDAP verdict.
LdapLookup = Callable[[str], Awaitable[ServiceAccountCheck]]

_NOT_CONFIGURED_MESSAGE = (
    "Scheduled runs are disabled: LDAP service-account check is not configured"
)


class ServiceAccountVerifier:
    """Rejects personal accounts."""

    def __init__(self, ldap_lookup: LdapLookup) -> None:
        """Inject the LDAP lookup (``ldap.service.is_service_account``)."""
        self._ldap_lookup = ldap_lookup

    async def verify(self, sa_claims: dict[str, Any]) -> None:
        """Raise unless the account is a service account.

        Raises:
            PersonalAccountRejected: LDAP (or, when LDAP is down, the token)
                says it is not a service account. HTTP 422.
            SchedulingDisabled: the LDAP check is not configured. HTTP 503.
        """
        uid = str(sa_claims.get("preferred_username", "")).strip()
        verdict = await self._ldap_lookup(uid)
        if verdict is ServiceAccountCheck.YES:
            return
        if verdict is ServiceAccountCheck.NOT_CONFIGURED:
            raise SchedulingDisabled(_NOT_CONFIGURED_MESSAGE)
        if verdict is ServiceAccountCheck.UNAVAILABLE:
            passed = self._token_says_service_account(sa_claims)
            logger.warning("sa_check_token_fallback", uid=uid, service_account=passed)
            if passed:
                return
        raise PersonalAccountRejected()

    @staticmethod
    def _token_says_service_account(claims: dict[str, Any]) -> bool:
        """``sn`` or ``family_name`` is "service account"."""
        return any(
            str(claims.get(name, "")).strip().casefold() == SA_TOKEN_SURNAME
            for name in SA_SURNAME_CLAIMS
        )
