"""Who may schedule workflows and manage service accounts.

The owner always comes from the validated JWT, never from the request body.
"""

from __future__ import annotations

import asyncio
from http import HTTPStatus

import jwt
from fastapi import Request

from deep_agent.temporal.identity.broker import CredentialBroker
from deep_agent.temporal.identity.constants import ROLE_DENIED
from deep_agent.temporal.identity.entities import Caller, Owner
from deep_agent.temporal.identity.errors import (
    AccessDenied,
    DeveloperAccessRequired,
    ServiceAccountForbidden,
    ServiceAccountRequired,
)

_BEARER_PREFIX = "Bearer "


class InvalidCredentials(AccessDenied):
    """Missing, expired or invalid JWT."""

    status_code = HTTPStatus.UNAUTHORIZED
    default_message = "Missing or invalid Authorization header"


class CallerResolver:
    """Validates the JWT and resolves the LDAP role."""

    async def resolve(self, request: Request) -> Caller:
        """Authenticated caller. Raises 401 or 403."""
        from deep_agent.aegra import auth

        if not auth.ENABLE_AUTH:
            owner = Owner(
                sub=auth.DEV_USER_ID,
                email="dev@localhost",
                preferred_username=auth.DEV_USER_ID,
                name=auth.DEV_USERNAME,
            )
            return Caller(owner=owner, ldap_role=None)

        header = request.headers.get("authorization", "")
        if not header.startswith(_BEARER_PREFIX):
            raise InvalidCredentials()
        try:
            claims = await asyncio.to_thread(
                auth._decode_token, header[len(_BEARER_PREFIX) :]
            )
        except jwt.PyJWTError:
            raise InvalidCredentials("Invalid or expired token") from None

        role = await auth._resolve_ldap_role(claims)
        if role == ROLE_DENIED:
            raise AccessDenied()
        return Caller(owner=Owner.from_claims(claims), ldap_role=role)


class ScheduleAuthorizer:
    """Authorization rules for schedules and service accounts."""

    def __init__(self, broker: CredentialBroker, resolver: CallerResolver) -> None:
        """Inject the broker and caller resolver."""
        self._broker = broker
        self._resolver = resolver

    async def caller(self, request: Request) -> Caller:
        """Authenticated caller that passed the LDAP check."""
        return await self._resolver.resolve(request)

    async def developer(self, request: Request) -> Caller:
        """Authenticated caller who is a developer."""
        caller = await self.caller(request)
        if not caller.is_developer:
            raise DeveloperAccessRequired()
        return caller

    async def authorize_schedule(self, request: Request, sa_name: str | None) -> Owner:
        """Developer with a usable SA. Returns the owner to store."""
        caller = await self.developer(request)
        await self.authorize_sa_for(caller.owner, sa_name)
        return caller.owner

    async def authorize_sa_for(self, owner: Owner, sa_name: str | None) -> None:
        """``sa_name`` is required, in the owner's folder, and still usable.

        Used when a schedule is created or its SA changed: the stored
        credentials must log in and LDAP must say it is a service account.
        Runs don't repeat this check.
        """
        if not sa_name:
            raise ServiceAccountRequired()
        await self._broker.verify_usable(sa_name, owner)

    async def authorize_manage(
        self, request: Request, schedule_owner_sub: str
    ) -> Caller:
        """Only the schedule's owner, who must still be a developer."""
        caller = await self.developer(request)
        self.ensure_owner(caller, schedule_owner_sub)
        return caller

    @staticmethod
    def ensure_owner(caller: Caller, schedule_owner_sub: str) -> None:
        """Raise 403 unless ``caller`` owns the schedule (empty owner → nobody)."""
        if caller.owner.sub != schedule_owner_sub:
            raise ServiceAccountForbidden("Only the schedule owner may do this")
