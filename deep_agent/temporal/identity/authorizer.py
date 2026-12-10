"""Who may schedule workflows and manage service accounts.

The owner always comes from the validated JWT, never from the request body.
"""

from __future__ import annotations

import asyncio
from http import HTTPStatus

import jwt
from fastapi import Request

from deep_agent.src.audit.context import audit_actor, bind_audit_context
from deep_agent.src.audit.emitter import emit_audit_event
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

_AUTHZ_DENIED = "temporal_authz_denied"

# Mirrors the cap bind_audit_context enforces; a longer value raises there.
_MAX_TRACE_ID_LEN = 512

# Request paths are caller-chosen and the denial below is pre-authentication.
_MAX_PATH_LEN = 200


def _audit_denied(reason: str, **details: object) -> None:
    """Record a refused Temporal operation.

    Every denial in this module was silent before RHITAIF-2076, so a refused
    attempt left no trace at all. Carries the reason and, where one was
    resolved, the caller's subject -- a denial with no actor is not an audit
    record. Never the token or the Authorization header.
    """
    # The bearer-token denial fires before authentication, so `path` is an
    # unauthenticated caller's string going to a 90-day partition. Cap it.
    path = details.get("path")
    if isinstance(path, str) and len(path) > _MAX_PATH_LEN:
        details["path"] = path[:_MAX_PATH_LEN] + "...truncated"
    emit_audit_event(_AUTHZ_DENIED, reason=reason, outcome="denied", **details)


def trace_id_from(request: Request) -> str | None:
    """Caller-supplied correlation id, or None if it is not usable.

    ``bind_audit_context`` rejects a blank or over-long value with
    ``ValueError``, which inside a request handler is a 500. The value comes
    straight off a request header, so a client could otherwise take every
    Temporal route down with ``X-Trace-ID: "   "``. Validate, never trust.
    """
    # Each header checked on its own. Chaining them with `or` meant a blank
    # X-Trace-ID counted as present and swallowed a perfectly good
    # X-Request-ID, losing the correlation for the whole request.
    for raw in (
        request.headers.get("x-trace-id"),
        request.headers.get("x-request-id"),
    ):
        candidate = (raw or "").strip()
        if candidate and len(candidate) <= _MAX_TRACE_ID_LEN:
            return candidate
    return None


def _bind_caller(request: Request, username: str | None) -> None:
    """Put the caller on every audit event raised later in this request.

    Every Temporal route resolves its caller through here, so this is the one
    place that has both the request and the identity. The agent's shared
    middleware binds its own logging context but not the audit one, and that
    middleware is out of scope for RHITAIF-2076.

    ``or None`` throughout: bind_audit_context rejects empty strings, and a
    header that is present but blank would otherwise 500 the request.
    """
    bind_audit_context(
        trace_id=trace_id_from(request),
        user=audit_actor(username),
    )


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
            _bind_caller(request, auth.DEV_USER_ID)
            return Caller(owner=owner, ldap_role=None)

        header = request.headers.get("authorization", "")
        if not header.startswith(_BEARER_PREFIX):
            _audit_denied("missing_bearer_token", path=request.url.path)
            raise InvalidCredentials()
        try:
            claims = await asyncio.to_thread(
                auth._decode_token, header[len(_BEARER_PREFIX) :]
            )
        except jwt.PyJWTError:
            _audit_denied("invalid_or_expired_token", path=request.url.path)
            raise InvalidCredentials("Invalid or expired token") from None

        # Bind before the role check, not after: a caller refused by LDAP is
        # still a known caller, and the denial event needs an actor. Binding
        # here is also what lets every event carry the actor in one place
        # instead of each one repeating it in its own details.
        owner = Owner.from_claims(claims)
        _bind_caller(request, audit_actor(owner.preferred_username, owner.sub))

        role = await auth._resolve_ldap_role(claims)
        if role == ROLE_DENIED:
            _audit_denied("ldap_role_denied", path=request.url.path)
            raise AccessDenied()
        return Caller(owner=owner, ldap_role=role)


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
            _audit_denied("developer_role_required", path=request.url.path)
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
            _audit_denied("service_account_required")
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
            _audit_denied("not_schedule_owner")
            raise ServiceAccountForbidden("Only the schedule owner may do this")
