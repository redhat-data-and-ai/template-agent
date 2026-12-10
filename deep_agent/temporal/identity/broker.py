"""Credential broker: the only place SA credentials are decrypted.

Plaintext lives only inside a single call, right before an SSO login. It is
never logged, cached, returned or stored.

Store calls are blocking (file or Vault I/O), so async methods run them in a
worker thread to keep the event loop free.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections import defaultdict, deque
from collections.abc import Callable
from typing import Any

import structlog

from deep_agent.src.audit.emitter import emit_audit_event
from deep_agent.temporal.identity.cipher import CredentialCipher
from deep_agent.temporal.identity.entities import (
    Owner,
    SACredentials,
    ServiceAccountRecord,
    TokenBundle,
)
from deep_agent.temporal.identity.errors import (
    RateLimited,
    SALoginFailed,
    ServiceAccountChanged,
    ServiceAccountExists,
    ServiceAccountForbidden,
    SSOUnavailable,
    TestConnectionFailed,
)
from deep_agent.temporal.identity.sso import SSOClient
from deep_agent.temporal.identity.vault import SecretStore
from deep_agent.temporal.identity.verifier import ServiceAccountVerifier

logger = structlog.get_logger()

# Audit event types for service-account token acquisition (RHITAIF-2076).
#
# get_token() runs on every activity, so only the paths that actually reach
# SSO emit. A cache hit emits nothing: a 30-minute workflow polls every five
# seconds, and auditing those would be hundreds of events per run against a
# cluster-wide Sumo index. One event per token lifetime, not per call.
_SA_TOKEN_ACQUIRED = "temporal_sa_token_acquired"
_SA_TOKEN_REFRESHED = "temporal_sa_token_refreshed"
_SA_TOKEN_FAILED = "temporal_sa_token_failed"

ClaimsDecoder = Callable[[str], dict[str, Any]]
CacheKey = tuple[str, str]  # (owner sub, sa_name)


class SlidingWindowRateLimiter:
    """At most ``max_attempts`` per key per ``window_seconds``."""

    def __init__(self, max_attempts: int, window_seconds: int) -> None:
        """Set the limit."""
        self._max = max_attempts
        self._window = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        """Record an attempt; raise :class:`RateLimited` when over the limit."""
        now = time.monotonic()
        hits = self._hits[key]
        while hits and now - hits[0] > self._window:
            hits.popleft()
        if len(hits) >= self._max:
            raise RateLimited()
        hits.append(now)


class CredentialBroker:
    """Registers SAs and issues SA tokens. Every call is scoped to one user's folder."""

    def __init__(
        self,
        *,
        store: SecretStore,
        cipher: CredentialCipher,
        sso: SSOClient,
        verifier: ServiceAccountVerifier,
        claims_decoder: ClaimsDecoder,
        rate_limiter: SlidingWindowRateLimiter,
        refresh_skew_seconds: int,
    ) -> None:
        """Inject collaborators (swappable in tests)."""
        self._store = store
        self._cipher = cipher
        self._sso = sso
        self._verifier = verifier
        self._decode_claims = claims_decoder
        self._rate_limiter = rate_limiter
        self._skew = refresh_skew_seconds
        self._cache: dict[CacheKey, TokenBundle] = {}
        self._locks: dict[CacheKey, asyncio.Lock] = defaultdict(asyncio.Lock)
        # Bumped when an SA is removed or rotated; a login that started before
        # the bump must not cache its token.
        self._generation: dict[CacheKey, int] = defaultdict(int)
        # sha256 of the stored ciphertext each cached token came from. The vault
        # is read on every get_token; a different fingerprint means the SA was
        # rotated (possibly on another pod), so the cached token is dropped.
        self._fingerprints: dict[CacheKey, str] = {}

    # ── Register / rotate / remove ───────────────────────────────────────────

    async def register(
        self, sa_name: str, ciphertext: str, caller: Owner
    ) -> ServiceAccountRecord:
        """Login test, SA check, then store. Nothing is stored on failure."""
        self._rate_limiter.check(caller.sub)
        if await asyncio.to_thread(self._store.read, caller.vault_user, sa_name):
            raise ServiceAccountExists()
        await self._test_and_verify(sa_name, ciphertext, caller)
        record = ServiceAccountRecord(sa_name=sa_name, ciphertext=ciphertext)
        if not await asyncio.to_thread(self._store.create, caller.vault_user, record):
            raise ServiceAccountExists()  # registered concurrently
        logger.info("sa_registered", sa_name=sa_name, user=caller.vault_user)
        return record

    async def update(self, sa_name: str, ciphertext: str, caller: Owner) -> None:
        """Replace credentials (same checks as register) and drop cached tokens."""
        await self.ensure_can_use(sa_name, caller)
        self._rate_limiter.check(caller.sub)
        await self._test_and_verify(sa_name, ciphertext, caller)
        record = ServiceAccountRecord(sa_name, ciphertext)
        if not await asyncio.to_thread(self._store.replace, caller.vault_user, record):
            raise ServiceAccountForbidden()  # removed while verifying: don't recreate
        self._invalidate(_key(caller, sa_name))
        logger.info("sa_credentials_updated", sa_name=sa_name, user=caller.vault_user)

    async def remove(self, sa_name: str, caller: Owner) -> None:
        """Delete the SA and its cached tokens. Its schedules pause on next run."""
        await self.ensure_can_use(sa_name, caller)
        await asyncio.to_thread(self._store.delete, caller.vault_user, sa_name)
        self._invalidate(_key(caller, sa_name))
        logger.info("sa_removed", sa_name=sa_name, user=caller.vault_user)

    async def list_usable(self, caller: Owner) -> list[ServiceAccountRecord]:
        """Service accounts in the caller's folder."""
        return await asyncio.to_thread(self._store.records, caller.vault_user)

    # ── Authorization ────────────────────────────────────────────────────────

    async def ensure_can_use(self, sa_name: str, caller: Owner) -> ServiceAccountRecord:
        """Raise 403 unless the SA is in the caller's folder."""
        record = await asyncio.to_thread(self._store.read, caller.vault_user, sa_name)
        if record is None:
            raise ServiceAccountForbidden()
        return record

    async def verify_usable(self, sa_name: str, owner: Owner) -> None:
        """Full check before a schedule uses the SA (on create or SA change).

        The SA must be in the owner's folder, its stored credentials must still
        log in, the token must be for this realm, and LDAP must say it is a
        service account. Runs don't repeat the LDAP check.
        """
        record = await self.ensure_can_use(sa_name, owner)
        await self._test_and_verify(sa_name, record.ciphertext, owner)

    # ── Tokens ───────────────────────────────────────────────────────────────

    async def get_token(self, owner: Owner, sa_name: str) -> TokenBundle:
        """Valid token for the owner's SA.

        The vault is the source of truth and is read on every call, so a change
        made on any pod takes effect at once:
        - entry missing (SA removed) → fail, and the cached token is dropped;
        - entry changed (SA rotated) → cached token dropped, fresh login;
        - unchanged → the cached token is reused or refreshed.
        """
        key = _key(owner, sa_name)
        async with self._locks[key]:
            record = await asyncio.to_thread(
                self._store.read, owner.vault_user, sa_name
            )
            if record is None:
                self._invalidate(key)
                logger.warning(
                    "sa_not_registered", sa_name=sa_name, user=owner.vault_user
                )
                emit_audit_event(
                    _SA_TOKEN_FAILED,
                    sa_name=sa_name,
                    reason="not_registered",
                    outcome="failure",
                )
                raise SALoginFailed("Service account is not registered")
            fingerprint = _fingerprint(record.ciphertext)
            if self._fingerprints.get(key) != fingerprint:
                self._invalidate(key)  # rotated, or not cached yet
            cached = self._cache.get(key)
            if cached and not cached.expires_within(self._skew):
                return cached
            generation = self._generation[key]
            bundle = await self._refresh(cached) if cached else None
            if bundle is not None:
                # Emitted here rather than inside _refresh so the method
                # keeps its signature: the owner and SA name are only in
                # scope at this level.
                emit_audit_event(
                    _SA_TOKEN_REFRESHED,
                    sa_name=sa_name,
                    outcome="success",
                )
            if bundle is None:
                bundle, fingerprint = await self._fresh_login(owner, sa_name, record)
            # Removed or rotated locally while we awaited? Don't cache a stale
            # token. (No await between this check and the cache write.) This is
            # temporary: the retry reads the current vault entry, and fails
            # permanently there only if the SA was really removed.
            if self._generation[key] != generation:
                self._cache.pop(key, None)
                raise ServiceAccountChanged()
            self._cache[key] = bundle
            self._fingerprints[key] = fingerprint
            return bundle

    async def _refresh(self, cached: TokenBundle) -> TokenBundle | None:
        if not cached.can_refresh(self._skew):
            return None
        try:
            return await self._sso.refresh(cached.refresh_token)
        except SSOUnavailable:
            raise
        except SALoginFailed:
            return None  # refresh token rejected → fall through to a fresh login

    async def _fresh_login(
        self, owner: Owner, sa_name: str, record: ServiceAccountRecord
    ) -> tuple[TokenBundle, str]:
        """Log in with the stored credentials. Returns the token and fingerprint.

        Checks the token is for this realm. The LDAP service-account check is
        done at registration and when a schedule is created or its SA changed,
        not on every run.
        """
        try:
            decrypted = self._cipher.decrypt(record.ciphertext)
            bundle = await self._sso.login(decrypted.credentials)
            await self._claims(bundle)  # token must be for this agent's realm
        except Exception as exc:
            # Never the exception message: an SSO error body can echo the
            # submitted credentials back. Type only.
            emit_audit_event(
                _SA_TOKEN_FAILED,
                sa_name=sa_name,
                reason="login_rejected",
                error_type=type(exc).__name__,
                outcome="failure",
            )
            raise
        ciphertext = record.ciphertext
        if decrypted.used_previous_key:
            rewritten = await asyncio.to_thread(
                self._reencrypt,
                owner.vault_user,
                sa_name,
                decrypted.credentials,
                record.ciphertext,
            )
            ciphertext = rewritten or ciphertext  # our own rewrite isn't a rotation
        logger.info("sa_login_succeeded", sa_name=sa_name, user=owner.vault_user)
        emit_audit_event(
            _SA_TOKEN_ACQUIRED,
            sa_name=sa_name,
            outcome="success",
        )
        return bundle, _fingerprint(ciphertext)

    # ── Key rotation ─────────────────────────────────────────────────────────

    def reencrypt_all(self) -> int:
        """Move every file for this agent to the current key. Returns how many.

        Blocking: call it from a worker thread. Local only (no SSO). Files already on the current key are skipped, and a
        bad file is logged and skipped so one failure does not stop the rest.
        """
        count = 0
        for user in self._store.users():
            try:
                records = self._store.records(user)
            except Exception as exc:
                logger.warning(
                    "sa_reencrypt_failed", user=user, reason=type(exc).__name__
                )
                continue
            for record in records:
                try:
                    decrypted = self._cipher.decrypt(record.ciphertext)
                    if decrypted.used_previous_key and self._reencrypt(
                        user, record.sa_name, decrypted.credentials, record.ciphertext
                    ):
                        count += 1
                except Exception as exc:
                    logger.warning(
                        "sa_reencrypt_failed",
                        user=user,
                        sa_name=record.sa_name,
                        reason=type(exc).__name__,
                    )
        return count

    # ── internals ────────────────────────────────────────────────────────────

    def _invalidate(self, key: CacheKey) -> None:
        """Drop the cached token and stop in-flight logins from caching one."""
        self._generation[key] += 1
        self._cache.pop(key, None)
        self._fingerprints.pop(key, None)

    def _reencrypt(
        self, user: str, sa_name: str, credentials: SACredentials, read_ciphertext: str
    ) -> str | None:
        """Rewrite with the current key, only if the entry is unchanged since read.

        Returns the new ciphertext, or ``None`` (skipped) if it was removed or
        rotated meanwhile, so a stale snapshot never overwrites newer
        credentials.
        """
        record = ServiceAccountRecord(sa_name, self._cipher.encrypt(credentials))
        if not self._store.replace(user, record, expected=read_ciphertext):
            logger.info("sa_reencrypt_skipped_changed", user=user, sa_name=sa_name)
            return None
        logger.info("sa_ciphertext_reencrypted", user=user, sa_name=sa_name)
        return record.ciphertext

    async def _test_and_verify(
        self, sa_name: str, ciphertext: str, caller: Owner
    ) -> None:
        """Login, realm check, then service account check."""
        credentials = self._cipher.decrypt(ciphertext).credentials
        try:
            bundle = await self._sso.login(credentials)
        except SSOUnavailable:
            raise  # SSO's problem, not the credentials: 503, try again later
        except SALoginFailed:
            logger.warning(
                "sa_test_connection_failed", sa_name=sa_name, caller=caller.sub
            )
            _audit_sa_verification_failed(sa_name, "credentials_rejected")
            raise TestConnectionFailed() from None
        try:
            await self._verifier.verify(await self._claims(bundle))
        except SALoginFailed:
            logger.warning(
                "sa_token_realm_mismatch", sa_name=sa_name, caller=caller.sub
            )
            _audit_sa_verification_failed(sa_name, "realm_mismatch")
            raise TestConnectionFailed() from None
        except Exception as exc:
            logger.warning(
                "sa_verification_failed",
                sa_name=sa_name,
                caller=caller.sub,
                reason=type(exc).__name__,
            )
            _audit_sa_verification_failed(
                sa_name, "not_a_service_account", type(exc).__name__
            )
            raise

    async def _claims(self, bundle: TokenBundle) -> dict[str, Any]:
        """Validate the token against this agent's SSO realm."""
        try:
            return await asyncio.to_thread(self._decode_claims, bundle.access_token)
        except Exception as exc:
            raise SALoginFailed("SA token is not valid for this agent's realm") from exc


def _audit_sa_verification_failed(
    sa_name: str, reason: str, error_type: str | None = None
) -> None:
    """Record a rejected credential at registration or rotation.

    Registration and rotation test the credentials by logging in to SSO, so
    a rejection here is a failed token acquisition. Without this, a refused
    credential left only a structlog warning while every success produced an
    audit record -- an asymmetry an auditor reads as "nobody ever failed".

    No caller argument: every route that reaches here resolves its caller
    through the authorizer first, which binds the actor onto the audit
    context, and the emitter reads it from there. Same as the other
    ``_SA_TOKEN_FAILED`` emit in ``get_token``.
    """
    emit_audit_event(
        _SA_TOKEN_FAILED,
        sa_name=sa_name,
        reason=reason,
        error_type=error_type,
        outcome="failure",
    )


def _key(owner: Owner, sa_name: str) -> CacheKey:
    return (owner.sub, sa_name)


def _fingerprint(ciphertext: str) -> str:
    return hashlib.sha256(ciphertext.encode()).hexdigest()
