"""Identity for scheduled runs: owner owns the thread, service account runs it.

- broker:       registers SAs, issues SA tokens
- authorizer:   checks who may schedule and with which SA
- run_identity: builds the owner + SA context for each activity

``identity`` is built lazily, so importing this package needs no env vars.
"""

from __future__ import annotations

import asyncio
from functools import cached_property

import structlog

from deep_agent.temporal.identity.authorizer import CallerResolver, ScheduleAuthorizer
from deep_agent.temporal.identity.broker import (
    CredentialBroker,
    SlidingWindowRateLimiter,
)
from deep_agent.temporal.identity.cipher import CredentialCipher
from deep_agent.temporal.identity.constants import (
    SA_REGISTRATION_MAX_ATTEMPTS,
    SA_REGISTRATION_WINDOW_SECONDS,
    TOKEN_REFRESH_SKEW_SECONDS,
    VAULT_BACKEND_HASHICORP,
)
from deep_agent.temporal.identity.delegation import delegation_store
from deep_agent.temporal.identity.errors import SchedulingDisabled
from deep_agent.temporal.identity.hashicorp_vault import HashiCorpVaultStore
from deep_agent.temporal.identity.run_identity import ScheduledRunIdentity
from deep_agent.temporal.identity.settings import IdentitySettings
from deep_agent.temporal.identity.sso import SSOClient
from deep_agent.temporal.identity.vault import LocalVault, SecretStore
from deep_agent.temporal.identity.verifier import ServiceAccountVerifier


def _decode_claims(token: str) -> dict:
    from deep_agent.aegra.auth import _decode_token

    return _decode_token(token)


logger = structlog.get_logger()


class IdentityContainer:
    """Builds each component once, on first use."""

    @cached_property
    def settings(self) -> IdentitySettings:
        """Settings from the template config.

        Invalid scheduling settings disable scheduling (503) instead of
        crashing; nothing is cached until they load, so a fix takes effect.
        """
        try:
            return IdentitySettings.load()
        except (ValueError, RuntimeError) as exc:
            raise SchedulingDisabled(f"Scheduled runs are disabled: {exc}") from None

    @cached_property
    def broker(self) -> CredentialBroker:
        """Credential broker."""
        from deep_agent.src.ldap.service import is_service_account

        s = self.settings
        return CredentialBroker(
            store=self._store(s),
            cipher=CredentialCipher(s.encryption_key, s.encryption_key_previous),
            sso=SSOClient(
                s.sso_issuer_url,
                s.sso_client_id,
                s.sso_client_secret,
                token_url=s.sso_token_url,
            ),
            verifier=ServiceAccountVerifier(ldap_lookup=is_service_account),
            claims_decoder=_decode_claims,
            rate_limiter=SlidingWindowRateLimiter(
                SA_REGISTRATION_MAX_ATTEMPTS, SA_REGISTRATION_WINDOW_SECONDS
            ),
            refresh_skew_seconds=TOKEN_REFRESH_SKEW_SECONDS,
        )

    @staticmethod
    def _store(s: IdentitySettings) -> SecretStore:
        """Vault KV v2 when configured, otherwise the local folder."""
        if s.vault_backend == VAULT_BACKEND_HASHICORP and s.vault_config is not None:
            return HashiCorpVaultStore(s.vault_config)
        return LocalVault(s.vault_path, s.vault_token, s.namespace)

    async def reencrypt_on_startup(self) -> None:
        """After a key rotation, move this agent's SA files to the new key.

        Runs only when the previous key is set. Never raises: startup goes on,
        and any file missed here is re-encrypted on its next fresh login.
        """
        try:
            s = self.settings
            if not s.encryption_key_previous:
                return
            if not s.encryption_key:
                logger.error("sa_ciphertext_rotation_skipped", reason="no current key")
                return
            count = await asyncio.to_thread(self.broker.reencrypt_all)
            logger.info("sa_ciphertext_rotated", count=count)
        except SchedulingDisabled as exc:
            logger.error("scheduling_disabled", reason=str(exc))  # agent keeps starting
        except Exception:
            logger.exception("sa_ciphertext_rotation_failed")

    @cached_property
    def authorizer(self) -> ScheduleAuthorizer:
        """Schedule and SA authorizer."""
        return ScheduleAuthorizer(self.broker, CallerResolver())

    @cached_property
    def run_identity(self) -> ScheduledRunIdentity:
        """Run identity used by activities."""
        return ScheduledRunIdentity(self.broker, delegation_store)


identity = IdentityContainer()

__all__ = ["IdentityContainer", "identity", "delegation_store"]
