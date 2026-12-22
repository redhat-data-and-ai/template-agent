"""Unit tests for the scheduled-run identity package."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from cryptography.fernet import Fernet

from deep_agent.src.ldap.service import ServiceAccountCheck
from deep_agent.temporal.identity.broker import (
    CredentialBroker,
    SlidingWindowRateLimiter,
)
from deep_agent.temporal.identity.cipher import CredentialCipher
from deep_agent.temporal.identity.constants import (
    DELEGATION_HEADER,
)
from deep_agent.temporal.identity.delegation import DelegationStore
from deep_agent.temporal.identity.entities import (
    AgentNamespace,
    Caller,
    Owner,
    RolePolicy,
    RunReference,
    SACredentials,
    ServiceAccountRecord,
    TokenBundle,
)
from deep_agent.temporal.identity.errors import (
    AccessDenied,
    CredentialDecryptionFailed,
    InvalidServiceAccountName,
    InvalidVaultUser,
    PersonalAccountRejected,
    RateLimited,
    SALoginFailed,
    SchedulingDisabled,
    ServiceAccountChanged,
    ServiceAccountExists,
    ServiceAccountForbidden,
    StoredRecordInvalid,
    TestConnectionFailed,
    VaultAccessDenied,
)
from deep_agent.temporal.identity.run_identity import ScheduledRunIdentity
from deep_agent.temporal.identity.vault import LocalVault
from deep_agent.temporal.identity.verifier import ServiceAccountVerifier

VAULT_TOKEN = "vault-token"
NAMESPACE = AgentNamespace(agent="agent", org="aurora")
ALICE = Owner(
    sub="alice-sub", email="alice@example.com", preferred_username="alice", name="Alice"
)
BOB = Owner(sub="bob-sub", email="bob@example.com", preferred_username="bob")
SA_CLAIMS = {
    "sub": "sa-sub",
    "preferred_username": "team+bot",
    "email": "team+bot@example.com",
    "sn": "service account",
}


def _verifier(
    ldap: ServiceAccountCheck = ServiceAccountCheck.UNAVAILABLE,
) -> ServiceAccountVerifier:
    """Verifier with a fixed LDAP verdict (default: LDAP down → token decides)."""
    return ServiceAccountVerifier(ldap_lookup=AsyncMock(return_value=ldap))


CREDS = SACredentials(username="team+bot", password="s3cret")


def _bundle(ttl: float = 300, refresh: str = "rt") -> TokenBundle:
    return TokenBundle(
        access_token="sa-at", refresh_token=refresh, expires_at=time.time() + ttl
    )


@pytest.fixture
def vault(tmp_path):
    LocalVault.initialize(tmp_path, VAULT_TOKEN)
    return LocalVault(tmp_path, VAULT_TOKEN, NAMESPACE)


@pytest.fixture
def cipher():
    return CredentialCipher(Fernet.generate_key().decode())


@pytest.fixture
def sso():
    client = MagicMock()
    client.login = AsyncMock(return_value=_bundle())
    client.refresh = AsyncMock(return_value=_bundle())
    return client


@pytest.fixture
def broker(vault, cipher, sso):
    return CredentialBroker(
        store=vault,
        cipher=cipher,
        sso=sso,
        verifier=_verifier(),
        claims_decoder=lambda _token: dict(SA_CLAIMS),
        rate_limiter=SlidingWindowRateLimiter(max_attempts=3, window_seconds=60),
        refresh_skew_seconds=60,
    )


# ── Vault, cipher, verifier ──────────────────────────────────────────────────


class TestAgentNamespace:
    def test_with_org(self):
        assert AgentNamespace("agent", "aurora").path_parts == ("aurora", "agent")

    def test_without_org(self):
        assert AgentNamespace("agent").path_parts == ("agent",)


class TestLocalVault:
    def test_round_trip(self, vault):
        record = ServiceAccountRecord("team-bot", "cipher")
        vault.write("alice", record)
        assert vault.read("alice", "team-bot") == record
        assert vault.records("alice") == [record]
        assert vault.delete("alice", "team-bot") is True
        assert vault.read("alice", "team-bot") is None

    def test_users_are_isolated(self, vault):
        vault.write("alice", ServiceAccountRecord("team-bot", "alice-copy"))
        vault.write("bob", ServiceAccountRecord("team-bot", "bob-copy"))
        assert vault.read("alice", "team-bot").ciphertext == "alice-copy"
        assert vault.read("bob", "team-bot").ciphertext == "bob-copy"
        assert vault.records("carol") == []

    def test_path_with_org(self, vault, tmp_path):
        vault.write("alice", ServiceAccountRecord("team-bot", "cipher"))
        path = tmp_path / "aurora" / "agent" / "alice" / "team-bot.json"
        assert path.stat().st_mode & 0o777 == 0o600
        assert path.read_text() == '{"ciphertext": "cipher"}'

    def test_path_without_org(self, tmp_path):
        LocalVault.initialize(tmp_path, VAULT_TOKEN)
        vault = LocalVault(tmp_path, VAULT_TOKEN, AgentNamespace(agent="agent"))
        vault.write("alice", ServiceAccountRecord("team-bot", "cipher"))
        # "_" stands in for the missing org, so "agent" and "<org>/agent" never overlap
        assert (tmp_path / "_" / "agent" / "alice" / "team-bot.json").exists()

    def test_wrong_token_denied(self, tmp_path, vault):
        vault = LocalVault(tmp_path, "wrong", NAMESPACE)
        with pytest.raises(VaultAccessDenied):
            vault.read("alice", "team-bot")

    def test_uninitialised_vault_denied(self, tmp_path):
        vault = LocalVault(tmp_path / "nope", VAULT_TOKEN, NAMESPACE)
        with pytest.raises(VaultAccessDenied):
            vault.records("alice")

    @pytest.mark.parametrize("bad", ["../escape", "a/b", "", "UPPER", "team-bot\n"])
    def test_rejects_unsafe_sa_names(self, vault, bad):
        with pytest.raises(InvalidServiceAccountName):
            vault.read("alice", bad)

    @pytest.mark.parametrize("bad", ["..", ".", "a/b", "", "../alice", "alice\n"])
    def test_rejects_unsafe_usernames(self, vault, bad):
        with pytest.raises(InvalidVaultUser):
            vault.read(bad, "team-bot")


class TestCredentialCipher:
    def test_round_trip(self, cipher):
        result = cipher.decrypt(cipher.encrypt(CREDS))
        assert result.credentials == CREDS
        assert result.used_previous_key is False

    def test_previous_key_accepted_during_rotation(self):
        old, new = Fernet.generate_key().decode(), Fernet.generate_key().decode()
        ciphertext = CredentialCipher(old).encrypt(CREDS)
        result = CredentialCipher(new, previous_key=old).decrypt(ciphertext)
        assert result.credentials == CREDS
        assert result.used_previous_key is True

    def test_unknown_key_fails(self, cipher):
        other = CredentialCipher(Fernet.generate_key().decode())
        encrypted = other.encrypt(CREDS)
        with pytest.raises(CredentialDecryptionFailed):
            cipher.decrypt(encrypted)

    def test_password_not_in_repr(self):
        assert "s3cret" not in repr(CREDS)


class TestServiceAccountVerifier:
    HUMAN = {"preferred_username": "alice", "sn": "Doe", "family_name": "Doe"}
    SA_TOKEN = {"preferred_username": "bot", "sn": "service account"}

    async def test_ldap_yes_passes(self):
        lookup = AsyncMock(return_value=ServiceAccountCheck.YES)
        await ServiceAccountVerifier(lookup).verify(self.HUMAN)  # token ignored
        lookup.assert_awaited_once_with("alice")

    async def test_ldap_no_is_final(self):
        verifier = _verifier(ServiceAccountCheck.NO)
        with pytest.raises(PersonalAccountRejected):
            await verifier.verify(self.SA_TOKEN)

    @pytest.mark.parametrize(
        "claims",
        [
            {"preferred_username": "bot", "sn": "service account"},
            {"preferred_username": "bot", "family_name": "Service Account"},
            {"preferred_username": "bot", "sn": "  SERVICE ACCOUNT "},
        ],
    )
    async def test_ldap_down_falls_back_to_token(self, claims):
        await _verifier(ServiceAccountCheck.UNAVAILABLE).verify(claims)

    @pytest.mark.parametrize(
        "claims",
        [
            {"preferred_username": "alice", "sn": "Doe"},
            {"preferred_username": "alice"},
            {"preferred_username": "alice", "sn": "service account team"},
        ],
    )
    async def test_ldap_down_and_token_not_sa_rejected(self, claims):
        verifier = _verifier(ServiceAccountCheck.UNAVAILABLE)
        with pytest.raises(PersonalAccountRejected):
            await verifier.verify(claims)

    async def test_not_configured_refuses_even_with_sa_token(self):
        verifier = _verifier(ServiceAccountCheck.NOT_CONFIGURED)
        with pytest.raises(SchedulingDisabled, match="not configured") as exc:
            await verifier.verify(self.SA_TOKEN)
        assert exc.value.status_code == 503


# ── Register / rotate / remove ─────────────────────────────────────────────


class TestRegistration:
    async def test_register_stores_ciphertext_in_callers_folder(
        self, broker, vault, cipher
    ):
        ciphertext = cipher.encrypt(CREDS)
        await broker.register("team-bot", ciphertext, ALICE)
        # Folder = the owner's sub, not the username
        assert vault.read("alice-sub", "team-bot").ciphertext == ciphertext
        assert vault.read("alice", "team-bot") is None
        assert vault.read("bob-sub", "team-bot") is None

    async def test_failed_login_stores_nothing(self, broker, vault, cipher, sso):
        sso.login.side_effect = SALoginFailed()
        encrypted = cipher.encrypt(CREDS)
        with pytest.raises(TestConnectionFailed):
            await broker.register("team-bot", encrypted, ALICE)
        assert vault.read("alice", "team-bot") is None

    async def test_sso_down_is_503_not_bad_credentials(
        self, broker, vault, cipher, sso
    ):
        from deep_agent.temporal.identity.errors import SSOUnavailable

        sso.login.side_effect = SSOUnavailable("SSO grant failed: ConnectTimeout")
        encrypted = cipher.encrypt(CREDS)
        with pytest.raises(SSOUnavailable) as exc:
            await broker.register("team-bot", encrypted, ALICE)
        assert exc.value.status_code == 503
        assert vault.read("alice-sub", "team-bot") is None

    async def test_personal_account_stores_nothing(self, broker, vault, cipher):
        broker._decode_claims = lambda _t: {"sub": "x", "email": "alice@example.com"}
        encrypted = cipher.encrypt(CREDS)
        with pytest.raises(PersonalAccountRejected):
            await broker.register("team-bot", encrypted, ALICE)
        assert vault.read("alice", "team-bot") is None

    async def test_wrong_realm_token_is_test_connection_failure(self, broker, cipher):
        def bad_decoder(_t):
            raise ValueError("bad issuer")

        broker._decode_claims = bad_decoder
        encrypted = cipher.encrypt(CREDS)
        with pytest.raises(TestConnectionFailed):
            await broker.register("team-bot", encrypted, ALICE)

    async def test_same_name_twice_for_same_user_conflicts(self, broker, cipher):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        encrypted = cipher.encrypt(CREDS)
        with pytest.raises(ServiceAccountExists):
            await broker.register("team-bot", encrypted, ALICE)

    async def test_two_users_can_register_the_same_sa(self, broker, vault, cipher):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        await broker.register("team-bot", cipher.encrypt(CREDS), BOB)
        assert vault.read("alice-sub", "team-bot") is not None
        assert vault.read("bob-sub", "team-bot") is not None

    async def test_missing_sub_rejected(self, broker, cipher):
        encrypted = cipher.encrypt(CREDS)
        owner = Owner(sub="", preferred_username="x")
        with pytest.raises(InvalidVaultUser):
            await broker.register("team-bot", encrypted, owner)

    async def test_rate_limited_per_caller(self, broker, cipher, sso):
        sso.login.side_effect = SALoginFailed()
        for _ in range(3):
            encrypted_credentials = cipher.encrypt(CREDS)
            with pytest.raises(TestConnectionFailed):
                await broker.register("team-bot", encrypted_credentials, ALICE)
        encrypted = cipher.encrypt(CREDS)
        with pytest.raises(RateLimited):
            await broker.register("team-bot", encrypted, ALICE)


class TestManagement:
    async def _registered(self, broker, cipher):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)

    async def test_others_cannot_see_or_use(self, broker, cipher):
        await self._registered(broker, cipher)
        assert [r.sa_name for r in await broker.list_usable(ALICE)] == ["team-bot"]
        assert await broker.list_usable(BOB) == []
        with pytest.raises(ServiceAccountForbidden):
            await broker.ensure_can_use("team-bot", BOB)

    async def test_others_cannot_rotate_or_remove(self, broker, cipher):
        await self._registered(broker, cipher)
        encrypted = cipher.encrypt(CREDS)
        with pytest.raises(ServiceAccountForbidden):
            await broker.update("team-bot", encrypted, BOB)
        with pytest.raises(ServiceAccountForbidden):
            await broker.remove("team-bot", BOB)

    async def test_unknown_sa_is_forbidden(self, broker):
        with pytest.raises(ServiceAccountForbidden):
            await broker.ensure_can_use("ghost", ALICE)

    async def test_rotate_evicts_only_callers_cached_token(self, broker, cipher, sso):
        await self._registered(broker, cipher)
        await broker.register("team-bot", cipher.encrypt(CREDS), BOB)
        await broker.get_token(ALICE, "team-bot")
        await broker.get_token(BOB, "team-bot")
        await broker.update("team-bot", cipher.encrypt(CREDS), ALICE)
        assert (BOB.sub, "team-bot") in broker._cache
        sso.login.reset_mock()
        await broker.get_token(BOB, "team-bot")
        sso.login.assert_not_awaited()  # Bob served from cache
        await broker.get_token(ALICE, "team-bot")
        sso.login.assert_awaited_once()  # Alice logs in again

    async def test_remove(self, broker, cipher, vault):
        await self._registered(broker, cipher)
        await broker.remove("team-bot", ALICE)
        assert vault.read("alice", "team-bot") is None


# ── Tokens ───────────────────────────────────────────────────────────────────


class TestGetToken:
    async def _registered(self, broker, cipher, sso):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        sso.login.reset_mock()

    async def test_cached_token_reused(self, broker, cipher, sso):
        await self._registered(broker, cipher, sso)
        first = await broker.get_token(ALICE, "team-bot")
        assert await broker.get_token(ALICE, "team-bot") is first
        sso.login.assert_awaited_once()

    async def test_cache_is_per_user(self, broker, cipher, sso):
        await self._registered(broker, cipher, sso)
        await broker.register("team-bot", cipher.encrypt(CREDS), BOB)
        sso.login.reset_mock()
        await broker.get_token(ALICE, "team-bot")
        await broker.get_token(BOB, "team-bot")
        assert sso.login.await_count == 2

    async def test_reads_owners_folder_only(self, broker, cipher, sso):
        await self._registered(broker, cipher, sso)
        with pytest.raises(SALoginFailed):
            await broker.get_token(BOB, "team-bot")

    async def test_near_expiry_refreshes(self, broker, cipher, sso):
        await self._registered(broker, cipher, sso)
        sso.login.return_value = _bundle(ttl=10)  # inside the 60s skew
        await broker.get_token(ALICE, "team-bot")
        await broker.get_token(ALICE, "team-bot")
        sso.refresh.assert_awaited_once_with("rt")

    async def test_cache_hit_emits_no_audit_event(self, broker, cipher, sso):
        """RHITAIF-2076 volume guard.

        get_token runs on every activity, and a 30-minute workflow polls
        every five seconds. Auditing cache hits would be hundreds of events
        per run against a cluster-wide index, so only a real SSO round trip
        may emit.
        """
        await self._registered(broker, cipher, sso)

        with patch("deep_agent.temporal.identity.broker.emit_audit_event") as emit:
            await broker.get_token(ALICE, "team-bot")  # cold: hits SSO
            acquired = [c.args[0] for c in emit.call_args_list]

            emit.reset_mock()
            await broker.get_token(ALICE, "team-bot")  # cached
            await broker.get_token(ALICE, "team-bot")  # cached
            cached_calls = emit.call_args_list

        assert acquired == ["temporal_sa_token_acquired"]
        assert cached_calls == []

    async def test_unregistered_sa_is_audited_as_failure(self, broker):
        with (
            patch("deep_agent.temporal.identity.broker.emit_audit_event") as emit,
            pytest.raises(SALoginFailed),
        ):
            await broker.get_token(ALICE, "never-registered")

        assert emit.call_args.args[0] == "temporal_sa_token_failed"
        assert emit.call_args.kwargs["reason"] == "not_registered"
        assert emit.call_args.kwargs["outcome"] == "failure"

    async def test_refresh_failure_falls_back_to_fresh_login(self, broker, cipher, sso):
        await self._registered(broker, cipher, sso)
        sso.login.return_value = _bundle(ttl=10)
        sso.refresh.side_effect = SALoginFailed()
        await broker.get_token(ALICE, "team-bot")
        await broker.get_token(ALICE, "team-bot")
        assert sso.login.await_count == 2

    async def test_removed_sa_fails_no_fallback(self, broker):
        with pytest.raises(SALoginFailed):
            await broker.get_token(ALICE, "ghost")

    async def test_run_login_does_not_recheck_ldap(self, broker, cipher, sso):
        """The SA check runs at registration and schedule creation, not per run."""
        await self._registered(broker, cipher, sso)
        broker._verifier = MagicMock(verify=AsyncMock(side_effect=AssertionError))
        await broker.get_token(ALICE, "team-bot")

    async def test_run_login_still_checks_realm(self, broker, cipher, sso):
        await self._registered(broker, cipher, sso)

        def wrong_realm(_t):
            raise ValueError("bad issuer")

        broker._decode_claims = wrong_realm
        with pytest.raises(SALoginFailed, match="realm"):
            await broker.get_token(ALICE, "team-bot")

    async def test_vault_is_read_on_every_call(self, broker, vault, cipher, sso):
        await self._registered(broker, cipher, sso)
        with patch.object(vault, "read", wraps=vault.read) as read:
            await broker.get_token(ALICE, "team-bot")
            await broker.get_token(ALICE, "team-bot")
        assert read.call_count == 2
        sso.login.assert_awaited_once()  # unchanged entry → cached token reused

    async def test_removed_on_another_pod_takes_effect_at_once(
        self, broker, vault, cipher, sso
    ):
        await self._registered(broker, cipher, sso)
        await broker.get_token(ALICE, "team-bot")  # cached here
        vault.delete("alice-sub", "team-bot")  # removed via another pod
        with pytest.raises(SALoginFailed, match="not registered"):
            await broker.get_token(ALICE, "team-bot")
        assert not broker._cache

    async def test_rotated_on_another_pod_forces_fresh_login(
        self, broker, vault, cipher, sso
    ):
        await self._registered(broker, cipher, sso)
        await broker.get_token(ALICE, "team-bot")
        rotated = SACredentials(username="team+bot", password="new-password")
        vault.write(
            "alice-sub", ServiceAccountRecord("team-bot", cipher.encrypt(rotated))
        )  # rotated via another pod
        await broker.get_token(ALICE, "team-bot")
        assert sso.login.await_count == 2
        assert sso.login.await_args.args[0] == rotated

    async def test_old_key_ciphertext_reencrypted(self, vault, sso):
        old, new = Fernet.generate_key().decode(), Fernet.generate_key().decode()
        old_ct = CredentialCipher(old).encrypt(CREDS)
        vault.write("alice-sub", ServiceAccountRecord("team-bot", old_ct))
        broker = CredentialBroker(
            store=vault,
            cipher=CredentialCipher(new, previous_key=old),
            sso=sso,
            verifier=_verifier(),
            claims_decoder=lambda _t: dict(SA_CLAIMS),
            rate_limiter=SlidingWindowRateLimiter(3, 60),
            refresh_skew_seconds=60,
        )
        await broker.get_token(ALICE, "team-bot")
        new_ct = vault.read("alice-sub", "team-bot").ciphertext
        assert new_ct != old_ct
        assert CredentialCipher(new).decrypt(new_ct).credentials == CREDS
        # Our own re-encryption is not a rotation: the cached token is kept.
        await broker.get_token(ALICE, "team-bot")
        sso.login.assert_awaited_once()


class TestVerifyUsable:
    """Full check when a schedule is created or its SA changed."""

    async def test_registered_sa_passes(self, broker, cipher):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        await broker.verify_usable("team-bot", ALICE)

    async def test_not_in_owners_folder_is_403(self, broker, cipher):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        with pytest.raises(ServiceAccountForbidden):
            await broker.verify_usable("team-bot", BOB)

    async def test_credentials_no_longer_work(self, broker, cipher, sso):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        sso.login.side_effect = SALoginFailed()
        with pytest.raises(TestConnectionFailed):
            await broker.verify_usable("team-bot", ALICE)

    async def test_no_longer_a_service_account(self, broker, cipher):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        broker._decode_claims = lambda _t: {"sub": "x", "email": "someone@example.com"}
        with pytest.raises(PersonalAccountRejected):
            await broker.verify_usable("team-bot", ALICE)


# ── Authorization ────────────────────────────────────────────────────────────


class TestScheduleAuthorizer:
    def _authorizer(self, broker, caller):
        from deep_agent.temporal.identity.authorizer import ScheduleAuthorizer

        resolver = MagicMock()
        resolver.resolve = AsyncMock(return_value=caller)
        return ScheduleAuthorizer(broker, resolver)

    async def test_sa_required(self, broker):
        from deep_agent.temporal.identity.errors import ServiceAccountRequired

        caller = Caller(ALICE, None)
        authorizer = self._authorizer(broker, caller)
        request = MagicMock()
        with pytest.raises(ServiceAccountRequired):
            await authorizer.authorize_schedule(request, "")

    async def test_owner_comes_from_caller(self, broker, cipher):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        owner = await self._authorizer(broker, Caller(ALICE, None)).authorize_schedule(
            MagicMock(), "team-bot"
        )
        assert owner == ALICE

    async def test_sa_checked_in_given_owners_folder(self, broker, cipher):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        authorizer = self._authorizer(broker, Caller(ALICE, None))
        await authorizer.authorize_sa_for(ALICE, "team-bot")
        with pytest.raises(ServiceAccountForbidden):
            await authorizer.authorize_sa_for(BOB, "team-bot")

    async def test_cannot_use_someone_elses_sa(self, broker, cipher):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        caller = Caller(BOB, None)
        authorizer = self._authorizer(broker, caller)
        request = MagicMock()
        with pytest.raises(ServiceAccountForbidden):
            await authorizer.authorize_schedule(request, "team-bot")

    async def test_owner_manages_own_schedule(self, broker):
        await self._authorizer(broker, Caller(ALICE, "builders")).authorize_manage(
            MagicMock(), "alice-sub"
        )

    @pytest.mark.parametrize("role", ["owners", "admins", "builders"])
    async def test_nobody_manages_someone_elses_schedule(self, broker, role):
        caller = Caller(BOB, role)
        authorizer = self._authorizer(broker, caller)
        request = MagicMock()
        with pytest.raises(ServiceAccountForbidden):
            await authorizer.authorize_manage(request, "alice-sub")

    async def test_schedule_without_owner_cannot_be_managed(self, broker):
        caller = Caller(ALICE, "owners")
        authorizer = self._authorizer(broker, caller)
        request = MagicMock()
        with pytest.raises(ServiceAccountForbidden):
            await authorizer.authorize_manage(request, "")

    @pytest.mark.parametrize("role", ["owners", "admins", "builders", None])
    async def test_developers_may_schedule(self, broker, cipher, role):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        await self._authorizer(broker, Caller(ALICE, role)).authorize_schedule(
            MagicMock(), "team-bot"
        )

    async def test_plain_users_cannot_schedule(self, broker, cipher):
        from deep_agent.temporal.identity.errors import DeveloperAccessRequired

        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        caller = Caller(ALICE, "users")
        authorizer = self._authorizer(broker, caller)
        request = MagicMock()
        with pytest.raises(DeveloperAccessRequired):
            await authorizer.authorize_schedule(request, "team-bot")

    async def test_plain_users_cannot_manage_even_own_schedule(self, broker):
        from deep_agent.temporal.identity.errors import DeveloperAccessRequired

        caller = Caller(ALICE, "users")
        authorizer = self._authorizer(broker, caller)
        request = MagicMock()
        with pytest.raises(DeveloperAccessRequired):
            await authorizer.authorize_manage(request, "alice-sub")

    async def test_resolver_rejects_ldap_denied(self):
        from deep_agent.temporal.identity.authorizer import CallerResolver

        request = MagicMock()
        request.headers = {"authorization": "Bearer tok"}
        resolver = CallerResolver()
        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", True),
            patch(
                "deep_agent.aegra.auth._decode_token", return_value={"sub": "alice-sub"}
            ),
            patch(
                "deep_agent.aegra.auth._resolve_ldap_role",
                AsyncMock(return_value="denied"),
            ),
            pytest.raises(AccessDenied),
        ):
            await resolver.resolve(request)


# ── Delegation ───────────────────────────────────────────────────────────────


class FakeRedis:
    """In-memory stand-in for the ``cache_*`` helpers, with TTL and outages."""

    def __init__(self) -> None:
        self.data: dict[str, tuple[str, float]] = {}
        self.down = False

    def set(self, key: str, value: str, ttl: int) -> bool:
        if self.down:
            return False
        self.data[key] = (value, time.time() + ttl)
        return True

    def get(self, key: str) -> str | None:
        if self.down:
            return None
        value, expires = self.data.get(key, ("", 0.0))
        return value if value and time.time() < expires else None

    def delete(self, key: str) -> bool:
        if self.down:
            return False
        self.data.pop(key, None)
        return True


def _store(redis: FakeRedis, ttl: int = 300, **kwargs) -> DelegationStore:
    kwargs.setdefault("encrypt", lambda text: "enc:" + text[::-1])
    kwargs.setdefault("decrypt", lambda text: text.removeprefix("enc:")[::-1])
    return DelegationStore(
        ttl,
        cache_set=redis.set,
        cache_get=redis.get,
        cache_delete=redis.delete,
        **kwargs,
    )


class TestDelegationStore:
    async def test_issue_resolve_revoke(self):
        store = _store(FakeRedis())
        ticket = await store.issue({"identity": "alice-sub"})
        assert await store.resolve(ticket) == {"identity": "alice-sub"}
        await store.revoke(ticket)
        with pytest.raises(PermissionError):
            await store.resolve(ticket)

    async def test_redis_holds_hashed_key_and_encrypted_value(self):
        redis = FakeRedis()
        ticket = await _store(redis).issue(
            {"identity": "alice-sub", "access_token": "sa-at"}
        )
        ((key, (value, _)),) = redis.data.items()
        assert key == "sched_delegation:" + hashlib.sha256(ticket.encode()).hexdigest()
        assert ticket not in key
        assert "sa-at" not in value
        assert value.startswith("enc:")

    async def test_unknown_expired_and_tampered_tickets_rejected(self):
        redis = FakeRedis()
        expired = await _store(redis, ttl=0).issue({"identity": "alice-sub"})
        store = _store(redis)
        for ticket in (expired, "forged"):
            with pytest.raises(PermissionError):
                await store.resolve(ticket)
        good = await store.issue({"identity": "alice-sub"})
        redis.data = {k: ("garbage", e) for k, (_, e) in redis.data.items()}
        with pytest.raises(PermissionError):
            await store.resolve(good)

    async def test_works_across_processes(self):
        """A ticket issued by one process resolves in another (shared Redis)."""
        redis = FakeRedis()
        ticket = await _store(redis).issue({"identity": "alice-sub"})
        assert (await _store(redis).resolve(ticket))["identity"] == "alice-sub"

    async def test_redis_down_on_issue_is_temporary(self):
        from deep_agent.temporal.identity.errors import DelegationUnavailable

        redis = FakeRedis()
        redis.down = True
        store = _store(redis)
        with pytest.raises(DelegationUnavailable) as exc:
            await store.issue({"identity": "alice-sub"})
        assert exc.value.status_code == 503

    async def test_missing_encryption_key_is_temporary(self):
        from deep_agent.temporal.identity.errors import DelegationUnavailable

        def no_key(_: str) -> str:
            raise ValueError("MCP_TOKEN_ENCRYPTION_KEY not set")

        redis = FakeRedis()
        store = _store(redis, encrypt=no_key)
        with pytest.raises(DelegationUnavailable, match="MCP_TOKEN_ENCRYPTION_KEY"):
            await store.issue({"identity": "a"})

    async def test_redis_down_on_resolve_fails_closed(self):
        redis = FakeRedis()
        store = _store(redis)
        ticket = await store.issue({"identity": "alice-sub"})
        redis.down = True
        with pytest.raises(PermissionError):
            await store.resolve(ticket)

    async def test_revoke_never_raises(self):
        redis = FakeRedis()
        store = _store(redis)
        ticket = await store.issue({"identity": "alice-sub"})
        redis.down = True
        await store.revoke(ticket)  # left to expire


class TestScheduledRunIdentity:
    async def test_user_is_owner_with_sa_token(self):
        with patch(
            "deep_agent.aegra.auth._resolve_ldap_role",
            AsyncMock(return_value="builders"),
        ):
            user = await ScheduledRunIdentity.build_user(ALICE, "team-bot", _bundle())
        assert user["identity"] == "alice-sub"  # → ThreadORM.user_id
        assert user["email"] == "alice@example.com"
        assert user["access_token"] == "sa-at"  # → MCP/model + personalization
        assert user["actor"] == "team-bot"
        assert user["ldap_role"] == "builders"

    async def test_owner_no_longer_developer_fails(self):
        from deep_agent.temporal.identity.errors import DeveloperAccessRequired

        bundle = _bundle()
        with (
            patch(
                "deep_agent.aegra.auth._resolve_ldap_role",
                AsyncMock(return_value="users"),
            ),
            pytest.raises(DeveloperAccessRequired),
        ):
            await ScheduledRunIdentity.build_user(ALICE, "team-bot", bundle)

    async def test_owner_lost_access_fails(self):
        bundle = _bundle()
        with (
            patch(
                "deep_agent.aegra.auth._resolve_ldap_role",
                AsyncMock(return_value="denied"),
            ),
            pytest.raises(AccessDenied),
        ):
            await ScheduledRunIdentity.build_user(ALICE, "team-bot", bundle)

    async def test_headers_ticket_revoked_after_block(self):
        store = _store(FakeRedis())
        broker = MagicMock()
        broker.get_token = AsyncMock(return_value=_bundle())
        run_identity = ScheduledRunIdentity(broker, store)
        with patch(
            "deep_agent.aegra.auth._resolve_ldap_role", AsyncMock(return_value=None)
        ):
            async with run_identity.headers(ALICE, "team-bot") as headers:
                ticket = headers[DELEGATION_HEADER]
                assert (await store.resolve(ticket))["identity"] == "alice-sub"
        with pytest.raises(PermissionError):
            await store.resolve(ticket)

    def test_thread_id_is_deterministic_per_run_and_step(self):
        ref = RunReference("sched-a", "wf-a", "run-1", "invoke")
        same = ScheduledRunIdentity.thread_id(ref)
        assert same == ScheduledRunIdentity.thread_id(ref)
        assert same != ScheduledRunIdentity.thread_id(
            RunReference("sched-a", "wf-a", "run-2", "invoke")
        )

    def test_thread_metadata(self):
        ref = RunReference("sched-a", "wf-a", "run-1", "invoke")
        meta = ScheduledRunIdentity.thread_metadata(ALICE, "team-bot", ref)
        assert meta == {
            "user_identity": "alice",
            "owner": "alice-sub",
            "source": "temporal_workflow",
            "actor": "team-bot",
            "schedule_id": "sched-a",
            "workflow_run_id": "run-1",
        }


class TestAuthPyDelegationBranch:
    async def test_ticket_resolves_to_owner_user(self):
        from deep_agent.aegra import auth

        store = _store(FakeRedis())
        ticket = await store.issue({"identity": "alice-sub", "actor": "team-bot"})
        with patch.object(auth, "delegation_store", store):
            user = await auth.authenticate({DELEGATION_HEADER: ticket})
        assert user["identity"] == "alice-sub"

    async def test_forged_ticket_rejected(self):
        from deep_agent.aegra import auth

        with (
            patch.object(auth, "delegation_store", _store(FakeRedis())),
            pytest.raises(PermissionError),
        ):
            await auth.authenticate({DELEGATION_HEADER: "forged"})


class TestIdentitySettings:
    def _load(self, **overrides):
        from deep_agent.temporal.identity.settings import IdentitySettings

        app = MagicMock(
            SCHEDULE_VAULT_PATH=".vault",
            SCHEDULE_VAULT_TOKEN="vt",
            SA_CREDENTIAL_ENCRYPTION_KEY=" k ",
            SA_CREDENTIAL_ENCRYPTION_KEY_PREVIOUS=None,
            DEPLOYED_AGENT_NAME="sales-agent",
            DEPLOYED_AGENT_ORG="",
            AGENT_PORT=5002,
            SCHEDULE_VAULT_BACKEND="local",
            SCHEDULE_VAULT_ADDR="",
            SCHEDULE_VAULT_KV_MOUNT="secret",
            SCHEDULE_VAULT_K8S_ROLE="",
            SCHEDULE_VAULT_K8S_AUTH_MOUNT="kubernetes",
            SCHEDULE_VAULT_ROLE_ID="",
            SCHEDULE_VAULT_APPROLE_MOUNT="approle",
            SCHEDULE_VAULT_NAMESPACE="",
            SCHEDULE_VAULT_TLS_VERIFY=True,
        )
        for key, value in overrides.items():
            setattr(app, key, value)
        with (
            patch("deep_agent.src.settings.settings", app),
            patch("deep_agent.aegra.auth.SSO_ISSUER_URL", "https://sso/realms/x/"),
            patch("deep_agent.aegra.auth.SSO_CLIENT_ID", "agent-client"),
            patch("deep_agent.aegra.auth.SSO_CLIENT_SECRET", "s"),
        ):
            return IdentitySettings.load()

    def _hashicorp(self, **overrides):
        overrides.setdefault("SCHEDULE_VAULT_PATH", "")
        return self._load(SCHEDULE_VAULT_BACKEND="hashicorp", **overrides)

    def test_vault_defaults(self):
        s = self._load()
        assert s.vault_backend == "local"
        assert s.vault_config is None  # local: path and token are the folder's
        assert str(s.vault_path) == ".vault"
        h = self._hashicorp()
        assert h.vault_config.prefix == "_/sales-agent/sa"
        assert h.vault_config.mount == "secret"

    def test_local_path_defaults_to_dot_vault(self):
        assert str(self._load(SCHEDULE_VAULT_PATH="").vault_path) == ".vault"
        assert str(self._load(SCHEDULE_VAULT_PATH="/tmp/v").vault_path) == "/tmp/v"

    def test_vault_prefix_with_org_and_override(self):
        assert (
            self._hashicorp(DEPLOYED_AGENT_ORG="acme").vault_config.prefix
            == "acme/sales-agent/sa"
        )
        # An override is a base path: org and agent are still appended
        assert (
            self._hashicorp(SCHEDULE_VAULT_PATH="team/sa/").vault_config.prefix
            == "team/sa/_/sales-agent"
        )
        assert (
            self._hashicorp(
                SCHEDULE_VAULT_PATH="team/sa", DEPLOYED_AGENT_ORG="acme"
            ).vault_config.prefix
            == "team/sa/acme/sales-agent"
        )

    def test_agents_sharing_vault_path_get_separate_prefixes(self):
        prefixes = {
            self._hashicorp(
                SCHEDULE_VAULT_PATH="team/sa",
                DEPLOYED_AGENT_NAME=agent,
                DEPLOYED_AGENT_ORG=org,
            ).vault_config.prefix
            for agent, org in [
                ("sales-agent", ""),
                ("hr-agent", ""),
                ("sales-agent", "acme"),
                ("sales-agent", "globex"),
            ]
        }
        assert len(prefixes) == 4

    @pytest.mark.parametrize("name", ["", "   "])
    def test_hashicorp_requires_agent_name(self, name):
        with pytest.raises(ValueError, match="DEPLOYED_AGENT_NAME must be set"):
            self._hashicorp(DEPLOYED_AGENT_NAME=name)

    def test_local_backend_keeps_default_agent_name(self):
        s = self._load(DEPLOYED_AGENT_NAME="")
        assert s.namespace.agent == "local-agent"

    @pytest.mark.parametrize("path", ["/Users/me/.vault", ".vault", "./v", "~/v"])
    def test_hashicorp_rejects_leftover_local_folder(self, path):
        with pytest.raises(ValueError, match="looks like a local folder"):
            self._hashicorp(SCHEDULE_VAULT_PATH=path)

    def test_token_is_shared_between_backends(self):
        assert self._load(SCHEDULE_VAULT_TOKEN="t-1").vault_token == "t-1"
        h = self._hashicorp(SCHEDULE_VAULT_TOKEN=" t-1 ", SCHEDULE_VAULT_ROLE_ID="r")
        assert h.vault_config.token == "t-1"  # used as the AppRole secret_id
        assert h.vault_config.approle_role_id == "r"

    def test_unknown_vault_backend_rejected(self):
        with pytest.raises(ValueError, match="SCHEDULE_VAULT_BACKEND"):
            self._load(SCHEDULE_VAULT_BACKEND="s3")

    def test_reuses_template_sso_config(self):
        with patch.dict("os.environ", {}, clear=False) as env:
            env.pop("SSO_TOKEN_URL", None)
            s = self._load()
        assert s.sso_issuer_url == "https://sso/realms/x/"
        assert s.sso_token_url == ""  # → OIDC discovery
        assert s.sso_client_id == "agent-client"

    def test_sso_token_url_override(self):
        with patch.dict("os.environ", {"SSO_TOKEN_URL": " https://idp/token "}):
            assert self._load().sso_token_url == "https://idp/token"

    def test_reuses_template_agent_settings(self):
        s = self._load()
        assert s.namespace == AgentNamespace(agent="sales-agent")
        assert s.agent_port == 5002
        assert s.encryption_key == "k"
        assert s.encryption_key_previous == ""

    def test_default_agent_name_when_unset(self):
        assert self._load(DEPLOYED_AGENT_NAME="").namespace.agent == "local-agent"


# ── Key rotation ─────────────────────────────────────────────────────────────


class TestReencryptAll:
    OLD = Fernet.generate_key().decode()
    NEW = Fernet.generate_key().decode()

    def _broker(self, vault, sso):
        return CredentialBroker(
            store=vault,
            cipher=CredentialCipher(self.NEW, previous_key=self.OLD),
            sso=sso,
            verifier=_verifier(),
            claims_decoder=lambda _t: dict(SA_CLAIMS),
            rate_limiter=SlidingWindowRateLimiter(3, 60),
            refresh_skew_seconds=60,
        )

    def test_vault_lists_user_folders(self, vault):
        vault.write("bob", ServiceAccountRecord("a", "x"))
        vault.write("alice", ServiceAccountRecord("b", "y"))
        assert vault.users() == ["alice", "bob"]

    def _rec(self, key, sa):
        """A stored record encrypted with ``key``."""
        return ServiceAccountRecord(sa, CredentialCipher(key).encrypt(CREDS))

    def test_moves_old_files_and_skips_current_ones(self, vault, sso):
        vault.write("alice-sub", self._rec(self.OLD, "team-bot"))
        vault.write("bob-sub", self._rec(self.OLD, "team-bot"))
        current = self._rec(self.NEW, "other-bot")
        vault.write("bob-sub", current)

        assert self._broker(vault, sso).reencrypt_all() == 2

        new_only = CredentialCipher(self.NEW)
        for user in ("alice-sub", "bob-sub"):
            stored = vault.read(user, "team-bot")
            assert new_only.decrypt(stored.ciphertext).credentials == CREDS
        assert vault.read("bob-sub", "other-bot").ciphertext == current.ciphertext
        sso.login.assert_not_called()  # local only

    def test_second_run_does_nothing(self, vault, sso):
        vault.write("alice-sub", self._rec(self.OLD, "team-bot"))
        broker = self._broker(vault, sso)
        assert broker.reencrypt_all() == 1
        assert broker.reencrypt_all() == 0

    def test_bad_file_is_skipped(self, vault, sso):
        vault.write("alice-sub", ServiceAccountRecord("broken", "not-a-token"))
        vault.write("alice-sub", self._rec(self.OLD, "team-bot"))
        assert self._broker(vault, sso).reencrypt_all() == 1

    def test_other_agents_are_untouched(self, tmp_path, vault, sso):
        record = self._rec(self.OLD, "team-bot")
        other = LocalVault(tmp_path, VAULT_TOKEN, AgentNamespace(agent="hr-agent"))
        other.write("alice-sub", record)
        vault.write("alice-sub", record)

        assert self._broker(vault, sso).reencrypt_all() == 1
        assert other.read("alice-sub", "team-bot").ciphertext == record.ciphertext


class TestReencryptOnStartup:
    def _container(self, key="k", previous="p"):
        from deep_agent.temporal.identity import IdentityContainer

        container = IdentityContainer()
        container.__dict__["settings"] = MagicMock(
            encryption_key=key, encryption_key_previous=previous
        )
        container.__dict__["broker"] = MagicMock()
        return container

    async def test_runs_when_previous_key_is_set(self):
        container = self._container()
        container.broker.reencrypt_all.return_value = 3
        await container.reencrypt_on_startup()
        container.broker.reencrypt_all.assert_called_once()

    async def test_skips_without_previous_key(self):
        container = self._container(previous="")
        await container.reencrypt_on_startup()
        container.broker.reencrypt_all.assert_not_called()

    async def test_skips_without_current_key(self):
        container = self._container(key="")
        await container.reencrypt_on_startup()
        container.broker.reencrypt_all.assert_not_called()

    async def test_never_raises(self):
        container = self._container()
        container.broker.reencrypt_all.side_effect = VaultAccessDenied()
        await container.reencrypt_on_startup()  # startup continues


# ── Configurable roles ───────────────────────────────────────────────────────


class TestRolePolicy:
    @pytest.fixture(autouse=True)
    def _fresh_cache(self):
        from deep_agent.temporal.identity.settings import role_policy

        role_policy.cache_clear()
        yield
        role_policy.cache_clear()

    def _load(self, developers):
        from deep_agent.temporal.identity.settings import role_policy

        app = MagicMock(SCHEDULE_DEVELOPER_ROLES=developers)
        with patch("deep_agent.src.settings.settings", app):
            return role_policy()

    def test_default(self):
        policy = self._load("owners,admins,builders")
        assert policy.developer_roles == {"owners", "admins", "builders"}

    def test_spaces_and_case_ignored(self):
        assert self._load(" Owners , ADMINS ").developer_roles == {"owners", "admins"}

    @pytest.mark.parametrize(
        ("developers", "message"),
        [("owners,maintainers", "unknown role"), ("", "at least one role")],
    )
    def test_invalid_config_raises(self, developers, message):
        with pytest.raises(ValueError, match=message):
            self._load(developers)

    def test_custom_policy_changes_who_is_a_developer(self):
        strict = RolePolicy(developer_roles=frozenset({"owners"}))
        assert not Caller(ALICE, "builders", strict).is_developer
        assert Caller(ALICE, "owners", strict).is_developer
        assert Caller(ALICE, None, strict).is_developer  # auth disabled

    def test_users_can_be_developers_if_configured(self):
        everyone = RolePolicy(
            developer_roles=frozenset({"owners", "admins", "builders", "users"})
        )
        assert Caller(ALICE, "users", everyone).is_developer

    async def test_authorizer_uses_policy(self, broker):
        from deep_agent.temporal.identity.authorizer import ScheduleAuthorizer
        from deep_agent.temporal.identity.errors import DeveloperAccessRequired

        strict = RolePolicy(developer_roles=frozenset({"owners"}))
        resolver = MagicMock()
        resolver.resolve = AsyncMock(return_value=Caller(ALICE, "builders", strict))
        authorizer = ScheduleAuthorizer(broker, resolver)
        request = MagicMock()
        with pytest.raises(DeveloperAccessRequired):
            await authorizer.developer(request)

    def test_bad_config_disables_scheduling_with_503(self):
        from deep_agent.temporal.identity.errors import SchedulingDisabled

        app = MagicMock(SCHEDULE_DEVELOPER_ROLES="owners,typo")
        with (
            patch("deep_agent.src.settings.settings", app),
            pytest.raises(SchedulingDisabled, match="unknown role") as exc,
        ):
            Caller(ALICE, "builders")  # role policy loaded on first use
        assert exc.value.status_code == 503

    def test_colon_in_deployed_org_disables_scheduling_with_503(self):
        from deep_agent.src.settings import settings as app
        from deep_agent.temporal.identity import IdentityContainer
        from deep_agent.temporal.identity.errors import SchedulingDisabled

        with (
            patch.object(app, "DEPLOYED_AGENT_ORG", "acme:sales"),
            pytest.raises(SchedulingDisabled, match="must not contain ':'") as exc,
        ):
            _ = IdentityContainer().settings
        assert exc.value.status_code == 503


# ── Coverage: SSO client ─────────────────────────────────────────────────────


class TestSSOClient:
    @staticmethod
    def _client(handler, **kwargs):
        import httpx

        from deep_agent.temporal.identity.sso import SSOClient

        real = httpx.AsyncClient
        transport = httpx.MockTransport(handler)
        patcher = patch(
            "deep_agent.temporal.identity.sso.httpx.AsyncClient",
            side_effect=lambda **_: real(transport=transport),
        )
        return SSOClient(
            kwargs.get("issuer", "https://sso/realms/x"),
            kwargs.get("client_id", "agent"),
            kwargs.get("secret", "s"),
            token_url=kwargs.get("token_url", "https://sso/token"),
        ), patcher

    async def test_login_posts_password_grant(self):
        import httpx

        seen = {}

        def handler(request):
            seen["form"] = dict(httpx.QueryParams(request.content.decode()))
            return httpx.Response(
                200, json={"access_token": "at", "refresh_token": "rt"}
            )

        sso, patcher = self._client(handler)
        with patcher:
            bundle = await sso.login(CREDS)
        assert bundle.access_token == "at"
        assert seen["form"]["grant_type"] == "password"
        assert seen["form"]["username"] == "team+bot"
        assert seen["form"]["client_id"] == "agent"
        assert seen["form"]["client_secret"] == "s"

    async def test_refresh_grant(self):
        import httpx

        def handler(request):
            assert b"grant_type=refresh_token" in request.content
            return httpx.Response(200, json={"access_token": "new"})

        sso, patcher = self._client(handler)
        with patcher:
            assert (await sso.refresh("rt")).access_token == "new"

    async def test_no_client_secret_is_not_sent(self):
        import httpx

        def handler(request):
            assert b"client_secret" not in request.content
            return httpx.Response(200, json={"access_token": "at"})

        sso, patcher = self._client(handler, secret="")
        with patcher:
            await sso.login(CREDS)

    @pytest.mark.parametrize(
        "response",
        [
            {"status_code": 401, "text": "bad password s3cret"},
            {"status_code": 200, "text": "not json"},
            {"status_code": 200, "json": {"token_type": "bearer"}},
        ],
    )
    async def test_failures_raise_without_leaking_body(self, response):
        import httpx

        sso, patcher = self._client(lambda _r: httpx.Response(**response))
        with patcher, pytest.raises(SALoginFailed) as exc:
            await sso.login(CREDS)
        assert "s3cret" not in str(exc.value)

    @pytest.mark.parametrize(
        ("handler_kind", "temporary"),
        [
            ("401", False),
            ("400", False),
            ("429", True),
            ("503", True),
            ("timeout", True),
        ],
    )
    async def test_sso_side_failures_are_temporary(self, handler_kind, temporary):
        """4xx = bad credentials (permanent); 5xx, 429, network = temporary."""
        import httpx

        from deep_agent.temporal.identity.errors import SSOUnavailable

        def handler(request):
            if handler_kind == "timeout":
                raise httpx.ConnectTimeout("slow", request=request)
            return httpx.Response(int(handler_kind), text="nope")

        sso, patcher = self._client(handler)
        with patcher, pytest.raises(SALoginFailed) as exc:
            await sso.login(CREDS)
        assert isinstance(exc.value, SSOUnavailable) is temporary
        assert (exc.value.status_code >= 500) is temporary

    @pytest.mark.parametrize(
        ("issuer", "client_id"), [("", ""), ("", "agent"), ("https://sso", "")]
    )
    async def test_not_configured(self, issuer, client_id):
        from deep_agent.temporal.identity.sso import SSOClient

        client = SSOClient(issuer, client_id)
        with pytest.raises(SALoginFailed, match="not configured"):
            await client.login(CREDS)

    async def test_discovery_finds_token_endpoint_once(self):
        import httpx

        calls = {"discovery": 0, "token": []}

        def handler(request):
            if request.url.path.endswith("/.well-known/openid-configuration"):
                calls["discovery"] += 1
                return httpx.Response(
                    200, json={"token_endpoint": "https://idp.example.com/oauth2/token"}
                )
            calls["token"].append(str(request.url))
            return httpx.Response(200, json={"access_token": "at"})

        sso, patcher = self._client(
            handler, issuer="https://idp.example.com/", token_url=""
        )
        with patcher:
            await sso.login(CREDS)
            await sso.refresh("rt")
        assert calls["discovery"] == 1  # cached after the first lookup
        assert calls["token"] == ["https://idp.example.com/oauth2/token"] * 2

    @pytest.mark.parametrize(
        "discovery",
        [
            {"status_code": 404},
            {"status_code": 200, "json": {"issuer": "x"}},  # no token_endpoint
            {"status_code": 200, "text": "not json"},
        ],
    )
    async def test_discovery_failure_falls_back_to_keycloak_path(self, discovery):
        import httpx

        posted = []

        def handler(request):
            if request.method == "GET":
                return httpx.Response(**discovery)
            posted.append(str(request.url))
            return httpx.Response(200, json={"access_token": "at"})

        sso, patcher = self._client(
            handler, issuer="https://sso/realms/x", token_url=""
        )
        with patcher:
            await sso.login(CREDS)
        assert posted == ["https://sso/realms/x/protocol/openid-connect/token"]

    async def test_discovery_retried_after_failure(self):
        import httpx

        from deep_agent.temporal.identity.errors import SSOUnavailable

        state = {"discovery_up": False, "posted": []}

        def handler(request):
            if request.method == "GET":
                if not state["discovery_up"]:
                    return httpx.Response(503)
                return httpx.Response(
                    200, json={"token_endpoint": "https://idp.example.com/token"}
                )
            state["posted"].append(str(request.url))
            return httpx.Response(200, json={"access_token": "at"})

        sso, patcher = self._client(
            handler, issuer="https://idp.example.com", token_url=""
        )
        with patcher:
            with pytest.raises(SSOUnavailable):
                await sso.login(CREDS)  # discovery down → SSOUnavailable
            state["discovery_up"] = True
            await sso.login(CREDS)
            await sso.login(CREDS)
        assert state["posted"] == [
            "https://idp.example.com/token",
            "https://idp.example.com/token",
        ]

    @pytest.mark.parametrize(
        ("discovered", "override"),
        [("http://idp.example.com/token", ""), ("", "http://idp.example.com/token")],
    )
    async def test_https_issuer_rejects_http_endpoint(self, discovered, override):
        import httpx

        posted = []

        def handler(request):
            if request.method == "GET":
                return httpx.Response(200, json={"token_endpoint": discovered})
            posted.append(request)
            return httpx.Response(200, json={"access_token": "at"})

        sso, patcher = self._client(
            handler, issuer="https://idp.example.com", token_url=override
        )
        with patcher, pytest.raises(SALoginFailed, match="HTTPS"):
            await sso.login(CREDS)
        assert posted == []  # credentials never sent

    async def test_http_issuer_allowed_for_local_dev(self):
        import httpx

        posted = []

        def handler(request):
            if request.method == "GET":
                return httpx.Response(
                    200, json={"token_endpoint": "http://localhost:8080/token"}
                )
            posted.append(str(request.url))
            return httpx.Response(200, json={"access_token": "at"})

        sso, patcher = self._client(
            handler, issuer="http://localhost:8080", token_url=""
        )
        with patcher:
            await sso.login(CREDS)
        assert posted == ["http://localhost:8080/token"]

    async def test_override_skips_discovery(self):
        import httpx

        methods = []

        def handler(request):
            methods.append(request.method)
            return httpx.Response(200, json={"access_token": "at"})

        sso, patcher = self._client(handler, token_url="https://override/token")
        with patcher:
            await sso.login(CREDS)
        assert methods == ["POST"]


# ── Coverage: entities, cipher, vault, broker, container, authorizer ─────────


class TestEntities:
    def test_owner_from_and_to_claims(self):
        claims = {
            "sub": "s",
            "email": "a@x.org",
            "preferred_username": "a",
            "name": "A",
        }
        owner = Owner.from_claims({**claims, "extra": 1})
        assert owner.as_claims() == claims

    def test_owner_fallbacks(self):
        assert Owner(sub="s").ldap_uid == "s"

    @pytest.mark.parametrize(
        ("owner", "expected"),
        [
            (
                Owner(sub="s", email="first.last@x.com", preferred_username="flast"),
                "flast",
            ),
            (Owner(sub="s", email="first.last@x.com"), "s"),  # email never used
            (Owner(sub="s"), "s"),
        ],
    )
    def test_thread_label_is_username_else_sub(self, owner, expected):
        ref = RunReference("sched-a", "wf-a", "run-1", "invoke")
        meta = ScheduledRunIdentity.thread_metadata(owner, "team-bot", ref)
        assert meta["user_identity"] == expected

    def test_token_bundle_from_sso_response(self):
        bundle = TokenBundle.from_sso_response(
            {
                "access_token": "a",
                "refresh_token": "r",
                "expires_in": 100,
                "refresh_expires_in": 1000,
            },
            default_ttl=300,
        )
        assert not bundle.expires_within(10)
        assert bundle.can_refresh(60)

    def test_cannot_refresh_without_token_or_when_expiring(self):
        now = time.time()
        assert not TokenBundle("a", "", now + 300).can_refresh(60)
        assert not TokenBundle(
            "a", "r", now + 300, refresh_expires_at=now + 30
        ).can_refresh(60)


class TestCoverageEdges:
    def test_cipher_requires_key(self):
        with pytest.raises(RuntimeError):
            CredentialCipher("")

    def test_cipher_rejects_malformed_payload(self):
        key = Fernet.generate_key()
        ciphertext = Fernet(key).encrypt(b"not json").decode()
        key_text = key.decode()
        cipher = CredentialCipher(key_text)
        with pytest.raises(CredentialDecryptionFailed):
            cipher.decrypt(ciphertext)

    def test_vault_initialize_requires_token(self, tmp_path):
        with pytest.raises(ValueError):
            LocalVault.initialize(tmp_path, "")

    def test_vault_delete_missing_and_empty_users(self, vault):
        assert vault.delete("alice", "ghost") is False
        assert vault.users() == []

    def test_rate_limit_window_expires(self):
        limiter = SlidingWindowRateLimiter(max_attempts=1, window_seconds=10)
        with patch(
            "deep_agent.temporal.identity.broker.time.monotonic", side_effect=[0, 11]
        ):
            limiter.check("alice")
            limiter.check("alice")  # first attempt aged out

    async def test_expired_token_without_refresh_token_logs_in_again(
        self, broker, cipher, sso
    ):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        sso.login.reset_mock()
        sso.login.return_value = _bundle(ttl=10, refresh="")
        await broker.get_token(ALICE, "team-bot")
        await broker.get_token(ALICE, "team-bot")
        assert sso.login.await_count == 2
        sso.refresh.assert_not_awaited()


class TestContainerWiring:
    def test_builds_broker_and_authorizer(self, tmp_path):
        from deep_agent.temporal.identity import IdentityContainer
        from deep_agent.temporal.identity.authorizer import ScheduleAuthorizer
        from deep_agent.temporal.identity.settings import IdentitySettings

        container = IdentityContainer()
        container.__dict__["settings"] = IdentitySettings(
            sso_issuer_url="https://sso",
            sso_client_id="agent",
            sso_client_secret="",
            vault_path=tmp_path,
            vault_token=VAULT_TOKEN,
            encryption_key=Fernet.generate_key().decode(),
            encryption_key_previous="",
            namespace=NAMESPACE,
            agent_port=5002,
        )
        assert isinstance(container.broker, CredentialBroker)
        assert isinstance(container.authorizer, ScheduleAuthorizer)

    def test_decode_claims_uses_auth(self):
        from deep_agent.temporal.identity import _decode_claims

        with patch("deep_agent.aegra.auth._decode_token", return_value={"sub": "x"}):
            assert _decode_claims("tok") == {"sub": "x"}


class TestCallerResolver:
    @staticmethod
    def _request(header=None):
        request = MagicMock()
        request.headers = {"authorization": header} if header else {}
        return request

    async def test_auth_disabled_returns_dev_user(self):
        from deep_agent.temporal.identity.authorizer import CallerResolver

        with patch("deep_agent.aegra.auth.ENABLE_AUTH", False):
            caller = await CallerResolver().resolve(self._request())
        assert caller.ldap_role is None
        assert caller.is_developer

    async def test_missing_bearer_is_401(self):
        from deep_agent.temporal.identity.authorizer import (
            CallerResolver,
            InvalidCredentials,
        )

        resolver = CallerResolver()
        request = self._request()
        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", True),
            pytest.raises(InvalidCredentials),
        ):
            await resolver.resolve(request)

    async def test_invalid_token_is_401(self):
        import jwt

        from deep_agent.temporal.identity.authorizer import (
            CallerResolver,
            InvalidCredentials,
        )

        resolver = CallerResolver()
        request = self._request("Bearer bad")
        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", True),
            patch(
                "deep_agent.aegra.auth._decode_token",
                side_effect=jwt.ExpiredSignatureError(),
            ),
            pytest.raises(InvalidCredentials),
        ):
            await resolver.resolve(request)

    async def test_valid_token_builds_owner_from_claims(self):
        from deep_agent.temporal.identity.authorizer import CallerResolver

        claims = {"sub": "alice-sub", "preferred_username": "alice"}
        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", True),
            patch("deep_agent.aegra.auth._decode_token", return_value=claims),
            patch(
                "deep_agent.aegra.auth._resolve_ldap_role",
                AsyncMock(return_value="builders"),
            ),
        ):
            caller = await CallerResolver().resolve(self._request("Bearer ok"))
        assert caller.owner == Owner.from_claims(claims)
        assert caller.ldap_role == "builders"


class TestStartupHooks:
    def test_settings_property_loads_once(self):
        from deep_agent.temporal.identity import IdentityContainer

        with patch(
            "deep_agent.temporal.identity.IdentitySettings.load", return_value="loaded"
        ) as load:
            container = IdentityContainer()
            assert container.settings == "loaded"
            assert container.settings == "loaded"
        load.assert_called_once()

    async def test_lifespan_reencrypts_then_starts_worker(self):
        from deep_agent.aegra import http_app

        calls: list[str] = []
        container = MagicMock()
        container.reencrypt_on_startup = AsyncMock(
            side_effect=lambda: calls.append("reencrypt")
        )
        with (
            patch.dict(
                "os.environ",
                {
                    "FEATURE_ENABLE_TEMPORAL_SUPPORT": "true",
                    "TEMPORAL_HOST": "localhost:7233",
                },
            ),
            patch("deep_agent.aegra.startup.run_startup", AsyncMock()),
            patch("deep_agent.src.observability.otel_setup.setup_otel_metrics"),
            patch("deep_agent.src.observability.otel_setup.setup_otel_traces"),
            patch.object(http_app, "_verify_custom_thread_delete"),
            patch("deep_agent.temporal.identity.identity", container),
            patch(
                "deep_agent.temporal.worker.start_worker",
                side_effect=lambda: calls.append("worker"),
            ),
            patch("deep_agent.temporal.worker.stop_worker", AsyncMock()),
        ):
            async with http_app._lifespan(MagicMock()):
                pass
        assert calls == ["reencrypt", "worker"]

    async def test_lifespan_continues_on_bad_role_config(self):
        from deep_agent.aegra import http_app
        from deep_agent.temporal.identity import IdentityContainer
        from deep_agent.temporal.identity.settings import role_policy

        container = IdentityContainer()
        container.reencrypt_on_startup = AsyncMock()
        start = MagicMock()
        role_policy.cache_clear()
        with (
            patch.dict(
                "os.environ",
                {
                    "FEATURE_ENABLE_TEMPORAL_SUPPORT": "true",
                    "TEMPORAL_HOST": "localhost:7233",
                },
            ),
            patch(
                "deep_agent.src.settings.settings",
                MagicMock(SCHEDULE_DEVELOPER_ROLES="typo"),
            ),
            patch("deep_agent.aegra.startup.run_startup", AsyncMock()),
            patch("deep_agent.src.observability.otel_setup.setup_otel_metrics"),
            patch("deep_agent.src.observability.otel_setup.setup_otel_traces"),
            patch.object(http_app, "_verify_custom_thread_delete"),
            patch("deep_agent.temporal.identity.identity", container),
            patch("deep_agent.temporal.worker.start_worker", start),
            patch("deep_agent.temporal.worker.stop_worker", AsyncMock()),
        ):
            async with http_app._lifespan(MagicMock()):
                pass
        role_policy.cache_clear()
        start.assert_called_once()  # agent (and chat) still come up


class TestRunIdentityWiring:
    def test_container_builds_run_identity(self):
        from deep_agent.temporal.identity import IdentityContainer

        container = IdentityContainer()
        container.__dict__["broker"] = MagicMock()
        assert isinstance(container.run_identity, ScheduledRunIdentity)

    def test_container_uses_the_shared_redis_store(self):
        from deep_agent.temporal.identity import IdentityContainer, delegation_store

        container = IdentityContainer()
        container.__dict__["broker"] = MagicMock()
        assert container.run_identity._store is delegation_store


class TestStoreSelection:
    def _settings(self, tmp_path, backend):
        from deep_agent.temporal.identity.hashicorp_vault import VaultConfig
        from deep_agent.temporal.identity.settings import IdentitySettings

        return IdentitySettings(
            sso_issuer_url="",
            sso_client_id="",
            sso_client_secret="",
            vault_path=tmp_path,
            vault_token=VAULT_TOKEN,
            encryption_key="",
            encryption_key_previous="",
            namespace=NAMESPACE,
            agent_port=5002,
            vault_backend=backend,
            vault_config=VaultConfig(
                addr="https://vault.example.com", mount="secret", prefix="p", token="t"
            ),
        )

    def test_local_by_default(self, tmp_path):
        from deep_agent.temporal.identity import IdentityContainer

        store = IdentityContainer._store(self._settings(tmp_path, "local"))
        assert isinstance(store, LocalVault)

    def test_hashicorp_when_configured(self, tmp_path):
        from deep_agent.temporal.identity import IdentityContainer
        from deep_agent.temporal.identity.hashicorp_vault import HashiCorpVaultStore

        store = IdentityContainer._store(self._settings(tmp_path, "hashicorp"))
        assert isinstance(store, HashiCorpVaultStore)


# ── Review fixes ─────────────────────────────────────────────────────────────


class TestSubFolders:
    """Each owner's folder is their permanent ID (sub), not their username."""

    async def test_reused_username_cannot_see_or_use(self, broker, cipher):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        new_alice = Owner(sub="new-sub", preferred_username="alice")  # same username
        assert await broker.list_usable(new_alice) == []
        with pytest.raises(ServiceAccountForbidden):
            await broker.ensure_can_use("team-bot", new_alice)
        with pytest.raises(SALoginFailed) as exc:
            await broker.get_token(new_alice, "team-bot")
        assert "alice" not in str(exc.value)  # generic message, no username

    async def test_renamed_user_keeps_their_service_accounts(self, broker, cipher):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        renamed = Owner(sub=ALICE.sub, preferred_username="alice.smith")
        assert [r.sa_name for r in await broker.list_usable(renamed)] == ["team-bot"]

    @pytest.mark.parametrize(
        "sub", ["3f2a9c1e-7d4b-4a77-b0aa-1c2d3e4f5a6b", "auth0|1234", "Mixed-Case-ID"]
    )
    def test_real_world_subs_are_path_safe(self, vault, sub):
        vault.write(sub, ServiceAccountRecord("team-bot", "x"))
        assert vault.read(sub, "team-bot").ciphertext == "x"

    @pytest.mark.parametrize("sub", ["", "..", "a/b", ".hidden"])
    def test_unsafe_subs_rejected(self, vault, sub):
        with pytest.raises(InvalidVaultUser):
            vault.read(sub, "team-bot")


class TestAtomicCreate:
    def test_local_create_only_if_absent(self, vault, tmp_path):
        assert vault.create("alice", ServiceAccountRecord("team-bot", "a")) is True
        assert vault.create("alice", ServiceAccountRecord("team-bot", "b")) is False
        assert vault.read("alice", "team-bot").ciphertext == "a"  # not overwritten
        leftovers = list((tmp_path / "aurora" / "agent" / "alice").glob("*.tmp"))
        assert leftovers == []

    async def test_concurrent_registration_is_409(self, broker, cipher):
        encrypted = cipher.encrypt(CREDS)
        with (
            patch.object(broker._store, "create", return_value=False),
            pytest.raises(ServiceAccountExists),
        ):
            await broker.register("team-bot", encrypted, ALICE)


class TestCorruptedRecords:
    def test_local_read_corrupted_is_503(self, vault, tmp_path):
        folder = tmp_path / "aurora" / "agent" / "alice"
        folder.mkdir(parents=True)
        (folder / "team-bot.json").write_text("{not json")
        with pytest.raises(StoredRecordInvalid) as exc:
            vault.read("alice", "team-bot")
        assert exc.value.status_code == 503

    def test_local_list_skips_corrupted(self, vault, tmp_path):
        vault.write("alice", ServiceAccountRecord("good-bot", "x"))
        (tmp_path / "aurora" / "agent" / "alice" / "bad-bot.json").write_text("[]")
        assert [r.sa_name for r in vault.records("alice")] == ["good-bot"]


class TestStorageNamespace:
    def test_storage_parts(self):
        assert AgentNamespace("Sales-Agent", "ACME").storage_parts == (
            "acme",
            "sales-agent",
        )
        assert AgentNamespace("sales-agent").storage_parts == ("_", "sales-agent")

    @pytest.mark.parametrize(
        ("agent", "org"), [("reports", "acme:sales"), ("sales:reports", "acme")]
    )
    def test_colon_in_org_or_agent_is_rejected(self, agent, org):
        """``:`` would let two deployments share one schedule ID space and queue."""
        with pytest.raises(ValueError, match="must not contain ':'"):
            AgentNamespace(agent, org)

    def test_namespace_is_trimmed_lowercase(self):
        namespace = AgentNamespace(" Sales-Agent ", " ACME ")
        assert (namespace.agent, namespace.org) == ("sales-agent", "acme")
        assert namespace == AgentNamespace("sales-agent", "acme")

    @pytest.mark.parametrize(
        "other",
        [
            AgentNamespace(agent="hr-agent"),  # different agent, same org
            AgentNamespace(agent="sales-agent", org="globex"),  # same agent, other org
        ],
    )
    def test_service_accounts_are_isolated_per_agent_and_org(self, tmp_path, other):
        LocalVault.initialize(tmp_path, VAULT_TOKEN)
        mine = LocalVault(
            tmp_path, VAULT_TOKEN, AgentNamespace(agent="sales-agent", org="acme")
        )
        theirs = LocalVault(tmp_path, VAULT_TOKEN, other)
        mine.write("alice-sub", ServiceAccountRecord("team-bot", "ct"))

        assert mine.read("alice-sub", "team-bot") is not None
        assert theirs.read("alice-sub", "team-bot") is None  # same user, other agent
        assert theirs.records("alice-sub") == []
        assert mine.read("bob-sub", "team-bot") is None  # same agent, other user

    def test_no_org_and_org_agent_never_overlap(self, tmp_path):
        LocalVault.initialize(tmp_path, VAULT_TOKEN)
        solo = LocalVault(tmp_path, VAULT_TOKEN, AgentNamespace(agent="acme"))
        nested = LocalVault(
            tmp_path, VAULT_TOKEN, AgentNamespace(agent="foo", org="acme")
        )
        solo.write("foo", ServiceAccountRecord("team-bot", "solo"))
        assert nested.users() == []


class TestSSOAlwaysVerifiesTLS:
    async def test_token_and_discovery_calls_verify_tls(self):
        import httpx

        from deep_agent.temporal.identity.sso import SSOClient

        seen = []
        real = httpx.AsyncClient

        def factory(**kwargs):
            seen.append(kwargs.get("verify"))

            def handler(request):
                if request.method == "GET":
                    return httpx.Response(
                        200, json={"token_endpoint": "https://idp/token"}
                    )
                return httpx.Response(200, json={"access_token": "at"})

            return real(transport=httpx.MockTransport(handler))

        with patch(
            "deep_agent.temporal.identity.sso.httpx.AsyncClient", side_effect=factory
        ):
            await SSOClient("https://idp", "agent").login(CREDS)
        assert seen == [True, True]


class TestSecretsNotInRepr:
    def test_app_settings_repr_hides_schedule_secrets(self):
        from deep_agent.src.settings import Settings

        s = Settings(
            SCHEDULE_VAULT_TOKEN="vt-s3cret",
            SA_CREDENTIAL_ENCRYPTION_KEY="key-s3cret",
            SA_CREDENTIAL_ENCRYPTION_KEY_PREVIOUS="old-s3cret",
        )
        text = repr(s)
        for secret in ("vt-s3cret", "key-s3cret", "old-s3cret"):
            assert secret not in text

    def test_identity_settings_repr_hides_secrets(self, tmp_path):
        from deep_agent.temporal.identity.settings import IdentitySettings

        s = IdentitySettings(
            sso_issuer_url="https://sso",
            sso_client_id="agent",
            sso_client_secret="client-s3cret",
            vault_path=tmp_path,
            vault_token="vt-s3cret",
            encryption_key="key-s3cret",
            encryption_key_previous="old-s3cret",
            namespace=NAMESPACE,
            agent_port=5002,
        )
        text = repr(s)
        for secret in ("client-s3cret", "vt-s3cret", "key-s3cret", "old-s3cret"):
            assert secret not in text
        assert "agent" in text  # non-secret fields still shown


class TestInvalidSettingsDisableSchedulingOnly:
    def _bad_backend(self):
        app = MagicMock(
            SCHEDULE_VAULT_BACKEND="s3",
            SCHEDULE_VAULT_PATH=".vault",
            SCHEDULE_VAULT_TOKEN="",
            SA_CREDENTIAL_ENCRYPTION_KEY="",
            SA_CREDENTIAL_ENCRYPTION_KEY_PREVIOUS="",
            DEPLOYED_AGENT_NAME="sales-agent",
            DEPLOYED_AGENT_ORG="",
            AGENT_PORT=5002,
        )
        return patch("deep_agent.src.settings.settings", app)

    def test_settings_raise_scheduling_disabled_503(self):
        from deep_agent.temporal.identity import IdentityContainer
        from deep_agent.temporal.identity.errors import SchedulingDisabled

        with self._bad_backend(), pytest.raises(SchedulingDisabled) as exc:
            IdentityContainer().settings
        assert exc.value.status_code == 503
        assert "SCHEDULE_VAULT_BACKEND" in str(exc.value)

    async def test_startup_reencrypt_logs_and_continues(self):
        from deep_agent.temporal.identity import IdentityContainer

        with (
            self._bad_backend(),
            patch("deep_agent.temporal.identity.logger") as log,
        ):
            await IdentityContainer().reencrypt_on_startup()  # must not raise
        log.error.assert_called_once()
        assert "SCHEDULE_VAULT_BACKEND" in log.error.call_args.kwargs["reason"]

    async def test_lifespan_continues_with_invalid_backend(self):
        from deep_agent.aegra import http_app
        from deep_agent.temporal.identity import IdentityContainer

        start = MagicMock()
        with (
            patch.dict(
                "os.environ",
                {
                    "FEATURE_ENABLE_TEMPORAL_SUPPORT": "true",
                    "TEMPORAL_HOST": "localhost:7233",
                },
            ),
            self._bad_backend(),
            patch("deep_agent.aegra.startup.run_startup", AsyncMock()),
            patch("deep_agent.src.observability.otel_setup.setup_otel_metrics"),
            patch("deep_agent.src.observability.otel_setup.setup_otel_traces"),
            patch.object(http_app, "_verify_custom_thread_delete"),
            patch("deep_agent.temporal.identity.identity", IdentityContainer()),
            patch("deep_agent.temporal.worker.start_worker", start),
            patch("deep_agent.temporal.worker.stop_worker", AsyncMock()),
        ):
            async with http_app._lifespan(MagicMock()):
                pass
        start.assert_called_once()  # agent (and chat) still come up


class TestConcurrentChanges:
    """Races with remove/update while an operation awaits SSO."""

    async def _registered(self, broker, cipher, sso):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        sso.login.reset_mock()

    async def test_update_does_not_recreate_removed_account(
        self, broker, vault, cipher, sso
    ):
        await self._registered(broker, cipher, sso)

        async def login_then_removed(_creds):
            await broker.remove("team-bot", ALICE)  # deleted while verifying
            return _bundle()

        sso.login.side_effect = login_then_removed
        encrypted = cipher.encrypt(CREDS)
        with pytest.raises(ServiceAccountForbidden):
            await broker.update("team-bot", encrypted, ALICE)
        assert vault.read("alice-sub", "team-bot") is None  # not recreated

    async def test_removed_token_is_not_cached(self, broker, cipher, sso):
        await self._registered(broker, cipher, sso)

        async def login_then_removed(_creds):
            await broker.remove("team-bot", ALICE)
            return _bundle()

        sso.login.side_effect = login_then_removed
        with pytest.raises(ServiceAccountChanged):  # temporary: the run retries
            await broker.get_token(ALICE, "team-bot")
        assert broker._cache == {}
        sso.login.side_effect = None
        with pytest.raises(
            SALoginFailed, match="not registered"
        ):  # still gone, nothing served from cache
            await broker.get_token(ALICE, "team-bot")

    async def test_reencrypt_does_not_overwrite_rotated_credentials(self, vault, sso):
        old, new = Fernet.generate_key().decode(), Fernet.generate_key().decode()
        vault.write(
            "alice-sub",
            ServiceAccountRecord("team-bot", CredentialCipher(old).encrypt(CREDS)),
        )
        rotated = CredentialCipher(new).encrypt(SACredentials("team+bot", "rotated"))

        async def login_then_rotated(_creds):
            vault.write(
                "alice-sub", ServiceAccountRecord("team-bot", rotated)
            )  # update
            return _bundle()

        sso.login.side_effect = login_then_rotated
        broker = CredentialBroker(
            store=vault,
            cipher=CredentialCipher(new, previous_key=old),
            sso=sso,
            verifier=_verifier(),
            claims_decoder=lambda _t: dict(SA_CLAIMS),
            rate_limiter=SlidingWindowRateLimiter(3, 60),
            refresh_skew_seconds=60,
        )
        await broker.get_token(ALICE, "team-bot")
        assert vault.read("alice-sub", "team-bot").ciphertext == rotated  # kept


class TestLocalReplace:
    def test_replace_missing_is_false_and_creates_nothing(self, vault, tmp_path):
        assert (
            vault.replace("alice-sub", ServiceAccountRecord("team-bot", "x")) is False
        )
        assert vault.users() == []

    def test_replace_existing(self, vault):
        vault.write("alice-sub", ServiceAccountRecord("team-bot", "old"))
        assert (
            vault.replace("alice-sub", ServiceAccountRecord("team-bot", "new")) is True
        )
        assert vault.read("alice-sub", "team-bot").ciphertext == "new"

    def test_replace_only_if_unchanged(self, vault):
        vault.write("alice-sub", ServiceAccountRecord("team-bot", "current"))
        record = ServiceAccountRecord("team-bot", "stale-rewrite")
        assert vault.replace("alice-sub", record, expected="something-else") is False
        assert vault.read("alice-sub", "team-bot").ciphertext == "current"
        assert vault.replace("alice-sub", record, expected="current") is True

    def test_lock_file_not_listed_as_record(self, vault):
        vault.write("alice-sub", ServiceAccountRecord("team-bot", "x"))
        vault.replace("alice-sub", ServiceAccountRecord("team-bot", "y"))
        assert [r.sa_name for r in vault.records("alice-sub")] == ["team-bot"]


class TestStoredLeftovers:
    """Concurrent deletes and keys written outside the app."""

    def test_concurrent_delete_is_absent_not_500(self, vault):
        vault.write("alice-sub", ServiceAccountRecord("team-bot", "x"))
        path = vault._path("alice-sub", "team-bot")
        real_unlink = Path.unlink

        def removed_by_someone_else(self, *args, **kwargs):
            real_unlink(self)
            real_unlink(self, *args, **kwargs)  # second unlink: already gone

        with patch.object(Path, "unlink", removed_by_someone_else):
            assert vault.delete("alice-sub", "team-bot") is False
        assert not path.exists()

    def test_read_of_vanished_file_is_none(self, vault):
        vault.write("alice-sub", ServiceAccountRecord("team-bot", "x"))
        real_read = Path.read_text

        def vanished(self, *args, **kwargs):
            if self.suffix == ".json":
                raise FileNotFoundError(self)
            return real_read(self, *args, **kwargs)

        with patch.object(Path, "read_text", vanished):
            assert vault.read("alice-sub", "team-bot") is None
            assert vault.records("alice-sub") == []
            assert (
                vault.replace("alice-sub", ServiceAccountRecord("team-bot", "y"))
                is False
            )

    def test_invalid_names_are_skipped(self, vault):
        vault.write("alice-sub", ServiceAccountRecord("team-bot", "x"))
        user_dir = vault._user_dir("alice-sub")
        (user_dir / "Bad Name.json").write_text('{"ciphertext": "y"}')
        (user_dir.parent / "bad user").mkdir()
        assert [r.sa_name for r in vault.records("alice-sub")] == ["team-bot"]
        assert vault.users() == ["alice-sub"]

    def test_reencrypt_continues_after_a_failing_user(self, vault, sso):
        old, new = Fernet.generate_key().decode(), Fernet.generate_key().decode()
        for user in ("alice-sub", "bob-sub"):
            vault.write(
                user,
                ServiceAccountRecord("team-bot", CredentialCipher(old).encrypt(CREDS)),
            )
        broker = CredentialBroker(
            store=vault,
            cipher=CredentialCipher(new, previous_key=old),
            sso=sso,
            verifier=_verifier(),
            claims_decoder=lambda _t: dict(SA_CLAIMS),
            rate_limiter=SlidingWindowRateLimiter(3, 60),
            refresh_skew_seconds=60,
        )
        real_records = vault.records

        def alice_fails(user):
            if user == "alice-sub":
                raise InvalidServiceAccountName()
            return real_records(user)

        with patch.object(vault, "records", side_effect=alice_fails):
            assert broker.reencrypt_all() == 1  # bob still rotated


class TestOffEventLoop:
    """Store calls run in a worker thread, never on the event loop thread."""

    async def test_store_calls_run_in_worker_threads(self, broker, cipher, vault):
        import threading

        loop_thread = threading.get_ident()
        seen: set[int] = set()
        for name in ("read", "create", "replace", "delete", "records"):
            real = getattr(vault, name)

            def spy(*args, _real=real, **kwargs):
                seen.add(threading.get_ident())
                return _real(*args, **kwargs)

            setattr(vault, name, spy)
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        await broker.list_usable(ALICE)
        await broker.update("team-bot", cipher.encrypt(CREDS), ALICE)
        await broker.get_token(ALICE, "team-bot")
        await broker.remove("team-bot", ALICE)
        assert seen
        assert loop_thread not in seen

    async def test_rotation_during_login_is_not_cached(self, broker, cipher, sso):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)

        async def login_then_rotated(_creds):
            broker._invalidate((ALICE.sub, "team-bot"))  # update() finished meanwhile
            return _bundle()

        sso.login.side_effect = login_then_rotated
        with pytest.raises(ServiceAccountChanged):
            await broker.get_token(ALICE, "team-bot")
        assert broker._cache == {}
