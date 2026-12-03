"""Unit tests for the scheduled-run identity package."""

from __future__ import annotations

import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from cryptography.fernet import Fernet

from deep_agent.temporal.identity.broker import (
    CredentialBroker,
    SlidingWindowRateLimiter,
)
from deep_agent.temporal.identity.cipher import CredentialCipher
from deep_agent.temporal.identity.entities import (
    AgentNamespace,
    Caller,
    Owner,
    RolePolicy,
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
    ServiceAccountExists,
    ServiceAccountForbidden,
    TestConnectionFailed,
    VaultAccessDenied,
)
from deep_agent.temporal.identity.vault import LocalVault
from deep_agent.temporal.identity.verifier import ServiceAccountVerifier

VAULT_TOKEN = "vault-token"
NAMESPACE = AgentNamespace(agent="agent", org="aurora")
ALICE = Owner(
    sub="alice-sub", email="alice@redhat.com", preferred_username="alice", name="Alice"
)
BOB = Owner(sub="bob-sub", email="bob@redhat.com", preferred_username="bob")
SA_CLAIMS = {
    "sub": "sa-sub",
    "preferred_username": "team+bot",
    "email": "team+bot@redhat.com",
    "sn": "service account",
}


def _verifier(ldap: bool | None = None) -> ServiceAccountVerifier:
    """Verifier whose LDAP lookup returns ``ldap`` (None = LDAP cannot answer)."""
    return ServiceAccountVerifier(ldap_lookup=AsyncMock(return_value=ldap))


CREDS = SACredentials(username="team+bot", password="s3cret")


def _bundle(ttl: float = 300, refresh: str = "rt") -> TokenBundle:
    return TokenBundle(
        access_token="sa-at", refresh_token=refresh, expires_at=time.time() + ttl
    )


@pytest.fixture()
def vault(tmp_path):
    LocalVault.initialize(tmp_path, VAULT_TOKEN)
    return LocalVault(tmp_path, VAULT_TOKEN, NAMESPACE)


@pytest.fixture()
def cipher():
    return CredentialCipher(Fernet.generate_key().decode())


@pytest.fixture()
def sso():
    client = MagicMock()
    client.login = AsyncMock(return_value=_bundle())
    client.refresh = AsyncMock(return_value=_bundle())
    return client


@pytest.fixture()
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
        assert (tmp_path / "agent" / "alice" / "team-bot.json").exists()

    def test_wrong_token_denied(self, tmp_path, vault):
        with pytest.raises(VaultAccessDenied):
            LocalVault(tmp_path, "wrong", NAMESPACE).read("alice", "team-bot")

    def test_uninitialised_vault_denied(self, tmp_path):
        with pytest.raises(VaultAccessDenied):
            LocalVault(tmp_path / "nope", VAULT_TOKEN, NAMESPACE).records("alice")

    @pytest.mark.parametrize("bad", ["../escape", "a/b", "", "UPPER"])
    def test_rejects_unsafe_sa_names(self, vault, bad):
        with pytest.raises(InvalidServiceAccountName):
            vault.read("alice", bad)

    @pytest.mark.parametrize("bad", ["..", ".", "a/b", "", "../alice"])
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
        with pytest.raises(CredentialDecryptionFailed):
            cipher.decrypt(other.encrypt(CREDS))

    def test_password_not_in_repr(self):
        assert "s3cret" not in repr(CREDS)


class TestServiceAccountVerifier:
    HUMAN = {"preferred_username": "alice", "sn": "Doe", "family_name": "Doe"}

    async def test_ldap_says_service_account(self):
        lookup = AsyncMock(return_value=True)
        await ServiceAccountVerifier(lookup).verify(self.HUMAN)  # token ignored
        lookup.assert_awaited_once_with("alice")

    async def test_ldap_says_human_is_final(self):
        with pytest.raises(PersonalAccountRejected):
            await _verifier(ldap=False).verify(SA_CLAIMS)  # token not consulted

    @pytest.mark.parametrize(
        "claims",
        [
            {"preferred_username": "bot", "sn": "service account"},
            {"preferred_username": "bot", "family_name": "Service Account"},
            {"preferred_username": "bot", "sn": "  SERVICE ACCOUNT "},
        ],
    )
    async def test_ldap_unavailable_falls_back_to_token(self, claims):
        await _verifier(ldap=None).verify(claims)

    @pytest.mark.parametrize(
        "claims",
        [
            {"preferred_username": "alice", "sn": "Doe"},
            {"preferred_username": "alice"},
            {"preferred_username": "alice", "sn": "service account team"},
        ],
    )
    async def test_ldap_unavailable_and_token_not_sa_rejected(self, claims):
        with pytest.raises(PersonalAccountRejected):
            await _verifier(ldap=None).verify(claims)

    async def test_no_username_skips_ldap(self):
        lookup = AsyncMock(return_value=True)
        with pytest.raises(PersonalAccountRejected):
            await ServiceAccountVerifier(lookup).verify({"sn": "Doe"})
        lookup.assert_not_awaited()


# ── Register / rotate / remove ─────────────────────────────────────────────


class TestRegistration:
    async def test_register_stores_ciphertext_in_callers_folder(
        self, broker, vault, cipher
    ):
        ciphertext = cipher.encrypt(CREDS)
        await broker.register("team-bot", ciphertext, ALICE)
        assert vault.read("alice", "team-bot").ciphertext == ciphertext
        assert vault.read("bob", "team-bot") is None

    async def test_failed_login_stores_nothing(self, broker, vault, cipher, sso):
        sso.login.side_effect = SALoginFailed()
        with pytest.raises(TestConnectionFailed):
            await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        assert vault.read("alice", "team-bot") is None

    async def test_personal_account_stores_nothing(self, broker, vault, cipher):
        broker._decode_claims = lambda _t: {"sub": "x", "email": "alice@redhat.com"}
        with pytest.raises(PersonalAccountRejected):
            await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        assert vault.read("alice", "team-bot") is None

    async def test_wrong_realm_token_is_test_connection_failure(self, broker, cipher):
        def bad_decoder(_t):
            raise ValueError("bad issuer")

        broker._decode_claims = bad_decoder
        with pytest.raises(TestConnectionFailed):
            await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)

    async def test_same_name_twice_for_same_user_conflicts(self, broker, cipher):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        with pytest.raises(ServiceAccountExists):
            await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)

    async def test_two_users_can_register_the_same_sa(self, broker, vault, cipher):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        await broker.register("team-bot", cipher.encrypt(CREDS), BOB)
        assert vault.read("alice", "team-bot") is not None
        assert vault.read("bob", "team-bot") is not None

    async def test_missing_preferred_username_rejected(self, broker, cipher):
        with pytest.raises(InvalidVaultUser):
            await broker.register("team-bot", cipher.encrypt(CREDS), Owner(sub="x"))

    async def test_rate_limited_per_caller(self, broker, cipher, sso):
        sso.login.side_effect = SALoginFailed()
        for _ in range(3):
            with pytest.raises(TestConnectionFailed):
                await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        with pytest.raises(RateLimited):
            await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)


class TestManagement:
    async def _registered(self, broker, cipher):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)

    async def test_others_cannot_see_or_use(self, broker, cipher):
        await self._registered(broker, cipher)
        assert [r.sa_name for r in broker.list_usable(ALICE)] == ["team-bot"]
        assert broker.list_usable(BOB) == []
        with pytest.raises(ServiceAccountForbidden):
            broker.ensure_can_use("team-bot", BOB)

    async def test_others_cannot_rotate_or_remove(self, broker, cipher):
        await self._registered(broker, cipher)
        with pytest.raises(ServiceAccountForbidden):
            await broker.update("team-bot", cipher.encrypt(CREDS), BOB)
        with pytest.raises(ServiceAccountForbidden):
            broker.remove("team-bot", BOB)

    async def test_unknown_sa_is_forbidden(self, broker):
        with pytest.raises(ServiceAccountForbidden):
            broker.ensure_can_use("ghost", ALICE)

    async def test_rotate_evicts_only_callers_cached_token(self, broker, cipher, sso):
        await self._registered(broker, cipher)
        await broker.get_token(ALICE, "team-bot")
        await broker.update("team-bot", cipher.encrypt(CREDS), ALICE)
        sso.login.reset_mock()
        await broker.get_token(ALICE, "team-bot")
        sso.login.assert_awaited_once()

    async def test_remove(self, broker, cipher, vault):
        await self._registered(broker, cipher)
        broker.remove("team-bot", ALICE)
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

    async def test_fresh_login_reverifies_account(self, broker, cipher, sso):
        await self._registered(broker, cipher, sso)
        broker._decode_claims = lambda _t: {"sub": "x", "email": "someone@redhat.com"}
        with pytest.raises(PersonalAccountRejected):
            await broker.get_token(ALICE, "team-bot")

    async def test_old_key_ciphertext_reencrypted(self, vault, sso):
        old, new = Fernet.generate_key().decode(), Fernet.generate_key().decode()
        old_ct = CredentialCipher(old).encrypt(CREDS)
        vault.write("alice", ServiceAccountRecord("team-bot", old_ct))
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
        new_ct = vault.read("alice", "team-bot").ciphertext
        assert new_ct != old_ct
        assert CredentialCipher(new).decrypt(new_ct).credentials == CREDS


# ── Authorization ────────────────────────────────────────────────────────────


class TestScheduleAuthorizer:
    def _authorizer(self, broker, caller):
        from deep_agent.temporal.identity.authorizer import ScheduleAuthorizer

        resolver = MagicMock()
        resolver.resolve = AsyncMock(return_value=caller)
        return ScheduleAuthorizer(broker, resolver)

    async def test_sa_required(self, broker):
        from deep_agent.temporal.identity.errors import ServiceAccountRequired

        with pytest.raises(ServiceAccountRequired):
            await self._authorizer(broker, Caller(ALICE, None)).authorize_schedule(
                MagicMock(), ""
            )

    async def test_owner_comes_from_caller(self, broker, cipher):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        owner = await self._authorizer(broker, Caller(ALICE, None)).authorize_schedule(
            MagicMock(), "team-bot"
        )
        assert owner == ALICE

    async def test_admin_edit_checks_schedule_owners_folder(self, broker, cipher):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        authorizer = self._authorizer(broker, Caller(BOB, "admins"))
        authorizer.authorize_sa_for(ALICE, "team-bot")
        with pytest.raises(ServiceAccountForbidden):
            authorizer.authorize_sa_for(BOB, "team-bot")

    async def test_cannot_use_someone_elses_sa(self, broker, cipher):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        with pytest.raises(ServiceAccountForbidden):
            await self._authorizer(broker, Caller(BOB, None)).authorize_schedule(
                MagicMock(), "team-bot"
            )

    async def test_manage_owner_or_admin(self, broker):
        await self._authorizer(broker, Caller(ALICE, None)).authorize_manage(
            MagicMock(), "alice-sub"
        )
        await self._authorizer(broker, Caller(BOB, "owners")).authorize_manage(
            MagicMock(), "alice-sub"
        )
        with pytest.raises(ServiceAccountForbidden):
            await self._authorizer(broker, Caller(BOB, "builders")).authorize_manage(
                MagicMock(), "alice-sub"
            )

    @pytest.mark.parametrize("role", ["owners", "admins", "builders", None])
    async def test_developers_may_schedule(self, broker, cipher, role):
        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        await self._authorizer(broker, Caller(ALICE, role)).authorize_schedule(
            MagicMock(), "team-bot"
        )

    async def test_plain_users_cannot_schedule(self, broker, cipher):
        from deep_agent.temporal.identity.errors import DeveloperAccessRequired

        await broker.register("team-bot", cipher.encrypt(CREDS), ALICE)
        with pytest.raises(DeveloperAccessRequired):
            await self._authorizer(broker, Caller(ALICE, "users")).authorize_schedule(
                MagicMock(), "team-bot"
            )

    async def test_plain_users_cannot_manage_even_own_schedule(self, broker):
        from deep_agent.temporal.identity.errors import DeveloperAccessRequired

        with pytest.raises(DeveloperAccessRequired):
            await self._authorizer(broker, Caller(ALICE, "users")).authorize_manage(
                MagicMock(), "alice-sub"
            )

    async def test_resolver_rejects_ldap_denied(self):
        from deep_agent.temporal.identity.authorizer import CallerResolver

        request = MagicMock()
        request.headers = {"authorization": "Bearer tok"}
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
            await CallerResolver().resolve(request)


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

    def test_reuses_template_sso_config(self):
        s = self._load()
        assert s.sso_token_url == "https://sso/realms/x/protocol/openid-connect/token"
        assert s.sso_client_id == "agent-client"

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

    def test_moves_old_files_and_skips_current_ones(self, vault, sso):
        old_ct = CredentialCipher(self.OLD).encrypt(CREDS)
        new_ct = CredentialCipher(self.NEW).encrypt(CREDS)
        vault.write("alice", ServiceAccountRecord("team-bot", old_ct))
        vault.write("bob", ServiceAccountRecord("team-bot", old_ct))
        vault.write("bob", ServiceAccountRecord("other-bot", new_ct))

        assert self._broker(vault, sso).reencrypt_all() == 2

        new_only = CredentialCipher(self.NEW)
        for user, sa in [("alice", "team-bot"), ("bob", "team-bot")]:
            assert (
                new_only.decrypt(vault.read(user, sa).ciphertext).credentials == CREDS
            )
        assert vault.read("bob", "other-bot").ciphertext == new_ct  # untouched
        sso.login.assert_not_called()  # local only

    def test_second_run_does_nothing(self, vault, sso):
        old_ct = CredentialCipher(self.OLD).encrypt(CREDS)
        vault.write("alice", ServiceAccountRecord("team-bot", old_ct))
        broker = self._broker(vault, sso)
        assert broker.reencrypt_all() == 1
        assert broker.reencrypt_all() == 0

    def test_bad_file_is_skipped(self, vault, sso):
        old_ct = CredentialCipher(self.OLD).encrypt(CREDS)
        vault.write("alice", ServiceAccountRecord("broken", "not-a-token"))
        vault.write("alice", ServiceAccountRecord("team-bot", old_ct))
        assert self._broker(vault, sso).reencrypt_all() == 1

    def test_other_agents_are_untouched(self, tmp_path, vault, sso):
        old_ct = CredentialCipher(self.OLD).encrypt(CREDS)
        other = LocalVault(tmp_path, VAULT_TOKEN, AgentNamespace(agent="hr-agent"))
        other.write("alice", ServiceAccountRecord("team-bot", old_ct))
        vault.write("alice", ServiceAccountRecord("team-bot", old_ct))

        assert self._broker(vault, sso).reencrypt_all() == 1
        assert other.read("alice", "team-bot").ciphertext == old_ct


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

    def _load(self, developers, admins):
        from deep_agent.temporal.identity.settings import role_policy

        app = MagicMock(
            SCHEDULE_DEVELOPER_ROLES=developers, SCHEDULE_ADMIN_ROLES=admins
        )
        with patch("deep_agent.src.settings.settings", app):
            return role_policy()

    def test_defaults(self):
        policy = self._load("owners,admins,builders", "owners,admins")
        assert policy.developer_roles == {"owners", "admins", "builders"}
        assert policy.admin_roles == {"owners", "admins"}

    def test_spaces_and_case_ignored(self):
        policy = self._load(" Owners , ADMINS ", "owners")
        assert policy.developer_roles == {"owners", "admins"}

    @pytest.mark.parametrize(
        ("developers", "admins", "message"),
        [
            ("owners,maintainers", "owners", "unknown role"),
            ("", "owners", "at least one role"),
            ("owners", "owners,admins", "subset"),
        ],
    )
    def test_invalid_config_raises(self, developers, admins, message):
        with pytest.raises(ValueError, match=message):
            self._load(developers, admins)

    def test_custom_policy_changes_who_is_a_developer(self):
        strict = RolePolicy(
            developer_roles=frozenset({"owners"}), admin_roles=frozenset({"owners"})
        )
        assert not Caller(ALICE, "builders", strict).is_developer
        assert Caller(ALICE, "owners", strict).is_developer
        assert Caller(ALICE, None, strict).is_developer  # auth disabled

    def test_users_can_be_developers_if_configured(self):
        open_policy = RolePolicy(
            developer_roles=frozenset({"owners", "admins", "builders", "users"}),
            admin_roles=frozenset({"owners"}),
        )
        assert Caller(ALICE, "users", open_policy).is_developer
        assert not Caller(ALICE, "admins", open_policy).is_schedule_admin

    async def test_authorizer_uses_policy(self, broker):
        from deep_agent.temporal.identity.authorizer import ScheduleAuthorizer
        from deep_agent.temporal.identity.errors import DeveloperAccessRequired

        strict = RolePolicy(
            developer_roles=frozenset({"owners"}), admin_roles=frozenset({"owners"})
        )
        resolver = MagicMock()
        resolver.resolve = AsyncMock(return_value=Caller(ALICE, "builders", strict))
        with pytest.raises(DeveloperAccessRequired):
            await ScheduleAuthorizer(broker, resolver).developer(MagicMock())

    def test_startup_check_fails_on_bad_config(self):
        from deep_agent.temporal.identity import IdentityContainer

        app = MagicMock(
            SCHEDULE_DEVELOPER_ROLES="owners,typo", SCHEDULE_ADMIN_ROLES="owners"
        )
        with (
            patch("deep_agent.src.settings.settings", app),
            pytest.raises(ValueError, match="unknown role"),
        ):
            IdentityContainer().check_config()
