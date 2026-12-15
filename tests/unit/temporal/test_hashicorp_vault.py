"""Tests for the HashiCorp Vault (KV v2) secret store, against a fake Vault."""

from __future__ import annotations

import json
from unittest.mock import patch

import httpx
import pytest

from deep_agent.temporal.identity.entities import ServiceAccountRecord
from deep_agent.temporal.identity.errors import (
    InvalidServiceAccountName,
    InvalidVaultUser,
    StoredRecordInvalid,
    VaultAccessDenied,
)
from deep_agent.temporal.identity.hashicorp_vault import (
    HashiCorpVaultStore,
    VaultConfig,
)

PREFIX = "acme/sales-agent/sa"


class FakeVault:
    """Minimal in-memory KV v2 + Kubernetes auth."""

    def __init__(self, token: str = "root") -> None:
        self.valid_tokens = {token}
        self.kv: dict[str, dict] = {}
        self.versions: dict[str, int] = {}
        self.soft_deleted: set[str] = set()  # latest version deleted, metadata kept
        self.mount_missing = False
        self.logins = 0
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == "/v1/auth/approle/login":
            body = json.loads(request.content)
            if body != {"role_id": "role-1", "secret_id": "secret-1"}:
                return httpx.Response(
                    400, json={"errors": ["invalid role or secret ID"]}
                )
            self.logins += 1
            token = f"approle-{self.logins}"
            self.valid_tokens.add(token)
            return httpx.Response(
                200, json={"auth": {"client_token": token, "lease_duration": 3600}}
            )
        if path == "/v1/auth/kubernetes/login":
            self.logins += 1
            token = f"k8s-{self.logins}"
            self.valid_tokens.add(token)
            return httpx.Response(
                200, json={"auth": {"client_token": token, "lease_duration": 3600}}
            )
        if request.headers.get("X-Vault-Token") not in self.valid_tokens:
            return httpx.Response(403, json={"errors": ["permission denied"]})
        if self.mount_missing:
            return httpx.Response(404, json={"errors": ["no handler for route"]})
        kind, _, key = path.removeprefix("/v1/secret/").partition("/")
        if kind == "data" and request.method == "GET":
            if key not in self.kv or key in self.soft_deleted:
                return httpx.Response(404)
            return httpx.Response(
                200,
                json={
                    "data": {
                        "data": self.kv[key],
                        "metadata": {"version": self.versions.get(key, 1)},
                    }
                },
            )
        if kind == "data" and request.method == "POST":
            body = json.loads(request.content)
            cas = body.get("options", {}).get("cas")
            if cas is not None and cas != self.versions.get(key, 0):
                return httpx.Response(400, json={"errors": ["check-and-set mismatch"]})
            self.kv[key] = body["data"]
            self.soft_deleted.discard(key)
            self.versions[key] = self.versions.get(key, 0) + 1
            return httpx.Response(200, json={"data": {"version": self.versions[key]}})
        if kind == "metadata" and request.method == "GET":
            if key not in self.versions:
                return httpx.Response(404)
            return httpx.Response(
                200, json={"data": {"current_version": self.versions[key]}}
            )
        if kind == "metadata" and request.method == "DELETE":
            self.kv.pop(key, None)
            self.versions.pop(key, None)
            self.soft_deleted.discard(key)
            return httpx.Response(204)
        if kind == "metadata" and request.method == "LIST":
            children = {
                k.removeprefix(f"{key}/").split("/")[0]
                + ("/" if "/" in k.removeprefix(f"{key}/") else "")
                for k in self.kv
                if k.startswith(f"{key}/")
            }
            if not children:
                return httpx.Response(404)
            return httpx.Response(200, json={"data": {"keys": sorted(children)}})
        return httpx.Response(400)


def _store(fake: FakeVault, **cfg) -> HashiCorpVaultStore:
    config = VaultConfig(
        addr="https://vault.example.com",
        mount="secret",
        prefix=PREFIX,
        token=cfg.pop("token", "root"),
        **cfg,
    )
    client = httpx.Client(
        base_url=config.addr, transport=httpx.MockTransport(fake.handler)
    )
    return HashiCorpVaultStore(config, client=client)


class TestKvOperations:
    def test_write_read_round_trip(self):
        fake = FakeVault()
        store = _store(fake)
        store.write("alice", ServiceAccountRecord("team-bot", "ct-1"))
        assert fake.kv == {f"{PREFIX}/alice/team-bot": {"ciphertext": "ct-1"}}
        assert store.read("alice", "team-bot") == ServiceAccountRecord(
            "team-bot", "ct-1"
        )

    def test_read_missing_is_none(self):
        assert _store(FakeVault()).read("alice", "ghost") is None

    def test_users_are_isolated(self):
        store = _store(FakeVault())
        store.write("alice", ServiceAccountRecord("team-bot", "a"))
        store.write("bob", ServiceAccountRecord("team-bot", "b"))
        assert store.read("alice", "team-bot").ciphertext == "a"
        assert store.read("bob", "team-bot").ciphertext == "b"

    def test_records_and_users(self):
        store = _store(FakeVault())
        store.write("alice", ServiceAccountRecord("b-bot", "x"))
        store.write("alice", ServiceAccountRecord("a-bot", "y"))
        store.write("bob", ServiceAccountRecord("c-bot", "z"))
        assert [r.sa_name for r in store.records("alice")] == ["a-bot", "b-bot"]
        assert store.records("carol") == []
        assert store.users() == ["alice", "bob"]

    def test_users_empty(self):
        assert _store(FakeVault()).users() == []

    def test_delete(self):
        fake = FakeVault()
        store = _store(fake)
        store.write("alice", ServiceAccountRecord("team-bot", "x"))
        assert store.delete("alice", "team-bot") is True
        assert fake.kv == {}
        assert store.delete("alice", "team-bot") is False

    @pytest.mark.parametrize(
        ("user", "sa", "error"),
        [
            ("..", "team-bot", InvalidVaultUser),
            ("alice", "../x", InvalidServiceAccountName),
        ],
    )
    def test_unsafe_names_rejected_before_any_call(self, user, sa, error):
        fake = FakeVault()
        store = _store(fake)
        with pytest.raises(error):
            store.read(user, sa)
        assert fake.requests == []


class TestAuth:
    def test_static_token_header_and_namespace(self):
        fake = FakeVault()
        _store(fake, namespace="team-ns").read("alice", "x")
        sent = fake.requests[-1].headers
        assert sent["X-Vault-Token"] == "root"
        assert sent["X-Vault-Namespace"] == "team-ns"

    def test_wrong_token_is_503(self):
        vault = FakeVault()
        store = _store(vault, token="wrong")
        with pytest.raises(VaultAccessDenied):
            store.read("alice", "x")

    def test_kubernetes_login(self, tmp_path):
        jwt = tmp_path / "token"
        jwt.write_text("pod-jwt")
        fake = FakeVault()
        with patch(
            "deep_agent.temporal.identity.hashicorp_vault.VAULT_K8S_JWT_PATH", str(jwt)
        ):
            store = _store(fake, token="", k8s_role="sales-agent")
            store.write("alice", ServiceAccountRecord("team-bot", "x"))
            store.read("alice", "team-bot")
        assert fake.logins == 1  # token cached between calls
        login = fake.requests[0]
        assert json.loads(login.content) == {"role": "sales-agent", "jwt": "pod-jwt"}

    def test_kubernetes_relogin_once_on_403(self, tmp_path):
        jwt = tmp_path / "token"
        jwt.write_text("pod-jwt")
        fake = FakeVault()
        with patch(
            "deep_agent.temporal.identity.hashicorp_vault.VAULT_K8S_JWT_PATH", str(jwt)
        ):
            store = _store(fake, token="", k8s_role="sales-agent")
            store.read("alice", "x")
            fake.valid_tokens.clear()  # token revoked
            fake.valid_tokens.add("root")
            assert store.read("alice", "x") is None
        assert fake.logins == 2

    def test_kubernetes_login_failure_is_503(self, tmp_path):
        vault = FakeVault()
        store = _store(vault, token="", k8s_role="sales-agent")
        with (
            patch(
                "deep_agent.temporal.identity.hashicorp_vault.VAULT_K8S_JWT_PATH",
                str(tmp_path / "missing"),
            ),
            pytest.raises(VaultAccessDenied),
        ):
            store.read("alice", "x")

    def test_approle_login_and_token_reuse(self):
        fake = FakeVault()
        store = _store(fake, approle_role_id="role-1", token="secret-1")
        store.write("alice", ServiceAccountRecord("team-bot", "x"))
        store.read("alice", "team-bot")
        assert fake.logins == 1  # token cached between calls
        assert fake.requests[0].url.path == "/v1/auth/approle/login"
        assert fake.requests[-1].headers["X-Vault-Token"] == "approle-1"

    def test_token_is_the_approle_secret_id(self):
        fake = FakeVault()
        store = _store(fake, token="secret-1", approle_role_id="role-1")
        store.read("alice", "x")
        # SCHEDULE_VAULT_TOKEN is the secret_id: sent to login, never as X-Vault-Token
        assert json.loads(fake.requests[0].content)["secret_id"] == "secret-1"
        assert all(r.headers.get("X-Vault-Token") != "secret-1" for r in fake.requests)
        assert fake.logins == 1

    def test_approle_wins_over_kubernetes(self):
        fake = FakeVault()
        _store(
            fake,
            token="secret-1",
            k8s_role="sales-agent",
            approle_role_id="role-1",
        ).read("alice", "x")
        assert fake.requests[0].url.path == "/v1/auth/approle/login"

    def test_approle_relogin_once_on_403(self):
        fake = FakeVault()
        store = _store(fake, approle_role_id="role-1", token="secret-1")
        store.read("alice", "x")
        fake.valid_tokens.clear()  # token revoked
        assert store.read("alice", "x") is None
        assert fake.logins == 2

    def test_approle_custom_mount_and_namespace(self):
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            if request.url.path == "/v1/auth/corp-approle/login":
                return httpx.Response(
                    200, json={"auth": {"client_token": "t", "lease_duration": 60}}
                )
            return httpx.Response(404)

        config = VaultConfig(
            addr="https://v",
            mount="secret",
            prefix=PREFIX,
            token="s",
            approle_role_id="r",
            approle_mount="corp-approle",
            namespace="team-ns",
        )
        store = HashiCorpVaultStore(
            config,
            client=httpx.Client(
                base_url="https://v", transport=httpx.MockTransport(handler)
            ),
        )
        assert store.read("alice", "x") is None
        assert seen[0].headers["X-Vault-Namespace"] == "team-ns"

    def test_approle_bad_secret_is_503(self):
        vault = FakeVault()
        store = _store(vault, approle_role_id="role-1", token="wrong")
        with pytest.raises(VaultAccessDenied):
            store.read("alice", "x")

    def test_unreachable_vault_is_503(self):
        def boom(_request):
            raise httpx.ConnectError("down")

        config = VaultConfig(addr="https://v", mount="secret", prefix=PREFIX, token="t")
        store = HashiCorpVaultStore(
            config,
            client=httpx.Client(
                base_url="https://v", transport=httpx.MockTransport(boom)
            ),
        )
        with pytest.raises(VaultAccessDenied):
            store.read("alice", "x")

    def test_server_error_is_503(self):
        store = _store(FakeVault())
        store._http = httpx.Client(
            base_url="https://v",
            transport=httpx.MockTransport(lambda _r: httpx.Response(500)),
        )
        record = ServiceAccountRecord("team-bot", "x")
        with pytest.raises(VaultAccessDenied):
            store.write("alice", record)

    @pytest.mark.parametrize(
        "config",
        [
            VaultConfig(addr="", mount="secret", prefix=PREFIX, token="t"),
            VaultConfig(addr="https://v", mount="secret", prefix=PREFIX),
            VaultConfig(
                addr="https://v", mount="secret", prefix=PREFIX, approle_role_id="r"
            ),
        ],
    )
    def test_misconfiguration_rejected(self, config):
        with pytest.raises(RuntimeError):
            HashiCorpVaultStore(config)

    def test_token_not_in_repr(self):
        config = VaultConfig(
            addr="https://v", mount="secret", prefix=PREFIX, token="s3cret"
        )
        assert "s3cret" not in repr(config)
        approle = VaultConfig(
            addr="https://v",
            mount="secret",
            prefix=PREFIX,
            approle_role_id="r",
            token="s3cret-id",
        )
        assert "s3cret-id" not in repr(approle)


class TestReviewFixes:
    def test_create_only_if_absent(self):
        fake = FakeVault()
        store = _store(fake)
        assert store.create("alice", ServiceAccountRecord("team-bot", "a")) is True
        assert store.create("alice", ServiceAccountRecord("team-bot", "b")) is False
        assert fake.kv[f"{PREFIX}/alice/team-bot"]["ciphertext"] == "a"

    def test_malformed_read_is_503(self):
        fake = FakeVault()
        store = _store(fake)
        fake.kv[f"{PREFIX}/alice/team-bot"] = {"wrong": "shape"}
        with pytest.raises(StoredRecordInvalid):
            store.read("alice", "team-bot")
        assert store.records("alice") == []  # skipped when listing

    def test_malformed_list_is_503(self):
        store = _store(FakeVault())
        store._http = httpx.Client(
            base_url="https://v",
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(200, json={"data": {}})
            ),
        )
        with pytest.raises(StoredRecordInvalid):
            store.users()

    def test_delete_of_corrupted_entry_still_works(self):
        fake = FakeVault()
        store = _store(fake)
        store.write("alice", ServiceAccountRecord("team-bot", "x"))
        fake.kv[f"{PREFIX}/alice/team-bot"] = {"wrong": "shape"}
        assert store.delete("alice", "team-bot") is True
        assert fake.kv == {}


KEY = f"{PREFIX}/alice/team-bot"


class TestSoftDeleted:
    """Latest version deleted outside the app; metadata (and version) remain."""

    def _soft_deleted(self) -> tuple[FakeVault, HashiCorpVaultStore]:
        fake = FakeVault()
        store = _store(fake)
        store.write("alice", ServiceAccountRecord("team-bot", "old"))
        fake.soft_deleted.add(KEY)
        return fake, store

    def test_read_is_none(self):
        _, store = self._soft_deleted()
        assert store.read("alice", "team-bot") is None
        assert store.records("alice") == []

    def test_delete_purges_metadata_and_reports_absent(self):
        fake, store = self._soft_deleted()
        assert store.delete("alice", "team-bot") is False
        assert KEY not in fake.versions  # purged
        assert store.create("alice", ServiceAccountRecord("team-bot", "new")) is True

    def test_create_overwrites_soft_deleted_key(self):
        fake, store = self._soft_deleted()
        assert store.create("alice", ServiceAccountRecord("team-bot", "new")) is True
        assert store.read("alice", "team-bot").ciphertext == "new"
        assert fake.versions[KEY] == 2

    def test_create_still_refuses_live_record(self):
        fake, store = self._soft_deleted()
        fake.soft_deleted.clear()
        assert store.create("alice", ServiceAccountRecord("team-bot", "new")) is False
        assert fake.kv[KEY]["ciphertext"] == "old"

    def test_create_loses_to_concurrent_write(self):
        fake, store = self._soft_deleted()
        real_request = store._request

        def racing_request(method, path, allow=(), **kwargs):
            resp = real_request(method, path, allow=allow, **kwargs)
            if method == "GET" and "/metadata/" in path:
                fake.versions[KEY] += 1  # someone writes after we read metadata
            return resp

        store._request = racing_request
        assert store.create("alice", ServiceAccountRecord("team-bot", "new")) is False

    def test_create_after_concurrent_purge_is_false(self):
        fake, store = self._soft_deleted()
        fake.soft_deleted.clear()
        real_request = store._request

        def purge_first(method, path, allow=(), **kwargs):
            if method == "GET" and "/metadata/" in path:
                fake.versions.pop(KEY)  # purged right after our cas: 0 failed
            return real_request(method, path, allow=allow, **kwargs)

        store._request = purge_first
        assert store.create("alice", ServiceAccountRecord("team-bot", "new")) is False

    def test_replace_is_false(self):
        _, store = self._soft_deleted()
        assert store.replace("alice", ServiceAccountRecord("team-bot", "x")) is False

    def test_malformed_metadata_is_503(self):
        fake, store = self._soft_deleted()
        real_request = store._request

        def bad_metadata(method, path, allow=(), **kwargs):
            if method == "GET" and "/metadata/" in path:
                return httpx.Response(200, json={"data": {}})
            return real_request(method, path, allow=allow, **kwargs)

        store._request = bad_metadata
        record = ServiceAccountRecord("team-bot", "new")
        with pytest.raises(StoredRecordInvalid):
            store.create("alice", record)


class TestBadRequest:
    def test_non_cas_400_is_503_not_duplicate(self):
        store = _store(FakeVault())
        store._http = httpx.Client(
            base_url="https://v",
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(400, json={"errors": ["invalid data"]})
            ),
        )
        record = ServiceAccountRecord("team-bot", "x")
        with pytest.raises(VaultAccessDenied):
            store.create("alice", record)


class TestMissingMount:
    """Vault returns 404 for every path when the KV mount does not exist."""

    def _store(self) -> HashiCorpVaultStore:
        fake = FakeVault()
        fake.mount_missing = True
        return _store(fake)

    def test_write_is_503(self):
        store = self._store()
        record = ServiceAccountRecord("team-bot", "x")
        with pytest.raises(VaultAccessDenied):
            store.write("alice", record)

    def test_create_is_503_not_success(self):
        store = self._store()
        record = ServiceAccountRecord("team-bot", "x")
        with pytest.raises(VaultAccessDenied):
            store.create("alice", record)

    def test_reads_treat_404_as_absent(self):
        store = self._store()
        assert store.read("alice", "team-bot") is None
        assert store.records("alice") == []
        assert store.delete("alice", "team-bot") is False


class TestReplace:
    def test_replace_missing_is_false(self):
        assert (
            _store(FakeVault()).replace("alice", ServiceAccountRecord("t", "x"))
            is False
        )

    def test_replace_existing_and_only_if_unchanged(self):
        fake = FakeVault()
        store = _store(fake)
        store.write("alice", ServiceAccountRecord("team-bot", "current"))
        stale = ServiceAccountRecord("team-bot", "stale")
        assert store.replace("alice", stale, expected="other") is False
        assert fake.kv[f"{PREFIX}/alice/team-bot"]["ciphertext"] == "current"
        assert store.replace("alice", stale, expected="current") is True
        assert fake.kv[f"{PREFIX}/alice/team-bot"]["ciphertext"] == "stale"

    def test_replace_loses_to_concurrent_write(self):
        fake = FakeVault()
        store = _store(fake)
        store.write("alice", ServiceAccountRecord("team-bot", "v1"))
        real_request = store._request

        def racing_request(method, path, allow=(), **kwargs):
            resp = real_request(method, path, allow=allow, **kwargs)
            if method == "GET":  # someone writes between our read and our write
                fake.versions[f"{PREFIX}/alice/team-bot"] += 1
            return resp

        store._request = racing_request
        assert store.replace("alice", ServiceAccountRecord("team-bot", "v2")) is False

    def test_replace_malformed_is_503(self):
        fake = FakeVault()
        store = _store(fake)
        store.write("alice", ServiceAccountRecord("team-bot", "x"))
        store._http = httpx.Client(
            base_url="https://v",
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(200, json={"data": {}})
            ),
        )
        record = ServiceAccountRecord("team-bot", "y")
        with pytest.raises(StoredRecordInvalid):
            store.replace("alice", record)


class TestOutOfBandKeys:
    def test_invalid_names_are_skipped(self):
        fake = FakeVault()
        store = _store(fake)
        store.write("alice", ServiceAccountRecord("team-bot", "x"))
        fake.kv[f"{PREFIX}/alice/Bad Name"] = {"ciphertext": "y"}
        fake.kv[f"{PREFIX}/bad user/team-bot"] = {"ciphertext": "z"}
        assert [r.sa_name for r in store.records("alice")] == ["team-bot"]
        assert store.users() == ["alice"]


class TestServiceAccountIsolation:
    """Agents sharing one Vault base path must not see each other's SAs."""

    @staticmethod
    def _agent_store(fake: FakeVault, agent: str, org: str = "") -> HashiCorpVaultStore:
        from unittest.mock import MagicMock

        from deep_agent.temporal.identity.entities import AgentNamespace
        from deep_agent.temporal.identity.settings import vault_config

        app = MagicMock(
            SCHEDULE_VAULT_PATH="team/sa",  # shared by every agent
            SCHEDULE_VAULT_ADDR="https://vault.example.com",
            SCHEDULE_VAULT_KV_MOUNT="secret",
            SCHEDULE_VAULT_TOKEN="root",
            SCHEDULE_VAULT_K8S_ROLE="",
            SCHEDULE_VAULT_K8S_AUTH_MOUNT="kubernetes",
            SCHEDULE_VAULT_ROLE_ID="",
            SCHEDULE_VAULT_APPROLE_MOUNT="approle",
            SCHEDULE_VAULT_NAMESPACE="",
            SCHEDULE_VAULT_TLS_VERIFY=True,
        )
        config = vault_config(app, AgentNamespace(agent=agent, org=org))
        client = httpx.Client(
            base_url=config.addr, transport=httpx.MockTransport(fake.handler)
        )
        return HashiCorpVaultStore(config, client=client)

    @pytest.mark.parametrize(
        ("agent", "org"),
        [("hr-agent", "acme"), ("sales-agent", "globex"), ("sales-agent", "")],
    )
    def test_other_agent_cannot_see_service_account(self, agent, org):
        fake = FakeVault()
        mine = self._agent_store(fake, "sales-agent", "acme")
        theirs = self._agent_store(fake, agent, org)
        mine.write("alice-sub", ServiceAccountRecord("team-bot", "ct"))

        assert mine.read("alice-sub", "team-bot") is not None
        assert theirs.read("alice-sub", "team-bot") is None  # same user, other agent
        assert theirs.records("alice-sub") == []
        assert theirs.users() == []
        assert theirs.create("alice-sub", ServiceAccountRecord("team-bot", "other"))
        assert mine.read("alice-sub", "team-bot").ciphertext == "ct"  # untouched

    def test_other_owner_cannot_see_service_account(self):
        fake = FakeVault()
        store = self._agent_store(fake, "sales-agent", "acme")
        store.write("alice-sub", ServiceAccountRecord("team-bot", "ct"))
        assert store.read("bob-sub", "team-bot") is None
        assert store.records("bob-sub") == []

    def test_keys_are_scoped_by_org_agent_and_owner(self):
        fake = FakeVault()
        self._agent_store(fake, "sales-agent", "acme").write(
            "alice-sub", ServiceAccountRecord("team-bot", "ct")
        )
        assert list(fake.kv) == ["team/sa/acme/sales-agent/alice-sub/team-bot"]
