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
        self.logins = 0
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == "/v1/auth/kubernetes/login":
            self.logins += 1
            token = f"k8s-{self.logins}"
            self.valid_tokens.add(token)
            return httpx.Response(
                200, json={"auth": {"client_token": token, "lease_duration": 3600}}
            )
        if request.headers.get("X-Vault-Token") not in self.valid_tokens:
            return httpx.Response(403, json={"errors": ["permission denied"]})
        kind, _, key = path.removeprefix("/v1/secret/").partition("/")
        if kind == "data" and request.method == "GET":
            if key not in self.kv:
                return httpx.Response(404)
            return httpx.Response(200, json={"data": {"data": self.kv[key]}})
        if kind == "data" and request.method == "POST":
            body = json.loads(request.content)
            if body.get("options", {}).get("cas") == 0 and key in self.kv:
                return httpx.Response(400, json={"errors": ["check-and-set mismatch"]})
            self.kv[key] = body["data"]
            return httpx.Response(200, json={"data": {"version": 1}})
        if kind == "metadata" and request.method == "DELETE":
            self.kv.pop(key, None)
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
        with pytest.raises(error):
            _store(fake).read(user, sa)
        assert fake.requests == []


class TestAuth:
    def test_static_token_header_and_namespace(self):
        fake = FakeVault()
        _store(fake, namespace="team-ns").read("alice", "x")
        sent = fake.requests[-1].headers
        assert sent["X-Vault-Token"] == "root"
        assert sent["X-Vault-Namespace"] == "team-ns"

    def test_wrong_token_is_503(self):
        with pytest.raises(VaultAccessDenied):
            _store(FakeVault(), token="wrong").read("alice", "x")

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
        with (
            patch(
                "deep_agent.temporal.identity.hashicorp_vault.VAULT_K8S_JWT_PATH",
                str(tmp_path / "missing"),
            ),
            pytest.raises(VaultAccessDenied),
        ):
            _store(FakeVault(), token="", k8s_role="sales-agent").read("alice", "x")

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
        with pytest.raises(VaultAccessDenied):
            store.write("alice", ServiceAccountRecord("team-bot", "x"))

    @pytest.mark.parametrize(
        "config",
        [
            VaultConfig(addr="", mount="secret", prefix=PREFIX, token="t"),
            VaultConfig(addr="https://v", mount="secret", prefix=PREFIX),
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
        fake.kv[f"{PREFIX}/alice/team-bot"] = {"wrong": "shape"}
        assert _store(fake).delete("alice", "team-bot") is True
        assert fake.kv == {}
