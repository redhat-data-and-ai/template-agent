"""End-to-end: service accounts are isolated per org, agent and owner.

Drives the real service-account HTTP routes for several agents deployed in
different orgs, all called by the *same* user and sharing one storage
location (local folder, or one Vault ``SCHEDULE_VAULT_PATH``). Everything
is real -- settings, ``IdentityContainer``, authorizer, broker, Fernet
cipher and both secret stores -- except the two external services: the SSO
login and the LDAP service-account check.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from cryptography.fernet import Fernet
from fastapi import FastAPI
from fastapi.testclient import TestClient

from deep_agent.aegra import service_account_routes as routes
from deep_agent.temporal import identity as identity_pkg
from deep_agent.temporal.identity import IdentityContainer
from deep_agent.temporal.identity.entities import Owner, SACredentials, TokenBundle
from deep_agent.temporal.identity.errors import IdentityError, SALoginFailed
from deep_agent.temporal.identity.hashicorp_vault import HashiCorpVaultStore
from deep_agent.temporal.identity.settings import IdentitySettings
from deep_agent.temporal.identity.vault import LocalVault

from .test_hashicorp_vault import FakeVault

USER = "alice-sub"  # the same person in every agent
VAULT_TOKEN = "vault-token"
KEY = (
    Fernet.generate_key().decode()
)  # one key everywhere: isolation must not rely on keys

AGENT_B = ("a", "b")  # org a, agent b: where s1 is registered
AGENT_C = ("a", "c")  # same org, different agent
OTHER_ORG_B = ("x", "b")  # different org, same agent name


def _settings(org: str, agent: str, backend: str, vault_path: str) -> IdentitySettings:
    app = MagicMock(
        SCHEDULE_VAULT_PATH=vault_path,
        SCHEDULE_VAULT_TOKEN=VAULT_TOKEN if backend == "local" else "root",
        SA_CREDENTIAL_ENCRYPTION_KEY=KEY,
        SA_CREDENTIAL_ENCRYPTION_KEY_PREVIOUS=None,
        DEPLOYED_AGENT_NAME=agent,
        DEPLOYED_AGENT_ORG=org,
        AGENT_PORT=5002,
        SCHEDULE_VAULT_BACKEND=backend,
        SCHEDULE_VAULT_ADDR="https://vault.example.com",
        SCHEDULE_VAULT_KV_MOUNT="secret",
        SCHEDULE_VAULT_K8S_ROLE="",
        SCHEDULE_VAULT_K8S_AUTH_MOUNT="kubernetes",
        SCHEDULE_VAULT_ROLE_ID="",
        SCHEDULE_VAULT_APPROLE_MOUNT="approle",
        SCHEDULE_VAULT_NAMESPACE="",
        SCHEDULE_VAULT_TLS_VERIFY=True,
    )
    with (
        patch("deep_agent.src.settings.settings", app),
        patch("deep_agent.aegra.auth.SSO_ISSUER_URL", "https://sso/realms/x/"),
        patch("deep_agent.aegra.auth.SSO_CLIENT_ID", "agent-client"),
        patch("deep_agent.aegra.auth.SSO_CLIENT_SECRET", "s"),
    ):
        return IdentitySettings.load()


class Agent:
    """One deployed agent: its own identity container and HTTP client."""

    def __init__(self, org: str, agent: str, backend: str, vault_path: str) -> None:
        self.container = IdentityContainer()
        self.container.__dict__["settings"] = _settings(org, agent, backend, vault_path)
        broker = self.container.broker  # real broker, real store, real cipher
        # External services only: SSO accepts the SA, LDAP says it is an SA.
        broker._sso = MagicMock(
            login=AsyncMock(
                return_value=TokenBundle("access", "refresh", expires_at=9e9)
            )
        )
        broker._verifier = MagicMock(verify=AsyncMock())
        broker._decode_claims = lambda _token: {"sub": "sa-sub"}

        app = FastAPI()
        app.include_router(routes.router)
        app.add_exception_handler(IdentityError, routes.identity_error_handler)
        self._client = TestClient(app)

    def call(self, method: str, path: str = "", **kwargs) -> httpx.Response:
        with patch.object(routes, "identity", self.container):
            return self._client.request(
                method, f"/api/schedules/service-accounts{path}", **kwargs
            )

    def register(self, sa_name: str) -> httpx.Response:
        ciphertext = self.container.broker._cipher.encrypt(
            SACredentials(username=f"{sa_name}-user", password="secret")
        )
        return self.call("POST", json={"sa_name": sa_name, "ciphertext": ciphertext})

    def names(self) -> list[str]:
        return [r["sa_name"] for r in self.call("GET").json()]

    async def token(self, sa_name: str, user: str = USER) -> TokenBundle:
        return await self.container.broker.get_token(Owner(sub=user), sa_name)


@pytest.fixture(autouse=True)
def _same_user_everywhere():
    with (
        patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
        patch("deep_agent.aegra.auth.DEV_USER_ID", USER),
        patch.object(routes, "emit_audit_event"),
    ):
        yield


@pytest.fixture(params=["local", "hashicorp"])
def agents(request, tmp_path):
    """Three agents sharing one storage location, keyed by (org, agent)."""
    if request.param == "local":
        LocalVault.initialize(tmp_path, VAULT_TOKEN)
        vault_path = str(tmp_path)
        yield {
            key: Agent(*key, backend="local", vault_path=vault_path)
            for key in (AGENT_B, AGENT_C, OTHER_ORG_B)
        }
        return

    fake = FakeVault()

    def store(config):
        client = httpx.Client(
            base_url=config.addr, transport=httpx.MockTransport(fake.handler)
        )
        return HashiCorpVaultStore(config, client=client)

    with patch.object(identity_pkg, "HashiCorpVaultStore", store):
        agents = {
            key: Agent(*key, backend="hashicorp", vault_path="team/sa")
            for key in (AGENT_B, AGENT_C, OTHER_ORG_B)
        }
        for agent in agents.values():
            agent.container.broker  # store is built while the patch is active
        yield agents


class TestServiceAccountIsolation:
    def test_registered_sa_is_visible_only_in_its_own_agent(self, agents):
        assert agents[AGENT_B].register("s1").status_code == 201

        assert agents[AGENT_B].names() == ["s1"]
        assert agents[AGENT_C].names() == []  # same org, different agent
        assert agents[OTHER_ORG_B].names() == []  # different org, same agent name

    def test_other_agents_cannot_rotate_or_delete_it(self, agents):
        agents[AGENT_B].register("s1")

        for key in (AGENT_C, OTHER_ORG_B):
            rotate = agents[key].call("PUT", "/s1", json={"ciphertext": "x"})
            delete = agents[key].call("DELETE", "/s1")
            assert rotate.status_code == 403
            assert delete.status_code == 403
        assert agents[AGENT_B].names() == ["s1"]  # still there

    def test_same_name_can_be_registered_independently_per_agent(self, agents):
        assert agents[AGENT_B].register("s1").status_code == 201
        # Not "already exists": each agent has its own s1
        assert agents[AGENT_C].register("s1").status_code == 201
        assert agents[OTHER_ORG_B].register("s1").status_code == 201

        assert agents[AGENT_C].call("DELETE", "/s1").status_code == 200
        assert agents[AGENT_B].names() == ["s1"]  # unaffected
        assert agents[OTHER_ORG_B].names() == ["s1"]  # unaffected

    async def test_scheduled_runs_cannot_use_another_agents_sa(self, agents):
        agents[AGENT_B].register("s1")

        assert (await agents[AGENT_B].token("s1")).access_token == "access"
        for key in (AGENT_C, OTHER_ORG_B):
            with pytest.raises(SALoginFailed, match="not registered"):
                await agents[key].token("s1")

    async def test_other_owner_in_same_agent_cannot_use_it(self, agents):
        agents[AGENT_B].register("s1")
        with pytest.raises(SALoginFailed, match="not registered"):
            await agents[AGENT_B].token("s1", user="bob-sub")
