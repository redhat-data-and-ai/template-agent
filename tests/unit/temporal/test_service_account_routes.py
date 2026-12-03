"""Route tests for /api/schedules/service-accounts."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from deep_agent.aegra import service_account_routes as routes
from deep_agent.temporal.identity.entities import Caller, Owner, ServiceAccountRecord
from deep_agent.temporal.identity.errors import (
    DeveloperAccessRequired,
    IdentityError,
    PersonalAccountRejected,
    ServiceAccountForbidden,
)

ALICE = Owner(sub="alice-sub", email="alice@example.com", preferred_username="alice")
BASE = "/api/schedules/service-accounts"


@pytest.fixture()
def container():
    c = MagicMock()
    c.authorizer.developer = AsyncMock(return_value=Caller(ALICE, "builders"))
    c.broker.register = AsyncMock(return_value=ServiceAccountRecord("team-bot", "ct"))
    c.broker.update = AsyncMock()
    c.broker.list_usable = AsyncMock(
        return_value=[ServiceAccountRecord("team-bot", "ct")]
    )
    c.broker.remove = AsyncMock()
    return c


@pytest.fixture()
def client(container):
    app = FastAPI()
    app.include_router(routes.router)
    app.add_exception_handler(IdentityError, routes.identity_error_handler)
    with patch.object(routes, "identity", container):
        yield TestClient(app)


class TestServiceAccountRoutes:
    def test_register_returns_name_only(self, client, container):
        resp = client.post(BASE, json={"sa_name": "team-bot", "ciphertext": "ct"})
        assert resp.status_code == 201
        assert resp.json() == {"sa_name": "team-bot"}
        container.broker.register.assert_awaited_once_with("team-bot", "ct", ALICE)

    def test_list_returns_names_only(self, client, container):
        assert client.get(BASE).json() == [{"sa_name": "team-bot"}]
        container.broker.list_usable.assert_awaited_once_with(ALICE)

    def test_rotate(self, client, container):
        resp = client.put(f"{BASE}/team-bot", json={"ciphertext": "new"})
        assert resp.json() == {"sa_name": "team-bot"}
        container.broker.update.assert_awaited_once_with("team-bot", "new", ALICE)

    def test_delete(self, client, container):
        resp = client.delete(f"{BASE}/team-bot")
        assert resp.json() == {"sa_name": "team-bot", "status": "deleted"}
        container.broker.remove.assert_awaited_once_with("team-bot", ALICE)

    @pytest.mark.parametrize(
        ("error", "status"),
        [
            (PersonalAccountRejected(), 422),
            (ServiceAccountForbidden(), 403),
        ],
    )
    def test_identity_errors_map_to_status(self, client, container, error, status):
        container.broker.register.side_effect = error
        resp = client.post(BASE, json={"sa_name": "team-bot", "ciphertext": "ct"})
        assert resp.status_code == status
        assert resp.json() == {"detail": str(error)}

    def test_non_developer_is_403_and_broker_untouched(self, client, container):
        container.authorizer.developer.side_effect = DeveloperAccessRequired()
        assert (
            client.post(BASE, json={"sa_name": "x", "ciphertext": "ct"}).status_code
            == 403
        )
        container.broker.register.assert_not_awaited()

    def test_scheduling_disabled_is_503_with_reason(self, client, container):
        from deep_agent.temporal.identity.errors import SchedulingDisabled

        container.authorizer.developer.side_effect = SchedulingDisabled(
            "Scheduled runs are disabled: unknown role(s) ['buildrs']"
        )
        resp = client.get(BASE)
        assert resp.status_code == 503
        assert "buildrs" in resp.json()["detail"]
