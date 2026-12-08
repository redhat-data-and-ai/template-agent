"""Auth checks on workflow routes: owner capture, manage rule, SA folder lookup."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from deep_agent.aegra import workflow_routes
from deep_agent.aegra.service_account_routes import identity_error_handler
from deep_agent.temporal.identity.entities import Caller, Owner
from deep_agent.temporal.identity.errors import (
    IdentityError,
    ServiceAccountForbidden,
)

ALICE = Owner(sub="alice-sub", email="alice@example.com", preferred_username="alice")
BOB = Owner(sub="bob-sub", email="bob@example.com", preferred_username="bob")


@pytest.fixture()
def authorizer():
    from deep_agent.temporal.identity.authorizer import ScheduleAuthorizer

    broker = MagicMock()
    broker.verify_usable = AsyncMock()
    resolver = MagicMock()
    resolver.resolve = AsyncMock(return_value=Caller(ALICE, None))
    return ScheduleAuthorizer(broker, resolver)


@pytest.fixture()
def client(authorizer):
    app = FastAPI()
    app.include_router(workflow_routes.router)
    app.add_exception_handler(IdentityError, identity_error_handler)
    container = MagicMock(authorizer=authorizer)
    mock_repo = MagicMock()
    mock_repo.store_consent = AsyncMock()
    with (
        patch.object(workflow_routes, "identity", container),
        patch.object(workflow_routes, "_check_temporal"),
        patch.object(
            workflow_routes, "count_user_workflows", AsyncMock(return_value=0)
        ),
        patch.object(
            workflow_routes, "PersonalizationRepository", return_value=mock_repo
        ),
        patch.object(
            workflow_routes,
            "settings",
            MagicMock(database_uri="postgresql://test/test"),
        ),
    ):
        yield TestClient(app)


def _schedule_owned_by(owner: Owner):
    return patch.object(
        workflow_routes, "_schedule_owner", AsyncMock(return_value=owner)
    )


class TestCreate:
    def test_owner_comes_from_caller_not_body(self, client):
        create = AsyncMock(return_value={"status": "success"})
        with patch.object(workflow_routes, "_create_wf", create):
            resp = client.post(
                "/api/workflows",
                json={
                    "name": "daily",
                    "prompt": "hi",
                    "cron": "0 3 * * *",
                    "consent_accepted": True,
                    "service_account": "team-bot",
                    "owner": {"sub": "mallory"},  # ignored
                },
            )
        assert resp.status_code == 200
        assert create.await_args.args[4] == ALICE

    def test_missing_sa_is_400(self, client):
        resp = client.post(
            "/api/workflows",
            json={
                "name": "daily",
                "prompt": "hi",
                "cron": "* * * * *",
                "consent_accepted": True,
            },
        )
        assert resp.status_code == 400

    def test_sa_not_in_callers_folder_is_403(self, client, authorizer):
        authorizer._broker.verify_usable.side_effect = ServiceAccountForbidden()
        resp = client.post(
            "/api/workflows",
            json={
                "name": "d",
                "prompt": "hi",
                "cron": "* * * * *",
                "consent_accepted": True,
                "service_account": "x",
            },
        )
        assert resp.status_code == 403


class TestDeveloperOnly:
    def test_plain_user_cannot_create(self, client, authorizer):
        authorizer._resolver.resolve = AsyncMock(return_value=Caller(ALICE, "users"))
        resp = client.post(
            "/api/workflows",
            json={
                "name": "d",
                "prompt": "hi",
                "cron": "* * * * *",
                "consent_accepted": True,
                "service_account": "team-bot",
            },
        )
        assert resp.status_code == 403
        assert "Developer access required" in resp.json()["detail"]

    def test_plain_user_cannot_list(self, client, authorizer):
        authorizer._resolver.resolve = AsyncMock(return_value=Caller(ALICE, "users"))
        assert client.get("/api/workflows").status_code == 403


class TestManage:
    def test_non_owner_cannot_delete(self, client):
        with _schedule_owned_by(BOB):
            resp = client.delete("/api/workflows/daily")
        assert resp.status_code == 403

    def test_owner_can_delete(self, client):
        with (
            _schedule_owned_by(ALICE),
            patch.object(workflow_routes, "_delete_wf", AsyncMock(return_value={})),
        ):
            resp = client.delete("/api/workflows/daily")
        assert resp.status_code == 200

    def test_owner_changing_sa_checks_own_folder(self, client, authorizer):
        with (
            _schedule_owned_by(ALICE),
            patch.object(
                workflow_routes, "_update_wf", AsyncMock(return_value={"status": "ok"})
            ),
        ):
            resp = client.put(
                "/api/workflows/daily", json={"service_account": "team-bot"}
            )
        assert resp.status_code == 200
        authorizer._broker.verify_usable.assert_awaited_once_with("team-bot", ALICE)

    def test_admin_role_cannot_edit_someone_elses_schedule(self, client, authorizer):
        authorizer._resolver.resolve = AsyncMock(return_value=Caller(ALICE, "admins"))
        update = AsyncMock()
        with (
            _schedule_owned_by(BOB),
            patch.object(workflow_routes, "_update_wf", update),
        ):
            resp = client.put("/api/workflows/daily", json={"prompt": "changed"})
        assert resp.status_code == 403
        update.assert_not_awaited()


class TestBulkOps:
    @pytest.mark.parametrize(
        ("path", "fn"),
        [
            ("/api/workflows/pause-all", "_pause_all_wf"),
            ("/api/workflows/resume-all", "_resume_all_wf"),
            ("/api/workflows/delete-all", "_delete_all_wf"),
        ],
    )
    def test_scoped_to_callers_own_schedules(self, client, path, fn):
        op = AsyncMock(return_value={"status": "success"})
        with patch.object(workflow_routes, fn, op):
            assert client.post(path).status_code == 200
        op.assert_awaited_once_with(ALICE)

    def test_plain_user_cannot_delete_all(self, client, authorizer):
        authorizer._resolver.resolve = AsyncMock(return_value=Caller(ALICE, "users"))
        op = AsyncMock()
        with patch.object(workflow_routes, "_delete_all_wf", op):
            assert client.post("/api/workflows/delete-all").status_code == 403
        op.assert_not_awaited()


class TestOtherAgentsSchedules:
    async def test_schedule_of_another_agent_is_not_found(self):
        from fastapi import HTTPException

        desc = MagicMock()
        desc.memo = AsyncMock(return_value={"agent": "hr-agent", "org": ""})
        handle = MagicMock()
        handle.describe = AsyncMock(return_value=desc)
        temporal = MagicMock()
        temporal.get_schedule_handle.return_value = handle
        with (
            patch.object(
                workflow_routes,
                "get_temporal_client",
                AsyncMock(return_value=temporal),
            ),
            patch.object(workflow_routes, "belongs_to_agent", return_value=False),
            pytest.raises(HTTPException) as exc,
        ):
            await workflow_routes._schedule_owner("daily")
        assert exc.value.status_code == 404


class TestScheduleOwnerLookup:
    @staticmethod
    def _temporal(describe):
        handle = MagicMock()
        handle.describe = describe
        temporal = MagicMock()
        temporal.get_schedule_handle.return_value = handle
        return patch.object(
            workflow_routes, "get_temporal_client", AsyncMock(return_value=temporal)
        )

    @pytest.mark.parametrize(
        ("error", "status"),
        [(RuntimeError("schedule not found"), 404), (RuntimeError("timeout"), 503)],
    )
    async def test_temporal_errors(self, error, status):
        from fastapi import HTTPException

        with (
            self._temporal(AsyncMock(side_effect=error)),
            pytest.raises(HTTPException) as exc,
        ):
            await workflow_routes._schedule_owner("daily")
        assert exc.value.status_code == status

    @pytest.mark.parametrize(
        ("blueprint", "expected"),
        [
            ({"owner": {"sub": "bob-sub", "preferred_username": "bob"}}, "bob-sub"),
            ({}, ""),  # created before owners were recorded → no owner
        ],
    )
    async def test_reads_owner_from_blueprint(self, blueprint, expected):
        desc = MagicMock()
        desc.memo = AsyncMock(return_value={})
        with (
            self._temporal(AsyncMock(return_value=desc)),
            patch.object(workflow_routes, "_decode_blueprint", return_value=blueprint),
            patch.object(workflow_routes, "belongs_to_agent", return_value=True),
        ):
            owner = await workflow_routes._schedule_owner("daily")
        assert owner.sub == expected


class TestPerScheduleRoutesRequireManager:
    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("get", "/api/workflows/daily"),
            ("post", "/api/workflows/daily/trigger"),
            ("post", "/api/workflows/daily/pause"),
            ("post", "/api/workflows/daily/resume"),
            ("get", "/api/workflows/daily/runs"),
        ],
    )
    def test_non_owner_is_403(self, client, method, path):
        with _schedule_owned_by(BOB):
            assert getattr(client, method)(path).status_code == 403


class TestListOwnerOnly:
    def test_list_passes_callers_username(self, client):
        lister = AsyncMock(return_value={"status": "success", "workflows": []})
        with patch.object(workflow_routes, "_list_wf", lister):
            assert client.get("/api/workflows").status_code == 200
        lister.assert_awaited_once_with(ALICE)


class TestScheduleIdIsPerUser:
    """The route builds the ID from the caller, so other users' schedules are 404."""

    @staticmethod
    def _temporal(describe):
        handle = MagicMock()
        handle.describe = describe
        temporal = MagicMock()
        temporal.get_schedule_handle.return_value = handle
        return temporal

    def test_lookup_uses_callers_own_schedule_id(self, client):
        temporal = self._temporal(AsyncMock(side_effect=RuntimeError("not found")))
        with (
            patch.object(
                workflow_routes, "schedule_id_for", side_effect=lambda u, n: f"{u}/{n}"
            ),
            patch.object(
                workflow_routes,
                "get_temporal_client",
                AsyncMock(return_value=temporal),
            ),
        ):
            resp = client.delete("/api/workflows/daily")
        assert resp.status_code == 404  # Bob's "daily" is never looked up
        temporal.get_schedule_handle.assert_called_once_with("alice/daily")

    def test_action_gets_the_full_schedule_id(self, client):
        delete = AsyncMock(return_value={})
        with (
            patch.object(
                workflow_routes, "schedule_id_for", side_effect=lambda u, n: f"{u}/{n}"
            ),
            _schedule_owned_by(ALICE),
            patch.object(workflow_routes, "_delete_wf", delete),
        ):
            assert client.delete("/api/workflows/daily").status_code == 200
        delete.assert_awaited_once_with("alice/daily")

    def test_unbuildable_id_is_400(self, client):
        with patch.object(
            workflow_routes, "schedule_id_for", side_effect=ValueError("bad username")
        ):
            resp = client.delete("/api/workflows/daily")
        assert resp.status_code == 400
        assert resp.json()["detail"] == "bad username"

    def test_create_rejects_unbuildable_id_before_creating(self, client):
        create = AsyncMock()
        with (
            patch.object(
                workflow_routes, "schedule_id_for", side_effect=ValueError("too long")
            ),
            patch.object(workflow_routes, "_create_wf", create),
        ):
            resp = client.post(
                "/api/workflows",
                json={
                    "name": "d",
                    "prompt": "hi",
                    "cron": "* * * * *",
                    "consent_accepted": True,
                    "service_account": "team-bot",
                },
            )
        assert resp.status_code == 400
        create.assert_not_awaited()


class TestRouteErrorHandling:
    def test_trigger_error_returns_503(self, client):
        with (
            _schedule_owned_by(ALICE),
            patch.object(
                workflow_routes,
                "_trigger_wf",
                AsyncMock(return_value={"status": "error", "message": "fail"}),
            ),
        ):
            resp = client.post("/api/workflows/daily/trigger")
        assert resp.status_code == 503

    def test_pause_error_returns_503(self, client):
        with (
            _schedule_owned_by(ALICE),
            patch.object(
                workflow_routes,
                "_pause_wf",
                AsyncMock(return_value={"status": "error", "message": "fail"}),
            ),
        ):
            resp = client.post("/api/workflows/daily/pause")
        assert resp.status_code == 503

    def test_resume_error_returns_503(self, client):
        with (
            _schedule_owned_by(ALICE),
            patch.object(
                workflow_routes,
                "_resume_wf",
                AsyncMock(return_value={"status": "error", "message": "fail"}),
            ),
        ):
            resp = client.post("/api/workflows/daily/resume")
        assert resp.status_code == 503

    def test_delete_error_returns_503(self, client):
        with (
            _schedule_owned_by(ALICE),
            patch.object(
                workflow_routes,
                "_delete_wf",
                AsyncMock(return_value={"status": "error", "message": "fail"}),
            ),
        ):
            resp = client.delete("/api/workflows/daily")
        assert resp.status_code == 503

    def test_trigger_success_returns_200(self, client):
        with (
            _schedule_owned_by(ALICE),
            patch.object(
                workflow_routes,
                "_trigger_wf",
                AsyncMock(return_value={"status": "success"}),
            ),
        ):
            resp = client.post("/api/workflows/daily/trigger")
        assert resp.status_code == 200


class TestTemporalUnavailable:
    def test_get_workflow_temporal_error_returns_503(self, client):
        with (
            _schedule_owned_by(ALICE),
            patch.object(
                workflow_routes,
                "get_temporal_client",
                AsyncMock(side_effect=Exception("connection refused")),
            ),
        ):
            resp = client.get("/api/workflows/daily")
        assert resp.status_code == 503

    def test_list_runs_temporal_error_returns_503(self, client):
        with (
            _schedule_owned_by(ALICE),
            patch.object(
                workflow_routes,
                "get_temporal_client",
                AsyncMock(side_effect=Exception("connection refused")),
            ),
        ):
            resp = client.get("/api/workflows/daily/runs")
        assert resp.status_code == 503
