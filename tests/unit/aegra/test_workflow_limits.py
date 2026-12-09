"""Unit tests for workflow-per-user limits in workflow_routes.py."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from deep_agent.aegra.workflow_routes import create_workflow, get_quota
from deep_agent.temporal.identity.entities import AgentNamespace, Caller, Owner
from deep_agent.temporal.tools.workflow_tools import (
    _parse_note,
    count_user_workflows,
)

OWNER = Owner(sub="u-1", email="test-user@example.com", preferred_username="test-user")


@pytest.fixture(autouse=True)
def authorized_developer():
    """A developer with a usable service account (auth is tested elsewhere)."""
    container = MagicMock()
    container.authorizer.authorize_schedule = AsyncMock(return_value=OWNER)
    container.authorizer.developer = AsyncMock(return_value=Caller(OWNER, None))
    mock_repo = MagicMock()
    mock_repo.store_consent = AsyncMock()
    with (
        patch("deep_agent.aegra.workflow_routes.identity", container),
        patch(
            "deep_agent.aegra.workflow_routes.PersonalizationRepository",
            return_value=mock_repo,
        ),
        patch(
            "deep_agent.aegra.workflow_routes.settings",
            MagicMock(database_uri="postgresql://test/test"),
        ),
    ):
        yield container


ALICE = Owner(sub="alice-sub", preferred_username="alice")
BOB = Owner(sub="bob-sub", preferred_username="bob")
SALES_MEMO = {"agent": "sales-agent", "org": "", "owner": "alice-sub"}


@pytest.fixture(autouse=True)
def sales_agent():
    """Every test runs as ``sales-agent`` (no org)."""
    container = MagicMock()
    container.settings.namespace = AgentNamespace(agent="sales-agent")
    with patch("deep_agent.temporal.tools.workflow_tools.identity", container):
        yield


def sid(name: str, user: str = "alice") -> str:
    return f"sched-:sales-agent:{user}:{name}"


class TestParseNote:
    def test_full_note(self):
        result = _parse_note("my-wf | 0 9 * * MON | alice")
        assert result == {"name": "my-wf", "cron": "0 9 * * MON", "created_by": "alice"}

    def test_note_without_created_by(self):
        result = _parse_note("my-wf | 0 9 * * MON")
        assert result == {"name": "my-wf", "cron": "0 9 * * MON"}
        assert "created_by" not in result

    def test_empty_note(self):
        result = _parse_note("")
        assert result == {"name": ""}

    def test_name_only(self):
        result = _parse_note("my-wf")
        assert result == {"name": "my-wf"}


class TestCountUserWorkflows:
    def _make_sched(self, sched_id: str, note: str):
        mock_sched = AsyncMock()
        mock_sched.id = sched_id
        mock_sched.schedule.state.note = note
        mock_sched.memo = AsyncMock(return_value=SALES_MEMO)
        return mock_sched

    def _make_client(self, schedules: list):
        mock_client = AsyncMock()
        mock_iter = AsyncMock()
        mock_iter.__aiter__ = lambda self: self
        mock_iter.__anext__ = AsyncMock(side_effect=[*schedules, StopAsyncIteration])
        mock_client.list_schedules = AsyncMock(return_value=mock_iter)
        return mock_client

    @pytest.mark.asyncio
    async def test_counts_matching_user(self):
        sched = self._make_sched(sid("wf1"), "wf1 | 0 9 * * * | alice")
        client = self._make_client([sched])
        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            count = await count_user_workflows(ALICE)
        assert count == 1

    @pytest.mark.asyncio
    async def test_does_not_count_other_user(self):
        sched = self._make_sched(sid("wf1"), "wf1 | 0 9 * * * | alice")
        client = self._make_client([sched])
        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            count = await count_user_workflows(BOB)
        assert count == 0

    @pytest.mark.asyncio
    async def test_raises_on_temporal_error(self):
        with (
            patch(
                "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
                side_effect=Exception("connection failed"),
            ),
            pytest.raises(Exception, match="connection failed"),
        ):
            await count_user_workflows(ALICE)

    @pytest.mark.asyncio
    async def test_skips_non_sched_prefix(self):
        sched = self._make_sched("other-wf1", "wf1 | 0 9 * * * | alice")
        client = self._make_client([sched])
        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            count = await count_user_workflows(ALICE)
        assert count == 0

    @pytest.mark.asyncio
    async def test_counts_multiple_for_same_user(self):
        s1 = self._make_sched(sid("wf1"), "wf1 | 0 9 * * * | alice")
        s2 = self._make_sched(sid("wf2"), "wf2 | 0 10 * * * | alice")
        s3 = self._make_sched(sid("wf3", "bob"), "wf3 | 0 11 * * * | bob")
        client = self._make_client([s1, s2, s3])
        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            count = await count_user_workflows(ALICE)
        assert count == 2

    @pytest.mark.asyncio
    async def test_no_created_by_in_note(self):
        sched = self._make_sched("sched-wf1", "wf1 | 0 9 * * *")
        client = self._make_client([sched])
        with patch(
            "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
            return_value=client,
        ):
            count = await count_user_workflows(ALICE)
        assert count == 0


class TestCreateWorkflowLimit:
    def _make_request(self, auth_header: str = "Bearer valid-token"):
        from unittest.mock import MagicMock

        request = MagicMock()
        request.headers = {"authorization": auth_header}
        return request

    @pytest.mark.asyncio
    async def test_rejects_when_limit_reached(self):
        request = self._make_request()
        from deep_agent.aegra.workflow_routes import CreateWorkflowRequest

        req = CreateWorkflowRequest(
            name="new-wf", prompt="hello", cron="0 9 * * *", consent_accepted=True
        )

        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
            patch("deep_agent.aegra.workflow_routes.temporal_config") as mock_cfg,
            patch(
                "deep_agent.aegra.workflow_routes.count_user_workflows",
                new_callable=AsyncMock,
                return_value=10,
            ),
            pytest.raises(HTTPException) as exc,
        ):
            mock_cfg.enabled = True
            mock_cfg.max_workflows_per_user = 10
            await create_workflow(request, req)

        assert exc.value.status_code == 429
        assert "limit reached" in exc.value.detail.lower()

    @pytest.mark.asyncio
    async def test_allows_when_under_limit(self):
        request = self._make_request()
        from deep_agent.aegra.workflow_routes import CreateWorkflowRequest

        req = CreateWorkflowRequest(
            name="new-wf", prompt="hello", cron="0 9 * * *", consent_accepted=True
        )

        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
            patch("deep_agent.aegra.workflow_routes.temporal_config") as mock_cfg,
            patch(
                "deep_agent.aegra.workflow_routes.count_user_workflows",
                new_callable=AsyncMock,
                return_value=5,
            ),
            patch(
                "deep_agent.aegra.workflow_routes._create_wf",
                new_callable=AsyncMock,
                return_value={"status": "success", "id": "sched-new-wf"},
            ),
        ):
            mock_cfg.enabled = True
            mock_cfg.max_workflows_per_user = 10
            result = await create_workflow(request, req)

        assert result["status"] == "success"

    @pytest.mark.asyncio
    async def test_unlimited_when_zero(self):
        request = self._make_request()
        from deep_agent.aegra.workflow_routes import CreateWorkflowRequest

        req = CreateWorkflowRequest(
            name="new-wf", prompt="hello", cron="0 9 * * *", consent_accepted=True
        )

        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
            patch("deep_agent.aegra.workflow_routes.temporal_config") as mock_cfg,
            patch(
                "deep_agent.aegra.workflow_routes._create_wf",
                new_callable=AsyncMock,
                return_value={"status": "success", "id": "sched-new-wf"},
            ),
        ):
            mock_cfg.enabled = True
            mock_cfg.max_workflows_per_user = 0
            result = await create_workflow(request, req)

        assert result["status"] == "success"

    @pytest.mark.asyncio
    async def test_post_create_rollback_on_quota_exceeded(self):
        request = self._make_request()
        from deep_agent.aegra.workflow_routes import CreateWorkflowRequest

        req = CreateWorkflowRequest(
            name="new-wf", prompt="hello", cron="0 9 * * *", consent_accepted=True
        )

        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
            patch("deep_agent.aegra.workflow_routes.temporal_config") as mock_cfg,
            patch(
                "deep_agent.aegra.workflow_routes._create_wf",
                new_callable=AsyncMock,
                return_value={"status": "success", "id": "sched-new-wf"},
            ),
            patch(
                "deep_agent.aegra.workflow_routes.count_user_workflows",
                new_callable=AsyncMock,
                side_effect=[1, 3],
            ),
            patch(
                "deep_agent.aegra.workflow_routes._delete_wf",
                new_callable=AsyncMock,
                return_value={"status": "success"},
            ) as mock_delete,
            pytest.raises(HTTPException) as exc,
        ):
            mock_cfg.enabled = True
            mock_cfg.max_workflows_per_user = 2
            await create_workflow(request, req)

        assert exc.value.status_code == 429
        mock_delete.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_post_create_recount_failure_still_returns_success(self):
        request = self._make_request()
        from deep_agent.aegra.workflow_routes import CreateWorkflowRequest

        req = CreateWorkflowRequest(
            name="new-wf", prompt="hello", cron="0 9 * * *", consent_accepted=True
        )

        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
            patch("deep_agent.aegra.workflow_routes.temporal_config") as mock_cfg,
            patch(
                "deep_agent.aegra.workflow_routes._create_wf",
                new_callable=AsyncMock,
                return_value={"status": "success", "id": "sched-new-wf"},
            ),
            patch(
                "deep_agent.aegra.workflow_routes.count_user_workflows",
                new_callable=AsyncMock,
                side_effect=[1, Exception("Temporal unavailable")],
            ),
        ):
            mock_cfg.enabled = True
            mock_cfg.max_workflows_per_user = 2
            result = await create_workflow(request, req)

        assert result["status"] == "success"


class TestGetQuota:
    def _make_request(self):
        from unittest.mock import MagicMock

        request = MagicMock()
        request.headers = {"authorization": "Bearer valid-token"}
        return request

    @pytest.mark.asyncio
    async def test_returns_quota(self):
        request = self._make_request()

        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
            patch("deep_agent.aegra.workflow_routes.temporal_config") as mock_cfg,
            patch(
                "deep_agent.aegra.workflow_routes.count_user_workflows",
                new_callable=AsyncMock,
                return_value=3,
            ),
        ):
            mock_cfg.enabled = True
            mock_cfg.max_workflows_per_user = 10
            result = await get_quota(request)

        assert result["used"] == 3
        assert result["limit"] == 10
        assert result["remaining"] == 7
        assert result["can_create"] is True

    @pytest.mark.asyncio
    async def test_quota_at_limit(self):
        request = self._make_request()

        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
            patch("deep_agent.aegra.workflow_routes.temporal_config") as mock_cfg,
            patch(
                "deep_agent.aegra.workflow_routes.count_user_workflows",
                new_callable=AsyncMock,
                return_value=10,
            ),
        ):
            mock_cfg.enabled = True
            mock_cfg.max_workflows_per_user = 10
            result = await get_quota(request)

        assert result["used"] == 10
        assert result["remaining"] == 0
        assert result["can_create"] is False

    @pytest.mark.asyncio
    async def test_quota_unlimited(self):
        request = self._make_request()

        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
            patch("deep_agent.aegra.workflow_routes.temporal_config") as mock_cfg,
            patch(
                "deep_agent.aegra.workflow_routes.count_user_workflows",
                new_callable=AsyncMock,
                return_value=50,
            ),
        ):
            mock_cfg.enabled = True
            mock_cfg.max_workflows_per_user = 0
            result = await get_quota(request)

        assert result["remaining"] == -1
        assert result["can_create"] is True

    @pytest.mark.asyncio
    async def test_counts_callers_own_schedules(self):
        with (
            patch("deep_agent.aegra.workflow_routes.temporal_config") as mock_cfg,
            patch(
                "deep_agent.aegra.workflow_routes.count_user_workflows",
                new_callable=AsyncMock,
                return_value=1,
            ) as count,
        ):
            mock_cfg.enabled = True
            mock_cfg.max_workflows_per_user = 2
            await get_quota(self._make_request())

        count.assert_awaited_once_with(OWNER)

    @pytest.mark.asyncio
    async def test_post_create_rollback_delete_fails_pauses(self):
        request = self._make_request()
        from deep_agent.aegra.workflow_routes import CreateWorkflowRequest

        req = CreateWorkflowRequest(
            name="new-wf", prompt="hello", cron="0 9 * * *", consent_accepted=True
        )

        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
            patch("deep_agent.aegra.workflow_routes.temporal_config") as mock_cfg,
            patch(
                "deep_agent.aegra.workflow_routes._create_wf",
                new_callable=AsyncMock,
                return_value={"status": "success", "id": "sched-new-wf"},
            ),
            patch(
                "deep_agent.aegra.workflow_routes.count_user_workflows",
                new_callable=AsyncMock,
                side_effect=[1, 3],
            ),
            patch(
                "deep_agent.aegra.workflow_routes._delete_wf",
                new_callable=AsyncMock,
                return_value={"status": "error", "message": "delete failed"},
            ),
            patch(
                "deep_agent.aegra.workflow_routes._pause_wf",
                new_callable=AsyncMock,
                return_value={"status": "success"},
            ) as mock_pause,
            pytest.raises(HTTPException) as exc,
        ):
            mock_cfg.enabled = True
            mock_cfg.max_workflows_per_user = 2
            await create_workflow(request, req)

        assert exc.value.status_code == 429
        mock_pause.assert_awaited_once()
