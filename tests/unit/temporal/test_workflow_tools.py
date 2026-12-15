"""Unit tests for workflow management tool functions."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from deep_agent.temporal.identity.entities import AgentNamespace, Owner
from deep_agent.temporal.tools.workflow_tools import (
    _decode_blueprint,
    _safe_literal,
    agent_task_queue,
    belongs_to_agent,
    create_workflow,
    delete_workflow,
    list_workflows,
    pause_workflow,
    resume_workflow,
    schedule_id_for,
    schedule_memo,
    trigger_workflow,
    update_workflow,
    workflow_name,
)

OWNER = Owner(sub="owner-sub", email="jdoe@example.com", preferred_username="jdoe")
SALES = AgentNamespace(agent="sales-agent", org="acme")
SALES_MEMO = {"agent": "sales-agent", "org": "acme", "owner": "owner-sub"}


@pytest.fixture(autouse=True)
def sales_agent():
    """Every test runs as the ``acme`` org's ``sales-agent``."""
    container = MagicMock()
    container.settings.namespace = SALES
    with patch("deep_agent.temporal.tools.workflow_tools.identity", container):
        yield


def sid(name: str, user: str = "jdoe") -> str:
    return f"sched-acme:sales-agent:{user}:{name}"


class TestHelpers:
    def test_schedule_id_has_org_agent_user_and_name(self):
        assert schedule_id_for("jdoe", "weekly") == sid("weekly")
        assert schedule_id_for("bob", "weekly") != schedule_id_for("jdoe", "weekly")

    def test_mixed_case_config_gives_lowercase_id_memo_and_queue(self):
        container = MagicMock()
        container.settings.namespace = AgentNamespace(agent="Sales-Agent", org="ACME")
        with (
            patch("deep_agent.temporal.tools.workflow_tools.identity", container),
            patch("deep_agent.temporal.tools.workflow_tools.temporal_config") as cfg,
        ):
            cfg.task_queue = "durable-workflows"
            assert schedule_id_for("jdoe", "weekly") == sid("weekly")
            assert schedule_memo(OWNER) == SALES_MEMO
            assert agent_task_queue() == "durable-workflows:acme:sales-agent"
            assert belongs_to_agent(SALES_MEMO)

    def test_schedule_id_without_org(self):
        container = MagicMock()
        container.settings.namespace = AgentNamespace(agent="sales-agent")
        with patch("deep_agent.temporal.tools.workflow_tools.identity", container):
            assert schedule_id_for("jdoe", "weekly") == "sched-:sales-agent:jdoe:weekly"

    @pytest.mark.parametrize(
        ("user", "name"),
        [("", "weekly"), ("jdoe", ""), ("j:doe", "weekly"), ("jdoe", "a:b")],
    )
    def test_schedule_id_rejects_empty_or_separator(self, user, name):
        with pytest.raises(ValueError):
            schedule_id_for(user, name)

    def test_schedule_id_length_is_capped(self):
        with pytest.raises(ValueError, match="too long"):
            schedule_id_for("jdoe", "x" * 1000)

    def test_workflow_name(self):
        assert workflow_name(sid("weekly")) == "weekly"
        assert workflow_name("weekly") == "weekly"

    def test_workflow_name_starting_with_sched_is_kept_whole(self):
        assert workflow_name(sid("sched-weekly")) == "sched-weekly"

    def test_safe_literal_escapes_quotes(self):
        assert _safe_literal('test"name') == 'test\\"name'
        assert _safe_literal("test\\path") == "test\\\\path"
        assert _safe_literal("clean") == "clean"

    def test_decode_blueprint_dict(self):
        action = MagicMock()
        action.args = [{"name": "test", "prompt": "hello"}]
        result = _decode_blueprint(action)
        assert result == {"name": "test", "prompt": "hello"}

    def test_decode_blueprint_protobuf(self):
        payload = MagicMock()
        payload.data = '{"name": "test", "prompt": "hi"}'
        action = MagicMock()
        action.args = [payload]
        result = _decode_blueprint(action)
        assert result == {"name": "test", "prompt": "hi"}

    def test_decode_blueprint_no_args(self):
        action = MagicMock(spec=[])
        result = _decode_blueprint(action)
        assert result == {}

    def test_decode_blueprint_empty_args(self):
        action = MagicMock()
        action.args = []
        result = _decode_blueprint(action)
        assert result == {}

    def test_decode_blueprint_bad_json(self):
        payload = MagicMock()
        payload.data = "not-json"
        action = MagicMock()
        action.args = [payload]
        result = _decode_blueprint(action)
        assert result == {}


@pytest.fixture()
def mock_client():
    client = AsyncMock()
    # get_schedule_handle is SYNC — returns a handle object, not a coroutine
    client.get_schedule_handle = MagicMock()
    with patch(
        "deep_agent.temporal.tools.workflow_tools.get_temporal_client",
        new_callable=AsyncMock,
        return_value=client,
    ):
        yield client


class TestCreateWorkflow:
    async def test_success(self, mock_client):
        mock_client.create_schedule = AsyncMock()
        result = await create_workflow(
            "weekly", "hello", "0 9 * * MON", "team-sa", OWNER
        )
        assert result["status"] == "success"
        assert result["name"] == "weekly"
        assert result["id"] == sid("weekly")
        assert result["cron"] == "0 9 * * MON"
        kwargs = mock_client.create_schedule.call_args.kwargs
        assert kwargs["id"] == sid("weekly")
        assert kwargs["schedule"].action.id.startswith(
            "wf-acme:sales-agent:jdoe:weekly-"
        )

    async def test_schedule_runs_on_this_agents_task_queue(self, mock_client):
        mock_client.create_schedule = AsyncMock()
        with patch(
            "deep_agent.temporal.tools.workflow_tools.temporal_config"
        ) as config:
            config.task_queue = "durable-workflows"
            await create_workflow("weekly", "hi", "* * * * *", "sa", OWNER)
        schedule = mock_client.create_schedule.call_args.kwargs["schedule"]
        assert schedule.action.task_queue == "durable-workflows:acme:sales-agent"

    async def test_two_users_same_name_get_different_schedules(self, mock_client):
        mock_client.create_schedule = AsyncMock()
        bob = Owner(sub="bob-sub", preferred_username="bob")
        await create_workflow("weekly", "hi", "* * * * *", "sa", OWNER)
        await create_workflow("weekly", "hi", "* * * * *", "sa", bob)
        ids = [c.kwargs["id"] for c in mock_client.create_schedule.call_args_list]
        assert ids == [sid("weekly"), sid("weekly", "bob")]

    async def test_already_exists(self, mock_client):
        mock_client.create_schedule = AsyncMock(
            side_effect=Exception("schedule already exists")
        )
        result = await create_workflow(
            "weekly", "hello", "0 9 * * MON", "team-sa", OWNER
        )
        assert result["status"] == "error"
        assert "already exists" in result["message"]

    async def test_generic_error(self, mock_client):
        mock_client.create_schedule = AsyncMock(
            side_effect=RuntimeError("connection lost")
        )
        result = await create_workflow(
            "weekly", "hello", "0 9 * * MON", "team-sa", OWNER
        )
        assert result["status"] == "error"
        assert "connection lost" in result["message"]

    async def test_custom_timeout_retries(self, mock_client):
        mock_client.create_schedule = AsyncMock()
        result = await create_workflow(
            "wf", "prompt", "* * * * *", "team-sa", OWNER, timeout_minutes=60, retries=5
        )
        assert result["status"] == "success"

        call_args = mock_client.create_schedule.call_args
        schedule = call_args.kwargs.get("schedule", call_args[1].get("schedule"))
        blueprint = (
            schedule.action.args[0] if schedule.action.args else schedule.action.arg
        )
        assert blueprint["timeout_minutes"] == 60
        assert blueprint["retries"] == 5

    @pytest.mark.parametrize(
        ("org", "vault_dir"),
        [("acme", ("acme", "sales-agent")), ("", ("sales-agent",))],
    )
    async def test_blueprint_agent_org_match_vault_path(
        self, mock_client, org, vault_dir
    ):
        namespace = AgentNamespace(agent="sales-agent", org=org)
        mock_client.create_schedule = AsyncMock()
        container = MagicMock()
        container.settings.namespace = namespace
        with patch("deep_agent.temporal.tools.workflow_tools.identity", container):
            await create_workflow("wf", "p", "* * * * *", "team-sa", OWNER)

        schedule = mock_client.create_schedule.call_args.kwargs["schedule"]
        blueprint = (
            schedule.action.args[0] if schedule.action.args else schedule.action.arg
        )
        assert blueprint["agent"] == "sales-agent"
        assert blueprint["org"] == org  # "" when no org — never a default
        assert namespace.path_parts == vault_dir


class TestListWorkflows:
    async def test_returns_workflows(self, mock_client):
        sched = MagicMock()
        sched.memo = AsyncMock(return_value=SALES_MEMO)
        sched.id = sid("weekly")
        sched.info.next_action_times = []
        sched.info.recent_actions = []
        sched.schedule.state.paused = False
        sched.schedule.state.note = "weekly | 0 9 * * MON | jdoe"
        sched.schedule.spec.cron_expressions = []

        async def mock_list():
            async def _gen():
                yield sched

            return _gen()

        mock_client.list_schedules = mock_list

        result = await list_workflows(OWNER)
        assert result["status"] == "success"
        assert result["count"] == 1
        assert result["workflows"][0]["name"] == "weekly"
        assert result["workflows"][0]["cron"] == "0 9 * * MON"
        assert result["workflows"][0]["status"] == "active"

    async def test_paused_workflow(self, mock_client):
        sched = MagicMock()
        sched.memo = AsyncMock(return_value=SALES_MEMO)
        sched.id = sid("paused")
        sched.info.next_action_times = []
        sched.info.recent_actions = []
        sched.schedule.state.paused = True
        sched.schedule.state.note = "paused | 0 0 * * * | jdoe"
        sched.schedule.spec.cron_expressions = []

        async def mock_list():
            async def _gen():
                yield sched

            return _gen()

        mock_client.list_schedules = mock_list

        result = await list_workflows(OWNER)
        assert result["workflows"][0]["status"] == "paused"

    async def test_skips_non_sched_prefix(self, mock_client):
        sched = MagicMock()
        sched.memo = AsyncMock(return_value={})
        sched.id = "other-thing"

        async def mock_list():
            async def _gen():
                yield sched

            return _gen()

        mock_client.list_schedules = mock_list

        result = await list_workflows(OWNER)
        assert result["count"] == 0

    async def test_error_handling(self, mock_client):
        mock_client.list_schedules = AsyncMock(side_effect=RuntimeError("fail"))
        result = await list_workflows(OWNER)
        assert result["status"] == "error"


class TestDeleteWorkflow:
    async def test_success(self, mock_client):
        handle = AsyncMock()
        mock_client.get_schedule_handle.return_value = handle
        result = await delete_workflow("weekly")
        assert result["status"] == "success"
        handle.delete.assert_called_once()

    async def test_not_found(self, mock_client):
        mock_client.get_schedule_handle.return_value.delete = AsyncMock(
            side_effect=Exception("not found")
        )
        result = await delete_workflow("missing")
        assert result["status"] == "error"


class TestPauseWorkflow:
    async def test_success(self, mock_client):
        handle = AsyncMock()
        mock_client.get_schedule_handle.return_value = handle
        result = await pause_workflow("weekly")
        assert result["status"] == "success"
        handle.update.assert_called_once()

    async def test_callback_sets_paused(self, mock_client):
        """Verify the updater callback actually sets paused=True."""
        handle = AsyncMock()
        mock_client.get_schedule_handle.return_value = handle

        await pause_workflow("weekly")
        updater = handle.update.call_args[0][0]

        mock_input = MagicMock()
        mock_input.description.schedule.state.paused = False
        mock_input.description.schedule.state.note = "test | * * * * *"
        result = updater(mock_input)
        assert result.schedule.state.paused is True
        assert result.schedule.state.note == "test | * * * * *"

    async def test_error(self, mock_client):
        mock_client.get_schedule_handle.side_effect = Exception("fail")
        result = await pause_workflow("bad")
        assert result["status"] == "error"


class TestResumeWorkflow:
    async def test_success(self, mock_client):
        handle = AsyncMock()
        mock_client.get_schedule_handle.return_value = handle
        result = await resume_workflow("weekly")
        assert result["status"] == "success"
        handle.update.assert_called_once()

    async def test_callback_sets_unpaused(self, mock_client):
        """Verify the updater callback actually sets paused=False."""
        handle = AsyncMock()
        mock_client.get_schedule_handle.return_value = handle

        await resume_workflow("weekly")
        updater = handle.update.call_args[0][0]

        mock_input = MagicMock()
        mock_input.description.schedule.state.paused = True
        mock_input.description.schedule.state.note = "test | * * * * *"
        result = updater(mock_input)
        assert result.schedule.state.paused is False
        assert result.schedule.state.note == "test | * * * * *"


class TestTriggerWorkflow:
    async def test_success(self, mock_client):
        handle = AsyncMock()
        mock_client.get_schedule_handle.return_value = handle
        result = await trigger_workflow("weekly")
        assert result["status"] == "success"
        handle.trigger.assert_called_once()

    async def test_error(self, mock_client):
        mock_client.get_schedule_handle.return_value.trigger = AsyncMock(
            side_effect=Exception("not found")
        )
        result = await trigger_workflow("missing")
        assert result["status"] == "error"


class TestUpdateWorkflow:
    async def test_update_prompt(self, mock_client):
        handle = AsyncMock()

        async def _capture_update(updater):
            desc_input = MagicMock()
            action = MagicMock()
            action.args = [{"prompt": "old", "name": "weekly"}]
            desc_input.description.schedule.action = action
            desc_input.description.schedule.spec = MagicMock()
            desc_input.description.schedule.state = MagicMock()
            desc_input.description.schedule.state.note = "weekly | 0 9 * * MON"
            return updater(desc_input)

        handle.update = _capture_update
        mock_client.get_schedule_handle.return_value = handle
        result = await update_workflow("weekly", prompt="new prompt")
        assert result["status"] == "success"

    async def test_update_cron(self, mock_client):
        handle = AsyncMock()

        async def _capture_update(updater):
            desc_input = MagicMock()
            action = MagicMock()
            action.args = [{"prompt": "hello", "name": "weekly"}]
            desc_input.description.schedule.action = action
            desc_input.description.schedule.spec = MagicMock()
            desc_input.description.schedule.state = MagicMock()
            desc_input.description.schedule.state.note = "weekly | 0 9 * * MON"
            result = updater(desc_input)
            assert result.schedule.state.note == "weekly | 0 10 * * MON"
            return result

        handle.update = _capture_update
        mock_client.get_schedule_handle.return_value = handle
        result = await update_workflow("weekly", cron="0 10 * * MON")
        assert result["status"] == "success"

    async def test_update_overlap_policy(self, mock_client):
        from temporalio.client import ScheduleActionStartWorkflow

        handle = AsyncMock()
        called = False

        async def _capture_update(updater):
            nonlocal called
            called = True
            desc_input = MagicMock()
            action = ScheduleActionStartWorkflow(
                "BlueprintWorkflow",
                args=[{"prompt": "hello", "name": "weekly"}],
                id="wf-id",
                task_queue="tq",
            )
            desc_input.description.schedule.action = action
            desc_input.description.schedule.spec = MagicMock()
            desc_input.description.schedule.state = MagicMock()
            desc_input.description.schedule.state.note = "weekly | 0 9 * * MON"
            desc_input.description.schedule.policy = MagicMock()
            result = updater(desc_input)
            from temporalio.client import ScheduleOverlapPolicy

            assert result.schedule.policy.overlap == ScheduleOverlapPolicy.ALLOW_ALL
            assert action.args[0]["schedule"]["overlap_policy"] == "allow"
            return result

        handle.update = _capture_update
        mock_client.get_schedule_handle.return_value = handle
        result = await update_workflow("weekly", overlap_policy="allow")
        assert result["status"] == "success"
        assert called, "handle.update was never called"

    async def test_update_overlap_policy_invalid_ignored(self, mock_client):
        handle = AsyncMock()
        original_overlap = object()
        called = False

        async def _capture_update(updater):
            nonlocal called
            called = True
            desc_input = MagicMock()
            action = MagicMock()
            action.args = [{"prompt": "hello", "name": "weekly"}]
            desc_input.description.schedule.action = action
            desc_input.description.schedule.spec = MagicMock()
            desc_input.description.schedule.state = MagicMock()
            desc_input.description.schedule.state.note = "weekly | 0 9 * * MON"
            desc_input.description.schedule.policy = MagicMock()
            desc_input.description.schedule.policy.overlap = original_overlap
            result = updater(desc_input)
            assert result.schedule.policy.overlap is original_overlap
            return result

        handle.update = _capture_update
        mock_client.get_schedule_handle.return_value = handle
        result = await update_workflow("weekly", overlap_policy="invalid")
        assert result["status"] == "success"
        assert called, "handle.update was never called"

    async def test_error(self, mock_client):
        mock_client.get_schedule_handle.return_value.update = AsyncMock(
            side_effect=Exception("fail")
        )
        result = await update_workflow("bad", prompt="x")
        assert result["status"] == "error"


class TestAgentScoping:
    @pytest.mark.parametrize(
        ("memo", "expected"),
        [
            ({"agent": "sales-agent", "org": "acme"}, True),
            ({"agent": "hr-agent", "org": "acme"}, False),
            ({"agent": "sales-agent", "org": "other"}, False),
            ({"agent": "sales-agent", "org": ""}, False),
            ({}, False),  # no memo → not this agent's
        ],
    )
    def test_belongs_to_agent(self, sales_agent, memo, expected):
        assert belongs_to_agent(memo) is expected

    def test_agent_without_org(self):
        container = MagicMock()
        container.settings.namespace = AgentNamespace(agent="sales-agent")
        with patch("deep_agent.temporal.tools.workflow_tools.identity", container):
            assert belongs_to_agent({"agent": "sales-agent", "org": ""})
            assert not belongs_to_agent({"agent": "sales-agent", "org": "acme"})

    async def test_create_records_agent_memo(self, mock_client, sales_agent):
        mock_client.create_schedule = AsyncMock()
        await create_workflow("wf", "p", "* * * * *", "team-sa", OWNER)
        memo = mock_client.create_schedule.call_args.kwargs["memo"]
        assert memo == {"agent": "sales-agent", "org": "acme", "owner": "owner-sub"}

    async def test_list_skips_other_agents(self, mock_client, sales_agent):
        def make(sched_id, memo):
            sched = MagicMock()
            sched.id = sched_id
            sched.memo = AsyncMock(return_value=memo)
            sched.info.next_action_times = []
            sched.info.recent_actions = []
            sched.schedule.state.paused = False
            sched.schedule.state.note = f"{sched_id} | * * * * * | jdoe"
            sched.schedule.spec.cron_expressions = []
            return sched

        mine = make(sid("mine"), SALES_MEMO)
        theirs = make(sid("theirs"), {"agent": "hr-agent", "org": "acme"})

        async def mock_list():
            async def _gen():
                yield mine
                yield theirs

            return _gen()

        mock_client.list_schedules = mock_list
        result = await list_workflows(OWNER)
        assert [w["id"] for w in result["workflows"]] == [sid("mine")]


class TestUpdateServiceAccount:
    async def test_cannot_clear_service_account(self):
        result = await update_workflow("daily", service_account="")
        assert result == {
            "status": "error",
            "message": "service_account cannot be cleared",
        }


class TestListIsOwnerOnly:
    async def test_only_callers_schedules_are_listed(self, mock_client):
        def make(sched_id, created_by):
            sched = MagicMock()
            sched.id = sched_id
            sched.memo = AsyncMock(return_value=SALES_MEMO)
            sched.info.next_action_times = []
            sched.info.recent_actions = []
            sched.schedule.state.paused = False
            sched.schedule.state.note = f"{sched_id} | * * * * * | {created_by}"
            sched.schedule.spec.cron_expressions = []
            return sched

        scheds = [make(sid("mine"), "jdoe"), make(sid("mine", "bob"), "bob")]

        async def mock_list():
            async def _gen():
                for sched in scheds:
                    yield sched

            return _gen()

        mock_client.list_schedules = mock_list
        result = await list_workflows(OWNER)
        assert [w["id"] for w in result["workflows"]] == [sid("mine")]

    async def test_empty_user_lists_nothing(self, mock_client):
        legacy = MagicMock()
        legacy.id = "sched-legacy"
        legacy.schedule.state.note = "legacy | * * * * *"

        async def mock_list():
            async def _gen():
                yield legacy

            return _gen()

        mock_client.list_schedules = mock_list
        assert (await list_workflows(Owner(sub="")))["workflows"] == []

    async def test_reassigned_username_does_not_see_old_owners_schedules(
        self, mock_client
    ):
        """Same username, different ``sub``: the stored owner decides."""
        old = MagicMock()
        old.id = sid("daily")  # same "jdoe" prefix as the new jdoe
        old.memo = AsyncMock(return_value={**SALES_MEMO, "owner": "old-jdoe-sub"})
        old.schedule.state.note = "daily | * * * * * | jdoe"

        async def mock_list():
            async def _gen():
                yield old

            return _gen()

        mock_client.list_schedules = mock_list
        assert (await list_workflows(OWNER))["workflows"] == []
