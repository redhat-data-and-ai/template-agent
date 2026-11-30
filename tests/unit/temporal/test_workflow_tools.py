"""Unit tests for workflow management tool functions."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from deep_agent.temporal.tools.workflow_tools import (
    _decode_blueprint,
    _safe_literal,
    _to_schedule_id,
    create_workflow,
    delete_workflow,
    list_workflows,
    pause_workflow,
    resume_workflow,
    trigger_workflow,
    update_workflow,
)


class TestHelpers:
    def test_to_schedule_id(self):
        assert _to_schedule_id("weekly") == "sched-weekly"
        assert _to_schedule_id("my-wf") == "sched-my-wf"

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
        result = await create_workflow("weekly", "hello", "0 9 * * MON")
        assert result["status"] == "success"
        assert result["name"] == "weekly"
        assert result["cron"] == "0 9 * * MON"

    async def test_already_exists(self, mock_client):
        mock_client.create_schedule = AsyncMock(
            side_effect=Exception("schedule already exists")
        )
        result = await create_workflow("weekly", "hello", "0 9 * * MON")
        assert result["status"] == "error"
        assert "already exists" in result["message"]

    async def test_generic_error(self, mock_client):
        mock_client.create_schedule = AsyncMock(
            side_effect=RuntimeError("connection lost")
        )
        result = await create_workflow("weekly", "hello", "0 9 * * MON")
        assert result["status"] == "error"
        assert "connection lost" in result["message"]

    async def test_custom_timeout_retries(self, mock_client):
        mock_client.create_schedule = AsyncMock()
        result = await create_workflow(
            "wf", "prompt", "* * * * *", timeout_minutes=60, retries=5
        )
        assert result["status"] == "success"

        call_args = mock_client.create_schedule.call_args
        schedule = call_args.kwargs.get("schedule", call_args[1].get("schedule"))
        blueprint = (
            schedule.action.args[0] if schedule.action.args else schedule.action.arg
        )
        assert blueprint["timeout_minutes"] == 60
        assert blueprint["retries"] == 5


class TestListWorkflows:
    async def test_returns_workflows(self, mock_client):
        sched = MagicMock()
        sched.id = "sched-weekly"
        sched.info.next_action_times = []
        sched.info.recent_actions = []
        sched.schedule.state.paused = False
        sched.schedule.state.note = "weekly | 0 9 * * MON"
        sched.schedule.spec.cron_expressions = []

        async def mock_list():
            async def _gen():
                yield sched

            return _gen()

        mock_client.list_schedules = mock_list

        result = await list_workflows()
        assert result["status"] == "success"
        assert result["count"] == 1
        assert result["workflows"][0]["name"] == "weekly"
        assert result["workflows"][0]["cron"] == "0 9 * * MON"
        assert result["workflows"][0]["status"] == "active"

    async def test_paused_workflow(self, mock_client):
        sched = MagicMock()
        sched.id = "sched-paused"
        sched.info.next_action_times = []
        sched.info.recent_actions = []
        sched.schedule.state.paused = True
        sched.schedule.state.note = "paused | 0 0 * * *"
        sched.schedule.spec.cron_expressions = []

        async def mock_list():
            async def _gen():
                yield sched

            return _gen()

        mock_client.list_schedules = mock_list

        result = await list_workflows()
        assert result["workflows"][0]["status"] == "paused"

    async def test_skips_non_sched_prefix(self, mock_client):
        sched = MagicMock()
        sched.id = "other-thing"

        async def mock_list():
            async def _gen():
                yield sched

            return _gen()

        mock_client.list_schedules = mock_list

        result = await list_workflows()
        assert result["count"] == 0

    async def test_error_handling(self, mock_client):
        mock_client.list_schedules = AsyncMock(side_effect=RuntimeError("fail"))
        result = await list_workflows()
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
        result = await updater(mock_input)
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
        result = await updater(mock_input)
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
            return await updater(desc_input)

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
            result = await updater(desc_input)
            assert result.schedule.state.note == "weekly | 0 10 * * MON"
            return result

        handle.update = _capture_update
        mock_client.get_schedule_handle.return_value = handle
        result = await update_workflow("weekly", cron="0 10 * * MON")
        assert result["status"] == "success"

    async def test_error(self, mock_client):
        mock_client.get_schedule_handle.return_value.update = AsyncMock(
            side_effect=Exception("fail")
        )
        result = await update_workflow("bad", prompt="x")
        assert result["status"] == "error"
