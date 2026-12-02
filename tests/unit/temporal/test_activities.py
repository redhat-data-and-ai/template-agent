"""Unit tests for Temporal activities (monolithic and split)."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from temporalio.exceptions import ApplicationError

from deep_agent.temporal.models import (
    AgentCall,
    PollInput,
    PollResult,
    ResultInput,
    StatusUpdateInput,
    StepResponse,
    SubmitResult,
)


def _make_activity_info(heartbeat_details=None):
    info = MagicMock()
    info.heartbeat_details = heartbeat_details or []
    return info


def _mock_auth(enabled=False):
    auth = AsyncMock()
    auth.enabled = enabled
    auth.gw_headers = AsyncMock(return_value={"Content-Type": "application/json"})
    return auth


def _make_response(status_code=200, json_data=None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data or {}
    resp.raise_for_status = MagicMock()
    return resp


class TestSubmitAgentInvoke:
    """Tests for the submit_agent_invoke split activity."""

    @pytest.fixture(autouse=True)
    def _patch_activity(self):
        with patch("deep_agent.temporal.activities.activity") as mock_activity:
            mock_activity.logger = MagicMock()
            mock_activity.logger.info = MagicMock()
            self._activity = mock_activity
            yield

    @pytest.fixture(autouse=True)
    def _patch_auth(self):
        with patch(
            "deep_agent.temporal.activities.get_auth_provider",
            return_value=_mock_auth(enabled=False),
        ):
            yield

    async def test_success(self):
        call = AgentCall(agent="test-agent", message="hello", timeout=10)
        dev_login_resp = _make_response(200, {})
        invoke_resp = _make_response(200, {"thread_id": "t1", "run_id": "r1"})

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=[dev_login_resp, invoke_resp])
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "deep_agent.temporal.activities.httpx.AsyncClient",
            return_value=mock_client,
        ):
            from deep_agent.temporal.activities import submit_agent_invoke

            result = await submit_agent_invoke(call)

        assert isinstance(result, SubmitResult)
        assert result.thread_id == "t1"
        assert result.run_id == "r1"

    async def test_missing_thread_id_raises(self):
        call = AgentCall(agent="test-agent", message="hello", timeout=10)
        dev_login_resp = _make_response(200, {})
        invoke_resp = _make_response(200, {"some": "data"})

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=[dev_login_resp, invoke_resp])
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "deep_agent.temporal.activities.httpx.AsyncClient",
            return_value=mock_client,
        ):
            from deep_agent.temporal.activities import submit_agent_invoke

            with pytest.raises(ApplicationError, match="Missing thread_id"):
                await submit_agent_invoke(call)


class TestPollAgentStatus:
    """Tests for the poll_agent_status split activity."""

    @pytest.fixture(autouse=True)
    def _patch_auth(self):
        with patch(
            "deep_agent.temporal.activities.get_auth_provider",
            return_value=_mock_auth(enabled=True),
        ):
            yield

    async def test_running(self):
        poll_input = PollInput(agent="test-agent", thread_id="t1", run_id="r1")
        poll_resp = _make_response(200, {"status": "running"})

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=poll_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "deep_agent.temporal.activities.httpx.AsyncClient",
            return_value=mock_client,
        ):
            from deep_agent.temporal.activities import poll_agent_status

            result = await poll_agent_status(poll_input)

        assert isinstance(result, PollResult)
        assert result.status == "running"

    async def test_success(self):
        poll_input = PollInput(agent="test-agent", thread_id="t1", run_id="r1")
        poll_resp = _make_response(200, {"status": "success"})

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=poll_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "deep_agent.temporal.activities.httpx.AsyncClient",
            return_value=mock_client,
        ):
            from deep_agent.temporal.activities import poll_agent_status

            result = await poll_agent_status(poll_input)

        assert result.status == "success"

    async def test_non_200_raises_application_error(self):
        """Non-200 poll response raises ApplicationError for retry."""
        poll_input = PollInput(agent="test-agent", thread_id="t1", run_id="r1")
        poll_resp = _make_response(429, {})

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=poll_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "deep_agent.temporal.activities.httpx.AsyncClient",
            return_value=mock_client,
        ):
            from deep_agent.temporal.activities import poll_agent_status

            with pytest.raises(ApplicationError, match="429"):
                await poll_agent_status(poll_input)

    async def test_non_200_auth_error_non_retryable(self):
        """401/403/404 poll responses are non-retryable."""
        poll_input = PollInput(agent="test-agent", thread_id="t1", run_id="r1")
        poll_resp = _make_response(401, {})

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=poll_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "deep_agent.temporal.activities.httpx.AsyncClient",
            return_value=mock_client,
        ):
            from deep_agent.temporal.activities import poll_agent_status

            with pytest.raises(ApplicationError) as exc_info:
                await poll_agent_status(poll_input)

            assert exc_info.value.non_retryable

    async def test_error_status(self):
        poll_input = PollInput(agent="test-agent", thread_id="t1", run_id="r1")
        poll_resp = _make_response(
            200, {"status": "error", "error_message": "LLM crash"}
        )

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=poll_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "deep_agent.temporal.activities.httpx.AsyncClient",
            return_value=mock_client,
        ):
            from deep_agent.temporal.activities import poll_agent_status

            result = await poll_agent_status(poll_input)

        assert result.status == "error"


class TestGetAgentResult:
    """Tests for the get_agent_result split activity."""

    @pytest.fixture(autouse=True)
    def _patch_auth(self):
        with patch(
            "deep_agent.temporal.activities.get_auth_provider",
            return_value=_mock_auth(enabled=True),
        ):
            yield

    async def test_success(self):
        result_input = ResultInput(agent="test-agent", thread_id="t1")
        state_resp = _make_response(
            200,
            {"values": {"messages": [{"type": "ai", "content": "AI answer"}]}},
        )

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=state_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "deep_agent.temporal.activities.httpx.AsyncClient",
            return_value=mock_client,
        ):
            from deep_agent.temporal.activities import get_agent_result

            result = await get_agent_result(result_input)

        assert isinstance(result, StepResponse)
        assert result.output == "AI answer"
        assert result.error is None

    async def test_no_ai_messages(self):
        result_input = ResultInput(agent="test-agent", thread_id="t1")
        state_resp = _make_response(
            200,
            {"values": {"messages": [{"type": "human", "content": "hello"}]}},
        )

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=state_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "deep_agent.temporal.activities.httpx.AsyncClient",
            return_value=mock_client,
        ):
            from deep_agent.temporal.activities import get_agent_result

            result = await get_agent_result(result_input)

        assert result.output == "Agent completed"

    async def test_state_fetch_failure(self):
        result_input = ResultInput(agent="test-agent", thread_id="t1")
        state_resp = _make_response(500, {})

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=state_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "deep_agent.temporal.activities.httpx.AsyncClient",
            return_value=mock_client,
        ):
            from deep_agent.temporal.activities import get_agent_result

            result = await get_agent_result(result_input)

        assert result.error is not None
        assert "500" in result.error


class TestUpdateThreadStatus:
    """Tests for the update_thread_status activity."""

    @pytest.fixture(autouse=True)
    def _patch_activity(self):
        with patch("deep_agent.temporal.activities.activity") as mock_activity:
            mock_activity.logger = MagicMock()
            mock_activity.logger.info = MagicMock()
            mock_activity.logger.warning = MagicMock()
            self._activity = mock_activity
            yield

    @pytest.fixture(autouse=True)
    def _patch_auth(self):
        with patch(
            "deep_agent.temporal.activities.get_auth_provider",
            return_value=_mock_auth(enabled=True),
        ):
            yield

    async def test_success(self):
        update = StatusUpdateInput(thread_id="t1", workflow_status="success")
        patch_resp = _make_response(200, {})

        mock_client = AsyncMock()
        mock_client.patch = AsyncMock(return_value=patch_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "deep_agent.temporal.activities.httpx.AsyncClient",
            return_value=mock_client,
        ):
            from deep_agent.temporal.activities import update_thread_status

            await update_thread_status(update)

        self._activity.logger.info.assert_called()

    async def test_failure_logs_warning(self):
        update = StatusUpdateInput(thread_id="t1", workflow_status="failed")
        patch_resp = _make_response(500, {})

        mock_client = AsyncMock()
        mock_client.patch = AsyncMock(return_value=patch_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "deep_agent.temporal.activities.httpx.AsyncClient",
            return_value=mock_client,
        ):
            from deep_agent.temporal.activities import update_thread_status

            await update_thread_status(update)

        self._activity.logger.warning.assert_called()


class TestPatchThreadMetadata:
    """Tests for _patch_thread_metadata helper."""

    @pytest.fixture(autouse=True)
    def _patch_activity(self):
        self._activity = MagicMock()
        self._activity.logger = MagicMock()
        with patch("deep_agent.temporal.activities.activity", self._activity):
            yield

    async def test_successful_patch(self) -> None:
        """PATCH 200 logs info."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.patch = AsyncMock(return_value=mock_resp)

        with (
            patch(
                "deep_agent.temporal.activities.get_auth_provider",
                return_value=_mock_auth(),
            ),
            patch(
                "deep_agent.temporal.activities.httpx.AsyncClient",
                return_value=mock_client,
            ),
        ):
            from deep_agent.temporal.activities import _patch_thread_metadata

            await _patch_thread_metadata("t1", {"workflow_name": "test"})

        self._activity.logger.info.assert_called()

    async def test_patch_failure_logs_warning(self) -> None:
        """PATCH non-200 logs warning."""
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.patch = AsyncMock(return_value=mock_resp)

        with (
            patch(
                "deep_agent.temporal.activities.get_auth_provider",
                return_value=_mock_auth(),
            ),
            patch(
                "deep_agent.temporal.activities.httpx.AsyncClient",
                return_value=mock_client,
            ),
        ):
            from deep_agent.temporal.activities import _patch_thread_metadata

            await _patch_thread_metadata("t1", {"workflow_name": "test"})

        mock_client.patch.assert_awaited_once()
        warn_msg = str(self._activity.logger.warning.call_args)
        assert "500" in warn_msg or "status" in warn_msg.lower()

    async def test_exception_caught_never_raises(self) -> None:
        """Auth failure is caught — helper never raises."""
        with patch(
            "deep_agent.temporal.activities.get_auth_provider",
            side_effect=RuntimeError("token refresh boom"),
        ):
            from deep_agent.temporal.activities import _patch_thread_metadata

            # Should NOT raise
            await _patch_thread_metadata("t1", {"workflow_name": "test"})

        self._activity.logger.warning.assert_called()

    async def test_agent_port_env_var(self) -> None:
        """Uses AGENT_PORT env var in the PATCH URL."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.patch = AsyncMock(return_value=mock_resp)

        with (
            patch.dict("os.environ", {"AGENT_PORT": "9999"}),
            patch(
                "deep_agent.temporal.activities.get_auth_provider",
                return_value=_mock_auth(),
            ),
            patch(
                "deep_agent.temporal.activities.httpx.AsyncClient",
                return_value=mock_client,
            ),
        ):
            from deep_agent.temporal.activities import _patch_thread_metadata

            await _patch_thread_metadata("t1", {"workflow_name": "test"})

        url = mock_client.patch.call_args[0][0]
        assert ":9999/" in url

    async def test_workflow_name_in_submit_metadata(self) -> None:
        """submit_agent_invoke passes workflow_name in invoke metadata."""
        call = AgentCall(agent="a", message="hi", workflow_name="weekly-report")
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"thread_id": "t1", "run_id": "r1"}
        mock_resp.raise_for_status = MagicMock()
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.post = AsyncMock(return_value=mock_resp)

        with (
            patch(
                "deep_agent.temporal.activities._build_gw_client_and_headers",
                return_value=(
                    mock_client,
                    {"Content-Type": "application/json"},
                    "http://gw",
                ),
            ),
            patch(
                "deep_agent.temporal.activities._patch_thread_metadata",
                new_callable=AsyncMock,
            ) as mock_patch,
            patch(
                "deep_agent.temporal.activities.activity",
                self._activity,
            ),
        ):
            from deep_agent.temporal.activities import submit_agent_invoke

            result = await submit_agent_invoke(call)

        assert result.thread_id == "t1"
        # Verify _patch_thread_metadata was called with workflow_name
        mock_patch.assert_awaited_once_with(
            "t1",
            {"source": "temporal_workflow", "workflow_name": "weekly-report"},
        )
        # Verify invoke body had workflow_name in metadata
        post_body = mock_client.post.call_args[1]["json"]
        assert post_body["metadata"]["workflow_name"] == "weekly-report"
