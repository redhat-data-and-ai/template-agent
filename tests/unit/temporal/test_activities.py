"""Unit tests for invoke_aif_agent activity."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from deep_agent.temporal.models import AgentCall, StepResponse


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


class TestInvokeAifAgent:
    @pytest.fixture(autouse=True)
    def _patch_activity(self):
        with patch("deep_agent.temporal.activities.activity") as mock_activity:
            mock_activity.logger = MagicMock()
            mock_activity.logger.info = MagicMock()
            mock_activity.info.return_value = _make_activity_info()
            mock_activity.heartbeat = MagicMock()
            self._activity = mock_activity
            yield

    @pytest.fixture(autouse=True)
    def _patch_auth(self):
        with patch(
            "deep_agent.temporal.activities.get_auth_provider",
            return_value=_mock_auth(enabled=False),
        ) as mock:
            self._auth_mock = mock
            yield

    async def test_success_flow(self):
        call = AgentCall(agent="test-agent", message="hello", timeout=10)
        invoke_resp = _make_response(200, {"thread_id": "t1", "run_id": "r1"})
        poll_resp = _make_response(200, {"status": "success"})
        state_resp = _make_response(
            200,
            {"values": {"messages": [{"type": "ai", "content": "AI response"}]}},
        )
        dev_login_resp = _make_response(200, {})

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=[dev_login_resp, invoke_resp])
        mock_client.get = AsyncMock(side_effect=[poll_resp, state_resp])
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "deep_agent.temporal.activities.httpx.AsyncClient", return_value=mock_client
        ):
            from deep_agent.temporal.activities import invoke_aif_agent

            result = await invoke_aif_agent(call)

        assert isinstance(result, StepResponse)
        assert result.output == "AI response"
        assert result.error is None

    async def test_missing_thread_id(self):
        call = AgentCall(agent="test-agent", message="hello", timeout=10)
        invoke_resp = _make_response(200, {"some": "data"})
        dev_login_resp = _make_response(200, {})

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=[dev_login_resp, invoke_resp])
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "deep_agent.temporal.activities.httpx.AsyncClient", return_value=mock_client
        ):
            from deep_agent.temporal.activities import invoke_aif_agent

            result = await invoke_aif_agent(call)

        assert result.output == "{'some': 'data'}"

    async def test_agent_failure(self):
        call = AgentCall(agent="test-agent", message="hello", timeout=10)
        invoke_resp = _make_response(200, {"thread_id": "t1", "run_id": "r1"})
        poll_resp = _make_response(
            200, {"status": "failed", "error_message": "LLM error"}
        )
        dev_login_resp = _make_response(200, {})

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=[dev_login_resp, invoke_resp])
        mock_client.get = AsyncMock(return_value=poll_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "deep_agent.temporal.activities.httpx.AsyncClient", return_value=mock_client
        ):
            from deep_agent.temporal.activities import invoke_aif_agent

            result = await invoke_aif_agent(call)

        assert result.error == "LLM error"
        assert result.output == ""

    async def test_polling_timeout(self):
        call = AgentCall(agent="test-agent", message="hello", timeout=5)
        invoke_resp = _make_response(200, {"thread_id": "t1", "run_id": "r1"})
        poll_resp = _make_response(200, {"status": "running"})
        dev_login_resp = _make_response(200, {})

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=[dev_login_resp, invoke_resp])
        mock_client.get = AsyncMock(return_value=poll_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch(
                "deep_agent.temporal.activities.httpx.AsyncClient",
                return_value=mock_client,
            ),
            patch(
                "deep_agent.temporal.activities.asyncio.sleep", new_callable=AsyncMock
            ),
        ):
            from deep_agent.temporal.activities import invoke_aif_agent

            result = await invoke_aif_agent(call)

        assert "timed out" in result.error

    async def test_heartbeat_resume(self):
        self._activity.info.return_value = _make_activity_info(
            heartbeat_details=["t1", "r1"]
        )
        call = AgentCall(agent="test-agent", message="hello", timeout=10)
        poll_resp = _make_response(200, {"status": "success"})
        state_resp = _make_response(
            200,
            {"values": {"messages": [{"type": "ai", "content": "resumed ok"}]}},
        )

        mock_client = AsyncMock()
        mock_client.post = AsyncMock()
        mock_client.get = AsyncMock(side_effect=[poll_resp, state_resp])
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch(
                "deep_agent.temporal.activities.httpx.AsyncClient",
                return_value=mock_client,
            ),
            patch(
                "deep_agent.temporal.activities.get_auth_provider",
                return_value=_mock_auth(enabled=True),
            ),
        ):
            from deep_agent.temporal.activities import invoke_aif_agent

            result = await invoke_aif_agent(call)

        assert result.output == "resumed ok"
        # Should NOT have called invoke again (skipped due to heartbeat resume)
        # post is for dev login only; with enabled=True no dev login either
        # So post should not be called at all
        mock_client.post.assert_not_called()

    async def test_state_fetch_failure(self):
        call = AgentCall(agent="test-agent", message="hello", timeout=10)
        invoke_resp = _make_response(200, {"thread_id": "t1", "run_id": "r1"})
        poll_resp = _make_response(200, {"status": "success"})
        state_resp = _make_response(500, {})
        dev_login_resp = _make_response(200, {})

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=[dev_login_resp, invoke_resp])
        mock_client.get = AsyncMock(side_effect=[poll_resp, state_resp])
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "deep_agent.temporal.activities.httpx.AsyncClient", return_value=mock_client
        ):
            from deep_agent.temporal.activities import invoke_aif_agent

            result = await invoke_aif_agent(call)

        assert result.error is not None
        assert "state fetch failed" in result.error

    async def test_non_string_content(self):
        call = AgentCall(agent="test-agent", message="hello", timeout=10)
        invoke_resp = _make_response(200, {"thread_id": "t1", "run_id": "r1"})
        poll_resp = _make_response(200, {"status": "completed"})
        state_resp = _make_response(
            200,
            {"values": {"messages": [{"type": "ai", "content": ["part1", "part2"]}]}},
        )
        dev_login_resp = _make_response(200, {})

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=[dev_login_resp, invoke_resp])
        mock_client.get = AsyncMock(side_effect=[poll_resp, state_resp])
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "deep_agent.temporal.activities.httpx.AsyncClient", return_value=mock_client
        ):
            from deep_agent.temporal.activities import invoke_aif_agent

            result = await invoke_aif_agent(call)

        assert result.output == "['part1', 'part2']"

    async def test_poll_non_200_continues(self):
        call = AgentCall(agent="test-agent", message="hello", timeout=10)
        invoke_resp = _make_response(200, {"thread_id": "t1", "run_id": "r1"})
        poll_429 = _make_response(429, {})
        poll_success = _make_response(200, {"status": "success"})
        state_resp = _make_response(
            200,
            {"values": {"messages": [{"type": "ai", "content": "ok"}]}},
        )
        dev_login_resp = _make_response(200, {})

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=[dev_login_resp, invoke_resp])
        mock_client.get = AsyncMock(side_effect=[poll_429, poll_success, state_resp])
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch(
                "deep_agent.temporal.activities.httpx.AsyncClient",
                return_value=mock_client,
            ),
            patch(
                "deep_agent.temporal.activities.asyncio.sleep", new_callable=AsyncMock
            ),
        ):
            from deep_agent.temporal.activities import invoke_aif_agent

            result = await invoke_aif_agent(call)

        assert result.output == "ok"
