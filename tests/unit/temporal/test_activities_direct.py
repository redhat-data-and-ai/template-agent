"""Unit tests for direct-invoke activities (no GW/AE)."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import httpx
import pytest
from temporalio.exceptions import ApplicationError

from deep_agent.temporal.activities import (
    _build_agent_client_and_headers,
    get_agent_result,
    poll_agent_status,
    submit_agent_invoke,
    update_thread_status,
)
from deep_agent.temporal.models import (
    AgentCall,
    PollInput,
    ResultInput,
    StatusUpdateInput,
)


class TestBuildAgentClientAndHeaders:
    @pytest.mark.asyncio
    async def test_returns_client_and_headers(self):
        mock_auth = AsyncMock()
        mock_auth.gw_headers = AsyncMock(
            return_value={"Authorization": "Bearer test-token"}
        )
        with patch(
            "deep_agent.temporal.activities.get_auth_provider",
            return_value=mock_auth,
        ):
            client, headers = await _build_agent_client_and_headers(30)

        assert isinstance(client, httpx.AsyncClient)
        assert headers["Authorization"] == "Bearer test-token"
        assert headers["Content-Type"] == "application/json"
        await client.aclose()


class TestSubmitAgentInvoke:
    @pytest.mark.asyncio
    async def test_creates_thread_and_run(self):
        mock_auth = AsyncMock()
        mock_auth.gw_headers = AsyncMock(return_value={})

        thread_resp = httpx.Response(
            200,
            json={"thread_id": "t-123"},
            request=httpx.Request("POST", "http://localhost:5002/threads"),
        )
        run_resp = httpx.Response(
            200,
            json={"run_id": "r-456"},
            request=httpx.Request("POST", "http://localhost:5002/threads/t-123/runs"),
        )

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=[thread_resp, run_resp])
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        call = AgentCall(agent="test", message="hello", workflow_name="wf-1")

        with (
            patch(
                "deep_agent.temporal.activities.get_auth_provider",
                return_value=mock_auth,
            ),
            patch(
                "deep_agent.temporal.activities._build_agent_client_and_headers",
                return_value=(mock_client, {"Content-Type": "application/json"}),
            ),
        ):
            result = await submit_agent_invoke(call)

        assert result.thread_id == "t-123"
        assert result.run_id == "r-456"

    @pytest.mark.asyncio
    async def test_raises_on_missing_thread_id(self):
        mock_auth = AsyncMock()
        mock_auth.gw_headers = AsyncMock(return_value={})

        thread_resp = httpx.Response(
            200,
            json={},
            request=httpx.Request("POST", "http://localhost:5002/threads"),
        )

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=thread_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        call = AgentCall(agent="test", message="hello")

        with (
            patch(
                "deep_agent.temporal.activities.get_auth_provider",
                return_value=mock_auth,
            ),
            patch(
                "deep_agent.temporal.activities._build_agent_client_and_headers",
                return_value=(mock_client, {"Content-Type": "application/json"}),
            ),
            pytest.raises(ApplicationError, match="Missing thread_id"),
        ):
            await submit_agent_invoke(call)


class TestPollAgentStatus:
    @pytest.mark.asyncio
    async def test_returns_status(self):
        resp = httpx.Response(
            200,
            json={"status": "success"},
            request=httpx.Request("GET", "http://localhost:5002/threads/t/runs/r"),
        )
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        poll_input = PollInput(agent="test", thread_id="t", run_id="r")

        with patch(
            "deep_agent.temporal.activities._build_agent_client_and_headers",
            return_value=(mock_client, {}),
        ):
            result = await poll_agent_status(poll_input)

        assert result.status == "success"

    @pytest.mark.asyncio
    async def test_raises_on_non_200(self):
        resp = httpx.Response(
            500,
            json={"error": "internal"},
            request=httpx.Request("GET", "http://localhost:5002/threads/t/runs/r"),
        )
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        poll_input = PollInput(agent="test", thread_id="t", run_id="r")

        with (
            patch(
                "deep_agent.temporal.activities._build_agent_client_and_headers",
                return_value=(mock_client, {}),
            ),
            pytest.raises(ApplicationError, match="Poll failed"),
        ):
            await poll_agent_status(poll_input)

    @pytest.mark.asyncio
    async def test_401_is_non_retryable(self):
        resp = httpx.Response(
            401,
            json={"error": "unauthorized"},
            request=httpx.Request("GET", "http://localhost:5002/threads/t/runs/r"),
        )
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        poll_input = PollInput(agent="test", thread_id="t", run_id="r")

        with patch(
            "deep_agent.temporal.activities._build_agent_client_and_headers",
            return_value=(mock_client, {}),
        ):
            with pytest.raises(ApplicationError) as exc:
                await poll_agent_status(poll_input)
            assert exc.value.non_retryable


class TestGetAgentResult:
    @pytest.mark.asyncio
    async def test_extracts_ai_message(self):
        resp = httpx.Response(
            200,
            json={
                "values": {
                    "messages": [
                        {"type": "human", "content": "hi"},
                        {"type": "ai", "content": "Hello! How can I help?"},
                    ]
                }
            },
            request=httpx.Request("GET", "http://localhost:5002/threads/t/state"),
        )
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        result_input = ResultInput(agent="test", thread_id="t")

        with patch(
            "deep_agent.temporal.activities._build_agent_client_and_headers",
            return_value=(mock_client, {}),
        ):
            result = await get_agent_result(result_input)

        assert result.output == "Hello! How can I help?"
        assert result.error is None

    @pytest.mark.asyncio
    async def test_returns_error_on_non_200(self):
        resp = httpx.Response(
            404,
            json={},
            request=httpx.Request("GET", "http://localhost:5002/threads/t/state"),
        )
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        result_input = ResultInput(agent="test", thread_id="t")

        with patch(
            "deep_agent.temporal.activities._build_agent_client_and_headers",
            return_value=(mock_client, {}),
        ):
            result = await get_agent_result(result_input)

        assert "404" in (result.error or "")

    @pytest.mark.asyncio
    async def test_fallback_when_no_ai_messages(self):
        resp = httpx.Response(
            200,
            json={"values": {"messages": [{"type": "human", "content": "hi"}]}},
            request=httpx.Request("GET", "http://localhost:5002/threads/t/state"),
        )
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        result_input = ResultInput(agent="test", thread_id="t")

        with patch(
            "deep_agent.temporal.activities._build_agent_client_and_headers",
            return_value=(mock_client, {}),
        ):
            result = await get_agent_result(result_input)

        assert result.output == "Agent completed"


class TestUpdateThreadStatus:
    @pytest.mark.asyncio
    async def test_patches_metadata(self):
        resp = httpx.Response(
            200,
            json={},
            request=httpx.Request("PATCH", "http://localhost:5002/threads/t"),
        )
        mock_client = AsyncMock()
        mock_client.patch = AsyncMock(return_value=resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        mock_auth = AsyncMock()
        mock_auth.gw_headers = AsyncMock(return_value={})

        update = StatusUpdateInput(thread_id="t-1", workflow_status="success")

        with (
            patch(
                "deep_agent.temporal.activities.get_auth_provider",
                return_value=mock_auth,
            ),
            patch("httpx.AsyncClient", return_value=mock_client),
        ):
            await update_thread_status(update)

        mock_client.patch.assert_awaited_once()
        call_kwargs = mock_client.patch.call_args
        assert "t-1" in str(call_kwargs)
        assert "success" in str(call_kwargs)

    @pytest.mark.asyncio
    async def test_does_not_raise_on_error(self):
        mock_auth = AsyncMock()
        mock_auth.gw_headers = AsyncMock(side_effect=Exception("auth failed"))

        update = StatusUpdateInput(thread_id="t-1", workflow_status="failed")

        with patch(
            "deep_agent.temporal.activities.get_auth_provider",
            return_value=mock_auth,
        ):
            await update_thread_status(update)


class TestAutoApproveInterrupt:
    @pytest.mark.asyncio
    async def test_approves_tool_interrupt(self):
        from deep_agent.temporal.activities import auto_approve_interrupt
        from deep_agent.temporal.models import AutoApproveInput

        state_resp = httpx.Response(
            200,
            json={
                "tasks": [
                    {
                        "interrupts": [
                            {
                                "id": "int-1",
                                "value": {"action_requests": [{"tool": "search"}]},
                            }
                        ]
                    }
                ]
            },
            request=httpx.Request("GET", "http://localhost:5002/threads/t/state"),
        )
        resume_resp = httpx.Response(
            200,
            json={"run_id": "new-run-123"},
            request=httpx.Request("POST", "http://localhost:5002/threads/t/runs"),
        )

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=state_resp)
        mock_client.post = AsyncMock(return_value=resume_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "deep_agent.temporal.activities._build_agent_client_and_headers",
            return_value=(mock_client, {}),
        ):
            result = await auto_approve_interrupt(
                AutoApproveInput(thread_id="t", run_id="r")
            )

        assert result.new_run_id == "new-run-123"
        assert result.actions_approved == 1
        assert result.is_mcp_auth is False

    @pytest.mark.asyncio
    async def test_detects_mcp_auth(self):
        from deep_agent.temporal.activities import auto_approve_interrupt
        from deep_agent.temporal.models import AutoApproveInput

        state_resp = httpx.Response(
            200,
            json={
                "tasks": [
                    {
                        "interrupts": [
                            {
                                "id": "int-1",
                                "value": {
                                    "type": "mcp_auth_required",
                                    "mcp_name": "jira",
                                },
                            }
                        ]
                    }
                ]
            },
            request=httpx.Request("GET", "http://localhost:5002/threads/t/state"),
        )

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=state_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "deep_agent.temporal.activities._build_agent_client_and_headers",
            return_value=(mock_client, {}),
        ):
            result = await auto_approve_interrupt(
                AutoApproveInput(thread_id="t", run_id="r")
            )

        assert result.is_mcp_auth is True
        assert result.actions_approved == 0

    @pytest.mark.asyncio
    async def test_raises_on_state_fetch_failure(self):
        from deep_agent.temporal.activities import auto_approve_interrupt
        from deep_agent.temporal.models import AutoApproveInput

        state_resp = httpx.Response(
            500,
            json={},
            request=httpx.Request("GET", "http://localhost:5002/threads/t/state"),
        )

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=state_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch(
                "deep_agent.temporal.activities._build_agent_client_and_headers",
                return_value=(mock_client, {}),
            ),
            pytest.raises(ApplicationError, match="500"),
        ):
            await auto_approve_interrupt(AutoApproveInput(thread_id="t", run_id="r"))

    @pytest.mark.asyncio
    async def test_raises_when_no_actions(self):
        from deep_agent.temporal.activities import auto_approve_interrupt
        from deep_agent.temporal.models import AutoApproveInput

        state_resp = httpx.Response(
            200,
            json={"tasks": [{"interrupts": []}]},
            request=httpx.Request("GET", "http://localhost:5002/threads/t/state"),
        )

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=state_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch(
                "deep_agent.temporal.activities._build_agent_client_and_headers",
                return_value=(mock_client, {}),
            ),
            pytest.raises(ApplicationError, match="no actions"),
        ):
            await auto_approve_interrupt(AutoApproveInput(thread_id="t", run_id="r"))
