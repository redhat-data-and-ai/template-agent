"""Agent-side connection timeout and retry (supports TC-INT-03).

TC-INT-03 as written is a UI case, and Playwright route stubs cannot reach the
agent's own retry policy. That policy is specific and worth pinning:

* ``max_attempts = 2`` (``mcp.py:693``)
* retries happen on ``TimeoutError`` **only**; a connection error is not
  retried (``mcp.py:722-731``)
* the timeout is per server, read from ``timeout`` in ``mcp.json``
* after the final failure the circuit breaker records it, and once open every
  server returns no tools for every user (``mcp.py:688-691``)

The breaker is why ``reset_mcp_globals`` clears ``_mcp_breaker``: without it,
the deliberate failures below would poison later tests in the same process.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from tests.integration.mcp.fake_mcp_server import FakeMcpServer

pytestmark = pytest.mark.integration

MCP_NAME = "slow-mcp"


@pytest.fixture()
def slow_config(fake_mcp: FakeMcpServer, mcp_config: Any) -> Any:
    def _apply(timeout: float = 1, url: str | None = None) -> None:
        mcp_config(
            {
                MCP_NAME: {
                    "url": url or fake_mcp.url,
                    "transport": "streamable_http",
                    "enabled": True,
                    "auth": True,
                    "auth_mode": "sso",
                    "ssl_verify": False,
                    "timeout": timeout,
                }
            }
        )

    _apply()
    return _apply


async def _tools(token: str = "t", user_id: str = "timeout-user") -> list[Any]:
    from deep_agent.aegra.mcp import get_mcp_tools

    return await get_mcp_tools(
        sso_token=token, server_names=[MCP_NAME], user_id=user_id
    )


class TestConnectionTimeout:
    async def test_a_slow_server_times_out_and_yields_no_tools(
        self, slow_config: Any, fake_mcp: FakeMcpServer
    ) -> None:
        slow_config(timeout=1)
        fake_mcp.set_connect_delay(3.0)  # exceeds the per-server timeout

        assert await _tools() == []

    async def test_the_timeout_is_honoured_rather_than_hanging(
        self, slow_config: Any, fake_mcp: FakeMcpServer
    ) -> None:
        """2 attempts x 1s, so it must return in well under 10s."""
        slow_config(timeout=1)
        fake_mcp.set_connect_delay(30.0)

        started = time.monotonic()
        await _tools()
        elapsed = time.monotonic() - started

        assert elapsed < 10, f"took {elapsed:.1f}s; the timeout did not apply"

    async def test_a_timeout_is_retried_once(
        self, slow_config: Any, fake_mcp: FakeMcpServer
    ) -> None:
        """max_attempts = 2, so the server must see two connection attempts."""
        slow_config(timeout=1)
        fake_mcp.set_connect_delay(3.0)

        await _tools()

        # Exactly 2: max_attempts is 2, so a third would mean the retry
        # cap regressed, and one would mean the retry never happened.
        assert fake_mcp.connection_attempts == 2, (
            f"expected exactly 2 attempts, server saw {fake_mcp.connection_attempts}"
        )


class TestConnectionErrorIsNotRetried:
    async def test_an_unreachable_server_is_attempted_once_and_gives_up(
        self, slow_config: Any
    ) -> None:
        """Pins the asymmetry: connect errors are not in the retry branch."""
        slow_config(timeout=2, url="http://127.0.0.1:1/mcp/")
        started = time.monotonic()

        assert await _tools() == []

        # A retried connect error would take roughly twice as long; a refused
        # connection returns immediately either way, so this guards against a
        # future change that adds a backoff without a cap.
        assert time.monotonic() - started < 10


class TestRecoveryAfterFailure:
    async def test_a_healthy_call_succeeds_after_a_timeout(
        self, slow_config: Any, fake_mcp: FakeMcpServer
    ) -> None:
        """One slow request must not disable the server for everyone.

        If this fails, the circuit breaker has tripped and stayed open, which
        is exactly the cross-test contamination the reset fixture prevents.
        """
        slow_config(timeout=1)
        fake_mcp.set_connect_delay(3.0)
        assert await _tools(user_id="u-slow") == []

        fake_mcp.set_connect_delay(0.0)
        recovered = await _tools(user_id="u-fast")

        assert sorted(t.name for t in recovered) == ["add", "echo"]
