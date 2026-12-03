"""Tests for loopback token sources and the loopback HTTP client."""

import time
from unittest.mock import AsyncMock, patch

import httpx
import jwt
import pytest

from deep_agent.headless.client import (
    CallableToken,
    CallerToken,
    LoopbackClient,
    LoopbackError,
    NoAuthToken,
)


def _token(exp_in: float) -> str:
    return jwt.encode(
        {"exp": time.time() + exp_in, "sub": "u"}, "k" * 32, algorithm="HS256"
    )


class TestTokens:
    async def test_no_auth(self):
        assert await NoAuthToken().headers() == {}

    async def test_caller_token_fresh_not_refreshed(self):
        token = _token(3600)
        with patch("deep_agent.aegra.auth._oidc_refresh", new=AsyncMock()) as refresh:
            headers = await CallerToken(token, "rt").headers()
        refresh.assert_not_called()
        assert headers == {
            "Authorization": f"Bearer {token}",
            "X-User-Refresh-Token": "rt",
        }

    async def test_caller_token_refreshed_near_expiry(self):
        with patch(
            "deep_agent.aegra.auth._oidc_refresh",
            new=AsyncMock(return_value=("new-at", "new-rt")),
        ):
            headers = await CallerToken(_token(10), "rt").headers()
        assert headers["Authorization"] == "Bearer new-at"
        assert headers["X-User-Refresh-Token"] == "new-rt"

    async def test_caller_token_refresh_failure_keeps_old(self):
        old = _token(10)
        with patch(
            "deep_agent.aegra.auth._oidc_refresh",
            new=AsyncMock(side_effect=httpx.ConnectError("down")),
        ):
            headers = await CallerToken(old, "rt").headers()
        assert headers["Authorization"] == f"Bearer {old}"

    async def test_caller_token_without_refresh_token(self):
        headers = await CallerToken(_token(10)).headers()
        assert "X-User-Refresh-Token" not in headers

    async def test_callable_token_filters_headers(self):
        factory = AsyncMock(
            return_value={
                "Authorization": "Bearer sa",
                "Content-Type": "application/json",
                "X-User-ID": "spoof",
            }
        )
        assert await CallableToken(factory).headers() == {"Authorization": "Bearer sa"}


def _client(handler) -> LoopbackClient:
    client = LoopbackClient(NoAuthToken(), base_url="http://127.0.0.1:1")
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


class TestLoopbackClient:
    async def test_default_base_url_is_loopback(self):
        with patch("deep_agent.src.settings.settings") as s:
            s.AGENT_PORT = 8123
            client = LoopbackClient(NoAuthToken())
        assert client._base == "http://127.0.0.1:8123"
        await client.aclose()

    async def test_error_maps_to_loopback_error(self):
        def handler(request):
            return httpx.Response(409, json={"detail": "no longer pending"})

        async with _client(handler) as client:
            with pytest.raises(LoopbackError) as exc:
                await client.start_run("t1", {})
        assert exc.value.status_code == 409
        assert exc.value.detail == "no longer pending"

    async def test_latest_run(self):
        seen = {}

        def handler(request):
            seen["params"] = dict(request.url.params)
            return httpx.Response(200, json=[{"run_id": "r2"}])

        async with _client(handler) as client:
            assert (await client.latest_run("t1")) == {"run_id": "r2"}
        assert seen["params"] == {"limit": "1"}

    async def test_latest_run_empty(self):
        async with _client(lambda r: httpx.Response(200, json=[])) as client:
            assert await client.latest_run("t1") is None

    async def test_cancel_is_best_effort(self):
        async with _client(lambda r: httpx.Response(500, text="boom")) as client:
            await client.cancel_run("t1", "r1")

    async def test_stream_run(self):
        def handler(request):
            assert request.headers["accept"] == "text/event-stream"
            return httpx.Response(200, content=b"event: values\ndata: {}\n\n")

        async with _client(handler) as client:
            chunks = [c async for c in client.stream_run("t1", "r1")]
        assert b"".join(chunks).startswith(b"event: values")
