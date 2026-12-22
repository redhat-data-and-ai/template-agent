"""Tests for loopback token sources and the loopback HTTP client."""

import json
import time
from contextlib import asynccontextmanager
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, call, patch

import httpx
import jwt
import pytest
from cryptography.fernet import Fernet

from deep_agent.headless import refresh_store
from deep_agent.headless.client import (
    CallableToken,
    CallerToken,
    LoopbackClient,
    LoopbackError,
    NoAuthToken,
)


def _token(exp_in: float, sub: str = "u") -> str:
    return jwt.encode(
        {"exp": time.time() + exp_in, "sub": sub}, "k" * 32, algorithm="HS256"
    )


@pytest.fixture(autouse=True)
def sso_lock(monkeypatch):
    """Shared SSO refresh lock + token cache, with a settable lock state."""
    from deep_agent.aegra import mcp

    calls: list[str] = []
    state = {"value": "no_redis"}
    redis: dict[str, str] = {}
    cipher = Fernet(Fernet.generate_key())

    def cache_write(key, value, _ttl):
        redis[key] = value
        return True

    monkeypatch.setattr(refresh_store, "cache_get", redis.get)
    monkeypatch.setattr(refresh_store, "cache_set", cache_write)
    monkeypatch.setattr(
        refresh_store,
        "encrypt_secret",
        lambda raw: cipher.encrypt(raw.encode()).decode(),
    )
    monkeypatch.setattr(
        refresh_store,
        "decrypt_secret",
        lambda encrypted: cipher.decrypt(encrypted.encode()).decode(),
    )
    refresh_store._local.clear()

    @asynccontextmanager
    async def fake_lock(name, ttl_seconds, wait_seconds):
        calls.append(name)
        yield state["value"]

    mcp._user_token_cache.clear()
    with patch("deep_agent.aegra.redis.distributed_lock", fake_lock):
        yield SimpleNamespace(calls=calls, state=state, redis=redis)
    mcp._user_token_cache.clear()
    refresh_store._local.clear()


@pytest.fixture(autouse=True)
def verify_test_tokens(monkeypatch):
    def decode(token, *, verify_expiry=True):
        return jwt.decode(
            token,
            "k" * 32,
            algorithms=["HS256"],
            options={"verify_exp": verify_expiry},
        )

    monkeypatch.setattr("deep_agent.aegra.auth._decode_token", decode)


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
        new = _token(3600)
        with patch(
            "deep_agent.aegra.auth._oidc_refresh",
            new=AsyncMock(return_value=(new, "new-rt")),
        ):
            headers = await CallerToken(_token(10), "rt").headers()
        assert headers["Authorization"] == f"Bearer {new}"
        assert headers["X-User-Refresh-Token"] == "new-rt"

    async def test_refreshed_token_for_another_user_is_rejected(self):
        old = _token(10, sub="alice")
        token = CallerToken(old, "rt")
        with (
            patch(
                "deep_agent.aegra.auth._oidc_refresh",
                new=AsyncMock(return_value=(_token(3600, sub="bob"), "bob-rt")),
            ),
            pytest.raises(LoopbackError) as exc,
        ):
            await token.headers()
        assert exc.value.status_code == 401
        # The other user's tokens are never stored or sent.
        assert token._access == old
        assert token._refresh == "rt"

    async def test_refresh_with_an_invalid_signature_is_rejected(self):
        old = _token(10, sub="alice")
        forged = jwt.encode(
            {"exp": time.time() + 3600, "sub": "alice"}, "x" * 32, algorithm="HS256"
        )
        token = CallerToken(old, "rt")
        with (
            patch(
                "deep_agent.aegra.auth._oidc_refresh",
                new=AsyncMock(return_value=(forged, "new-rt")),
            ),
            pytest.raises(LoopbackError) as exc,
        ):
            await token.headers()
        assert exc.value.status_code == 401
        assert token._access == old
        assert token._refresh == "rt"

    @pytest.mark.parametrize("original_expiry", [10, -10])
    async def test_rotated_refresh_survives_jwks_outage(self, original_expiry):
        from deep_agent.aegra.auth import _decode_token
        from deep_agent.aegra.mcp import _user_token_cache

        old = _token(original_expiry, sub="alice")
        new = _token(3600, sub="alice")
        source = CallerToken(old, "rt1")
        refresh = AsyncMock(return_value=(new, "rt2"))

        def decode(token, *, verify_expiry=True):
            if token == new:
                raise jwt.PyJWKClientConnectionError("JWKS unavailable")
            return _decode_token(token, verify_expiry=verify_expiry)

        with patch("deep_agent.aegra.auth._oidc_refresh", refresh):
            with patch("deep_agent.aegra.auth._decode_token", side_effect=decode):
                if original_expiry > 0:
                    assert await source.headers() == {"Authorization": f"Bearer {old}"}
                else:
                    with pytest.raises(LoopbackError) as exc:
                        await source.headers()
                    assert exc.value.status_code == 503
                assert "alice" not in _user_token_cache

            assert await source.headers() == {
                "Authorization": f"Bearer {new}",
                "X-User-Refresh-Token": "rt2",
            }

        refresh.assert_awaited_once_with("rt1")
        assert _user_token_cache["alice"] == (new, "rt2")

    @pytest.mark.parametrize("pending_subject", ["alice", "bob"])
    @pytest.mark.parametrize("store_mode", ["no_redis", "redis", "redis_read_failure"])
    async def test_pending_access_token_expires_during_jwks_outage(
        self, pending_subject, store_mode, sso_lock, monkeypatch
    ):
        from deep_agent.aegra.auth import _decode_token
        from deep_agent.aegra.mcp import _user_token_cache

        now = time.time()
        original = _token(-10, sub="alice")
        source = CallerToken(original, "rt1")
        pending = _token(30, sub=pending_subject)
        fresh = _token(3600, sub="alice")
        refresh = AsyncMock(side_effect=[(pending, "rt2"), (fresh, "rt3")])
        sso_lock.state["value"] = "no_redis" if store_mode == "no_redis" else "held"

        def unavailable(token, *, verify_expiry=True):
            if token == pending:
                raise jwt.PyJWKClientConnectionError("JWKS unavailable")
            return _decode_token(token, verify_expiry=verify_expiry)

        with (
            patch("deep_agent.headless.client.time", SimpleNamespace(time=lambda: now)),
            patch(
                "jwt.api_jwt.datetime",
                SimpleNamespace(now=lambda tz: datetime.fromtimestamp(now, tz)),
            ),
            patch("deep_agent.aegra.auth._oidc_refresh", refresh),
        ):
            with patch("deep_agent.aegra.auth._decode_token", side_effect=unavailable):
                with pytest.raises(LoopbackError) as exc:
                    await source.headers()
                assert exc.value.status_code == 503
            assert "alice" not in _user_token_cache

            now += 60
            if store_mode != "no_redis":
                assert sso_lock.redis
                assert all(pending not in value for value in sso_lock.redis.values())
            if store_mode == "redis_read_failure":
                monkeypatch.setattr(refresh_store, "cache_get", lambda _key: None)
            elif store_mode == "redis":
                refresh_store._local.clear()
            unrelated = CallerToken(original, "different-refresh-token")
            assert await unrelated.recover_pending() is None
            retry = CallerToken(original, "rt1")
            if pending_subject == "alice":
                assert await retry.recover_pending() == {
                    "Authorization": f"Bearer {fresh}",
                    "X-User-Refresh-Token": "rt3",
                }
                assert refresh.await_args_list == [call("rt1"), call("rt2")]
                assert _user_token_cache["alice"] == (fresh, "rt3")
                assert await CallerToken(original, "rt1").recover_pending() is None
            else:
                with pytest.raises(LoopbackError) as exc:
                    await retry.recover_pending()
                assert exc.value.status_code == 401
                refresh.assert_awaited_once_with("rt1")
                assert "alice" not in _user_token_cache

    async def test_fresh_peer_token_takes_priority_over_stale_pending_pair(
        self, sso_lock
    ):
        from deep_agent.aegra.mcp import _user_token_cache

        sso_lock.state["value"] = "held"
        original = _token(10, sub="alice")
        pending = _token(-10, sub="alice")
        fresh = _token(3600, sub="alice")
        key = refresh_store.session_key("alice", "rt1")
        pair = (pending, "rt2")
        await refresh_store.save(key, pair, shared=True)
        with patch.object(refresh_store, "cache_set", return_value=False):
            await refresh_store.discard(key, pair, shared=True)
        refresh_store._local.clear()
        _user_token_cache["alice"] = (fresh, "rt3")

        with patch("deep_agent.aegra.auth._oidc_refresh", new=AsyncMock()) as refresh:
            assert await CallerToken(original, "rt1").headers() == {
                "Authorization": f"Bearer {fresh}",
                "X-User-Refresh-Token": "rt3",
            }
            unrelated = CallerToken(_token(-10, sub="alice"), "unrelated-refresh")
            assert await unrelated.recover_pending() is None
        refresh.assert_not_awaited()

    async def test_pending_pair_loaded_from_redis_survives_redis_read_failure(self):
        key = refresh_store.session_key("alice", "rt1")
        pair = (_token(30, sub="alice"), "rt2")
        await refresh_store.save(key, pair, shared=True)
        refresh_store._local.clear()
        assert await refresh_store.load(key, shared=True) == pair

        with patch.object(refresh_store, "cache_get", return_value=None):
            assert await refresh_store.load(key, shared=True) == pair
            await refresh_store.discard(key, pair, shared=True)
            assert await refresh_store.load(key, shared=True) is None

    async def test_newer_redis_pair_supersedes_failed_local_retirement(self, sso_lock):
        key = refresh_store.session_key("alice", "rt1")
        old = (_token(10, sub="alice"), "rt2")
        new = (_token(3600, sub="alice"), "rt3")
        await refresh_store.save(key, old, shared=True)
        with patch.object(refresh_store, "cache_set", return_value=False):
            await refresh_store.discard(key, old, shared=True)
        assert await refresh_store.load(key, shared=True) is None

        sso_lock.redis[key] = refresh_store.encrypt_secret(json.dumps(new))
        assert await refresh_store.load(key, shared=True) == new

    async def test_failed_shared_writes_never_revive_a_superseded_pair(self, sso_lock):
        key = refresh_store.session_key("alice", "rt1")
        old = (_token(-10, sub="alice"), "rt2")
        replacement = (_token(30, sub="alice"), "rt3")
        newer = (_token(3600, sub="alice"), "rt4")
        await refresh_store.save(key, old, shared=True)
        with patch.object(refresh_store, "cache_set", return_value=False):
            await refresh_store.save(key, replacement, shared=True)
            assert await refresh_store.load(key, shared=True) == replacement
            await refresh_store.discard(key, replacement, shared=True)

        assert await refresh_store.load(key, shared=True) is None
        sso_lock.redis[key] = refresh_store.encrypt_secret(json.dumps(newer))
        assert await refresh_store.load(key, shared=True) == newer

    async def test_caller_token_refresh_failure_keeps_old(self):
        old = _token(10)
        with patch(
            "deep_agent.aegra.auth._oidc_refresh",
            new=AsyncMock(side_effect=httpx.ConnectError("down")),
        ):
            headers = await CallerToken(old, "rt").headers()
        assert headers["Authorization"] == f"Bearer {old}"

    @pytest.mark.parametrize(
        "error", [ValueError("not json"), KeyError("access_token")]
    )
    async def test_caller_token_malformed_refresh_keeps_old(self, error):
        old = _token(10)
        with patch(
            "deep_agent.aegra.auth._oidc_refresh", new=AsyncMock(side_effect=error)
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
    async def test_ignores_proxy_environment(self, monkeypatch):
        # Loopback calls carry the caller's tokens; they must never be proxied.
        monkeypatch.setenv("HTTP_PROXY", "http://proxy.example:3128")
        monkeypatch.setenv("ALL_PROXY", "http://proxy.example:3128")
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)

        client = LoopbackClient(NoAuthToken(), base_url="http://127.0.0.1:1")
        try:
            assert client._http.trust_env is False
            assert client._http._mounts == {}  # no proxy transport mounted
        finally:
            await client.aclose()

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
            assert await client.cancel_run("t1", "r1") is False

    async def test_cancel_reports_success(self):
        async with _client(lambda r: httpx.Response(200, json={})) as client:
            assert await client.cancel_run("t1", "r1") is True

    async def test_stream_run(self):
        def handler(request):
            assert request.headers["accept"] == "text/event-stream"
            return httpx.Response(200, content=b"event: values\ndata: {}\n\n")

        async with _client(handler) as client:
            chunks = [c async for c in client.stream_run("t1", "r1")]
        assert b"".join(chunks).startswith(b"event: values")

    async def test_path_segments_are_encoded(self):
        # A caller-supplied ID must not be able to reach another API path.
        seen = []

        def handler(request):
            seen.append(request.url.raw_path.decode())
            return httpx.Response(200, json={})

        async with _client(handler) as client:
            await client.get_run("t:1", "r?y")
            await client.get_state("t 1#frag")
        assert seen == [
            "/threads/t%3A1/runs/r%3Fy",
            "/threads/t%201%23frag/state",
        ]

    @pytest.mark.parametrize("bad", ["x/runs", "../assistants", "..", ".", ""])
    async def test_ids_that_leave_their_segment_are_rejected(self, bad):
        # ASGI servers decode %2F before routing and httpx drops dot
        # segments, so these must never be sent at all.
        seen = []

        def handler(request):
            seen.append(request.url.raw_path)
            return httpx.Response(200, json={})

        async with _client(handler) as client:
            with pytest.raises(ValueError):
                await client.get_thread(bad)
            with pytest.raises(ValueError):
                await client.get_run("t1", bad)
        assert seen == []


class TestClientCoverage:
    async def test_undecodable_token_cannot_be_refreshed(self):
        # No known user to bind the refresh to, so it is never spent.
        token_source = CallerToken("not-a-jwt", "rt")
        with (
            patch(
                "deep_agent.aegra.auth._oidc_refresh",
                new=AsyncMock(return_value=(_token(3600), "new-rt")),
            ) as refresh,
            pytest.raises(LoopbackError),
        ):
            await token_source.headers()
        refresh.assert_not_called()

    async def test_crud_calls_hit_expected_paths(self):
        seen: list[tuple[str, str]] = []

        def handler(request):
            seen.append((request.method, request.url.path))
            if request.method == "PATCH":
                return httpx.Response(204)
            return httpx.Response(
                200, json={"thread_id": "t1", "run_id": "r1", "status": "success"}
            )

        async with _client(handler) as client:
            assert (await client.create_thread({"a": 1}))["thread_id"] == "t1"
            assert (await client.get_thread("t1"))["thread_id"] == "t1"
            await client.patch_thread_metadata("t1", {"x": 1})
            assert (await client.start_run("t1", {}))["run_id"] == "r1"
            assert (await client.get_run("t1", "r1"))["status"] == "success"
            assert (await client.get_state("t1"))["thread_id"] == "t1"
        assert seen == [
            ("POST", "/threads"),
            ("GET", "/threads/t1"),
            ("PATCH", "/threads/t1"),
            ("POST", "/threads/t1/runs"),
            ("GET", "/threads/t1/runs/r1"),
            ("GET", "/threads/t1/state"),
        ]

    async def test_create_thread_with_id_is_idempotent(self):
        bodies: list[dict] = []

        def handler(request):
            import json

            bodies.append(json.loads(request.content))
            return httpx.Response(200, json={"thread_id": "fixed"})

        async with _client(handler) as client:
            await client.create_thread({"a": 1}, thread_id="fixed")
            await client.create_thread({"a": 1})
        assert bodies == [
            {"metadata": {"a": 1}, "thread_id": "fixed", "if_exists": "do_nothing"},
            {"metadata": {"a": 1}},
        ]

    async def test_stream_error_status_raises(self):
        async with _client(lambda r: httpx.Response(404, json={"detail": "gone"})) as c:
            with pytest.raises(LoopbackError) as exc:
                async for _ in c.stream_run("t1", "r1"):
                    pass
        assert exc.value.status_code == 404
        assert exc.value.detail == "gone"

    @pytest.mark.parametrize(
        ("response", "detail"),
        [
            (httpx.Response(500, text="plain failure"), "plain failure"),
            (httpx.Response(500, json=["a", "b"]), "['a', 'b']"),
            (httpx.Response(500, json={"message": "m"}), "m"),
        ],
    )
    async def test_short_detail_shapes(self, response, detail):
        async with _client(lambda r: response) as client:
            with pytest.raises(LoopbackError) as exc:
                await client.get_state("t1")
        assert exc.value.detail == detail


class TestSharedSsoRefresh:
    """CallerToken and the MCP SSO refresh must not both spend a rotating token."""

    async def test_refresh_takes_user_lock_and_stores_pair_for_mcp(self, sso_lock):
        from deep_agent.aegra.mcp import _user_token_cache

        new = _token(3600, sub="alice")
        with patch(
            "deep_agent.aegra.auth._oidc_refresh",
            new=AsyncMock(return_value=(new, "rt2")),
        ):
            await CallerToken(_token(10, sub="alice"), "rt1").headers()
        assert sso_lock.calls == ["sso:refresh:alice"]
        assert _user_token_cache["alice"] == (new, "rt2")

    async def test_adopts_pair_mcp_already_refreshed(self):
        from deep_agent.aegra.mcp import _user_token_cache

        fresh = _token(3600, sub="alice")
        _user_token_cache["alice"] = (fresh, "rt2")
        with patch("deep_agent.aegra.auth._oidc_refresh", new=AsyncMock()) as refresh:
            headers = await CallerToken(_token(10, sub="alice"), "rt1").headers()
        refresh.assert_not_called()  # rt1 is already spent; never reuse it
        assert headers["Authorization"] == f"Bearer {fresh}"
        assert headers["X-User-Refresh-Token"] == "rt2"

    async def test_uses_rotated_refresh_token_from_cache(self):
        from deep_agent.aegra.mcp import _user_token_cache

        _user_token_cache["alice"] = (_token(5, sub="alice"), "rt2")  # stale AT
        new = _token(3600, sub="alice")
        with patch(
            "deep_agent.aegra.auth._oidc_refresh",
            new=AsyncMock(return_value=(new, "rt3")),
        ) as refresh:
            await CallerToken(_token(10, sub="alice"), "rt1").headers()
        refresh.assert_awaited_once_with("rt2")

    async def test_held_lock_refreshes(self, sso_lock):
        sso_lock.state["value"] = "held"
        new = _token(3600, sub="alice")
        with patch(
            "deep_agent.aegra.auth._oidc_refresh",
            new=AsyncMock(return_value=(new, "rt2")),
        ):
            headers = await CallerToken(_token(10, sub="alice"), "rt1").headers()
        assert headers["Authorization"] == f"Bearer {new}"

    async def test_lock_timeout_adopts_cache_or_keeps_token(self, sso_lock):
        from deep_agent.aegra.mcp import _user_token_cache

        sso_lock.state["value"] = "timeout"
        old = _token(10, sub="alice")
        with patch("deep_agent.aegra.auth._oidc_refresh", new=AsyncMock()) as refresh:
            kept = await CallerToken(old, "rt1").headers()
            fresh = _token(3600, sub="alice")
            _user_token_cache["alice"] = (fresh, "rt2")
            adopted = await CallerToken(old, "rt1").headers()
        refresh.assert_not_called()
        assert kept["Authorization"] == f"Bearer {old}"
        assert adopted["Authorization"] == f"Bearer {fresh}"

    async def test_cached_token_for_other_user_is_not_adopted(self):
        from deep_agent.aegra.mcp import _user_token_cache

        _user_token_cache["alice"] = (_token(3600, sub="mallory"), "rt-m")
        new = _token(3600, sub="alice")
        with patch(
            "deep_agent.aegra.auth._oidc_refresh",
            new=AsyncMock(return_value=(new, "rt2")),
        ):
            headers = await CallerToken(_token(10, sub="alice"), "rt1").headers()
        assert headers["Authorization"] == f"Bearer {new}"

    async def test_subject_mismatch_never_reaches_shared_cache(self):
        from deep_agent.aegra.mcp import _user_token_cache

        access_token = _token(10, sub="alice")
        token_source = CallerToken(access_token, "rt1")
        with (
            patch(
                "deep_agent.aegra.auth._oidc_refresh",
                new=AsyncMock(return_value=(_token(3600, sub="bob"), "bob-rt")),
            ),
            pytest.raises(LoopbackError),
        ):
            await token_source.headers()
        assert "alice" not in _user_token_cache
