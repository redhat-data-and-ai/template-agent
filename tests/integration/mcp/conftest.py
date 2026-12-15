"""Fixtures for the MCP auth-flow integration suite (RHITAIF-1478).

Three things here are load-bearing, and each exists because getting it wrong
produces tests that pass while verifying nothing:

1. **Real Postgres and real Redis.** DCR client credentials are stored in
   Postgres via ``psycopg`` (``mcp_token_store.py:186``), not Redis, and
   ``distributed_lock`` calls ``get_redis_client()`` directly
   (``redis.py:265``) so without a live Redis every token-refresh test runs the
   ``"no_redis"`` degraded branch instead of the production locked path. Both
   services ``skip`` loudly when unreachable; they never pass quietly.

2. **A properly signed JWT.** ``_resolve_sso`` does not pass a token through;
   it calls ``refresh_access_token``, which parses ``exp`` via ``_jwt_exp``
   (``mcp.py:198-205``). An opaque string yields ``exp == 0.0``, takes the
   near-expiry branch, and is returned unchanged only because ``SSO_CLIENT_ID``
   happens to be unset. A test asserting "the token arrived unmodified" would
   pass while travelling an error path.

3. **A global-state reset.** The agent keeps process-global caches, a module
   singleton, a circuit breaker and three contextvars. Without resetting them,
   one test's state decides the next test's result. The circuit breaker is the
   worst: once open it makes *every* server return no tools, for all users and
   all auth modes.
"""

from __future__ import annotations

import os
import shutil
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import jwt
import psycopg
import pytest
from cryptography.fernet import Fernet

from tests.integration.mcp.fake_auth_server import FakeAuthServer
from tests.integration.mcp.fake_mcp_server import FakeMcpServer

# A fixed key keeps encrypted rows readable across tests in one run, while
# still being generated per-session so nothing leaks between runs.
_SESSION_FERNET_KEY = Fernet.generate_key().decode()

_DEFAULT_TEST_REDIS_URL = "redis://127.0.0.1:6379/15"

# 32 bytes: RFC 7518 section 3.2 minimum for HS256. A shorter secret makes
# pyjwt emit InsecureKeyLengthWarning on every call, and would break every
# SSO test outright if pyjwt ever promoted that warning to an error.
_JWT_TEST_SECRET = "rhitaif1478-test-signing-secret!"

_TEST_BASE_URL = "http://agent.test.local:8000"
_TEST_UI_ORIGIN = "http://ui.test.local:3000"


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def pinned_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin every setting that silently changes which branch the agent takes.

    Each of these has a default that makes some test pass for the wrong reason
    if left alone.
    """
    from deep_agent.src.settings import settings

    # Two different mechanisms, because the agent reads these two ways and
    # mixing them up produces tests that pass for the wrong reason.
    #
    #   os.environ  -> read at call time (mcp_crypto._parse_fernet_key)
    #   settings.X  -> read off a singleton built ONCE at import
    #                  (settings.py:453), so setenv after import is inert.
    #                  Verified: setenv leaves resolved_public_base_url
    #                  unchanged; setattr on the shared object changes it
    #                  everywhere, since all modules import the same instance.

    # Call-time env reads.
    monkeypatch.setenv("MCP_TOKEN_ENCRYPTION_KEY", _SESSION_FERNET_KEY)
    monkeypatch.delenv("MCP_TOKEN_ENCRYPTION_KEY_PREVIOUS", raising=False)

    # Singleton attributes.
    # MCP_DCR_ENABLED defaults True (settings.py:297) but is overridable; if a
    # runner has it false, resolve() returns "" and /connect 403s, so every DCR
    # test would pass or skip for the wrong reason.
    monkeypatch.setattr(settings, "MCP_DCR_ENABLED", True, raising=False)
    # Drives the DCR redirect_uris, the authorize redirect_uri, and the
    # callback's redirect_uri equality check (mcp_oauth_handlers.py:41-49).
    monkeypatch.setattr(
        settings, "AGENT_PUBLIC_BASE_URL", _TEST_BASE_URL, raising=False
    )
    # Without this the callback HTML skips postMessage entirely and only logs.
    monkeypatch.setattr(settings, "UI_ORIGIN", _TEST_UI_ORIGIN, raising=False)
    # Pinned so the SSO near-expiry branch is deterministic rather than
    # depending on whether the developer happens to have SSO configured.
    # These two MUST be setenv, not setattr. `mcp.py:191` and `mcp.py:250`
    # read os.environ directly, and nothing in deep_agent/ ever reads
    # settings.SSO_ISSUER_URL. A setattr here pinned nothing, while the
    # comment above claimed it made the branch deterministic: the opposite of
    # what the code did. `settings.py:34` also calls load_dotenv() at import,
    # so without this a developer's own .env decides the behaviour.
    monkeypatch.setenv("SSO_ISSUER_URL", "http://sso.test.local/realms/test")
    monkeypatch.setenv("SSO_CLIENT_ID", "test-client")


# --------------------------------------------------------------------------
# Global state reset
# --------------------------------------------------------------------------


def _test_redis_url() -> str:
    """The Redis this suite is allowed to touch. Never the agent's default."""
    return os.environ.get("TEST_REDIS_URL", _DEFAULT_TEST_REDIS_URL)


@pytest.fixture(autouse=True)
def _isolate_redis(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Point the agent's Redis accessor at the test database, for EVERY test.

    Without this, any test that does not request ``live_services`` resolves the
    module default ``redis://localhost:6379/0`` (``redis.py:26``), which is the
    same URL a locally running agent uses
    (``deployment/overlays/openshift/configmap-patch.yaml``). Two consequences,
    both reproduced by seeding a sentinel key in db 0 and watching it vanish
    after running ``test_sso_flow.py`` alone:

    * ``_clear_breaker_state`` deleted that agent's live circuit-breaker state,
      which un-trips a breaker whose entire job is to stop the agent hammering
      a dead MCP server
    * the suite's own breaker writes landed in the developer's database

    Applying the override to every test, rather than only to the ones that ask
    for live services, removes both. It must be set up before
    ``reset_mcp_globals`` runs, which is why that fixture depends on this one:
    pytest guarantees a requested fixture is set up first.

    Closing the client on teardown also stops a live db-0 connection surviving
    to session end and leaking into ``tests/unit`` on a full-tree run.
    """
    from deep_agent.aegra import redis as agent_redis

    monkeypatch.setattr(agent_redis, "REDIS_URL", _test_redis_url(), raising=False)
    monkeypatch.setattr(agent_redis, "_client", None, raising=False)
    yield
    agent_redis.close_redis_client()
    monkeypatch.setattr(agent_redis, "_client", None, raising=False)


def _clear_breaker_state() -> None:
    """Delete the circuit breaker's Redis state from the TEST database.

    Safe only because ``_isolate_redis`` has already repointed the module
    global; see that fixture for what this used to delete. Best-effort: when no
    Redis is reachable the breaker is purely in-process and the object reset in
    ``reset_mcp_globals`` is already sufficient.
    """
    try:
        from deep_agent.aegra.redis import get_redis_client

        client = get_redis_client()
        if client is None:
            return
        for key in client.scan_iter(match="aegra:circuit:*"):
            client.delete(key)
    except Exception:  # noqa: BLE001 - never fail a test on cleanup
        pass


@pytest.fixture(autouse=True)
def reset_mcp_globals(_isolate_redis: None) -> Iterator[None]:
    """Reset every process-global the MCP stack keeps, before and after a test.

    Enumerated rather than guessed. Adding a new module-level cache to the MCP
    stack without adding it here will produce cross-test contamination that
    looks like a flaky test.
    """

    def _reset() -> None:
        from deep_agent.aegra import mcp, mcp_auth, mcp_crypto, mcp_token_store

        # Tool and connection caches, keyed by user.
        mcp._cached_tools.clear()
        mcp._cached_tools_ts.clear()
        mcp._cached_connected_set.clear()
        mcp._user_token_cache.clear()

        # Once open, _connect_single_server returns [] for every server and
        # every auth mode until half-open (mcp.py:688-691). A deliberate
        # "endpoint unreachable" test would otherwise poison later tests.
        #
        # Dropping the in-process object is NOT enough: when Redis is
        # available the breaker keeps its failure count in a Redis hash
        # (`aegra:circuit:mcp-servers`), so the count survives the reset and
        # even survives the process. Verified by observing the key after a
        # run of the timeout suite. Six deliberate timeouts exceed the
        # threshold of 5 (mcp.py:180-181) and open the breaker for everything
        # that follows.
        mcp._mcp_breaker = None
        mcp._SSO_TOKEN_URL = ""
        _clear_breaker_state()

        # Module singleton plus its two 30s internal caches.
        mcp_auth._default_resolver = None

        # Fernet instances are cached at module level; a key change is
        # invisible without this.
        mcp_crypto.reset_mcp_crypto_cache()

        mcp_token_store._TABLES_ENSURED = False

        # Contextvars: without a reset, an SSO token set by one test leaks
        # into the next one's DCR resolution.
        mcp._current_access_token.set(None)
        mcp._current_refresh_token.set(None)
        mcp._current_user_id.set(None)

    _reset()
    yield
    _reset()


# --------------------------------------------------------------------------
# Real services, with loud skips
# --------------------------------------------------------------------------


def _services_are_mandatory() -> bool:
    """True when an unreachable backend must FAIL rather than skip.

    A skip is not a failure, so a CI job whose service containers never came
    up reports green having run only the 33 tests that need no backend. The
    40 that skip are every DCR, OAuth and post-auth-resume test, which is
    exactly the coverage AC5 and AC6 are scored on. Measured with both
    backends pointed at dead ports: ``33 passed, 40 skipped, exit 0``.

    GitHub Actions sets ``CI=true`` on every runner, so this needs no wiring
    in the workflow. Set ``MCP_TESTS_REQUIRE_SERVICES=1`` to get the same
    strictness locally.
    """
    truthy = {"1", "true", "yes"}
    return (
        os.environ.get("CI", "").lower() in truthy
        or os.environ.get("MCP_TESTS_REQUIRE_SERVICES", "").lower() in truthy
    )


def _unavailable(service: str, target: str, exc: Exception, hint: str) -> None:
    """Skip locally, fail loudly where the services are mandatory."""
    message = f"{service} unreachable at {target} ({exc.__class__.__name__}). {hint}"
    if _services_are_mandatory():
        pytest.fail(
            f"{message}\n"
            "Failing instead of skipping because CI (or "
            "MCP_TESTS_REQUIRE_SERVICES) is set: a skipped backend would let "
            "this job pass having run a third of the suite.",
            pytrace=False,
        )
    pytest.skip(message)


# The suite issues real DDL. `ensure_tables()` runs MIGRATE_OAUTH_TABLES on
# every get_client/upsert_client, and that migration DROPS mcp_oauth_clients
# outright when the table is missing any of agent_name / client_id /
# registration_data / updated_at -- i.e. against any older or drifted schema,
# which is exactly what a real deployment has. Reproduced: a row named
# `real-client-id-DO-NOT-LOSE` was destroyed while the suite printed
# "3 passed".
#
# So the database name must be opt-in and obviously disposable. A name on this
# list, or one containing "test", is accepted; anything else aborts the run.
_SAFE_DB_NAMES = {"postgres_test", "aif_test", "template_agent_test"}
_DEFAULT_TEST_DATABASE_URI = "postgresql://postgres:postgres@127.0.0.1:5432/aif_test"


def _postgres_uri() -> str:
    """Test Postgres URI. Honours TEST_DATABASE_URI, else a disposable default."""
    return os.environ.get("TEST_DATABASE_URI", _DEFAULT_TEST_DATABASE_URI)


_DISPOSABLE_CHECKED: set[str] = set()


def _is_disposable_database(uri: str) -> bool:
    """True when *uri* names a database this suite is allowed to write to."""
    import psycopg

    name = (psycopg.conninfo.conninfo_to_dict(uri).get("dbname") or "").strip()
    return name in _SAFE_DB_NAMES or "test" in name.lower()


def _assert_disposable_database(uri: str) -> None:
    """Refuse to run against a database that is not clearly a test database.

    This is the Postgres half of the isolation that `_isolate_redis` provides
    for Redis. Round 1 fixed Redis and never asked "where else?", and the
    answer was here: `live_services` is opt-in, 33 tests never request it, and
    the default pointed at the stock local `postgres` database.
    """
    import psycopg

    if _is_disposable_database(uri):
        return
    name = (psycopg.conninfo.conninfo_to_dict(uri).get("dbname") or "").strip()
    pytest.exit(
        f"Refusing to run against database {name!r}.\n"
        "This suite runs migrations that can DROP mcp_oauth_clients, so it "
        "only runs against a disposable database.\n"
        f"Use a name containing 'test' (or one of {sorted(_SAFE_DB_NAMES)}), "
        "e.g.\n"
        "  podman exec aif-test-pg psql -U postgres -c 'CREATE DATABASE aif_test;'\n"
        "  export TEST_DATABASE_URI="
        "postgresql://postgres:postgres@127.0.0.1:5432/aif_test",
        returncode=4,
    )


@pytest.fixture(scope="session")
def postgres_uri() -> str:
    """A reachable Postgres, or skip with a reason that says how to get one."""
    uri = _postgres_uri()
    _assert_disposable_database(uri)
    try:
        with psycopg.connect(uri, connect_timeout=3) as conn:
            conn.execute("SELECT 1")
    except Exception as exc:
        _unavailable(
            "Postgres",
            uri,
            exc,
            "Start one with: podman run -d --name aif-test-pg -p 5432:5432 "
            "-e POSTGRES_PASSWORD=postgres docker.io/library/postgres:16",
        )
    return uri


@pytest.fixture(scope="session")
def redis_url() -> str:
    """A reachable Redis, or skip with a reason that says how to get one."""
    url = _test_redis_url()
    try:
        import redis as redis_lib

        client = redis_lib.from_url(url, socket_connect_timeout=3)
        client.ping()
        client.close()
    except Exception as exc:
        _unavailable(
            "Redis",
            url,
            exc,
            "Start one with: podman run -d --name aif-test-redis -p 6379:6379 "
            "docker.io/library/redis:7",
        )
    return url


@pytest.fixture(scope="session", autouse=True)
def _cleanup_test_artifacts() -> Iterator[None]:
    """Remove the rows and keys this suite creates, at session end.

    Measured before this existed: every run left +8 rows in
    ``mcp_oauth_clients`` and +15 persistent Redis keys behind, growing
    without bound on a developer machine. Most other keys carry a TTL (OAuth
    state 300s, auth-set 7 days) and expire on their own; the token keys are
    written with a plain SET (``mcp_token_store.py:318``) and never would.

    Scoped by the ``test-agent-`` prefix that ``unique_agent_name`` generates,
    so this can only ever match rows and keys this suite created. It runs
    best-effort: a cleanup failure must not fail a green run.
    """
    yield

    prefix = "test-agent-"
    uri = _postgres_uri()

    # This fixture is autouse and session-scoped, so its teardown runs even
    # when `postgres_uri` called pytest.exit on a non-disposable database.
    # Without this check the guard refused the run and then wrote to the
    # refused database anyway, which is worse than not having a guard: it
    # reads as protection and is not.
    if not _is_disposable_database(uri):
        return

    try:
        import psycopg

        with psycopg.connect(uri, connect_timeout=3) as conn:
            conn.execute(
                "DELETE FROM mcp_oauth_clients WHERE agent_name LIKE %s",
                (f"{prefix}%",),
            )
            conn.commit()
    except Exception:  # noqa: BLE001 - never fail a run on cleanup
        pass

    try:
        import redis as redis_lib

        client = redis_lib.from_url(_test_redis_url(), socket_connect_timeout=3)
        for pattern in (f"*{prefix}*",):
            for key in client.scan_iter(match=pattern):
                client.delete(key)
        client.close()
    except Exception:  # noqa: BLE001
        pass


@pytest.fixture()
def live_services(
    postgres_uri: str, redis_url: str, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Point the agent's Postgres settings at the test database.

    Requesting this fixture also means "this test needs real backends", which
    is what makes it skip locally and fail in CI when they are missing.

    Redis is deliberately **not** handled here. ``_isolate_redis`` repoints it
    for every test in the package, including the ones that never request this
    fixture; that is what stops the suite reaching a developer's live db 0.
    """
    from deep_agent.src.settings import settings

    # settings.database_uri is a property over these five attributes, and the
    # singleton was built at import, so these must be setattr not setenv.
    parsed = psycopg.conninfo.conninfo_to_dict(postgres_uri)
    for attr, key, default in (
        ("POSTGRES_USER", "user", "postgres"),
        ("POSTGRES_PASSWORD", "password", "postgres"),
        ("POSTGRES_HOST", "host", "127.0.0.1"),
        ("POSTGRES_PORT", "port", 5432),
        ("POSTGRES_DB", "dbname", "postgres"),
    ):
        monkeypatch.setattr(
            settings, attr, type(default)(parsed.get(key, default)), raising=False
        )

    # Redis itself is already repointed for every test by _isolate_redis;
    # this only keeps the env var consistent for anything reading it directly.
    monkeypatch.setenv("REDIS_URL", redis_url)

    yield


# --------------------------------------------------------------------------
# Tokens
# --------------------------------------------------------------------------


@pytest.fixture()
def signed_jwt() -> Any:
    """Factory for a signed JWT with a real ``exp``.

    ``_jwt_exp`` (``mcp.py:198-205``) reads ``exp`` off the payload. A token
    without one reads as ``0.0``, i.e. expired long ago, which sends
    ``refresh_access_token`` down the near-expiry branch. Tests that mean to
    assert pass-through must use a token that is genuinely valid.
    """

    def _make(*, expires_in: int = 3600, subject: str = "test-user") -> str:
        now = int(time.time())
        return jwt.encode(
            {
                "sub": subject,
                "preferred_username": subject,
                "iat": now,
                "exp": now + expires_in,
                "iss": "http://sso.test.local/realms/test",
            },
            _JWT_TEST_SECRET,
            algorithm="HS256",
        )

    return _make


# --------------------------------------------------------------------------
# Fake servers
# --------------------------------------------------------------------------


@pytest.fixture()
def fake_mcp() -> Iterator[FakeMcpServer]:
    """An MCP-protocol server on an ephemeral port."""
    server = FakeMcpServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture()
def fake_auth() -> Iterator[FakeAuthServer]:
    """An OAuth 2.0 + RFC 7591 authorization server on an ephemeral port."""
    server = FakeAuthServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


# --------------------------------------------------------------------------
# Agent configuration
# --------------------------------------------------------------------------


@pytest.fixture()
def mcp_config(tmp_path: Path) -> Any:
    """Factory that repoints the agent at a temporary ``mcp.json``.

    ``agent_config`` is a single shared object imported by name into ten
    modules, so mutating ``_base_dir`` and clearing ``_configs_loaded``
    repoints all of them at once. Writing the file and letting the project's
    own JSONC loader read it also keeps the test honest about parsing: the real
    file carries ``//`` comments.
    """
    from deep_agent.src.agent.config import agent_config

    original_base_dir = agent_config._base_dir
    original_loaded = agent_config._configs_loaded

    def _apply(servers: dict[str, Any]) -> Path:
        # Copy the real config tree, then overwrite only mcp.json. The loader
        # also needs PROMPT.md, runtime/ and skills/; building a minimal dir by
        # hand would couple these tests to the loader's required-file list.
        config_dir = tmp_path / "agent"
        if not config_dir.exists():
            shutil.copytree(original_base_dir, config_dir)
        # Written with a comment on purpose: the loader must tolerate JSONC,
        # exactly as it must for the real config/agent/mcp.json.
        body = ",\n".join(
            f'        "{name}": {_json_block(cfg)}' for name, cfg in servers.items()
        )
        (config_dir / "mcp.json").write_text(
            "{\n"
            "    // Generated by the RHITAIF-1478 integration suite.\n"
            '    "mcpServers": {\n'
            f"{body}\n"
            "    }\n"
            "}\n"
        )
        agent_config._base_dir = config_dir
        agent_config._configs_loaded = False
        return config_dir / "mcp.json"

    yield _apply

    agent_config._base_dir = original_base_dir
    agent_config._configs_loaded = False
    # Force a reload from the original location so later suites are unaffected.
    agent_config._ensure_loaded()
    agent_config._configs_loaded = original_loaded


def _json_block(cfg: dict[str, Any]) -> str:
    import json

    return json.dumps(cfg, indent=8).replace("\n}", "\n        }")


@pytest.fixture()
def unique_agent_name() -> str:
    """A fresh agent name per test, so Postgres rows never collide."""
    return f"test-agent-{uuid.uuid4().hex[:8]}"
