"""Live-PostgreSQL regression test for personalization pool checkout validation.

RHITAIF-1926: when PostgreSQL terminates an idle pooled session through
``idle_session_timeout``, the pool must replace the dead connection at
checkout instead of handing it to ``list_rules_for_users()``, which used to
fail with ``psycopg.errors.IdleSessionTimeout`` and drop the user's rules.

Needs a reachable PostgreSQL (>= 14, for ``idle_session_timeout``)::

    kubectl port-forward svc/pgvector 5432:5432
    PERSONALIZATION_TEST_DATABASE_URI=postgresql://postgres:postgres@localhost:5432/template_agent \
        pytest tests/integration/test_personalization_pool_recovery.py

Skipped when the variable is unset.
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from urllib.parse import quote

import pytest

TEST_URI = os.getenv("PERSONALIZATION_TEST_DATABASE_URI")

pytestmark = pytest.mark.skipif(
    not TEST_URI,
    reason="PERSONALIZATION_TEST_DATABASE_URI not set (needs a live PostgreSQL)",
)

# Server-side idle timeout applied to the pooled sessions of this test only.
# Must stay above psycopg_pool's 1s initial checkout retry backoff, otherwise
# PostgreSQL also kills the replacement connections while the pool waits.
IDLE_SESSION_TIMEOUT_MS = 10_000

# Recovery budget. The pool's own checkout timeout is 30s; a replaced
# connection should arrive far sooner, so this asserts the "bounded
# checkout timeout" part of the acceptance criteria.
CHECKOUT_BUDGET_S = 10.0


@pytest.fixture
async def repo():
    """Repository whose pooled sessions PostgreSQL will time out quickly."""
    import deep_agent.src.personalization.repository as repo_mod

    options = quote(f"-c idle_session_timeout={IDLE_SESSION_TIMEOUT_MS}")
    separator = "&" if "?" in TEST_URI else "?"
    uri = f"{TEST_URI}{separator}options={options}"

    repo_mod._pool_registry.clear()
    repo_mod._TABLES_ENSURED = False

    yield repo_mod.PersonalizationRepository(uri)

    for pool in repo_mod._pool_registry.values():
        await pool.close()
    repo_mod._pool_registry.clear()
    repo_mod._TABLES_ENSURED = False


async def test_saved_rules_load_after_postgres_kills_idle_session(repo):
    """Rules still load after PostgreSQL terminates the pool's idle sessions."""
    import deep_agent.src.personalization.repository as repo_mod

    user_id = f"rhitaif1926-{uuid.uuid4()}"
    content = "Always answer in British English."

    await repo.ensure_tables()
    pool = await repo_mod._get_pool(repo._uri)
    async with pool.connection() as conn:
        await conn.execute(
            "INSERT INTO user_rules (user_id, content) VALUES (%s, %s)",
            (user_id, content),
        )

    try:
        # Warm the pool so it holds sessions, then stay idle long enough for
        # PostgreSQL to terminate them server-side.
        assert [r.content for r in await repo.list_rules_for_users([user_id])] == [
            content
        ]
        await asyncio.sleep(IDLE_SESSION_TIMEOUT_MS / 1000 + 2)

        started = time.monotonic()
        rules = await repo.list_rules_for_users([user_id])
        elapsed = time.monotonic() - started

        assert [r.content for r in rules] == [content]
        assert elapsed < CHECKOUT_BUDGET_S, (
            f"recovery took {elapsed:.1f}s, over the {CHECKOUT_BUDGET_S}s budget"
        )
    finally:
        async with pool.connection() as conn:
            await conn.execute("DELETE FROM user_rules WHERE user_id = %s", (user_id,))
