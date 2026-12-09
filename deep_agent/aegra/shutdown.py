"""Shutdown orchestrator — coordinated teardown on SIGTERM.

Mirrors ``startup.py``: idempotent orchestrator, individual step
functions, structured logging, defensive error handling.

Two independent paths trigger shutdown:

1. ``atexit`` callback (registered at import time from ``http_app.py``)
   — fires reliably when uvicorn handles SIGTERM and exits normally.
   Runs a synchronous cleanup (Langfuse flush, Redis close, graph
   cache clear). No event loop needed.

2. ``loop.add_signal_handler`` (registered on first graph request via
   ``startup.py``) — overrides uvicorn's handler, runs the full async
   shutdown with drain period. Only active after the first graph
   request, but that's when there's actually work to drain.

Aegra strips our custom app's lifespan and middleware, so neither
ASGI lifespan nor middleware-based registration works. The atexit
path is guaranteed because Aegra always imports ``http_app.py``.

Both paths call idempotent cleanup — the second call is a no-op.

Shutdown sequence (within ``terminationGracePeriodSeconds: 60``):

    1. Set ``_shutting_down`` flag → health probes return 503
    2. Drain period — in-flight requests finish (async path only)
    3. Flush and stop Langfuse
    4. Clear graph cache
    5. Close Redis
"""

import asyncio
import os
import signal
import time
from typing import Any

from deep_agent.utils.pylogger import get_python_logger

logger = get_python_logger()

_shutting_down = False
_shutdown_complete = False
_atexit_registered = False

SHUTDOWN_DRAIN_SECONDS = int(os.environ.get("SHUTDOWN_DRAIN_SECONDS", "15"))
SHUTDOWN_LANGFUSE_TIMEOUT_SECONDS = int(
    os.environ.get("SHUTDOWN_LANGFUSE_TIMEOUT_SECONDS", "5")
)
SHUTDOWN_GRACE_PERIOD_SECONDS = int(
    os.environ.get("SHUTDOWN_GRACE_PERIOD_SECONDS", "60")
)

SHUTDOWN_WORKER_TIMEOUT_SECONDS = int(
    os.environ.get("SHUTDOWN_WORKER_TIMEOUT_SECONDS", "20")
)

_TOTAL_BUDGET = (
    SHUTDOWN_DRAIN_SECONDS
    + SHUTDOWN_LANGFUSE_TIMEOUT_SECONDS
    + SHUTDOWN_WORKER_TIMEOUT_SECONDS
)
_HEADROOM = SHUTDOWN_GRACE_PERIOD_SECONDS - _TOTAL_BUDGET
if _HEADROOM < 5:
    logger.warning(
        "Shutdown budget (%ds drain + %ds langfuse + %ds worker = %ds) "
        "leaves only %ds before SIGKILL at %ds. Risk of incomplete cleanup.",
        SHUTDOWN_DRAIN_SECONDS,
        SHUTDOWN_LANGFUSE_TIMEOUT_SECONDS,
        SHUTDOWN_WORKER_TIMEOUT_SECONDS,
        _TOTAL_BUDGET,
        _HEADROOM,
        SHUTDOWN_GRACE_PERIOD_SECONDS,
    )


def is_shutting_down() -> bool:
    """Return True once shutdown has been initiated."""
    return _shutting_down


# -- Primary path: atexit (sync) ---------------------------------------------


def register_atexit() -> None:
    """Register the sync shutdown as an atexit callback.

    Called at import time from ``http_app.py``. Unlike signal handlers,
    atexit callbacks are not overwritten by uvicorn. Idempotent — safe
    to call multiple times (tests, reloads).
    """
    global _atexit_registered  # noqa: PLW0603
    if _atexit_registered:
        return
    _atexit_registered = True

    import atexit

    atexit.register(run_shutdown_sync)
    logger.info("Shutdown atexit handler registered")


def run_shutdown_sync() -> None:
    """Run shutdown synchronously at process exit via atexit.

    Handles cleanup that doesn't need an event loop: Langfuse flush,
    Redis close, graph cache clear. Skips drain and async scheduler
    stop (those only run in the async path).
    """
    global _shutting_down, _shutdown_complete  # noqa: PLW0603

    if _shutdown_complete:
        return
    if _shutting_down:
        logger.debug("Async shutdown already ran — sync cleanup skipped")
        _shutdown_complete = True
        return

    _shutting_down = True
    t0 = time.monotonic()
    results: dict[str, str] = {}

    import sys

    print("[shutdown] Graceful shutdown started", file=sys.stderr, flush=True)
    logger.info("Sync shutdown initiated (atexit)")

    for key, step in [
        ("inflight", _persist_inflight_runs),
        ("otel", _shutdown_otel),
        ("langfuse", _shutdown_langfuse_sync),
        ("graph_cache", _clear_graph_cache),
        ("ldap", _close_ldap_sync),
        ("redis", _close_redis),
        ("postgres", _close_postgres_sync),
    ]:
        try:
            results[key] = step()
        except Exception as exc:
            logger.warning("Shutdown step '%s' failed: %s", key, exc)
            results[key] = f"error: {exc}"

    _shutdown_complete = True
    elapsed = round((time.monotonic() - t0) * 1000, 1)
    print(
        f"[shutdown] Graceful shutdown complete in {elapsed}ms: {results}",
        file=sys.stderr,
        flush=True,
    )


# -- Secondary path: signal handler (async) ----------------------------------


def register_signal_handlers() -> None:
    """Install loop-aware SIGTERM/SIGINT handlers.

    Uses ``loop.add_signal_handler`` which overrides uvicorn's handler.
    Must be called from inside a running event loop. Called from
    ``startup.py`` after the first graph request.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        logger.warning("No running event loop — signal handlers not registered")
        return

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, _handle_signal, sig, loop)

    logger.info("Shutdown signal handlers registered (SIGTERM, SIGINT)")


def _handle_signal(signum: int, loop: asyncio.AbstractEventLoop) -> None:
    global _shutting_down  # noqa: PLW0603
    _shutting_down = True
    logger.info("Signal %d received — scheduling async shutdown", signum)
    loop.create_task(_shutdown_and_exit())


async def _shutdown_and_exit() -> None:
    """Run graceful shutdown then terminate the process."""
    await run_shutdown()
    logger.info("Shutdown complete — exiting")
    import sys

    sys.exit(0)


_async_shutdown_started = False


async def run_shutdown() -> dict[str, str]:
    """Full async shutdown with drain period.

    Only runs when signal handlers were registered (after first graph
    request). Safe to call multiple times — subsequent calls are no-ops.
    """
    global _shutting_down, _shutdown_complete, _async_shutdown_started  # noqa: PLW0603

    if _shutdown_complete or _async_shutdown_started:
        return {"status": "already_complete"}

    _async_shutdown_started = True
    _shutting_down = True

    t0 = time.monotonic()
    results: dict[str, str] = {}

    logger.info("Async shutdown initiated")

    for key, step in [
        # First: stop polling before anything else. Draining first left the
        # worker accepting new activities for 15s into a terminating pod.
        # Still ahead of redis/postgres, which a running activity uses.
        ("temporal_worker", _stop_temporal_worker),
        ("drain", _drain),
        ("inflight", _persist_inflight_runs),
        ("otel", _shutdown_otel),
        ("langfuse", _shutdown_langfuse),
        ("graph_cache", _clear_graph_cache),
        ("ldap", _close_ldap),
        ("redis", _close_redis),
        ("postgres", _close_postgres),
    ]:
        try:
            step_result = step()
            if asyncio.iscoroutine(step_result):
                step_result = await step_result
            results[key] = str(step_result)
        except Exception as exc:
            logger.warning("Shutdown step '%s' failed: %s", key, exc)
            results[key] = f"error: {exc}"

    _shutdown_complete = True
    elapsed = round((time.monotonic() - t0) * 1000, 1)

    logger.info("Async shutdown complete in %.1fms: %s", elapsed, results)
    return results


# -- Individual shutdown steps -----------------------------------------------


async def _stop_temporal_worker() -> str:
    """Stop the Temporal worker and record that schedules stopped running.

    This signal handler calls sys.exit() once the steps above are done, so
    FastAPI's lifespan shutdown -- where stop_worker() is also wired -- never
    runs in a pod. Without this step the worker is killed with the process
    and nothing records that this agent stopped serving its schedules.

    Imported lazily: the temporal package pulls in the identity stack, and
    this module is imported during app construction.
    """
    from deep_agent.temporal.config import temporal_config

    if not temporal_config.enabled:
        return "skipped (temporal disabled)"
    from deep_agent.temporal.worker import stop_worker

    # Bounded: the worker's own graceful shutdown can take 30s, and if the
    # worker task re-enters its retry loop instead of exiting, awaiting it
    # never returns. Either would eat the drain and the datastore closes
    # and get the pod SIGKILLed with cleanup half done.
    try:
        await asyncio.wait_for(stop_worker(), timeout=SHUTDOWN_WORKER_TIMEOUT_SECONDS)
    except TimeoutError:
        logger.warning(
            "temporal worker did not stop within %ss; continuing shutdown",
            SHUTDOWN_WORKER_TIMEOUT_SECONDS,
        )
        return f"timeout after {SHUTDOWN_WORKER_TIMEOUT_SECONDS}s"
    return "stopped"


def _persist_inflight_runs() -> str:
    """Persist inflight runs to Postgres before shutdown.

    Checks LIFECYCLE_PERSISTENCE_ENABLED before doing any work.
    Non-fatal — if persistence fails, shutdown continues.
    """
    try:
        from deep_agent.src.settings import settings as app_settings

        if not app_settings.LIFECYCLE_PERSISTENCE_ENABLED:
            return "skipped: lifecycle persistence disabled"

        from deep_agent.aegra.lifecycle import persist_inflight_runs

        count = persist_inflight_runs()
        return f"ok: {count} runs persisted"
    except Exception as exc:
        logger.warning("Inflight persistence failed: %s", exc)
        return f"error: {exc}"


async def _drain() -> str:
    if SHUTDOWN_DRAIN_SECONDS <= 0:
        return "skipped: drain disabled"
    logger.info("Draining for %ds", SHUTDOWN_DRAIN_SECONDS)
    await asyncio.sleep(SHUTDOWN_DRAIN_SECONDS)
    return "ok"


async def _shutdown_langfuse() -> str:
    try:
        from deep_agent.aegra.telemetry import get_langfuse_client

        client = get_langfuse_client()
        if client is None:
            return "skipped: not configured"

        await asyncio.wait_for(
            asyncio.to_thread(_langfuse_shutdown_blocking, client),
            timeout=SHUTDOWN_LANGFUSE_TIMEOUT_SECONDS,
        )
        return "ok"
    except asyncio.TimeoutError:
        logger.warning(
            "Langfuse shutdown timed out after %ds", SHUTDOWN_LANGFUSE_TIMEOUT_SECONDS
        )
        return "timeout"
    except Exception as exc:
        logger.warning("Langfuse shutdown failed: %s", exc)
        return f"error: {exc}"


def _shutdown_langfuse_sync() -> str:
    """Sync Langfuse flush for atexit path.

    Only flushes if a client was already initialized — avoids creating
    a new client during interpreter shutdown (which triggers
    ``RuntimeError: cannot schedule new futures``).
    """
    try:
        from deep_agent.aegra.telemetry import _langfuse_configured

        if not _langfuse_configured():
            return "skipped: not configured"

        from langfuse import get_client

        client = get_client()
        _langfuse_shutdown_blocking(client)
        return "ok"
    except Exception as exc:
        return f"skipped: {exc}"


def _langfuse_shutdown_blocking(client: Any) -> None:
    """Run the sync Langfuse shutdown."""
    if hasattr(client, "shutdown"):
        client.shutdown()
    elif hasattr(client, "flush"):
        client.flush()


def _clear_graph_cache() -> str:
    try:
        from deep_agent.aegra.graph import _graph_cache, _graph_cache_ts

        count = len(_graph_cache)
        _graph_cache.clear()
        _graph_cache_ts.clear()
        if count > 0:
            logger.info("Cleared %d cached graph(s)", count)
        return "ok"
    except Exception as exc:
        logger.warning("Graph cache clear failed: %s", exc)
        return f"error: {exc}"


def _shutdown_otel() -> str:
    """Shutdown OpenTelemetry providers and flush pending telemetry."""
    try:
        from deep_agent.aegra.otel import shutdown_telemetry

        shutdown_telemetry()
        return "ok"
    except Exception as exc:
        logger.warning("OTEL shutdown failed: %s", exc)
        return f"error: {exc}"


async def _close_ldap() -> str:
    """Close the LDAP connection and clear the membership cache."""
    try:
        from deep_agent.src.ldap.service import close_ldap

        await asyncio.to_thread(close_ldap)
        return "ok"
    except Exception as exc:
        logger.warning("LDAP close failed: %s", exc)
        return f"error: {exc}"


def _close_ldap_sync() -> str:
    """Close the LDAP connection synchronously (atexit path)."""
    try:
        from deep_agent.src.ldap.service import close_ldap

        close_ldap()
        return "ok"
    except Exception as exc:
        logger.warning("LDAP close failed: %s", exc)
        return f"error: {exc}"


def _close_redis() -> str:
    try:
        from deep_agent.aegra.redis import close_redis_client

        close_redis_client()
        return "ok"
    except Exception as exc:
        logger.warning("Redis close failed: %s", exc)
        return f"error: {exc}"


async def _close_postgres() -> str:
    """Close Postgres connection pools (aegra db_manager + personalization)."""
    closed = []
    try:
        from aegra_api.core.database import db_manager

        if db_manager.engine is not None:
            await db_manager.close()
            closed.append("db_manager")
    except Exception as exc:
        logger.warning("db_manager close failed: %s", exc)

    try:
        from deep_agent.src.personalization.repository import _pool_lock, _pool_registry

        async with _pool_lock:
            pool_count = len(_pool_registry)
            for uri, pool in list(_pool_registry.items()):
                try:
                    await pool.close()
                except Exception as exc:
                    logger.warning("Pool close failed for %s: %s", uri[:40], exc)
            _pool_registry.clear()
            if pool_count:
                closed.append("personalization")
    except Exception as exc:
        logger.warning("Personalization pool close failed: %s", exc)

    return f"ok: {', '.join(closed)}" if closed else "skipped: no pools"


def _close_postgres_sync() -> str:
    """Close Postgres pools synchronously (atexit path)."""
    try:
        from aegra_api.core.database import db_manager

        from deep_agent.src.personalization.repository import _pool_registry

        if (
            db_manager.engine is None
            and db_manager.lg_pool is None
            and not _pool_registry
        ):
            return "skipped: not initialized"

        created_loop = False
        try:
            loop = asyncio.get_event_loop()
            if loop.is_closed():
                raise RuntimeError("closed")
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            created_loop = True

        try:
            result = loop.run_until_complete(_close_postgres())
            return result
        finally:
            if created_loop:
                loop.close()
                asyncio.set_event_loop(None)
    except Exception as exc:
        logger.warning("Postgres sync close failed: %s", exc)
        return f"error: {exc}"
