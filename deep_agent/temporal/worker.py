"""In-process Temporal Worker — runs as background asyncio task inside the agent.

Guarded by TEMPORAL_HOST env var. If not set, Worker does not start.
Retries connection with exponential backoff on startup failures.
Resets retry budget after a successful connection.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta

import structlog
from temporalio.worker import Worker

from deep_agent.src.audit.emitter import emit_audit_event
from deep_agent.temporal.activities import (
    run_agent_headless,
    send_notification,
    update_thread_status,
)
from deep_agent.temporal.client import get_temporal_client
from deep_agent.temporal.config import temporal_config
from deep_agent.temporal.identity import identity
from deep_agent.temporal.identity.constants import VAULT_BACKEND_LOCAL
from deep_agent.temporal.identity.errors import SchedulingDisabled
from deep_agent.temporal.tools.workflow_tools import agent_task_queue
from deep_agent.temporal.workflow import BlueprintWorkflow

logger = structlog.get_logger()

# A worker going up or down changes whether this agent's schedules run at
# all, so it belongs in the trail next to the operations it carries out.
_WORKER_STARTED = "temporal_worker_started"
_WORKER_STOPPED = "temporal_worker_stopped"

_worker_task: asyncio.Task | None = None
_worker_gave_up = False

_MAX_RETRIES = 10
_INITIAL_BACKOFF_S = 5
_TOKEN_REFRESH_INTERVAL_S = 240
_TOKEN_REFRESH_RETRY_S = 15
_GRACEFUL_SHUTDOWN_TIMEOUT_S = 30


async def _run_worker() -> None:
    """Worker main loop — retries connection then polls for tasks.

    Polls only this agent's task queue, so it never runs another agent's or
    org's schedules.
    """
    try:
        task_queue = agent_task_queue()
    except SchedulingDisabled as exc:
        logger.error("temporal_worker_disabled", reason=str(exc))
        return
    _warn_if_local_vault()
    backoff = _INITIAL_BACKOFF_S
    attempt = 0
    _started_reported = False
    while True:
        attempt += 1
        try:
            client = await get_temporal_client()
            worker = Worker(
                client,
                task_queue=task_queue,
                workflows=[BlueprintWorkflow],
                activities=[
                    run_agent_headless,
                    send_notification,
                    update_thread_status,
                ],
                graceful_shutdown_timeout=timedelta(
                    seconds=_GRACEFUL_SHUTDOWN_TIMEOUT_S
                ),
            )
            async with worker:
                # Inside the context, not before it: Worker.__aenter__ is
                # what actually starts polling, so emitting above would
                # record a successful start for a worker that then failed
                # to connect. Before `attempt` is reset, so the event says
                # which try succeeded.
                logger.info(
                    "temporal_worker_started",
                    task_queue=task_queue,
                    namespace=temporal_config.namespace,
                    host=temporal_config.host,
                )
                emit_audit_event(
                    _WORKER_STARTED,
                    task_queue=task_queue,
                    namespace=temporal_config.namespace,
                    attempt=attempt,
                    outcome="success",
                )
                _started_reported = True
                attempt = 0
                backoff = _INITIAL_BACKOFF_S
                await _refresh_token_until_stopped()
        except asyncio.CancelledError:
            logger.info("temporal_worker_shutting_down")
            raise
        except Exception:
            # Only if a start was reported. A cold start against an
            # unreachable Temporal never gets past get_temporal_client(),
            # and reporting a stop for a worker that never ran would put
            # N stops and zero starts in the trail.
            if _started_reported:
                emit_audit_event(
                    _WORKER_STOPPED,
                    reason="connection_lost",
                    attempts=attempt,
                    outcome="failure",
                )
                _started_reported = False
            logger.exception(
                "temporal_worker_connect_failed",
                attempt=attempt,
                max_retries=_MAX_RETRIES,
                retry_in=backoff,
            )
            if attempt >= _MAX_RETRIES:
                logger.error("temporal_worker_gave_up")
                # Schedules stop running from here with nothing else saying so.
                emit_audit_event(
                    _WORKER_STOPPED,
                    reason="gave_up",
                    attempts=attempt,
                    outcome="failure",
                )
                globals()["_worker_gave_up"] = True
                return
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60)


async def _refresh_token_until_stopped() -> None:
    """Re-acquire the Temporal token on a timer for as long as the Worker runs.

    Only ever called from inside the live `async with worker` block, so it
    returns by being cancelled or by the refresh raising something that is
    not an `Exception` -- either way the caller's handlers see it unchanged.
    """
    delay = _TOKEN_REFRESH_INTERVAL_S
    while True:
        await asyncio.sleep(delay)
        # A brief Keycloak/network failure must not stop the running
        # Worker. Retry soon: the current token may expire before the
        # next regular tick.
        try:
            await get_temporal_client()
            delay = _TOKEN_REFRESH_INTERVAL_S
        except Exception:
            logger.warning("temporal_token_refresh_failed", exc_info=True)
            delay = _TOKEN_REFRESH_RETRY_S


def _warn_if_local_vault() -> None:
    """Warn that the local vault only works with one pod.

    It stores SA credentials on this pod's disk. With more than one pod, a
    service account registered on one pod is missing on the others, so their
    runs fail and the schedule is paused. Use the HashiCorp backend (or a
    shared volume) when running several pods.
    """
    try:
        backend = identity.settings.vault_backend
    except SchedulingDisabled:
        return
    if backend == VAULT_BACKEND_LOCAL:
        logger.warning(
            "scheduling_local_vault",
            message=(
                "SCHEDULE_VAULT_BACKEND=local keeps service accounts on this "
                "pod's disk; use 'hashicorp' (or a shared volume) when running "
                "more than one pod"
            ),
        )


def start_worker() -> None:
    """Start the Worker as a background asyncio task.

    Safe to call from agent startup. Does nothing if TEMPORAL_HOST is not set.
    """
    global _worker_task

    if not temporal_config.enabled:
        logger.info("temporal_worker_disabled", reason="TEMPORAL_HOST not set")
        return

    if _worker_task is not None and not _worker_task.done():
        logger.warning("temporal_worker_already_running")
        return

    _worker_task = asyncio.create_task(_run_worker())
    logger.info("temporal_worker_task_created")


def _ended_badly(task: asyncio.Task) -> bool:
    """True when the task stopped by itself rather than being cancelled.

    `_run_worker` returns normally after `gave_up`, and raises nothing, so
    a clean `result()` is not evidence of a clean stop -- but an exception
    or a non-cancellation exit means the worker died on its own and has
    already recorded why.
    """
    if task.cancelled():
        return False
    return task.exception() is not None or _worker_gave_up


def _record_stop(reason: str, outcome: str) -> None:
    """Write the worker-stop line and event.

    One place, because stop_worker has three exits -- already stopped,
    cancelled cleanly, and our own wait timing out -- and the event has to
    come out of all three.
    """
    # Never raise: this runs from a finally during pod teardown, where
    # stdout may already be closed. An exception here would replace the
    # CancelledError being propagated, which breaks asyncio's contract and
    # hides the timeout from the caller's `except TimeoutError`.
    try:
        logger.info("temporal_worker_stopped", reason=reason, outcome=outcome)
        emit_audit_event(_WORKER_STOPPED, reason=reason, outcome=outcome)
    except Exception:  # noqa: BLE001 - teardown must continue regardless
        pass


async def stop_worker() -> None:
    """Stop the Worker gracefully (for agent shutdown)."""
    global _worker_task
    task = _worker_task
    failure: BaseException | None = None
    if task is None:
        return
    if task.done():
        # On a real pod shutdown the runtime may cancel the task before
        # this hook runs. Emitting only when we did the cancelling meant
        # the stop was never recorded in practice.
        #
        # A task that ended on its own has already emitted its own stop
        # with the real reason (gave_up / connection_lost), so say so
        # rather than claiming a clean shutdown over the top of it.
        reason = "already_stopped"
        outcome = "failure" if _ended_badly(task) else "success"
        _record_stop(reason, outcome)
        if _worker_task is task:
            _worker_task = None
        return

    task.cancel()
    reason = "shutdown"
    outcome = "success"
    try:
        # gather rather than a bare await: a non-cancellation failure must
        # not be swallowed here (#576). It is re-raised below, after the
        # stop is recorded, because raising first loses the event.
        await asyncio.gather(task, return_exceptions=True)
        if not task.cancelled():
            outcome = "failure"
            failure = task.exception()
    except asyncio.CancelledError:
        # The shutdown step caps this wait at SHUTDOWN_WORKER_TIMEOUT_SECONDS
        # (20s), below the worker's own graceful window (30s), so our wait
        # gets cancelled whenever an activity is still in flight. Recording
        # in `finally` rather than after the await: a worker that stopped
        # taking work and left no trace is the exact thing this event is for.
        reason = "shutdown_timeout"
        outcome = "failure"
        raise
    finally:
        _record_stop(reason, outcome)
        # Only when it really stopped. Cancelling this coroutine normally
        # cancels the gather and the task with it, so this is usually true
        # even on the timeout path -- but a task that swallows repeated
        # cancels would otherwise be orphaned with nothing able to stop it.
        if task.done() and _worker_task is task:
            _worker_task = None
    if failure is not None:
        raise failure
