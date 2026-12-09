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

_worker_task: asyncio.Task | None = None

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
            logger.info(
                "temporal_worker_started",
                task_queue=task_queue,
                namespace=temporal_config.namespace,
                host=temporal_config.host,
            )
            async with worker:
                attempt = 0
                backoff = _INITIAL_BACKOFF_S
                delay = _TOKEN_REFRESH_INTERVAL_S
                while True:
                    await asyncio.sleep(delay)
                    # A brief Keycloak/network failure must not stop the
                    # running Worker. Retry soon: the current token may
                    # expire before the next regular tick.
                    try:
                        await get_temporal_client()
                        delay = _TOKEN_REFRESH_INTERVAL_S
                    except Exception:
                        logger.warning("temporal_token_refresh_failed", exc_info=True)
                        delay = _TOKEN_REFRESH_RETRY_S
        except asyncio.CancelledError:
            logger.info("temporal_worker_shutting_down")
            raise
        except Exception:
            logger.exception(
                "temporal_worker_connect_failed",
                attempt=attempt,
                max_retries=_MAX_RETRIES,
                retry_in=backoff,
            )
            if attempt >= _MAX_RETRIES:
                logger.error("temporal_worker_gave_up")
                return
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60)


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


async def stop_worker() -> None:
    """Stop the Worker gracefully (for agent shutdown)."""
    global _worker_task
    task = _worker_task
    if task is not None and not task.done():
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if not task.cancelled():
            task.result()
        logger.info("temporal_worker_stopped")
    if _worker_task is task:
        _worker_task = None
