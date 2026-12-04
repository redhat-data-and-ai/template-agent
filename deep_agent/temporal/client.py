"""Shared Temporal Client singleton — one gRPC connection for the agent process."""

from __future__ import annotations

import asyncio

import structlog
from temporalio.client import Client

from deep_agent.temporal.auth import TemporalAuthProvider
from deep_agent.temporal.config import temporal_config

logger = structlog.get_logger()

_client: Client | None = None
_auth: TemporalAuthProvider | None = None
_client_lock = asyncio.Lock()
_namespace_ensured: set[str] = set()


def get_auth_provider() -> TemporalAuthProvider:
    """Return the shared auth provider singleton."""
    global _auth
    if _auth is None:
        _auth = TemporalAuthProvider()
    return _auth


async def _ensure_namespace(client: Client, namespace: str) -> None:
    """Register the Temporal namespace if it does not exist."""
    if namespace in _namespace_ensured:
        return
    try:
        from google.protobuf.duration_pb2 import Duration
        from temporalio.api.workflowservice.v1 import RegisterNamespaceRequest

        retention = Duration(seconds=7 * 24 * 3600)
        await client.workflow_service.register_namespace(
            RegisterNamespaceRequest(
                namespace=namespace,
                workflow_execution_retention_period=retention,
            ),
        )
        logger.info("temporal_namespace_created", namespace=namespace)
        _namespace_ensured.add(namespace)
    except Exception as exc:
        msg = str(exc).lower()
        if "already registered" in msg or "already exists" in msg:
            logger.info("temporal_namespace_exists", namespace=namespace)
            _namespace_ensured.add(namespace)
        else:
            logger.warning(
                "temporal_namespace_create_skipped",
                namespace=namespace,
                error=str(exc),
            )


async def get_temporal_client() -> Client:
    """Return the shared Temporal Client. Creates on first call.

    On first connection, ensures the agent's Temporal namespace exists
    (creates it if missing). Refreshes rpc_metadata on every call so
    cached clients use current credentials. Serialized with asyncio.Lock
    to prevent duplicate connections.
    """
    global _client
    async with _client_lock:
        if _client is not None:
            _client.rpc_metadata = await get_auth_provider().temporal_metadata()
            await _ensure_namespace(_client, temporal_config.namespace)
            return _client

        auth = get_auth_provider()
        rpc_metadata = await auth.temporal_metadata()
        namespace = temporal_config.namespace

        _client = await Client.connect(
            temporal_config.host,
            namespace=namespace,
            rpc_metadata=rpc_metadata,
            tls=temporal_config.tls_enabled,
        )

        await _ensure_namespace(_client, namespace)

        logger.info(
            "temporal_client_connected",
            host=temporal_config.host,
            namespace=namespace,
            auth_enabled=auth.enabled,
            tls=temporal_config.tls_enabled,
        )
        return _client


async def close_temporal_client() -> None:
    """Close the shared Temporal Client."""
    global _client
    async with _client_lock:
        _client = None
