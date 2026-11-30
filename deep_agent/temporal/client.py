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


def get_auth_provider() -> TemporalAuthProvider:
    """Return the shared auth provider singleton."""
    global _auth
    if _auth is None:
        _auth = TemporalAuthProvider()
    return _auth


async def get_temporal_client() -> Client:
    """Return the shared Temporal Client. Creates on first call.

    Refreshes rpc_metadata on every call so cached clients use current
    credentials. The refresh is cheap (returns cached token until near
    expiry). Serialized with asyncio.Lock to prevent duplicate connections.
    """
    global _client
    async with _client_lock:
        if _client is not None:
            _client.rpc_metadata = await get_auth_provider().temporal_metadata()
            return _client

        auth = get_auth_provider()
        rpc_metadata = await auth.temporal_metadata()

        _client = await Client.connect(
            temporal_config.host,
            namespace=temporal_config.namespace,
            rpc_metadata=rpc_metadata,
            tls=temporal_config.tls_enabled,
        )
        logger.info(
            "temporal_client_connected",
            host=temporal_config.host,
            namespace=temporal_config.namespace,
            auth_enabled=auth.enabled,
            tls=temporal_config.tls_enabled,
        )
        return _client


async def close_temporal_client() -> None:
    """Close the shared Temporal Client."""
    global _client
    async with _client_lock:
        _client = None
