"""Shared Temporal Client singleton — one gRPC connection for the agent process."""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import structlog
from temporalio.client import Client

from deep_agent.temporal.auth import AifAuthProvider
from deep_agent.temporal.config import temporal_config

logger = structlog.get_logger()

_client: Client | None = None
_auth: AifAuthProvider | None = None


def get_auth_provider() -> AifAuthProvider:
    """Return the shared auth provider singleton."""
    global _auth
    if _auth is None:
        _auth = AifAuthProvider()
    return _auth


class _RefreshableMetadata(Mapping[str, str]):
    """Metadata wrapper that refreshes JWT on every access via __iter__.

    Temporal SDK reads rpc_metadata on each gRPC call. This ensures
    the JWT is always fresh without a custom interceptor.
    """

    def __init__(self, provider: AifAuthProvider) -> None:
        self._provider = provider
        self._cached: dict[str, str] = {}

    async def refresh(self) -> None:
        self._cached = await self._provider.temporal_metadata()

    def __getitem__(self, key: str) -> str:
        return self._cached[key]

    def __iter__(self) -> Iterator[str]:
        """Iterate over metadata keys."""
        return iter(self._cached)

    def __len__(self) -> int:
        return len(self._cached)


async def get_temporal_client() -> Client:
    """Return the shared Temporal Client. Creates on first call."""
    global _client
    if _client is not None:
        return _client

    auth = get_auth_provider()
    rpc_metadata = await auth.temporal_metadata()

    _client = await Client.connect(
        temporal_config.host,
        namespace=temporal_config.namespace,
        rpc_metadata=rpc_metadata,
    )
    logger.info(
        "temporal_client_connected",
        host=temporal_config.host,
        namespace=temporal_config.namespace,
        auth_enabled=auth.enabled,
    )
    return _client


async def close_temporal_client() -> None:
    """Close the shared Temporal Client."""
    global _client
    _client = None
