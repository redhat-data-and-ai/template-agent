"""Short-lived, session-bound storage for headless OAuth refresh responses."""

from __future__ import annotations

import asyncio
import hashlib
import json

from cachetools import TTLCache

from deep_agent.aegra.mcp_crypto import decrypt_secret, encrypt_secret
from deep_agent.aegra.redis import cache_delete, cache_get, cache_set
from deep_agent.utils.pylogger import get_python_logger

_TTL_SECONDS = 600
_local: TTLCache[str, tuple[str, str]] = TTLCache(maxsize=1024, ttl=_TTL_SECONDS)
logger = get_python_logger()


def session_key(subject: str, original_refresh: str) -> str:
    """Bind recovery to both the verified subject and the original credential."""
    digest = hashlib.sha256(f"{subject}\0{original_refresh}".encode()).hexdigest()
    return f"headless:refresh:{digest}"


async def load(key: str, *, shared: bool) -> tuple[str, str] | None:
    """Read a recovery response without treating its access token as verified."""
    local = _local.get(key)
    if local is not None:
        return local
    if shared:
        encrypted = await asyncio.to_thread(cache_get, key)
        if encrypted:
            try:
                access, refresh = json.loads(decrypt_secret(encrypted) or "null")
                if isinstance(access, str) and isinstance(refresh, str):
                    return access, refresh
            except (RuntimeError, TypeError, ValueError):
                logger.warning("headless_refresh_store_read_failed")
    return None


async def save(key: str, pair: tuple[str, str], *, shared: bool) -> None:
    """Retain an exchange result, encrypting it before any Redis write."""
    _local[key] = pair
    if shared:
        try:
            encrypted = encrypt_secret(json.dumps(pair))
        except (RuntimeError, ValueError):
            logger.warning("headless_refresh_store_encryption_unavailable")
            return
        if encrypted:
            written: bool = await asyncio.to_thread(
                cache_set, key, encrypted, _TTL_SECONDS
            )
            if written:
                _local.pop(key, None)


async def discard(key: str, *, shared: bool) -> None:
    """Remove a response after it is adopted or definitively rejected."""
    _local.pop(key, None)
    if shared:
        await asyncio.to_thread(cache_delete, key)
