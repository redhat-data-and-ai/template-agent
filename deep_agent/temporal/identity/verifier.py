"""Checks that an account is a service account, using claims SSO returned."""

from __future__ import annotations

from typing import Any

from deep_agent.temporal.identity.constants import SA_EMAIL_MARKER
from deep_agent.temporal.identity.errors import PersonalAccountRejected


class ServiceAccountVerifier:
    """Rejects personal accounts."""

    def __init__(self, marker: str = SA_EMAIL_MARKER) -> None:
        """``marker`` must appear before the ``@`` (``team+bot@...``)."""
        self._marker = marker

    def verify(self, sa_claims: dict[str, Any]) -> None:
        """Raise :class:`PersonalAccountRejected` unless the email has the marker."""
        local_part = str(sa_claims.get("email", "")).partition("@")[0]
        if self._marker not in local_part:
            raise PersonalAccountRejected()
