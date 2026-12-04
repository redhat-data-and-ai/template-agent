"""Shared fixtures for LDAP unit tests."""

import os

import pytest


@pytest.fixture(autouse=True)
def _no_ldap_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test with no ``LDAP_*`` env vars.

    Importing ``deep_agent.src.settings`` runs ``load_dotenv()``, which copies a
    developer's local ``.env`` (real ``LDAP_BIND_DN``, search bases, ...) into
    ``os.environ``. Without this, ``LdapSettings()`` picks those up and the
    tests pass or fail depending on test order and the machine's ``.env``.
    """
    for name in [key for key in os.environ if key.startswith("LDAP_")]:
        monkeypatch.delenv(name)
