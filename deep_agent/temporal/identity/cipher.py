"""Fernet encryption for SA credentials.

The client encrypts; only the broker decrypts. The previous key is accepted
during rotation, and ``decrypt`` reports when it was used.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from cryptography.fernet import Fernet, InvalidToken

from deep_agent.temporal.identity.entities import SACredentials
from deep_agent.temporal.identity.errors import CredentialDecryptionFailed


@dataclass(frozen=True)
class Decrypted:
    """Decrypted credentials, and whether the previous key was used."""

    credentials: SACredentials = field(repr=False)
    used_previous_key: bool


class CredentialCipher:
    """Encrypts and decrypts SA credentials."""

    def __init__(self, key: str, previous_key: str = "") -> None:
        """``key`` is required; ``previous_key`` is optional."""
        if not key:
            raise RuntimeError(
                "SA_CREDENTIAL_ENCRYPTION_KEY is required for scheduled runs"
            )
        self._primary = Fernet(key.encode())
        self._previous = Fernet(previous_key.encode()) if previous_key else None

    def encrypt(self, credentials: SACredentials) -> str:
        """Encrypt with the current key."""
        token: bytes = self._primary.encrypt(credentials.to_json().encode())
        return token.decode()

    def decrypt(self, ciphertext: str) -> Decrypted:
        """Decrypt with the current key, then the previous one."""
        for fernet, is_previous in ((self._primary, False), (self._previous, True)):
            if fernet is None:
                continue
            try:
                plaintext = fernet.decrypt(ciphertext.encode()).decode()
            except InvalidToken:
                continue
            try:
                return Decrypted(SACredentials.from_json(plaintext), is_previous)
            except (ValueError, KeyError) as exc:
                raise CredentialDecryptionFailed(
                    "Malformed credential payload"
                ) from exc
        raise CredentialDecryptionFailed()
