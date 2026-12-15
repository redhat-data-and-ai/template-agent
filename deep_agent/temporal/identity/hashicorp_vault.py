"""HashiCorp Vault (KV v2) implementation of ``SecretStore``.

Layout (``prefix`` is ``<SCHEDULE_VAULT_PATH>/<org|_>/<agent>``, or
``<org|_>/<agent>/sa`` when ``SCHEDULE_VAULT_PATH`` is empty)::

    <mount>/data/<prefix>/<owner sub>/<sa_name>   →  {"ciphertext": "..."}

The prefix always contains the org and agent and the next segment is the
owner's ``sub``, so service accounts are isolated per org, agent and owner.

The pod authenticates as itself; the user only decides which folder is
used, exactly as with ``LocalVault``. Auth method, first one configured wins:

1. AppRole: ``approle_role_id``, with ``token`` as the secret_id
2. Kubernetes: ``k8s_role``
3. Static token: ``token``

``token`` comes from ``SCHEDULE_VAULT_TOKEN``, the same setting the local
backend uses for its folder token.

Vault policy the pod needs::

    path "<mount>/data/<prefix>/*"     { capabilities = ["create", "read", "update"] }
    path "<mount>/metadata/<prefix>/*" { capabilities = ["read", "list", "delete"] }

Existence is decided by the metadata path: a key whose latest version was
soft-deleted outside the app (``vault kv delete``, ``delete_version_after``)
still has metadata, so it is treated as absent and purged or overwritten.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import structlog

from deep_agent.temporal.identity.constants import (
    VAULT_HTTP_TIMEOUT_SECONDS,
    VAULT_K8S_JWT_PATH,
    VAULT_TOKEN_RENEW_SKEW_SECONDS,
)
from deep_agent.temporal.identity.entities import ServiceAccountRecord
from deep_agent.temporal.identity.errors import StoredRecordInvalid, VaultAccessDenied
from deep_agent.temporal.identity.vault import (
    SecretStore,
    is_valid_sa_name,
    is_valid_user,
    validate_sa_name,
    validate_user,
)

logger = structlog.get_logger()

_CAS_MISMATCH = 400  # also used for other bad requests: check the body
_CAS_MISMATCH_TEXT = "check-and-set"
_NOT_FOUND = 404
_FORBIDDEN = 403


@dataclass(frozen=True)
class VaultConfig:
    """How to reach and authenticate to Vault."""

    addr: str
    mount: str
    prefix: str
    token: str = field(default="", repr=False)
    k8s_role: str = ""
    k8s_auth_mount: str = "kubernetes"
    approle_role_id: str = ""  # set → AppRole login, ``token`` is the secret_id
    approle_mount: str = "approle"
    namespace: str = ""
    tls_verify: bool = True


class HashiCorpVaultStore(SecretStore):
    """Per-user SA ciphertext in Vault KV v2."""

    def __init__(self, config: VaultConfig, client: httpx.Client | None = None) -> None:
        """``client`` is injectable for tests."""
        if not config.addr:
            raise RuntimeError("SCHEDULE_VAULT_ADDR is required for the Vault backend")
        if config.approle_role_id and not config.token:
            raise RuntimeError(
                "SCHEDULE_VAULT_TOKEN must hold the AppRole secret_id "
                "when SCHEDULE_VAULT_ROLE_ID is set"
            )
        if not (config.approle_role_id or config.k8s_role or config.token):
            raise RuntimeError(
                "Set SCHEDULE_VAULT_ROLE_ID + SCHEDULE_VAULT_TOKEN (AppRole), "
                "SCHEDULE_VAULT_K8S_ROLE or SCHEDULE_VAULT_TOKEN for the Vault backend"
            )
        self._cfg = config
        self._http = client or httpx.Client(
            base_url=config.addr.rstrip("/"),
            timeout=VAULT_HTTP_TIMEOUT_SECONDS,
            verify=config.tls_verify,
        )
        # AppRole / Kubernetes log in on first use; a static token never expires.
        self._token = "" if self._logs_in else config.token
        self._token_expires_at = 0.0 if self._logs_in else float("inf")

    @property
    def _logs_in(self) -> bool:
        """True when the token comes from a login (AppRole or Kubernetes)."""
        return bool(self._cfg.approle_role_id or self._cfg.k8s_role)

    # ── SecretStore ──────────────────────────────────────────────────────────

    def read(self, user: str, sa_name: str) -> ServiceAccountRecord | None:
        """Read one record."""
        resp = self._request("GET", self._data_path(user, sa_name), allow=(_NOT_FOUND,))
        if resp.status_code == _NOT_FOUND:
            return None
        try:
            return ServiceAccountRecord.from_dict(sa_name, resp.json()["data"]["data"])
        except (ValueError, KeyError, TypeError, AttributeError):
            raise StoredRecordInvalid() from None

    def write(self, user: str, record: ServiceAccountRecord) -> None:
        """Create or replace a record (a new KV version)."""
        self._request(
            "POST",
            self._data_path(user, record.sa_name),
            json={"data": record.to_dict()},
        )

    def create(self, user: str, record: ServiceAccountRecord) -> bool:
        """Write only if absent (KV v2 check-and-set).

        A soft-deleted key keeps its version counter, so ``cas: 0`` fails; it
        is then overwritten with ``cas`` set to its current version.
        """
        path = self._data_path(user, record.sa_name)
        if self._cas_write(path, record, version=0):
            return True
        version = self._soft_deleted_version(user, record.sa_name)
        return version is not None and self._cas_write(path, record, version)

    def replace(
        self, user: str, record: ServiceAccountRecord, expected: str | None = None
    ) -> bool:
        """Overwrite only if present (and matching ``expected``): check-and-set."""
        path = self._data_path(user, record.sa_name)
        current = self._request("GET", path, allow=(_NOT_FOUND,))
        if current.status_code == _NOT_FOUND:
            return False
        try:
            body = current.json()["data"]
            version = int(body["metadata"]["version"])
            stored = str(body["data"]["ciphertext"])
        except (ValueError, KeyError, TypeError, AttributeError):
            raise StoredRecordInvalid() from None
        if expected is not None and stored != expected:
            return False  # changed since it was read: keep the newer entry
        return self._cas_write(path, record, version)

    def delete(self, user: str, sa_name: str) -> bool:
        """Delete a record and all its versions; True if a live record existed.

        A soft-deleted leftover is purged too, so a later ``create`` succeeds.
        """
        metadata = self._metadata_path(user, sa_name)
        if self._request("GET", metadata, allow=(_NOT_FOUND,)).status_code == (
            _NOT_FOUND
        ):
            return False
        live = self._request("GET", self._data_path(user, sa_name), allow=(_NOT_FOUND,))
        self._request("DELETE", metadata)
        return bool(live.status_code != _NOT_FOUND)

    def records(self, user: str) -> list[ServiceAccountRecord]:
        """All records in the user's folder."""
        keys = self._list(self._metadata_dir(validate_user(user)))
        records = []
        for name in sorted(k for k in keys if not k.endswith("/")):
            if not is_valid_sa_name(name):  # written outside the app
                logger.warning("sa_record_invalid", user=user)
                continue
            try:
                record = self.read(user, name)
            except StoredRecordInvalid:
                logger.warning("sa_record_invalid", user=user, sa_name=name)
                continue
            if record is not None:
                records.append(record)
        return records

    def users(self) -> list[str]:
        """Every user folder under this agent."""
        folders = [k[:-1] for k in self._list(self._metadata_dir()) if k.endswith("/")]
        return sorted(f for f in folders if is_valid_user(f))

    # ── check-and-set helpers ────────────────────────────────────────────────

    def _cas_write(self, path: str, record: ServiceAccountRecord, version: int) -> bool:
        """Write only if the key is still at ``version``; False on a mismatch."""
        resp = self._request(
            "POST",
            path,
            json={"options": {"cas": version}, "data": record.to_dict()},
            allow=(_CAS_MISMATCH,),
        )
        if resp.status_code != _CAS_MISMATCH:
            return True
        if _CAS_MISMATCH_TEXT not in resp.text:
            logger.error("vault_request_failed", method="POST", status=resp.status_code)
            raise VaultAccessDenied()
        return False

    def _soft_deleted_version(self, user: str, sa_name: str) -> int | None:
        """Current version of a key whose latest version is unreadable, else None."""
        meta = self._request(
            "GET", self._metadata_path(user, sa_name), allow=(_NOT_FOUND,)
        )
        if meta.status_code == _NOT_FOUND:
            return None
        if self.read(user, sa_name) is not None:
            return None  # a live record: not ours to overwrite
        try:
            return int(meta.json()["data"]["current_version"])
        except (ValueError, KeyError, TypeError, AttributeError):
            raise StoredRecordInvalid() from None

    # ── paths ────────────────────────────────────────────────────────────────

    def _data_path(self, user: str, sa_name: str) -> str:
        return f"/v1/{self._cfg.mount}/data/{self._key(user, sa_name)}"

    def _metadata_path(self, user: str, sa_name: str) -> str:
        return f"/v1/{self._cfg.mount}/metadata/{self._key(user, sa_name)}"

    def _metadata_dir(self, user: str = "") -> str:
        suffix = f"/{user}" if user else ""
        return f"/v1/{self._cfg.mount}/metadata/{self._cfg.prefix}{suffix}"

    def _key(self, user: str, sa_name: str) -> str:
        return f"{self._cfg.prefix}/{validate_user(user)}/{validate_sa_name(sa_name)}"

    # ── HTTP + auth ──────────────────────────────────────────────────────────

    def _list(self, path: str) -> list[str]:
        resp = self._request("LIST", path, allow=(_NOT_FOUND,))
        if resp.status_code == _NOT_FOUND:
            return []
        try:
            keys = resp.json()["data"]["keys"]
        except (ValueError, KeyError, TypeError, AttributeError):
            raise StoredRecordInvalid() from None
        return [str(k) for k in keys]

    def _request(
        self, method: str, path: str, allow: tuple[int, ...] = (), **kwargs: Any
    ) -> httpx.Response:
        """Authenticated call; one re-login on 403.

        Only success and the ``allow`` statuses are returned; anything else,
        including a 404 the caller did not ask for (e.g. a missing mount on a
        write), is a 503.
        """
        for attempt in range(2):
            try:
                resp = self._http.request(
                    method, path, headers=self._headers(), **kwargs
                )
            except httpx.HTTPError as exc:
                logger.error("vault_unreachable", reason=type(exc).__name__)
                raise VaultAccessDenied() from None
            if resp.status_code == _FORBIDDEN and attempt == 0 and self._logs_in:
                self._token_expires_at = 0.0  # token revoked or expired → log in again
                continue
            if resp.is_success or resp.status_code in allow:
                return resp
            logger.error("vault_request_failed", method=method, status=resp.status_code)
            raise VaultAccessDenied()
        raise VaultAccessDenied()  # pragma: no cover - loop always returns or raises

    def _headers(self) -> dict[str, str]:
        headers = {"X-Vault-Token": self._current_token()}
        if self._cfg.namespace:
            headers["X-Vault-Namespace"] = self._cfg.namespace
        return headers

    def _current_token(self) -> str:
        if time.time() < self._token_expires_at - VAULT_TOKEN_RENEW_SKEW_SECONDS:
            return self._token
        self._login()
        return self._token

    def _login(self) -> None:
        """Get a Vault token with AppRole, else the pod's Kubernetes token."""
        cfg = self._cfg
        method = "approle" if cfg.approle_role_id else "kubernetes"
        try:
            if method == "approle":
                mount = cfg.approle_mount
                body = {
                    "role_id": cfg.approle_role_id,
                    "secret_id": cfg.token,
                }
            else:
                mount = cfg.k8s_auth_mount
                jwt = Path(VAULT_K8S_JWT_PATH).read_text().strip()
                body = {"role": cfg.k8s_role, "jwt": jwt}
            resp = self._http.post(
                f"/v1/auth/{mount}/login",
                json=body,
                headers={"X-Vault-Namespace": cfg.namespace} if cfg.namespace else None,
            )
            resp.raise_for_status()
            auth = resp.json()["auth"]
            token = str(auth["client_token"])
            lease = int(auth.get("lease_duration", 0))
        except (OSError, httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
            logger.error("vault_login_failed", method=method, reason=type(exc).__name__)
            raise VaultAccessDenied() from None
        self._token = token
        self._token_expires_at = time.time() + lease
        logger.info("vault_login_succeeded", method=method)
