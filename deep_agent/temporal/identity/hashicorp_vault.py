"""HashiCorp Vault (KV v2) implementation of ``SecretStore``.

Layout (``prefix`` defaults to ``<org|_>/<agent>/sa``)::

    <mount>/data/<prefix>/<owner sub>/<sa_name>   →  {"ciphertext": "..."}

The pod authenticates as itself (static token or Kubernetes auth); the user
only decides which folder is used, exactly as with ``LocalVault``.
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
    validate_sa_name,
    validate_user,
)

logger = structlog.get_logger()

_CAS_MISMATCH = 400  # check-and-set failed: the key already exists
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
    namespace: str = ""
    tls_verify: bool = True


class HashiCorpVaultStore(SecretStore):
    """Per-user SA ciphertext in Vault KV v2."""

    def __init__(self, config: VaultConfig, client: httpx.Client | None = None) -> None:
        """``client`` is injectable for tests."""
        if not config.addr:
            raise RuntimeError("SCHEDULE_VAULT_ADDR is required for the Vault backend")
        if not (config.token or config.k8s_role):
            raise RuntimeError(
                "Set SCHEDULE_VAULT_TOKEN or SCHEDULE_VAULT_K8S_ROLE for the Vault backend"
            )
        self._cfg = config
        self._http = client or httpx.Client(
            base_url=config.addr.rstrip("/"),
            timeout=VAULT_HTTP_TIMEOUT_SECONDS,
            verify=config.tls_verify,
        )
        self._token = config.token
        self._token_expires_at = float("inf") if config.token else 0.0

    # ── SecretStore ──────────────────────────────────────────────────────────

    def read(self, user: str, sa_name: str) -> ServiceAccountRecord | None:
        """Read one record."""
        resp = self._request("GET", self._data_path(user, sa_name))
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
        """Write only if absent (KV v2 check-and-set ``cas: 0``)."""
        resp = self._request(
            "POST",
            self._data_path(user, record.sa_name),
            json={"options": {"cas": 0}, "data": record.to_dict()},
            allow=(_CAS_MISMATCH,),
        )
        return bool(resp.status_code != _CAS_MISMATCH)

    def replace(
        self, user: str, record: ServiceAccountRecord, expected: str | None = None
    ) -> bool:
        """Overwrite only if present (and matching ``expected``): check-and-set."""
        path = self._data_path(user, record.sa_name)
        current = self._request("GET", path)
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
        resp = self._request(
            "POST",
            path,
            json={"options": {"cas": version}, "data": record.to_dict()},
            allow=(_CAS_MISMATCH,),
        )
        return bool(resp.status_code != _CAS_MISMATCH)

    def delete(self, user: str, sa_name: str) -> bool:
        """Delete a record and all its versions."""
        resp = self._request("GET", self._data_path(user, sa_name))
        if resp.status_code == _NOT_FOUND:
            return False
        self._request("DELETE", self._metadata_path(user, sa_name))
        return True

    def records(self, user: str) -> list[ServiceAccountRecord]:
        """All records in the user's folder."""
        names = [
            k
            for k in self._list(self._metadata_dir(validate_user(user)))
            if not k.endswith("/")
        ]
        records = []
        for name in sorted(names):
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
        return sorted(
            k.rstrip("/") for k in self._list(self._metadata_dir()) if k.endswith("/")
        )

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
        resp = self._request("LIST", path)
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
        """Authenticated call; one re-login on 403. 404 and ``allow`` are returned."""
        for attempt in range(2):
            try:
                resp = self._http.request(
                    method, path, headers=self._headers(), **kwargs
                )
            except httpx.HTTPError as exc:
                logger.error("vault_unreachable", reason=type(exc).__name__)
                raise VaultAccessDenied() from None
            if resp.status_code == _FORBIDDEN and attempt == 0 and self._cfg.k8s_role:
                self._token_expires_at = 0.0  # token revoked or expired → log in again
                continue
            if resp.status_code in (_NOT_FOUND, *allow) or resp.is_success:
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
        self._k8s_login()
        return self._token

    def _k8s_login(self) -> None:
        """Log in with the pod's Kubernetes service account token."""
        try:
            jwt = Path(VAULT_K8S_JWT_PATH).read_text().strip()
            resp = self._http.post(
                f"/v1/auth/{self._cfg.k8s_auth_mount}/login",
                json={"role": self._cfg.k8s_role, "jwt": jwt},
                headers={"X-Vault-Namespace": self._cfg.namespace}
                if self._cfg.namespace
                else None,
            )
            resp.raise_for_status()
            auth = resp.json()["auth"]
        except (OSError, httpx.HTTPError, KeyError, ValueError) as exc:
            logger.error("vault_login_failed", reason=type(exc).__name__)
            raise VaultAccessDenied() from None
        self._token = auth["client_token"]
        self._token_expires_at = time.time() + int(auth.get("lease_duration", 0))
        logger.info("vault_login_succeeded", role=self._cfg.k8s_role)
