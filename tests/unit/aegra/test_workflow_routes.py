"""Unit tests for deep_agent/aegra/workflow_routes.py — RBAC enforcement."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from deep_agent.aegra.workflow_routes import (
    _check_temporal,
    _require_auth,
    _validate_name,
)


class TestRequireAuth:
    """Verify _require_auth gates on privileged LDAP roles.

    | Scenario                                    | Workflow Access |
    |---------------------------------------------|-----------------|
    | AUTH_ENABLED=false (local dev)               | Yes             |
    | Groups defined, user is owner/admin/builder  | Yes             |
    | No groups in PROMPT.md (everyone=users)      | No (403)        |
    | Groups defined, user is users role           | No (403)        |
    | Groups defined, private, no group match      | No (403)        |
    | Unauthenticated                              | No (401)        |
    """

    def _make_request(self, auth_header: str = "") -> MagicMock:
        request = MagicMock()
        headers = {"authorization": auth_header} if auth_header else {}
        request.headers = headers
        return request

    @pytest.mark.asyncio
    async def test_auth_disabled_passes(self):
        """ENABLE_AUTH=false → full access (dev mode)."""
        request = self._make_request()
        with patch("deep_agent.aegra.auth.ENABLE_AUTH", False):
            result = await _require_auth(request)
        assert result is not None

    @pytest.mark.asyncio
    async def test_missing_auth_header_raises_401(self):
        request = self._make_request()
        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", True),
            pytest.raises(HTTPException) as exc,
        ):
            await _require_auth(request)
        assert exc.value.status_code == 401

    @pytest.mark.asyncio
    async def test_owners_role_passes(self):
        request = self._make_request("Bearer valid-token")
        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", True),
            patch(
                "deep_agent.aegra.auth._decode_token",
                return_value={"sub": "u1", "preferred_username": "alice"},
            ),
            patch(
                "deep_agent.src.ldap.resolve_user_role",
                new_callable=AsyncMock,
                return_value="owners",
            ),
        ):
            result = await _require_auth(request)
        assert result == "u1"

    @pytest.mark.asyncio
    async def test_admins_role_passes(self):
        request = self._make_request("Bearer valid-token")
        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", True),
            patch(
                "deep_agent.aegra.auth._decode_token",
                return_value={"sub": "u2", "preferred_username": "bob"},
            ),
            patch(
                "deep_agent.src.ldap.resolve_user_role",
                new_callable=AsyncMock,
                return_value="admins",
            ),
        ):
            result = await _require_auth(request)
        assert result == "u2"

    @pytest.mark.asyncio
    async def test_builders_role_passes(self):
        request = self._make_request("Bearer valid-token")
        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", True),
            patch(
                "deep_agent.aegra.auth._decode_token",
                return_value={"sub": "u3", "preferred_username": "charlie"},
            ),
            patch(
                "deep_agent.src.ldap.resolve_user_role",
                new_callable=AsyncMock,
                return_value="builders",
            ),
        ):
            result = await _require_auth(request)
        assert result == "u3"

    @pytest.mark.asyncio
    async def test_users_role_rejected(self):
        """Non-privileged 'users' role → 403."""
        request = self._make_request("Bearer valid-token")
        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", True),
            patch(
                "deep_agent.aegra.auth._decode_token",
                return_value={"sub": "u4", "preferred_username": "dave"},
            ),
            patch(
                "deep_agent.src.ldap.resolve_user_role",
                new_callable=AsyncMock,
                return_value="users",
            ),
            pytest.raises(HTTPException) as exc,
        ):
            await _require_auth(request)
        assert exc.value.status_code == 403

    @pytest.mark.asyncio
    async def test_denied_role_rejected(self):
        """LDAP 'denied' role → 403."""
        request = self._make_request("Bearer valid-token")
        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", True),
            patch(
                "deep_agent.aegra.auth._decode_token",
                return_value={"sub": "u5", "preferred_username": "outsider"},
            ),
            patch(
                "deep_agent.src.ldap.resolve_user_role",
                new_callable=AsyncMock,
                return_value="denied",
            ),
            pytest.raises(HTTPException) as exc,
        ):
            await _require_auth(request)
        assert exc.value.status_code == 403

    @pytest.mark.asyncio
    async def test_non_bearer_token_rejected(self):
        """Non-Bearer auth scheme with reject_anonymous → 401."""
        request = self._make_request("Basic dXNlcjpwYXNz")
        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", True),
            pytest.raises(HTTPException) as exc,
        ):
            await _require_auth(request)
        assert exc.value.status_code == 401


class TestCheckTemporal:
    def test_raises_503_when_disabled(self):
        with (
            patch("deep_agent.aegra.workflow_routes.temporal_config") as mock_cfg,
            pytest.raises(HTTPException) as exc,
        ):
            mock_cfg.enabled = False
            _check_temporal()
        assert exc.value.status_code == 503

    def test_passes_when_enabled(self):
        with patch("deep_agent.aegra.workflow_routes.temporal_config") as mock_cfg:
            mock_cfg.enabled = True
            _check_temporal()


class TestValidateName:
    def test_valid_names(self):
        for name in ["my-workflow", "test_123", "ABC"]:
            _validate_name(name)

    def test_invalid_names(self):
        for name in ["has space", "has/slash", "has.dot", "has@at", ""]:
            with pytest.raises(HTTPException) as exc:
                _validate_name(name)
            assert exc.value.status_code == 400
