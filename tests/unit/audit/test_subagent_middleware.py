"""Unit tests for audit middleware on subagents."""

from unittest.mock import MagicMock, patch

import pytest

from deep_agent.src.infrastructure.subagents import _subagent_middleware
from deep_agent.src.audit.middleware import AuditMiddleware


class TestSubagentMiddleware:
    @pytest.fixture(autouse=True)
    def _no_user_identity_middleware(self):
        with patch(
            "deep_agent.src.infrastructure.subagents.build_user_identity_middleware",
            return_value=None,
        ):
            yield

    @pytest.fixture(autouse=True)
    def _no_current_datetime_middleware(self):
        with patch(
            "deep_agent.src.infrastructure.subagents.build_current_datetime_middleware",
            return_value=None,
        ):
            yield

    @pytest.fixture(autouse=True)
    def _no_tool_access_middleware(self):
        """Keep these tests about audit/OPA composition.

        Subagents always get the global excluded_tools middleware; that coverage
        is asserted in tests/unit/test_tool_access.py.
        """
        with (
            patch(
                "deep_agent.src.infrastructure.subagents.build_tool_access_middleware",
                return_value=None,
            ),
            patch(
                "deep_agent.src.infrastructure.subagents.build_restricted_filesystem_middleware",
                return_value=None,
            ),
        ):
            yield

    def test_includes_audit_when_enabled(self):
        tool = MagicMock()
        tool.name = "mcp_search"
        audit_mw = AuditMiddleware(
            mcp_tool_names=frozenset({"mcp_search"}),
            agent="researcher",
        )
        with (
            patch(
                "deep_agent.src.infrastructure.subagents.build_audit_middleware",
                return_value=audit_mw,
            ),
            patch(
                "deep_agent.src.infrastructure.subagents.build_opa_middleware",
                return_value=None,
            ),
        ):
            result = _subagent_middleware("researcher", [tool], [])
        assert result is not None
        assert type(result[0]).__name__ == "McpServerStampMiddleware"
        assert isinstance(result[1], AuditMiddleware)
        assert result[1]._agent == "researcher"
        assert "mcp_search" in result[1]._mcp_tool_names

    def test_returns_none_when_audit_and_opa_disabled_and_no_fallback(self):
        with (
            patch(
                "deep_agent.src.infrastructure.subagents.build_audit_middleware",
                return_value=None,
            ),
            patch(
                "deep_agent.src.infrastructure.subagents.build_opa_middleware",
                return_value=None,
            ),
        ):
            result = _subagent_middleware("researcher", [], [])
            assert result is not None
            assert len(result) == 1
            assert type(result[0]).__name__ == "McpServerStampMiddleware"

    def test_includes_opa_when_enabled(self):
        opa_mw = MagicMock(name="OPAMiddleware")
        with (
            patch(
                "deep_agent.src.infrastructure.subagents.build_audit_middleware",
                return_value=None,
            ),
            patch(
                "deep_agent.src.infrastructure.subagents.build_opa_middleware",
                return_value=opa_mw,
            ),
        ):
            result = _subagent_middleware("researcher", [], [])
        assert result is not None
        assert type(result[0]).__name__ == "McpServerStampMiddleware"
        assert result[1:] == [opa_mw]

    def test_fallback_only_when_audit_disabled(self):
        fallback = MagicMock()
        with (
            patch(
                "deep_agent.src.infrastructure.subagents.build_audit_middleware",
                return_value=None,
            ),
            patch(
                "deep_agent.src.infrastructure.subagents.build_opa_middleware",
                return_value=None,
            ),
        ):
            result = _subagent_middleware("researcher", [], [fallback])
        assert result is not None
        assert type(result[0]).__name__ == "McpServerStampMiddleware"
        assert result[1:] == [fallback]
