"""Tests for approve policy narrowing and limits."""

from unittest.mock import patch

import pytest

from deep_agent.headless.policy import ApprovePolicy, agent_policy, clamp_max_approvals


class TestAllows:
    def test_modes(self):
        assert ApprovePolicy(mode="all").allows("x")
        assert ApprovePolicy(mode="allowlist", tools=["x"]).allows("x")
        assert not ApprovePolicy(mode="allowlist", tools=["x"]).allows("y")
        assert not ApprovePolicy(mode="none").allows("x")


class TestNarrow:
    def test_none_requested_keeps_agent_policy(self):
        base = ApprovePolicy(mode="allowlist", tools=["a"])
        assert base.narrow(None) == base

    def test_caller_cannot_widen_none(self):
        assert ApprovePolicy(mode="none").narrow(ApprovePolicy(mode="all")).mode == (
            "none"
        )

    def test_caller_cannot_widen_allowlist(self):
        base = ApprovePolicy(mode="allowlist", tools=["a"])
        assert base.narrow(ApprovePolicy(mode="all")) == base

    def test_caller_allowlist_under_all(self):
        out = ApprovePolicy(mode="all").narrow(
            ApprovePolicy(mode="allowlist", tools=["a"])
        )
        assert out == ApprovePolicy(mode="allowlist", tools=["a"])

    def test_allowlist_intersection(self):
        base = ApprovePolicy(mode="allowlist", tools=["a", "b"])
        out = base.narrow(ApprovePolicy(mode="allowlist", tools=["b", "c"]))
        assert out == ApprovePolicy(mode="allowlist", tools=["b"])

    def test_caller_none(self):
        assert ApprovePolicy().narrow(ApprovePolicy(mode="none")).mode == "none"


class TestSettings:
    def test_agent_policy_parses_tools(self):
        with patch("deep_agent.src.settings.settings") as s:
            s.HEADLESS_APPROVE_MODE = "allowlist"
            s.HEADLESS_APPROVE_TOOLS = " a, b ,,"
            assert agent_policy() == ApprovePolicy(mode="allowlist", tools=["a", "b"])

    @pytest.mark.parametrize(
        ("requested", "expected"), [(None, 100), (0, 1), (5, 5), (5000, 1000)]
    )
    def test_clamp(self, requested, expected):
        with patch("deep_agent.src.settings.settings") as s:
            s.HEADLESS_MAX_APPROVALS = 100
            assert clamp_max_approvals(requested) == expected
