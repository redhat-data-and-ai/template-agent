"""Unit tests for graph personalization helpers."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from deep_agent.aegra.graph import (
    _active_rule_contents,
    _personalization_uid,
    _rule_lookup_ids,
)


class TestRuleLookupIds:
    def test_prefers_personalization_uid(self):
        assert _rule_lookup_ids("uuid-1", "dpundir") == ["dpundir"]
        assert _rule_lookup_ids("uuid-1", None) == ["uuid-1"]
        assert _rule_lookup_ids(None, None) == []


class TestPersonalizationUid:
    def test_falls_back_to_identity(self):
        runtime = MagicMock()
        user = MagicMock()
        user.identity = "dpundir"
        with (
            patch(
                "deep_agent.src.infrastructure.backend.resolve_memory_user_id",
                return_value=None,
            ),
            patch("deep_agent.utils.pylogger._user_id_var") as user_id_var,
        ):
            user_id_var.get.return_value = None
            assert _personalization_uid(runtime, user) == "dpundir"

    def test_uses_verified_user_not_run_config(self):
        """Custom Rules must not be loadable for another user via run config."""
        runtime = MagicMock()
        runtime.server_info = None
        runtime.config = {"configurable": {"user_id": "bob"}}
        runtime.user = MagicMock()
        runtime.user.identity = "alice-sub"
        runtime.user.memory_user_id = "alice"
        assert _personalization_uid(runtime, runtime.user) == "alice"


class TestPersonalizationUidDevBypass:
    def test_dev_bypass_uses_bound_x_user_id_like_rest(self):
        """Auth off: rules saved via REST under X-User-ID must load in chat."""
        from deep_agent.utils.pylogger import _user_id_var

        user = MagicMock()
        user.identity = "dev-user"
        user.auth_bypass = True
        runtime = MagicMock()
        runtime.server_info = None
        runtime.user = user
        runtime.config = {}
        token = _user_id_var.set("alice")
        try:
            assert _personalization_uid(runtime, user) == "alice"
        finally:
            _user_id_var.reset(token)


class TestActiveRuleContents:
    @pytest.mark.asyncio
    async def test_empty_ids(self):
        assert await _active_rule_contents([]) == []

    @pytest.mark.asyncio
    async def test_uses_cache(self):
        with patch(
            "deep_agent.src.cache.personalization_cache.get_rules",
            new_callable=AsyncMock,
            return_value=[{"content": "Be concise"}, {"content": ""}],
        ):
            assert await _active_rule_contents(["u1"]) == ["Be concise"]

    @pytest.mark.asyncio
    async def test_loads_from_repo_and_dedupes(self):
        rule_a = MagicMock()
        rule_a.content = "Be concise"
        rule_b = MagicMock()
        rule_b.content = "Be concise"
        repo = MagicMock()
        repo.list_rules = AsyncMock(return_value=[rule_a, rule_b])

        with (
            patch(
                "deep_agent.src.cache.personalization_cache.get_rules",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "deep_agent.src.cache.personalization_cache.set_rules",
                new_callable=AsyncMock,
            ) as mock_set,
            patch(
                "deep_agent.src.personalization.repository.PersonalizationRepository",
                return_value=repo,
            ),
        ):
            result = await _active_rule_contents(["u1", "u1"])
        assert result == ["Be concise"]
        mock_set.assert_awaited()
