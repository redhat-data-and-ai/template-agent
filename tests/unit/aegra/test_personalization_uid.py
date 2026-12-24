"""Unit tests for graph personalization user-id resolution."""

import sys
from unittest.mock import MagicMock, patch

if "langgraph_sdk.runtime" not in sys.modules:
    sys.modules["langgraph_sdk.runtime"] = MagicMock()

from deep_agent.aegra.graph import _personalization_uid, _rule_lookup_ids


def _runtime(config, user=None):
    runtime = MagicMock()
    runtime.server_info = None
    runtime.user = user
    runtime.config = config
    return runtime


def _no_request_user():
    var = patch("deep_agent.utils.pylogger._user_id_var")
    return var


def test_local_uses_run_metadata_when_no_server_user():
    from deep_agent.src.infrastructure import backend

    runtime = _runtime({"metadata": {"user_id": "johnwick"}})
    with patch.object(backend.settings, "ENABLE_AUTH", False):
        assert _personalization_uid(runtime, None) == "johnwick"


def test_auth_on_without_user_ignores_run_metadata():
    runtime = _runtime({"metadata": {"user_id": "johnwick"}})
    with _no_request_user() as var:
        var.get.return_value = None
        assert _personalization_uid(runtime, None) is None


def test_dev_bypass_user_uses_run_metadata():
    user = MagicMock()
    user.identity = "dev-user"
    user.auth_bypass = True
    runtime = _runtime({"metadata": {"user_id": "johnwick"}}, user)
    assert _personalization_uid(runtime, user) == "johnwick"


def test_verified_username_wins_over_metadata():
    user = MagicMock()
    user.identity = "uuid-1"
    user.memory_user_id = "dpundir"
    runtime = _runtime({"metadata": {"user_id": "johnwick"}}, user)
    assert _personalization_uid(runtime, user) == "dpundir"


def test_authenticated_user_without_memory_user_id_uses_identity():
    user = MagicMock()
    user.identity = "uuid-1"
    runtime = _runtime({"configurable": {"user_id": "johnwick"}}, user)
    assert _personalization_uid(runtime, user) == "uuid-1"


def test_none_when_no_identity_sources():
    runtime = _runtime({})
    with _no_request_user() as var:
        var.get.return_value = None
        assert _personalization_uid(runtime, None) is None


def test_rule_lookup_uses_username_not_jwt_sub():
    assert _rule_lookup_ids("uuid-1", "dpundir") == ["dpundir"]


def test_rule_lookup_ids_dedupes():
    assert _rule_lookup_ids("same", "same") == ["same"]


def test_rule_lookup_ids_skips_missing():
    assert _rule_lookup_ids(None, "dpundir") == ["dpundir"]
    assert _rule_lookup_ids("uuid-1", None) == ["uuid-1"]
    assert _rule_lookup_ids(None, None) == []
