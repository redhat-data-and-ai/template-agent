"""Unit tests for backend module."""

import inspect
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from deepagents.backends.protocol import (
    EditResult,
    FileUploadResponse,
    ReadResult,
    WriteResult,
)

from deep_agent.src.infrastructure.backend import (
    _STORE_NAMESPACE_FACTORIES,
    DeduplicatingStoreBackend,
    _as_runtime,
    _backend_accepts_runtime,
    _base_python,
    _build_env,
    _get_assistant_id_from_config,
    _get_user_id_from_runtime,
    _make_state_backend,
    _make_store_backend,
    _safe_namespace_assistant,
    _safe_namespace_org,
    _safe_namespace_user,
    _text_from_read,
)


@pytest.fixture
def auth_disabled():
    """Local dev / no-auth deployment: ENABLE_AUTH=false."""
    from deep_agent.src.infrastructure import backend

    with patch.object(backend.settings, "ENABLE_AUTH", False):
        yield


class TestBasePython:
    def test_returns_string(self):
        result = _base_python()
        assert isinstance(result, str)
        assert "python" in result.lower()


class TestBuildEnv:
    def test_contains_virtual_env(self, tmp_path):
        env = _build_env(tmp_path)
        assert env["VIRTUAL_ENV"] == str(tmp_path)

    def test_contains_path(self, tmp_path):
        env = _build_env(tmp_path)
        assert str(tmp_path) in env["PATH"]

    def test_extra_env_overrides(self, tmp_path):
        env = _build_env(tmp_path, extra={"MY_VAR": "my_val"})
        assert env["MY_VAR"] == "my_val"

    def test_passthrough_vars(self, tmp_path):
        with patch.dict(os.environ, {"HOME": "/test/home", "USER": "tester"}):
            env = _build_env(tmp_path)
            assert env.get("HOME") == "/test/home"
            assert env.get("USER") == "tester"


def _make_ctx(server_info=None, config=None, context=None):
    """Build a minimal ctx mock for namespace tests."""
    ctx = MagicMock()
    ctx.runtime.server_info = server_info
    ctx.runtime.user = None
    ctx.runtime.config = config
    if context is not None:
        ctx.runtime.context = context
    return ctx


def _make_server_info(assistant_id="", user_identity=""):
    """Build a server_info mock with optional assistant_id and user."""
    si = MagicMock()
    si.assistant_id = assistant_id
    if user_identity:
        si.user = MagicMock()
        si.user.identity = user_identity
    else:
        si.user = None
    return si


class TestGetAssistantIdFromConfig:
    """Tests for _get_assistant_id_from_config."""

    def test_returns_assistant_id_from_metadata(self):
        ctx = _make_ctx(config={"metadata": {"assistant_id": "agent-42"}})
        assert _get_assistant_id_from_config(ctx) == "agent-42"

    def test_returns_default_when_config_is_none(self):
        ctx = _make_ctx(config=None)
        assert _get_assistant_id_from_config(ctx) == "default"

    def test_returns_default_when_config_missing_metadata(self):
        ctx = _make_ctx(config={"other_key": "val"})
        assert _get_assistant_id_from_config(ctx) == "default"

    def test_returns_default_when_metadata_has_no_assistant_id(self):
        ctx = _make_ctx(config={"metadata": {}})
        assert _get_assistant_id_from_config(ctx) == "default"

    def test_returns_default_when_assistant_id_is_empty_string(self):
        ctx = _make_ctx(config={"metadata": {"assistant_id": ""}})
        assert _get_assistant_id_from_config(ctx) == "default"

    def test_returns_default_when_config_is_not_dict(self):
        ctx = _make_ctx(config="not-a-dict")
        assert _get_assistant_id_from_config(ctx) == "default"

    def test_returns_default_when_runtime_has_no_config_attr(self):
        ctx = MagicMock()
        del ctx.runtime.config
        assert _get_assistant_id_from_config(ctx) == "default"

    def test_returns_default_when_metadata_is_none(self):
        ctx = _make_ctx(config={"metadata": None})
        assert _get_assistant_id_from_config(ctx) == "default"

    def test_returns_default_when_metadata_is_not_dict(self):
        ctx = _make_ctx(config={"metadata": ["not", "a", "dict"]})
        assert _get_assistant_id_from_config(ctx) == "default"


class TestSafeNamespaceUser:
    """Tests for _safe_namespace_user."""

    def test_returns_assistant_id_and_user_identity_from_server_info(self):
        si = _make_server_info(assistant_id="asst-1", user_identity="user@example.com")
        ctx = _make_ctx(server_info=si)
        assert _safe_namespace_user(ctx) == ("asst-1", "user@example.com")

    @pytest.mark.usefixtures("auth_disabled")
    def test_returns_only_assistant_id_when_user_is_none(self):
        si = _make_server_info(assistant_id="asst-1", user_identity="")
        ctx = _make_ctx(server_info=si)
        assert _safe_namespace_user(ctx) == ("asst-1",)

    @pytest.mark.usefixtures("auth_disabled")
    def test_returns_only_assistant_id_when_user_identity_empty(self):
        si = MagicMock()
        si.assistant_id = "asst-1"
        si.user = MagicMock()
        si.user.identity = ""
        ctx = _make_ctx(server_info=si)
        assert _safe_namespace_user(ctx) == ("asst-1",)

    @pytest.mark.usefixtures("auth_disabled")
    def test_returns_only_assistant_id_when_server_info_has_no_user_attr(self):
        si = MagicMock(spec=[])
        si.assistant_id = "asst-1"
        ctx = _make_ctx(server_info=si)
        assert _safe_namespace_user(ctx) == ("asst-1",)

    @pytest.mark.usefixtures("auth_disabled")
    def test_falls_back_to_config_when_server_info_is_none(self):
        ctx = _make_ctx(
            server_info=None,
            config={"metadata": {"assistant_id": "cfg-agent"}},
        )
        assert _safe_namespace_user(ctx) == ("cfg-agent",)

    def test_falls_back_to_config_when_assistant_id_empty(self):
        si = _make_server_info(assistant_id="", user_identity="user@x.com")
        ctx = _make_ctx(
            server_info=si,
            config={"metadata": {"assistant_id": "cfg-agent"}},
        )
        assert _safe_namespace_user(ctx) == ("cfg-agent", "user@x.com")

    @pytest.mark.usefixtures("auth_disabled")
    def test_falls_back_to_default_when_no_server_info_and_no_config(self):
        ctx = _make_ctx(server_info=None, config=None)
        assert _safe_namespace_user(ctx) == ("default",)

    @pytest.mark.usefixtures("auth_disabled")
    def test_appends_metadata_user_id_when_no_server_info(self):
        ctx = _make_ctx(
            server_info=None,
            config={"metadata": {"assistant_id": "cfg-agent", "user_id": "johnwick"}},
        )
        assert _safe_namespace_user(ctx) == ("cfg-agent", "johnwick")

    @pytest.mark.usefixtures("auth_disabled")
    def test_appends_configurable_user_id_when_no_server_info(self):
        ctx = _make_ctx(
            server_info=None,
            config={"configurable": {"user_id": "johnwick"}},
        )
        assert _safe_namespace_user(ctx) == ("default", "johnwick")

    def test_uses_verified_memory_user_id_over_identity(self):
        si = _make_server_info(assistant_id="asst-1", user_identity="uuid-1")
        si.user.memory_user_id = "dpundir"
        ctx = _make_ctx(server_info=si, config={})
        assert _safe_namespace_user(ctx) == ("asst-1", "dpundir")

    @pytest.mark.parametrize("bag", ["configurable", "metadata"])
    @pytest.mark.parametrize("key", ["user_id", "x_user_id"])
    def test_ignores_client_user_id_when_authenticated(self, bag, key):
        """AG-SEC-01: alice + run config user_id=bob must stay in alice's store."""
        si = _make_server_info(assistant_id="asst-1", user_identity="alice-sub")
        si.user.memory_user_id = "alice"
        ctx = _make_ctx(server_info=si, config={bag: {key: "bob"}})
        assert _safe_namespace_user(ctx) == ("asst-1", "alice")

    def test_ignores_client_user_id_without_memory_user_id(self):
        """Users built before memory_user_id existed fall back to identity."""
        si = _make_server_info(assistant_id="asst-1", user_identity="alice-sub")
        ctx = _make_ctx(
            server_info=si,
            config={"metadata": {"user_id": "bob"}, "configurable": {"user_id": "bob"}},
        )
        assert _safe_namespace_user(ctx) == ("asst-1", "alice-sub")

    def test_ignores_client_user_id_when_identity_empty(self):
        si = _make_server_info(assistant_id="asst-1", user_identity="")
        si.user = MagicMock()
        si.user.identity = ""
        ctx = _make_ctx(server_info=si, config={"metadata": {"user_id": "bob"}})
        with pytest.raises(PermissionError):
            _safe_namespace_user(ctx)

    @pytest.mark.parametrize("bag", ["configurable", "metadata"])
    def test_auth_on_without_user_fails_closed(self, bag):
        """Auth on but no user on the runtime: never use client run config."""
        ctx = _make_ctx(server_info=None, config={bag: {"user_id": "bob"}})
        with pytest.raises(PermissionError):
            _safe_namespace_user(ctx)

    def test_auth_on_without_user_ignores_bound_header(self):
        from deep_agent.utils.pylogger import _user_id_var

        ctx = _make_ctx(server_info=None, config={})
        token = _user_id_var.set("bob")
        try:
            with pytest.raises(PermissionError):
                _safe_namespace_user(ctx)
        finally:
            _user_id_var.reset(token)

    def test_dev_bypass_aegra_default_user_id_does_not_beat_header(self):
        """Aegra setdefaults configurable.user_id to identity; X-User-ID wins."""
        from deep_agent.utils.pylogger import _user_id_var

        si = _make_server_info(assistant_id="asst-1", user_identity="dev-user")
        si.user.auth_bypass = True
        ctx = _make_ctx(
            server_info=si, config={"configurable": {"user_id": "dev-user"}}
        )
        token = _user_id_var.set("alice")
        try:
            assert _safe_namespace_user(ctx) == ("asst-1", "alice")
        finally:
            _user_id_var.reset(token)

    def test_does_not_decode_service_account_token(self):
        """Scheduled runs carry the SA token; the namespace must be the owner's."""
        import base64
        import json

        payload = (
            base64.urlsafe_b64encode(json.dumps({"preferred_username": "bot"}).encode())
            .rstrip(b"=")
            .decode()
        )
        si = _make_server_info(assistant_id="asst-1", user_identity="alice-sub")
        si.user.memory_user_id = "alice"
        si.user.access_token = f"h.{payload}.s"
        ctx = _make_ctx(server_info=si, config={})
        assert _safe_namespace_user(ctx) == ("asst-1", "alice")

    def test_dev_bypass_user_honours_bff_user_id(self):
        si = _make_server_info(assistant_id="asst-1", user_identity="dev-user")
        si.user.auth_bypass = True
        ctx = _make_ctx(server_info=si, config={"metadata": {"user_id": "johnwick"}})
        assert _safe_namespace_user(ctx) == ("asst-1", "johnwick")

    def test_dev_bypass_user_falls_back_to_identity(self):
        si = _make_server_info(assistant_id="asst-1", user_identity="dev-user")
        si.user.auth_bypass = True
        ctx = _make_ctx(server_info=si, config={})
        assert _safe_namespace_user(ctx) == ("asst-1", "dev-user")

    def test_dev_bypass_user_prefers_bound_x_user_id_over_identity(self):
        """Auth off: Store owner must match Settings REST (X-User-ID first)."""
        from deep_agent.utils.pylogger import _user_id_var

        si = _make_server_info(assistant_id="asst-1", user_identity="dev-user")
        si.user.auth_bypass = True
        ctx = _make_ctx(server_info=si, config={})
        token = _user_id_var.set("alice")
        try:
            assert _safe_namespace_user(ctx) == ("asst-1", "alice")
        finally:
            _user_id_var.reset(token)

    def test_dev_bypass_run_user_id_wins_over_bound_header(self):
        from deep_agent.utils.pylogger import _user_id_var

        si = _make_server_info(assistant_id="asst-1", user_identity="dev-user")
        si.user.auth_bypass = True
        ctx = _make_ctx(server_info=si, config={"metadata": {"user_id": "johnwick"}})
        token = _user_id_var.set("alice")
        try:
            assert _safe_namespace_user(ctx) == ("asst-1", "johnwick")
        finally:
            _user_id_var.reset(token)

    def test_authenticated_user_ignores_bound_x_user_id(self):
        from deep_agent.utils.pylogger import _user_id_var

        si = _make_server_info(assistant_id="asst-1", user_identity="alice-sub")
        si.user.memory_user_id = "alice"
        ctx = _make_ctx(server_info=si, config={})
        token = _user_id_var.set("bob")
        try:
            assert _safe_namespace_user(ctx) == ("asst-1", "alice")
        finally:
            _user_id_var.reset(token)

    def test_works_with_real_aegra_user_model(self):
        from aegra_api.models.auth import User

        from deep_agent.aegra.auth import _make_user

        user = User(
            **_make_user(
                {"sub": "alice-sub", "preferred_username": "alice"}, "at", "rt"
            )
        )
        si = MagicMock()
        si.assistant_id = "asst-1"
        si.user = user
        ctx = _make_ctx(server_info=si, config={"configurable": {"user_id": "bob"}})
        assert _safe_namespace_user(ctx) == ("asst-1", "alice")

    def test_accepts_langgraph_runtime_without_nested_runtime_attr(self):
        """StoreBackend 0.7 passes Runtime, not a wrapper with ``.runtime``."""

        class Runtime:
            pass

        rt = Runtime()
        rt.server_info = _make_server_info(
            assistant_id="asst-rt", user_identity="jwt-sub"
        )
        rt.config = {}
        assert _safe_namespace_user(rt) == ("asst-rt", "jwt-sub")


class TestGetUserIdFromRuntime:
    def test_reads_metadata(self):
        runtime = MagicMock()
        runtime.config = {"metadata": {"user_id": "alice"}}
        assert _get_user_id_from_runtime(runtime) == "alice"

    def test_reads_configurable(self):
        runtime = MagicMock()
        runtime.config = {"configurable": {"user_id": "bob"}}
        assert _get_user_id_from_runtime(runtime) == "bob"

    def test_returns_none_when_missing(self):
        runtime = MagicMock()
        runtime.config = {"metadata": {"trace_id": "t1"}}
        assert _get_user_id_from_runtime(runtime) is None


class TestSafeNamespaceAssistant:
    """Tests for _safe_namespace_assistant."""

    def test_returns_assistant_id_from_server_info(self):
        si = _make_server_info(assistant_id="asst-2", user_identity="ignored")
        ctx = _make_ctx(server_info=si)
        assert _safe_namespace_assistant(ctx) == ("asst-2",)

    def test_falls_back_to_config_when_server_info_is_none(self):
        ctx = _make_ctx(
            server_info=None,
            config={"metadata": {"assistant_id": "cfg-asst"}},
        )
        assert _safe_namespace_assistant(ctx) == ("cfg-asst",)

    def test_falls_back_to_config_when_assistant_id_empty(self):
        si = _make_server_info(assistant_id="")
        ctx = _make_ctx(
            server_info=si,
            config={"metadata": {"assistant_id": "cfg-asst"}},
        )
        assert _safe_namespace_assistant(ctx) == ("cfg-asst",)

    def test_falls_back_to_default_when_no_config(self):
        ctx = _make_ctx(server_info=None, config=None)
        assert _safe_namespace_assistant(ctx) == ("default",)


class TestSafeNamespaceOrg:
    """Tests for _safe_namespace_org."""

    def test_returns_org_id_from_authenticated_user(self):
        si = _make_server_info(assistant_id="asst-1", user_identity="alice")
        si.user.org_id = "org-123"
        ctx = _make_ctx(server_info=si)
        assert _safe_namespace_org(ctx) == ("org-123",)

    def test_ignores_client_context_org_id(self):
        context = MagicMock()
        context.org_id = "victim-org"
        si = _make_server_info(assistant_id="asst-1", user_identity="alice")
        si.user.org_id = None
        ctx = _make_ctx(server_info=si, context=context)
        with patch.dict(os.environ, {"STORE_ORG_ID": "acme"}):
            assert _safe_namespace_org(ctx) == ("acme",)

    def test_raises_when_no_org_configured(self):
        """No silent shared "default" namespace across orgs."""
        ctx = _make_ctx(server_info=None)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STORE_ORG_ID", None)
            with pytest.raises(RuntimeError, match="STORE_ORG_ID"):
                _safe_namespace_org(ctx)


class TestStoreNamespaceFactories:
    """Tests for the _STORE_NAMESPACE_FACTORIES mapping."""

    def test_contains_all_expected_keys(self):
        assert set(_STORE_NAMESPACE_FACTORIES.keys()) == {"user", "assistant", "org"}

    def test_user_maps_to_safe_namespace_user(self):
        assert _STORE_NAMESPACE_FACTORIES["user"] is _safe_namespace_user

    def test_assistant_maps_to_safe_namespace_assistant(self):
        assert _STORE_NAMESPACE_FACTORIES["assistant"] is _safe_namespace_assistant

    def test_org_maps_to_safe_namespace_org(self):
        assert _STORE_NAMESPACE_FACTORIES["org"] is _safe_namespace_org


class TestBackendConstructorHelpers:
    """StateBackend/StoreBackend construction across deepagents versions."""

    def test_make_state_backend_returns_instance(self):
        assert _make_state_backend(MagicMock()) is not None

    def test_make_store_backend_returns_instance(self):
        def fake_namespace(ctx: object) -> tuple[str, ...]:
            return ("test",)

        assert _make_store_backend(MagicMock(), fake_namespace) is not None

    def test_accepts_runtime_matches_constructor(self):
        from deepagents.backends.state import StateBackend

        expected = "runtime" in inspect.signature(StateBackend).parameters
        assert _backend_accepts_runtime(StateBackend) is expected

    def test_accepts_runtime_false_without_runtime_param(self):
        class NoRuntime:
            def __init__(self) -> None:
                pass

        assert _backend_accepts_runtime(NoRuntime) is False

    def test_accepts_runtime_false_when_signature_unavailable(self):
        assert _backend_accepts_runtime(42) is False


class _FakeStoreInner:
    """Minimal backend that returns ReadResult from read/aread."""

    def __init__(self, content: str) -> None:
        self.content = content
        self.writes: list[str] = []
        self.read_error: str | None = None

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ):
        self.content = self.content.replace(old_string, new_string)
        return EditResult(path=file_path, occurrences=1)

    async def aedit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ):
        return self.edit(file_path, old_string, new_string, replace_all)

    def read(self, file_path: str, offset: int = 0, limit: int = 2000):
        if self.read_error:
            return ReadResult(error=self.read_error)
        return ReadResult(file_data={"content": self.content, "encoding": "utf-8"})

    async def aread(self, file_path: str, offset: int = 0, limit: int = 2000):
        return self.read(file_path, offset, limit)

    def write(self, file_path: str, content: str):
        self.content = content
        self.writes.append(content)
        return WriteResult(path=file_path)

    async def awrite(self, file_path: str, content: str):
        return self.write(file_path, content)


class TestTextFromRead:
    def test_returns_string_unchanged(self):
        assert _text_from_read("hello") == "hello"

    def test_extracts_file_data_content(self):
        result = ReadResult(
            file_data={
                "content": "The user's date of birth is June 12.\n",
                "encoding": "utf-8",
            }
        )
        assert _text_from_read(result) == "The user's date of birth is June 12.\n"

    def test_returns_none_on_error(self):
        assert _text_from_read(ReadResult(error="File not found")) is None

    def test_returns_none_for_none(self):
        assert _text_from_read(None) is None

    def test_returns_none_for_unknown_object(self):
        assert _text_from_read(object()) is None


class TestDeduplicatingStoreBackendEdit:
    """edit_file must not crash when the inner backend returns ReadResult."""

    def test_edit_replaces_single_fact_without_crashing(self):
        inner = _FakeStoreInner("The user's date of birth is June 12.\n")
        backend = DeduplicatingStoreBackend(inner)
        result = backend.edit(
            "user_profile.md",
            "The user's date of birth is June 12.",
            "The user's date of birth is June 30.",
        )
        assert result.error is None
        assert "June 30" in inner.content
        assert inner.writes == []

    async def test_aedit_replaces_single_fact_without_crashing(self):
        inner = _FakeStoreInner("The user's date of birth is June 12.\n")
        backend = DeduplicatingStoreBackend(inner)
        result = await backend.aedit(
            "user_profile.md",
            "The user's date of birth is June 12.",
            "The user's date of birth is June 30.",
        )
        assert result.error is None
        assert "June 30" in inner.content
        assert inner.writes == []

    async def test_aedit_returns_edit_result_when_post_read_fails(self):
        inner = _FakeStoreInner("The user's date of birth is June 12.\n")
        inner.read_error = "boom"
        backend = DeduplicatingStoreBackend(inner)
        result = await backend.aedit(
            "user_profile.md",
            "The user's date of birth is June 12.",
            "The user's date of birth is June 30.",
        )
        assert result.error is None
        assert "June 30" in inner.content


class TestAsRuntime:
    def test_returns_none_for_none(self):
        assert _as_runtime(None) is None

    def test_unwraps_nested_runtime(self):
        inner = MagicMock(name="runtime")
        ctx = MagicMock()
        ctx.runtime = inner
        assert _as_runtime(ctx) is inner

    def test_returns_ctx_when_no_nested_runtime(self):
        ctx = object()
        assert _as_runtime(ctx) is ctx


class TestDeduplicatingStoreBackendWrite:
    def test_write_keeps_single_fact(self):
        inner = _FakeStoreInner("")
        backend = DeduplicatingStoreBackend(inner)
        backend.write("user_profile.md", "- user likes python\n")
        assert inner.writes[-1] == "- user likes python\n"

    def test_write_drops_near_duplicate_facts(self):
        inner = _FakeStoreInner("")
        backend = DeduplicatingStoreBackend(inner)
        backend.write(
            "user_profile.md",
            "user weighs 70kg\nuser weight is 70 kg\nlikes python programming\n",
        )
        written = inner.writes[-1]
        assert written.count("70") == 1

    async def test_awrite_deduplicates(self):
        inner = _FakeStoreInner("")
        backend = DeduplicatingStoreBackend(inner)
        await backend.awrite(
            "user_profile.md",
            "user weighs 70kg\nuser weight is 70 kg\n",
        )
        assert inner.writes

    def test_write_keeps_birth_and_joining_dates(self):
        inner = _FakeStoreInner("")
        backend = DeduplicatingStoreBackend(inner)
        backend.write(
            "user_profile.md",
            "- The user's date of birth is June 11, 2003.\n"
            "- The user's joining date is 2 June 2020.\n",
        )
        written = inner.writes[-1]
        assert "date of birth is June 11, 2003" in written
        assert "joining date is 2 June 2020" in written

    def test_write_keeps_incomplete_joining_line_with_birth(self):
        inner = _FakeStoreInner("")
        backend = DeduplicatingStoreBackend(inner)
        backend.write(
            "user_profile.md",
            "- The user's date of birth is June 11, 2003.\n"
            "- The user's joining date is\n",
        )
        written = inner.writes[-1]
        assert "date of birth" in written
        assert "joining date" in written


class TestResolveRouteRoot:
    """Filesystem route roots may point outside the agent's config tree.

    Uploaded data lives on its own volume, so the /data/ route cannot be
    named relative to CONFIG_PATH the way /skills/ is. Roots accept an
    absolute path, and expand ${VAR} first so one agent.yaml works both in
    a pod and on a developer's machine. See adrs/upload-data-pvc.md.
    """

    def test_relative_root_stays_inside_the_config_tree(self):
        from deep_agent.src.agent.config import agent_config
        from deep_agent.src.infrastructure.backend import _resolve_route_root

        assert (
            _resolve_route_root("skills", "skills") == agent_config.base_dir / "skills"
        )

    def test_absolute_root_is_used_as_given(self):
        from deep_agent.src.infrastructure.backend import _resolve_route_root

        assert _resolve_route_root("/mnt/data/current", "data") == Path(
            "/mnt/data/current"
        )

    def test_env_var_is_expanded(self):
        """Lets the data route follow DATA_PATH without hardcoding a mount."""
        from deep_agent.src.infrastructure.backend import _resolve_route_root

        with patch.dict(os.environ, {"DATA_PATH": "/app/data"}):
            assert _resolve_route_root("${DATA_PATH}/current", "data") == Path(
                "/app/data/current"
            )

    def test_unset_variable_falls_back_instead_of_making_a_literal_path(self):
        """An unexpanded ${VAR} would silently become an empty directory."""
        from deep_agent.src.agent.config import agent_config
        from deep_agent.src.infrastructure.backend import _resolve_route_root

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DEFINITELY_UNSET_VAR", None)
            resolved = _resolve_route_root("${DEFINITELY_UNSET_VAR}/current", "data")

        assert resolved.is_relative_to(agent_config.base_dir)

    def test_empty_variable_falls_back_instead_of_escaping_to_the_root(self):
        """An empty ${VAR} collapses "${VAR}/current" to the filesystem root."""
        from deep_agent.src.agent.config import agent_config
        from deep_agent.src.infrastructure.backend import _resolve_route_root

        for value in ("", "   "):
            with patch.dict(os.environ, {"DATA_PATH": value}):
                resolved = _resolve_route_root("${DATA_PATH}/current", "data")

            assert resolved == agent_config.base_dir / "data"
            assert resolved != Path("/current")

    def test_fallback_uses_the_route_name_not_the_raw_pattern(self):
        """The old fallback produced a directory literally named "${VAR}"."""
        from deep_agent.src.agent.config import agent_config
        from deep_agent.src.infrastructure.backend import _resolve_route_root

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DEFINITELY_UNSET_VAR", None)
            resolved = _resolve_route_root("${DEFINITELY_UNSET_VAR}/current", "data")

        assert resolved == agent_config.base_dir / "data"
        assert "$" not in str(resolved)

    def test_shipped_data_route_points_at_the_data_volume(self):
        """The template default must follow DATA_PATH, not the config tree."""
        from deep_agent.src.agent.config import agent_config
        from deep_agent.src.infrastructure.backend import _resolve_route_root

        root = agent_config.get_filesystem_config().backend.roots["/data/"]
        with patch.dict(os.environ, {"DATA_PATH": "/app/data"}):
            resolved = _resolve_route_root(root, "data")

        assert resolved == Path("/app/data/current")
        assert not resolved.is_relative_to(agent_config.base_dir)


class TestReadOnlyFilesystemBackend:
    """Verify ReadOnlyFilesystemBackend reject-paths return correct deepagents result types.

    deepagents has a track record of changing result class shapes across patch
    versions (see _text_from_read comment in backend.py). These tests validate
    that WriteResult, EditResult, and FileUploadResponse constructors still
    accept the keyword arguments we pass.
    """

    def test_write_returns_write_result_with_error(self, tmp_path):
        from deep_agent.src.infrastructure.backend import ReadOnlyFilesystemBackend

        backend = ReadOnlyFilesystemBackend(root_dir=str(tmp_path), virtual_mode=True)
        result = backend.write("test.txt", "content")
        assert isinstance(result, WriteResult)
        assert result.error is not None
        assert "not permitted" in result.error

    def test_edit_returns_edit_result_with_error(self, tmp_path):
        from deep_agent.src.infrastructure.backend import ReadOnlyFilesystemBackend

        backend = ReadOnlyFilesystemBackend(root_dir=str(tmp_path), virtual_mode=True)
        result = backend.edit("test.txt", "old", "new")
        assert isinstance(result, EditResult)
        assert result.error is not None
        assert "not permitted" in result.error

    def test_upload_files_returns_responses_with_errors(self, tmp_path):
        from deep_agent.src.infrastructure.backend import ReadOnlyFilesystemBackend

        backend = ReadOnlyFilesystemBackend(root_dir=str(tmp_path), virtual_mode=True)
        results = backend.upload_files([("a.txt", b"data"), ("b.txt", b"more")])
        assert len(results) == 2
        for resp in results:
            assert isinstance(resp, FileUploadResponse)
            assert resp.error is not None
            assert "not permitted" in resp.error

    def test_delete_is_rejected_and_leaves_the_file_on_disk(self, tmp_path):
        """A read-only route must refuse deletes.

        delete was not overridden here, so the parent's real implementation
        ran and removed a file from /skills/ — a route configured read-only.
        """
        from deep_agent.src.infrastructure.backend import ReadOnlyFilesystemBackend

        victim = tmp_path / "victim.md"
        victim.write_text("content")
        backend = ReadOnlyFilesystemBackend(root_dir=str(tmp_path), virtual_mode=True)

        result = backend.delete("/victim.md")
        assert result.error is not None
        assert "not permitted" in result.error
        assert victim.exists(), "read-only backend deleted a real file"

    async def test_async_delete_is_rejected_too(self, tmp_path):
        """adelete delegates to delete, so the override must cover it."""
        from deep_agent.src.infrastructure.backend import ReadOnlyFilesystemBackend

        victim = tmp_path / "victim.md"
        victim.write_text("content")
        backend = ReadOnlyFilesystemBackend(root_dir=str(tmp_path), virtual_mode=True)

        result = await backend.adelete("/victim.md")
        assert result.error is not None
        assert "not permitted" in result.error
        assert victim.exists()

    def test_every_mutating_method_is_overridden(self, tmp_path):
        """Guard against a future deepagents version adding a mutating method.

        One that is missed is not read-only: the parent implementation runs
        and the route silently accepts the mutation.
        """
        from deepagents.backends.filesystem import FilesystemBackend

        from deep_agent.src.infrastructure.backend import ReadOnlyFilesystemBackend

        mutating = {"write", "edit", "delete", "upload_files"}
        parent_methods = {m for m in mutating if hasattr(FilesystemBackend, m)}
        overridden = {
            m
            for m in parent_methods
            if getattr(ReadOnlyFilesystemBackend, m)
            is not getattr(FilesystemBackend, m)
        }
        assert parent_methods == overridden, (
            f"not overridden, so still mutating: {sorted(parent_methods - overridden)}"
        )
