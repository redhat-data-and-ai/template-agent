"""Unit tests for TemporalConfig."""

import os
from unittest.mock import patch

from deep_agent.temporal.config import TemporalConfig, _slugify


class TestSlugify:
    def test_basic(self):
        assert _slugify("aurora-dva-test") == "aurora-dva-test"

    def test_uppercase(self):
        assert _slugify("Aurora-DVA-Test") == "aurora-dva-test"

    def test_special_chars(self):
        assert _slugify("my_agent.v2!") == "my-agent-v2"

    def test_multiple_hyphens(self):
        assert _slugify("a--b---c") == "a-b-c"

    def test_leading_trailing(self):
        assert _slugify("--hello--") == "hello"

    def test_spaces(self):
        assert _slugify("my agent name") == "my-agent-name"


class TestTemporalConfig:
    def test_agent_name_from_aif_agent_name(self):
        with patch.dict(os.environ, {"TEMPORAL_AGENT_NAME": "hr-bot"}, clear=False):
            cfg = TemporalConfig()
            assert cfg.agent_name == "hr-bot"

    def test_agent_name_fallback_to_deployed(self):
        env = {"DEPLOYED_AGENT_NAME": "sales-agent"}
        with patch.dict(os.environ, env, clear=False):
            os.environ.pop("TEMPORAL_AGENT_NAME", None)
            cfg = TemporalConfig()
            assert cfg.agent_name == "sales-agent"

    def test_agent_name_default(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TEMPORAL_AGENT_NAME", None)
            os.environ.pop("DEPLOYED_AGENT_NAME", None)
            cfg = TemporalConfig()
            assert cfg.agent_name == "local-agent"

    def test_agent_org_from_env(self):
        with patch.dict(os.environ, {"TEMPORAL_AGENT_ORG": "nebula"}, clear=False):
            cfg = TemporalConfig()
            assert cfg.agent_org == "nebula"

    def test_agent_org_fallback_to_deployed(self):
        env = {"DEPLOYED_AGENT_ORG": "galaxy"}
        with patch.dict(os.environ, env, clear=False):
            os.environ.pop("TEMPORAL_AGENT_ORG", None)
            cfg = TemporalConfig()
            assert cfg.agent_org == "galaxy"

    def test_agent_org_default(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TEMPORAL_AGENT_ORG", None)
            os.environ.pop("DEPLOYED_AGENT_ORG", None)
            cfg = TemporalConfig()
            assert cfg.agent_org == ""

    def test_host_from_temporal_host(self):
        with patch.dict(os.environ, {"TEMPORAL_HOST": "localhost:7233"}, clear=False):
            cfg = TemporalConfig()
            assert cfg.host == "localhost:7233"

    def test_host_fallback_to_temporal_address(self):
        env = {"TEMPORAL_ADDRESS": "remote:7233"}
        with patch.dict(os.environ, env, clear=False):
            os.environ.pop("TEMPORAL_HOST", None)
            cfg = TemporalConfig()
            assert cfg.host == "remote:7233"

    def test_host_empty_when_not_set(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TEMPORAL_HOST", None)
            os.environ.pop("TEMPORAL_ADDRESS", None)
            cfg = TemporalConfig()
            assert cfg.host == ""

    def test_namespace_derived_from_org_agent(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TEMPORAL_NAMESPACE", None)
            os.environ.pop("DEPLOYED_AGENT_ORG", None)
            os.environ.pop("DEPLOYED_AGENT_NAME", None)
            os.environ.pop("DEPLOYED_AGENT_ORG", None)
            os.environ.pop("DEPLOYED_AGENT_NAME", None)
            cfg = TemporalConfig()
            assert cfg.namespace == "-local-agent"

    def test_namespace_from_env_vars(self):
        with patch.dict(
            os.environ,
            {"DEPLOYED_AGENT_ORG": "acme", "DEPLOYED_AGENT_NAME": "sales-agent"},
            clear=False,
        ):
            os.environ.pop("TEMPORAL_NAMESPACE", None)
            cfg = TemporalConfig()
            assert cfg.namespace == "acme-sales-agent"

    def test_namespace_explicit_override(self):
        with patch.dict(os.environ, {"TEMPORAL_NAMESPACE": "custom-ns"}, clear=False):
            cfg = TemporalConfig()
            assert cfg.namespace == "custom-ns"

    def test_task_queue_derived_from_agent(self):
        env = {"DEPLOYED_AGENT_ORG": "aurora", "DEPLOYED_AGENT_NAME": "dva-test"}
        with patch.dict(os.environ, env, clear=False):
            os.environ.pop("TEMPORAL_TASK_QUEUE", None)
            os.environ.pop("TEMPORAL_NAMESPACE", None)
            cfg = TemporalConfig()
            assert cfg.task_queue == "aurora--dva-test-tq"

    def test_task_queue_explicit_override(self):
        with patch.dict(os.environ, {"TEMPORAL_TASK_QUEUE": "custom-q"}, clear=False):
            cfg = TemporalConfig()
            assert cfg.task_queue == "custom-q"

    def test_task_queue_default_local(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TEMPORAL_TASK_QUEUE", None)
            os.environ.pop("DEPLOYED_AGENT_NAME", None)
            os.environ.pop("DEPLOYED_AGENT_ORG", None)
            cfg = TemporalConfig()
            assert cfg.task_queue == "--local-agent-tq"

    def test_task_queue_no_collision_hyphenated_names(self):
        env1 = {"DEPLOYED_AGENT_ORG": "aurora", "DEPLOYED_AGENT_NAME": "hr-bot"}
        env2 = {"DEPLOYED_AGENT_ORG": "aurora-hr", "DEPLOYED_AGENT_NAME": "bot"}
        with patch.dict(os.environ, env1, clear=False):
            os.environ.pop("TEMPORAL_TASK_QUEUE", None)
            q1 = TemporalConfig().task_queue
        with patch.dict(os.environ, env2, clear=False):
            os.environ.pop("TEMPORAL_TASK_QUEUE", None)
            q2 = TemporalConfig().task_queue
        assert q1 == "aurora--hr-bot-tq"
        assert q2 == "aurora-hr--bot-tq"
        assert q1 != q2

    def test_agent_name_from_env(self):
        with patch.dict(os.environ, {"DEPLOYED_AGENT_NAME": "my-agent"}, clear=False):
            cfg = TemporalConfig()
            assert cfg.agent_name == "my-agent"

    def test_agent_name_default(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DEPLOYED_AGENT_NAME", None)
            cfg = TemporalConfig()
            assert cfg.agent_name == "local-agent"

    def test_agent_org_from_env(self):
        with patch.dict(os.environ, {"DEPLOYED_AGENT_ORG": "globex"}, clear=False):
            cfg = TemporalConfig()
            assert cfg.agent_org == "globex"

    def test_enabled_true_when_flag_and_host_set(self):
        env = {"TEMPORAL_HOST": "x:7233", "FEATURE_ENABLE_TEMPORAL_SUPPORT": "true"}
        with patch.dict(os.environ, env, clear=False):
            cfg = TemporalConfig()
            assert cfg.enabled is True

    def test_enabled_false_when_host_empty(self):
        env = {"FEATURE_ENABLE_TEMPORAL_SUPPORT": "true"}
        with patch.dict(os.environ, env, clear=False):
            os.environ.pop("TEMPORAL_HOST", None)
            os.environ.pop("TEMPORAL_ADDRESS", None)
            cfg = TemporalConfig()
            assert cfg.enabled is False

    def test_enabled_false_when_flag_off(self):
        env = {"TEMPORAL_HOST": "x:7233", "FEATURE_ENABLE_TEMPORAL_SUPPORT": "false"}
        with patch.dict(os.environ, env, clear=False):
            cfg = TemporalConfig()
            assert cfg.enabled is False

    def test_enabled_false_when_flag_not_set(self):
        with patch.dict(os.environ, {"TEMPORAL_HOST": "x:7233"}, clear=False):
            os.environ.pop("FEATURE_ENABLE_TEMPORAL_SUPPORT", None)
            cfg = TemporalConfig()
            assert cfg.enabled is False

    def test_agent_base_url_default(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AGENT_PORT", None)
            cfg = TemporalConfig()
            assert cfg.agent_base_url == "http://localhost:5002"

    def test_agent_base_url_from_env(self):
        with patch.dict(os.environ, {"AGENT_PORT": "6000"}, clear=False):
            cfg = TemporalConfig()
            assert cfg.agent_base_url == "http://localhost:6000"

    def test_sa_username_from_env(self):
        with patch.dict(os.environ, {"AGENT_AUTH_USERNAME": "my-sa"}, clear=False):
            cfg = TemporalConfig()
            assert cfg.sa_username == "my-sa"

    def test_sa_username_default_empty(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AGENT_AUTH_USERNAME", None)
            cfg = TemporalConfig()
            assert cfg.sa_username == ""

    def test_ssl_verify_default_true(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AGENT_SSL_VERIFY", None)
            cfg = TemporalConfig()
            assert cfg.ssl_verify is True

    def test_ssl_verify_false(self):
        with patch.dict(os.environ, {"AGENT_SSL_VERIFY": "false"}, clear=False):
            cfg = TemporalConfig()
            assert cfg.ssl_verify is False

    def test_ssl_verify_zero(self):
        with patch.dict(os.environ, {"AGENT_SSL_VERIFY": "0"}, clear=False):
            cfg = TemporalConfig()
            assert cfg.ssl_verify is False

    def test_tls_enabled_default_false(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TEMPORAL_TLS", None)
            cfg = TemporalConfig()
            assert cfg.tls_enabled is False

    def test_tls_enabled_true(self):
        with patch.dict(os.environ, {"TEMPORAL_TLS": "true"}, clear=False):
            cfg = TemporalConfig()
            assert cfg.tls_enabled is True

    def test_tls_enabled_one(self):
        with patch.dict(os.environ, {"TEMPORAL_TLS": "1"}, clear=False):
            cfg = TemporalConfig()
            assert cfg.tls_enabled is True

    def test_agent_port_default(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AGENT_PORT", None)
            cfg = TemporalConfig()
            assert cfg.agent_port == "5002"

    def test_agent_port_from_env(self):
        with patch.dict(os.environ, {"AGENT_PORT": "9999"}, clear=False):
            cfg = TemporalConfig()
            assert cfg.agent_port == "9999"

    def test_agent_base_url(self):
        with patch.dict(os.environ, {"AGENT_PORT": "5002"}, clear=False):
            cfg = TemporalConfig()
            assert cfg.agent_base_url == "http://localhost:5002"
