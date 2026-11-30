"""Unit tests for TemporalConfig."""

import os
from unittest.mock import patch

from deep_agent.temporal.config import TemporalConfig


class TestTemporalConfig:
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

    def test_namespace_default(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TEMPORAL_NAMESPACE", None)
            cfg = TemporalConfig()
            assert cfg.namespace == "default"

    def test_namespace_from_env(self):
        with patch.dict(os.environ, {"TEMPORAL_NAMESPACE": "my-ns"}, clear=False):
            cfg = TemporalConfig()
            assert cfg.namespace == "my-ns"

    def test_task_queue_default(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TEMPORAL_TASK_QUEUE", None)
            cfg = TemporalConfig()
            assert cfg.task_queue == "aif-workflows"

    def test_task_queue_from_env(self):
        with patch.dict(os.environ, {"TEMPORAL_TASK_QUEUE": "custom-q"}, clear=False):
            cfg = TemporalConfig()
            assert cfg.task_queue == "custom-q"

    def test_enabled_true_when_host_set(self):
        with patch.dict(os.environ, {"TEMPORAL_HOST": "x:7233"}, clear=False):
            cfg = TemporalConfig()
            assert cfg.enabled is True

    def test_enabled_false_when_host_empty(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TEMPORAL_HOST", None)
            os.environ.pop("TEMPORAL_ADDRESS", None)
            cfg = TemporalConfig()
            assert cfg.enabled is False

    def test_gateway_url_default(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AIF_GATEWAY_URL", None)
            cfg = TemporalConfig()
            assert cfg.gateway_url == "http://localhost:8081"

    def test_gateway_url_from_env(self):
        with patch.dict(os.environ, {"AIF_GATEWAY_URL": "http://gw:9090"}, clear=False):
            cfg = TemporalConfig()
            assert cfg.gateway_url == "http://gw:9090"

    def test_sa_username_from_aif_username(self):
        with patch.dict(os.environ, {"AIF_USERNAME": "my-sa"}, clear=False):
            cfg = TemporalConfig()
            assert cfg.sa_username == "my-sa"

    def test_sa_username_fallback(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AIF_USERNAME", None)
            os.environ.pop("AIF_AUTH_GW_USERNAME", None)
            cfg = TemporalConfig()
            assert cfg.sa_username == "dataverse-agent-sa"

    def test_ssl_verify_default_true(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AIF_SSL_VERIFY", None)
            cfg = TemporalConfig()
            assert cfg.ssl_verify is True

    def test_ssl_verify_false(self):
        with patch.dict(os.environ, {"AIF_SSL_VERIFY": "false"}, clear=False):
            cfg = TemporalConfig()
            assert cfg.ssl_verify is False

    def test_ssl_verify_zero(self):
        with patch.dict(os.environ, {"AIF_SSL_VERIFY": "0"}, clear=False):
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
