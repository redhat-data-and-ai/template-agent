"""Unit tests for the telemetry callback registrations."""

import sys
from unittest.mock import MagicMock, patch

from deep_agent.aegra import telemetry
from deep_agent.aegra.telemetry import (
    setup_guardian_guardrails,
    setup_token_budget_tracking,
    setup_tool_call_logging,
)


class TestSetupGuardianGuardrails:
    def setup_method(self):
        telemetry._guardian_initialized = False

    def test_idempotent_skips_all_calls(self):
        telemetry._guardian_initialized = True
        setup_guardian_guardrails()
        assert telemetry._guardian_initialized is True

    def test_disabled_in_config_returns_early(self):
        mock_cfg = MagicMock()
        mock_cfg.enabled = False
        mock_ac = MagicMock()
        mock_ac.get_guardrails_config.return_value = mock_cfg
        mock_settings = MagicMock()
        mock_settings.GUARDIAN_API_BASE = "http://guardian.example.com"

        with (
            patch("deep_agent.src.agent.config.agent_config", mock_ac),
            patch("deep_agent.src.guardrails.init_guardrails") as mock_init,
            patch("deep_agent.src.settings.settings", mock_settings),
        ):
            setup_guardian_guardrails()

        mock_init.assert_not_called()

    def test_no_api_base_returns_early(self):
        mock_cfg = MagicMock()
        mock_cfg.enabled = True
        mock_ac = MagicMock()
        mock_ac.get_guardrails_config.return_value = mock_cfg
        mock_settings = MagicMock()
        mock_settings.GUARDIAN_API_BASE = ""

        with (
            patch("deep_agent.src.agent.config.agent_config", mock_ac),
            patch("deep_agent.src.guardrails.init_guardrails") as mock_init,
            patch("deep_agent.src.settings.settings", mock_settings),
        ):
            setup_guardian_guardrails()

        mock_init.assert_not_called()

    def test_full_path_calls_init_and_registers_callback(self):
        mock_cfg = MagicMock()
        mock_cfg.enabled = True
        mock_ac = MagicMock()
        mock_ac.get_guardrails_config.return_value = mock_cfg
        mock_settings = MagicMock()
        mock_settings.GUARDIAN_API_BASE = "http://guardian.example.com"
        mock_init = MagicMock()
        mock_lc_context = MagicMock()
        mock_guardrails_callback = MagicMock()

        with (
            patch("deep_agent.src.agent.config.agent_config", mock_ac),
            patch("deep_agent.src.guardrails.init_guardrails", mock_init),
            patch("deep_agent.src.settings.settings", mock_settings),
            patch.dict(
                sys.modules,
                {
                    "langchain_core.tracers.context": mock_lc_context,
                    "deep_agent.src.guardrails.callback": mock_guardrails_callback,
                },
            ),
        ):
            setup_guardian_guardrails()

        mock_init.assert_called_once_with(mock_cfg)
        mock_lc_context.register_configure_hook.assert_called_once()

    def test_import_error_logs_warning_no_crash(self):
        mock_cfg = MagicMock()
        mock_cfg.enabled = True
        mock_ac = MagicMock()
        mock_ac.get_guardrails_config.return_value = mock_cfg
        mock_settings = MagicMock()
        mock_settings.GUARDIAN_API_BASE = "http://guardian.example.com"
        mock_init = MagicMock()

        with (
            patch("deep_agent.src.agent.config.agent_config", mock_ac),
            patch("deep_agent.src.guardrails.init_guardrails", mock_init),
            patch("deep_agent.src.settings.settings", mock_settings),
            patch.dict(sys.modules, {"langchain_core.tracers.context": None}),
        ):
            setup_guardian_guardrails()

        mock_init.assert_called_once_with(mock_cfg)


class TestSetupToolCallLogging:
    """Tool-call logging does not depend on guardrails."""

    def setup_method(self):
        telemetry._tool_call_logging_initialized = False

    def _register(self, *, guardrails_enabled: bool) -> MagicMock:
        mock_cfg = MagicMock()
        mock_cfg.enabled = guardrails_enabled
        mock_ac = MagicMock()
        mock_ac.get_guardrails_config.return_value = mock_cfg
        mock_lc_context = MagicMock()

        with (
            patch("deep_agent.src.agent.config.agent_config", mock_ac),
            patch.dict(
                sys.modules, {"langchain_core.tracers.context": mock_lc_context}
            ),
        ):
            setup_tool_call_logging()

        return mock_lc_context

    def test_registers_when_guardrails_are_disabled(self):
        """The reported state: guardrail.enabled false, zero tool_call_* lines."""
        mock_lc_context = self._register(guardrails_enabled=False)
        mock_lc_context.register_configure_hook.assert_called_once()

    def test_registers_when_guardrails_are_enabled(self):
        mock_lc_context = self._register(guardrails_enabled=True)
        mock_lc_context.register_configure_hook.assert_called_once()

    def test_registers_the_standalone_logging_handler(self):
        from deep_agent.src.audit.tool_callback import ToolCallLoggingCallbackHandler

        mock_lc_context = self._register(guardrails_enabled=False)
        args = mock_lc_context.register_configure_hook.call_args.args
        assert ToolCallLoggingCallbackHandler in args

    def test_idempotent_skips_all_calls(self, monkeypatch):
        monkeypatch.setattr(telemetry, "_tool_call_logging_initialized", True)
        mock_lc_context = self._register(guardrails_enabled=False)
        mock_lc_context.register_configure_hook.assert_not_called()

    def test_import_error_logs_warning_no_crash(self):
        with (
            patch.dict(sys.modules, {"langchain_core.tracers.context": None}),
            patch.object(telemetry, "logger") as mock_logger,
        ):
            setup_tool_call_logging()

        mock_logger.warning.assert_called_once()
        assert "tool-call logging disabled" in mock_logger.warning.call_args.args[0]

    def test_registration_failure_is_logged_not_raised(self):
        """A failing hook must not take the whole telemetry setup down.

        ``_setup_telemetry`` swallows everything, so without this branch a
        broken registration would silently remove tool-call audit logging with
        nothing in the logs to say so.
        """
        mock_ac = MagicMock()
        mock_ac.get_guardrails_config.return_value = MagicMock(enabled=False)
        mock_lc_context = MagicMock()
        mock_lc_context.register_configure_hook.side_effect = RuntimeError("boom")

        with (
            patch("deep_agent.src.agent.config.agent_config", mock_ac),
            patch.dict(
                sys.modules, {"langchain_core.tracers.context": mock_lc_context}
            ),
            patch.object(telemetry, "logger") as mock_logger,
        ):
            setup_tool_call_logging()

        mock_logger.warning.assert_called_once()
        assert (
            "Failed to register tool-call logging"
            in (mock_logger.warning.call_args.args[0])
        )
        assert mock_logger.warning.call_args.kwargs["exc_info"] is True


class TestSetupTokenBudgetTracking:
    def setup_method(self):
        telemetry._token_budget_tracing_initialized = False

    def test_idempotent_skips_all_calls(self):
        telemetry._token_budget_tracing_initialized = True
        setup_token_budget_tracking()
        assert telemetry._token_budget_tracing_initialized is True

    def test_not_active_returns_early(self):
        mock_budget_cfg = MagicMock()
        mock_budget_cfg.is_active = False
        mock_ac = MagicMock()
        mock_ac.get_token_budget_config.return_value = mock_budget_cfg
        mock_lc_context = MagicMock()

        with (
            patch("deep_agent.src.agent.config.agent_config", mock_ac),
            patch.dict(
                sys.modules, {"langchain_core.tracers.context": mock_lc_context}
            ),
        ):
            setup_token_budget_tracking()

        mock_lc_context.register_configure_hook.assert_not_called()
