"""Unit tests for interrupt parsing (auto-approve helpers)."""

from __future__ import annotations

from deep_agent.temporal.interrupts import (
    _interrupt_value,
    build_resume_body,
    count_actions,
    find_mcp_auth,
    parse_interrupts_from_state,
)


class TestInterruptValue:
    def test_dict_with_value_key(self):
        result = _interrupt_value({"value": {"action_requests": [1, 2]}})
        assert result == {"action_requests": [1, 2]}

    def test_plain_dict(self):
        result = _interrupt_value({"action_requests": [1]})
        assert result == {"action_requests": [1]}

    def test_json_string_value(self):
        result = _interrupt_value({"value": '{"action_requests": [1]}'})
        assert result == {"action_requests": [1]}

    def test_invalid_json_string(self):
        result = _interrupt_value({"value": "not json"})
        assert result == "not json"

    def test_non_dict(self):
        result = _interrupt_value("raw string")
        assert result == "raw string"


class TestFindMcpAuth:
    def test_finds_mcp_auth(self):
        interrupts = [
            {"value": {"type": "mcp_auth_required", "mcp_name": "jira"}},
        ]
        result = find_mcp_auth(interrupts)
        assert result is not None
        assert result["mcp_name"] == "jira"

    def test_no_mcp_auth(self):
        interrupts = [
            {"value": {"action_requests": [{"tool": "search"}]}},
        ]
        assert find_mcp_auth(interrupts) is None

    def test_empty_interrupts(self):
        assert find_mcp_auth([]) is None

    def test_mcp_auth_as_json_string(self):
        import json

        interrupts = [
            {"value": json.dumps({"type": "mcp_auth_required", "mcp_name": "slack"})},
        ]
        result = find_mcp_auth(interrupts)
        assert result is not None
        assert result["mcp_name"] == "slack"


class TestCountActions:
    def test_single_action(self):
        interrupts = [{"value": {"action_requests": [{"tool": "search"}]}}]
        assert count_actions(interrupts) == 1

    def test_multiple_parallel_actions(self):
        interrupts = [
            {
                "value": {
                    "action_requests": [
                        {"tool": "search"},
                        {"tool": "write"},
                        {"tool": "read"},
                    ]
                }
            }
        ]
        assert count_actions(interrupts) == 3

    def test_no_action_requests_defaults_to_one(self):
        interrupts = [{"value": {"some_other_field": True}}]
        assert count_actions(interrupts) == 1

    def test_multiple_interrupts(self):
        interrupts = [
            {"value": {"action_requests": [{"tool": "a"}]}},
            {"value": {"action_requests": [{"tool": "b"}, {"tool": "c"}]}},
        ]
        assert count_actions(interrupts) == 3

    def test_empty(self):
        assert count_actions([]) == 0

    def test_non_dict_value(self):
        interrupts = [{"value": "some string"}]
        assert count_actions(interrupts) == 1


class TestBuildResumeBody:
    def test_single_interrupt(self):
        interrupts = [
            {"id": "int-1", "value": {"action_requests": [{"tool": "search"}]}},
        ]
        body = build_resume_body(interrupts)
        assert body["assistant_id"] == "agent"
        resume = body["command"]["resume"]
        assert "int-1" in resume
        assert len(resume["int-1"]["decisions"]) == 1
        assert resume["int-1"]["decisions"][0]["type"] == "approve"

    def test_multiple_actions_per_interrupt(self):
        interrupts = [
            {
                "id": "int-1",
                "value": {
                    "action_requests": [
                        {"tool": "a"},
                        {"tool": "b"},
                        {"tool": "c"},
                    ]
                },
            },
        ]
        body = build_resume_body(interrupts)
        assert len(body["command"]["resume"]["int-1"]["decisions"]) == 3

    def test_multiple_interrupts(self):
        interrupts = [
            {"id": "int-1", "value": {"action_requests": [{"tool": "a"}]}},
            {"id": "int-2", "value": {"action_requests": [{"tool": "b"}]}},
        ]
        body = build_resume_body(interrupts)
        resume = body["command"]["resume"]
        assert "int-1" in resume
        assert "int-2" in resume

    def test_skips_interrupt_without_id(self):
        interrupts = [
            {"value": {"action_requests": [{"tool": "a"}]}},
        ]
        body = build_resume_body(interrupts)
        assert body["command"]["resume"] == {}


class TestParseInterruptsFromState:
    def test_extracts_from_tasks(self):
        state = {
            "tasks": [
                {
                    "interrupts": [
                        {"value": {"action_requests": [{"tool": "x"}]}},
                        {"value": {"action_requests": [{"tool": "y"}]}},
                    ]
                }
            ]
        }
        result = parse_interrupts_from_state(state)
        assert len(result) == 2

    def test_no_tasks(self):
        assert parse_interrupts_from_state({}) == []

    def test_no_interrupts(self):
        state = {"tasks": [{"interrupts": []}]}
        assert parse_interrupts_from_state(state) == []
