"""Tests for interrupt classification and the default-deny approval decision."""

import json

from deep_agent.headless.interrupts import (
    InterruptKind,
    StopReason,
    classify,
    decide,
    extract_interrupts,
)
from deep_agent.headless.policy import ApprovePolicy

ID_A = "a" * 32
ID_B = "b" * 32


def _hitl(iid: str, *names: str, allowed=("approve", "edit", "reject")) -> dict:
    return {
        "id": iid,
        "value": {
            "action_requests": [{"name": n, "args": {}} for n in names],
            "review_configs": [
                {"action_name": n, "allowed_decisions": list(allowed)} for n in names
            ],
        },
    }


class TestExtract:
    def test_top_level_interrupts(self):
        state = {"interrupts": [_hitl(ID_A, "t")]}
        assert extract_interrupts(state)[0]["id"] == ID_A

    def test_runs_wait_shape(self):
        assert extract_interrupts({"__interrupt__": [_hitl(ID_A, "t")]})
        assert extract_interrupts({"values": {"__interrupt__": [_hitl(ID_A, "t")]}})

    def test_falls_back_to_tasks(self):
        state = {"interrupts": [], "tasks": [{"interrupts": [_hitl(ID_B, "t")]}]}
        assert extract_interrupts(state)[0]["id"] == ID_B

    def test_empty(self):
        assert extract_interrupts({}) == []


class TestClassify:
    def test_tool_approval(self):
        assert classify(_hitl(ID_A, "x")) is InterruptKind.TOOL_APPROVAL

    def test_mcp_auth_json_string(self):
        value = json.dumps({"type": "mcp_auth_required", "mcp_name": "jira"})
        assert classify({"id": ID_A, "value": value}) is InterruptKind.MCP_AUTH

    def test_user_question(self):
        intr = {"id": ID_A, "value": {"type": "user_question", "question": "?"}}
        assert classify(intr) is InterruptKind.USER_QUESTION

    def test_unknown(self):
        assert classify({"id": ID_A, "value": "plain"}) is InterruptKind.UNKNOWN
        assert classify({"id": ID_A, "value": {"x": 1}}) is InterruptKind.UNKNOWN


class TestDecide:
    def test_approves_all_actions_keyed_by_id(self):
        d = decide([_hitl(ID_A, "t1", "t2"), _hitl(ID_B, "t3")], ApprovePolicy())
        assert d.approve
        assert d.resume == {
            ID_A: {"decisions": [{"type": "approve"}, {"type": "approve"}]},
            ID_B: {"decisions": [{"type": "approve"}]},
        }
        assert d.action_count == 3
        assert d.tools == ("t1", "t2", "t3")

    def test_allowlist_blocks_unlisted_tool(self):
        policy = ApprovePolicy(mode="allowlist", tools=["t1"])
        d = decide([_hitl(ID_A, "t1", "rm")], policy)
        assert not d.approve
        assert d.stop_reason is StopReason.DISALLOWED_TOOL
        assert d.tools == ("rm",)

    def test_none_mode_never_approves(self):
        d = decide([_hitl(ID_A, "t1")], ApprovePolicy(mode="none"))
        assert d.stop_reason is StopReason.DISALLOWED_TOOL

    def test_review_config_without_approve_stops(self):
        d = decide([_hitl(ID_A, "t1", allowed=("reject",))], ApprovePolicy())
        assert d.stop_reason is StopReason.DISALLOWED_TOOL

    def test_mcp_auth_stops_even_with_approvable_siblings(self):
        mcp = {"id": ID_B, "value": {"type": "mcp_auth_required", "mcp_name": "jira"}}
        d = decide([_hitl(ID_A, "t1"), mcp], ApprovePolicy())
        assert d.stop_reason is StopReason.MCP_AUTH_REQUIRED
        assert "jira" in d.detail

    def test_user_question_stops(self):
        q = {"id": ID_A, "value": {"type": "user_question"}}
        assert decide([q], ApprovePolicy()).stop_reason is StopReason.USER_QUESTION

    def test_unknown_stops(self):
        d = decide([{"id": ID_A, "value": {"type": "new"}}], ApprovePolicy())
        assert d.stop_reason is StopReason.UNKNOWN_INTERRUPT

    def test_missing_id_stops(self):
        intr = _hitl(ID_A, "t1")
        del intr["id"]
        assert decide([intr], ApprovePolicy()).stop_reason is (
            StopReason.MISSING_INTERRUPT_ID
        )

    def test_no_interrupts_stops(self):
        assert decide([], ApprovePolicy()).stop_reason is StopReason.UNKNOWN_INTERRUPT


class TestPerCallMode:
    """langchain HumanInTheLoopMiddleware(interrupt_mode="per_call")."""

    @staticmethod
    def _per_call(iid: str, name: str) -> dict:
        return {
            "id": iid,
            "value": {
                "type": "tool_approval",
                "tool_call_id": "c1",
                "name": name,
                "args": {},
                "description": "Tool execution requires approval",
            },
        }

    def test_classified_as_tool_approval(self):
        assert classify(self._per_call(ID_A, "t")) is InterruptKind.TOOL_APPROVAL

    def test_single_decision_per_interrupt(self):
        d = decide(
            [self._per_call(ID_A, "t1"), self._per_call(ID_B, "t2")], ApprovePolicy()
        )
        assert d.approve
        assert d.resume == {ID_A: {"type": "approve"}, ID_B: {"type": "approve"}}
        assert d.action_count == 2

    def test_allowlist_applies(self):
        d = decide(
            [self._per_call(ID_A, "rm")], ApprovePolicy(mode="allowlist", tools=["ls"])
        )
        assert d.stop_reason is StopReason.DISALLOWED_TOOL

    def test_tool_approval_without_name_is_unknown(self):
        intr = {"id": ID_A, "value": {"type": "tool_approval"}}
        assert decide([intr], ApprovePolicy()).stop_reason is (
            StopReason.UNKNOWN_INTERRUPT
        )


def test_malformed_review_config_entries_are_ignored():
    intr = _hitl(ID_A, "t1")
    intr["value"]["review_configs"].insert(0, "not-a-dict")
    assert decide([intr], ApprovePolicy()).approve
