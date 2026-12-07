"""Contract tests: real interrupt producers → our classifier → real resume.

These build interrupts with the actual code that raises them (langchain's
HumanInTheLoopMiddleware in both modes, the agent's MCP-login payload) instead
of hand-written dicts, so a dependency upgrade that changes the shape fails
here rather than silently stopping every headless run.
"""

from typing import Any

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from deep_agent.aegra.mcp_auth import NeedsAuthorization
from deep_agent.aegra.mcp_tool_auth import _mcp_auth_interrupt_payload
from deep_agent.headless.interrupts import (
    InterruptKind,
    StopReason,
    classify,
    decide,
)
from deep_agent.headless.policy import ApprovePolicy


class _ToolCallingFake(GenericFakeChatModel):
    def bind_tools(self, tools: Any, **_kw: Any) -> "_ToolCallingFake":
        return self


calls: list[str] = []


@tool
def write_note(text: str) -> str:
    """Write a note."""
    calls.append(f"write:{text}")
    return "written"


@tool
def send_ping(target: str) -> str:
    """Send a ping."""
    calls.append(f"ping:{target}")
    return "pinged"


def _agent(mode: str):
    model = _ToolCallingFake(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "write_note", "args": {"text": "hi"}, "id": "c1"},
                        {"name": "send_ping", "args": {"target": "x"}, "id": "c2"},
                    ],
                ),
                AIMessage(content="all done"),
            ]
        )
    )
    return create_agent(
        model,
        tools=[write_note, send_ping],
        middleware=[
            HumanInTheLoopMiddleware(
                interrupt_on={"write_note": True, "send_ping": True},
                interrupt_mode=mode,
            )
        ],
        checkpointer=InMemorySaver(),
    )


def _pending(agent, config) -> list[dict]:
    """Interrupts as Aegra's /state returns them: {id, value}."""
    state = agent.get_state(config)
    return [
        {"id": i.id, "value": i.value} for task in state.tasks for i in task.interrupts
    ]


def _drive(agent, config, policy: ApprovePolicy, max_rounds: int = 5):
    agent.invoke({"messages": [{"role": "user", "content": "go"}]}, config)
    approved_tools: list[str] = []
    for _ in range(max_rounds):
        pending = _pending(agent, config)
        if not pending:
            return approved_tools, None
        decision = decide(pending, policy)
        if not decision.approve:
            return approved_tools, decision
        approved_tools.extend(decision.tools)
        agent.invoke(Command(resume=decision.resume), config)
    raise AssertionError("did not finish")


@pytest.fixture(autouse=True)
def _reset():
    calls.clear()


@pytest.mark.parametrize("mode", ["batched", "per_call"])
def test_real_hitl_interrupt_classified_and_resumed(mode):
    agent = _agent(mode)
    config = {"configurable": {"thread_id": f"t-{mode}"}}
    agent.invoke({"messages": [{"role": "user", "content": "go"}]}, config)
    pending = _pending(agent, config)
    assert pending
    assert all(classify(i) is InterruptKind.TOOL_APPROVAL for i in pending)


@pytest.mark.parametrize("mode", ["batched", "per_call"])
def test_real_hitl_auto_approve_runs_both_tools(mode):
    agent = _agent(mode)
    config = {"configurable": {"thread_id": f"run-{mode}"}}
    approved, stopped = _drive(agent, config, ApprovePolicy())
    assert stopped is None
    assert sorted(approved) == ["send_ping", "write_note"]
    assert sorted(calls) == ["ping:x", "write:hi"]
    final = agent.get_state(config).values["messages"][-1]
    assert final.content == "all done"


@pytest.mark.parametrize("mode", ["batched", "per_call"])
def test_real_hitl_allowlist_stops_before_any_tool_runs(mode):
    agent = _agent(mode)
    config = {"configurable": {"thread_id": f"deny-{mode}"}}
    _approved, stopped = _drive(
        agent, config, ApprovePolicy(mode="allowlist", tools=["write_note"])
    )
    assert stopped is not None
    assert stopped.stop_reason is StopReason.DISALLOWED_TOOL
    assert "send_ping" in stopped.tools
    assert calls == []


def test_real_mcp_auth_payload_stops():
    value = _mcp_auth_interrupt_payload(
        NeedsAuthorization("jira", "https://agent/mcp/jira/connect")
    )
    interrupt = {"id": "a" * 32, "value": value}
    assert classify(interrupt) is InterruptKind.MCP_AUTH
    decision = decide([interrupt], ApprovePolicy())
    assert decision.stop_reason is StopReason.MCP_AUTH_REQUIRED
    assert "jira" in decision.detail
