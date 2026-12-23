"""Exercise real MCP adapters, task delegation and checkpoints without a live LLM."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from cryptography.fernet import Fernet
from deepagents import GeneralPurposeSubagentProfile, HarnessProfile, create_deep_agent
from fastapi import HTTPException
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import ToolException
from langchain_mcp_adapters.tools import convert_mcp_tool_to_langchain_tool
from langgraph.checkpoint.memory import InMemorySaver
from mcp import types

from deep_agent.aegra import mcp, mcp_host, mcp_routes
from deep_agent.aegra.graph import _graph_fingerprint
from deep_agent.aegra.lineage import (
    LineageHistoryMiddleware,
    LineageMiddleware,
    allows_lineage_call,
    has_lineage_tools,
    with_general_purpose_lineage,
)
from deep_agent.aegra.mcp_apps import (
    McpAppCallToolResultInterceptor,
    capture_call_tool_result_for_app,
    prepare_tools_for_model,
)
from deep_agent.aegra.mcp_crypto import reset_mcp_crypto_cache
from deep_agent.aegra.mcp_tool_auth import wrap_mcp_tools_for_auth
from deep_agent.aegra.serialization import deserialize_message, serialize_message
from deep_agent.src.agent.config import agent_config
from deep_agent.src.agent.config.middleware import ProfileConfig
from deep_agent.src.audit import middleware as audit
from deep_agent.src.audit.emitter import _scrub_details
from deep_agent.src.capability import enforce_capability, resolve_capability_manifest
from deep_agent.src.infrastructure.middleware import build_tool_access_middleware
from deep_agent.src.settings import settings

SERVER = "test-catalog"
TOOL = "traverse_lineage_tool"
PREFIX = "catalog"
MODEL_TOOL = f"{PREFIX}_{TOOL}"
ARGS = {"guids": ["root"], "direction": "DOWNSTREAM"}
GRAPH = {
    "direction": "DOWNSTREAM",
    "roots": ["root"],
    "nodes": [{"guid": "root", "name": "Orders"}],
    "edges": [],
}
ATLAN_GRAPH = {
    "direction": "DOWNSTREAM",
    "base_entity_guid": "root",
    "error": None,
    "guid_entity_map": {
        "root": {
            "guid": "root",
            "typeName": "Table",
            "displayText": "Orders",
            "attributes": {
                "name": "Orders",
                "schemaName": "Sales",
                "databaseName": "Commerce",
            },
        },
        "report": {
            "guid": "report",
            "typeName": "View",
            "displayText": "Report",
            "attributes": {
                "name": "Report",
                "schemaName": "Analytics",
                "databaseName": "Commerce",
            },
        },
    },
    "relations": [
        {
            "from_entity_id": "root",
            "to_entity_id": "report",
            "via_process_guids": ["aggregate"],
        }
    ],
    "process_map": {
        "aggregate": {
            "guid": "aggregate",
            "typeName": "Process",
            "attributes": {"name": "Aggregate orders"},
        }
    },
    "has_more": False,
    "size": 1,
}


@pytest.fixture
def config(monkeypatch):
    reset_mcp_crypto_cache()
    monkeypatch.setenv("MCP_TOKEN_ENCRYPTION_KEY", Fernet.generate_key().decode())
    monkeypatch.setattr(settings, "OPA_ENABLED", False)
    monkeypatch.setattr(settings, "GUARDIAN_API_BASE", None)
    user = mcp._current_user_id.set("alice")
    server = {"enabled": True, "tool_prefix": PREFIX, "url": "https://example.test"}
    parent = {"mcps": [SERVER], "middleware": {"human_approval": False}}
    child = {"tools": [MODEL_TOOL]}
    monkeypatch.setattr(agent_config, "get_mcp_servers", lambda: {SERVER: server})
    monkeypatch.setattr(agent_config, "get_orchestrator_config", lambda: parent)
    monkeypatch.setattr(
        agent_config, "get_all_subagent_configs", lambda: {"analyst": child}
    )
    try:
        yield SimpleNamespace(parent=parent, child=child, server=server)
    finally:
        mcp._current_user_id.reset(user)
        reset_mcp_crypto_cache()


class ScriptedModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        assert "lineageScope" not in str(messages)
        assert "mcp_apps" not in str(messages)
        return super()._generate(messages, *args, **kwargs)


def _call(name=MODEL_TOOL, arguments=ARGS, call_id="lookup"):
    return {"name": name, "args": arguments, "id": call_id, "type": "tool_call"}


def _model(*calls):
    return ScriptedModel(
        responses=[
            AIMessage(content="", tool_calls=list(calls)),
            AIMessage(content="done"),
        ]
    )


def _tool(
    *,
    name=TOOL,
    widget=False,
    error=False,
    graph=GRAPH,
    visibility=None,
    discovery=False,
):
    ui = {"resourceUri": "ui://catalog/graph.html"} if widget else {}
    if visibility is not None:
        ui["visibility"] = visibility
    definition = types.Tool(
        name=name,
        description="Read the graph",
        inputSchema={"type": "object"},
        _meta={"ui": ui},
    )
    result = types.CallToolResult(
        content=[types.TextContent(type="text", text="tool output")],
        structuredContent=graph,
        _meta={"private": "widget-only"},
        isError=error,
    )
    session = SimpleNamespace(call_tool=AsyncMock(return_value=result))
    lc = convert_mcp_tool_to_langchain_tool(
        session,
        definition,
        server_name=PREFIX,
        tool_name_prefix=True,
        tool_interceptors=[McpAppCallToolResultInterceptor()],
    )
    tools = prepare_tools_for_model([lc], SERVER, tool_prefix=PREFIX)
    tools = wrap_mcp_tools_for_auth(tools)
    if discovery:
        return tools[0]
    authorized, manifest = resolve_capability_manifest([lc.name], tools, [SERVER])
    return enforce_capability(authorized, manifest)[0]


async def _direct(*, arguments=ARGS, **options):
    tool = _tool(**options)
    assert has_lineage_tools([tool])
    graph = create_deep_agent(
        model=_model(_call(arguments=arguments)),
        tools=[tool],
        middleware=[LineageMiddleware()],
    )
    state = await graph.ainvoke({"messages": [("user", "show lineage")]})
    return next(m for m in state["messages"] if isinstance(m, ToolMessage))


def test_graph_cache_keys_child_only_discovery(config):
    def fingerprint(*tools):
        return _graph_fingerprint("model", "prompt", [], mcp_tools=list(tools))

    placeholder = SimpleNamespace(name="connect_catalog")
    tool = _tool(discovery=True)
    widget = _tool(widget=True, discovery=True)
    assert fingerprint(placeholder) != fingerprint(tool)
    assert fingerprint(tool) != fingerprint(widget)
    assert fingerprint(widget) != fingerprint(
        _tool(widget=True, visibility=["model"], discovery=True)
    )
    assert fingerprint(placeholder, widget) == fingerprint(widget, placeholder)


@pytest.mark.parametrize("widget", [True, False])
@pytest.mark.parametrize("graph", [GRAPH, ATLAN_GRAPH])
async def test_direct_and_serialized_lineage(config, widget, graph):
    message = await _direct(widget=widget, graph=graph)
    restored = deserialize_message(serialize_message(message))
    assert message.artifact == restored.artifact
    view = message.artifact["mcp_app" if widget else "lineage"]
    assert view["toolCallId"] == "lookup"
    assert view["toolName"] == TOOL
    assert view["server"] == SERVER
    assert view["arguments"] == ARGS
    assert view["result"]["structuredContent"] == graph
    assert allows_lineage_call(view["lineageScope"], "alice", SERVER, TOOL)
    assert _scrub_details(view)["lineageScope"] == "[REDACTED]"
    assert "lineageScope" not in str(message.content)
    if widget:
        assert view["resourceUri"] == "ui://catalog/graph.html"
        assert view["result"]["_meta"] == {"private": "widget-only"}
    else:
        assert "resourceUri" not in view
        assert "_meta" not in view["result"]


@pytest.mark.parametrize("delegated", [False, True])
async def test_history_after_catalog_disconnect(config, delegated):
    message = await _direct(widget=True)
    call = _call()
    if delegated:
        call = _call(
            "task", {"subagent_type": "analyst", "description": "read"}, "task-1"
        )
        message = ToolMessage(
            content="done",
            tool_call_id=call["id"],
            artifact={"mcp_apps": [message.artifact["mcp_app"]]},
        )
    saved = deserialize_message(serialize_message(message))
    assert "lineageScope" in str(saved)
    graph = create_deep_agent(
        model=ScriptedModel(responses=[AIMessage(content="continued")]),
        tools=[],
        middleware=[LineageHistoryMiddleware()],
    )
    # ScriptedModel rejects host-only scopes and delegated views in its inputs.
    state = await graph.ainvoke(
        {
            "messages": [
                ("user", "show"),
                AIMessage(content="", tool_calls=[call]),
                saved,
                AIMessage(content="done"),
                ("user", "continue"),
            ]
        }
    )
    assert state["messages"][-1].content == "continued"
    assert "lineageScope" in str(state["messages"][2])


async def test_ordinary_history_passes_through_unchanged():
    request = SimpleNamespace(
        messages=[
            ToolMessage(
                content="result",
                tool_call_id="other",
                artifact={
                    "lineage": "ordinary metadata",
                    "mcp_app": {"toolName": "search"},
                },
            )
        ]
    )
    handler = AsyncMock()
    await LineageHistoryMiddleware().awrap_model_call(request, handler)
    assert handler.await_args.args[0] is request


async def test_legacy_view_metadata_is_removed_only_for_inference(config):
    message = await _direct(widget=True)
    app = message.artifact["mcp_app"]
    message = message.model_copy(
        update={
            "artifact": None,
            "response_metadata": {"mcpApp": app, "status": "ok"},
            "additional_kwargs": {"other": "kept"},
        }
    )
    request = SimpleNamespace(messages=[message], override=SimpleNamespace)
    handler = AsyncMock()
    await LineageHistoryMiddleware().awrap_model_call(request, handler)
    [clean] = handler.await_args.args[0].messages
    assert clean.response_metadata == {"status": "ok"}
    assert clean.additional_kwargs == message.additional_kwargs
    assert message.response_metadata["mcpApp"] == app


@pytest.mark.parametrize("name", [MODEL_TOOL, "catalog_traverse_lineage"])
async def test_legacy_prefixed_widget_is_filtered_only_on_replay(config, name):
    message = await _direct(widget=True)
    view = {**message.artifact["mcp_app"], "toolName": name}
    saved = message.model_copy(update={"artifact": {"mcp_app": view}})
    request = SimpleNamespace(messages=[saved], override=SimpleNamespace)
    handler = AsyncMock()
    await LineageHistoryMiddleware().awrap_model_call(request, handler)
    assert handler.await_args.args[0].messages[0].artifact is None
    assert not allows_lineage_call(view["lineageScope"], "alice", SERVER, name)
    child = LineageMiddleware(subagent="analyst")
    assert child.after_agent({"messages": [saved]}, None) is None


async def test_atlan_graph_preserves_multiple_roots(config):
    roots = ["root", "report"]
    graph = {**ATLAN_GRAPH, "base_entity_guid": roots}
    message = await _direct(graph=graph, arguments={**ARGS, "guids": roots})
    view = message.artifact["lineage"]
    assert view["arguments"]["guids"] == roots
    assert view["result"]["structuredContent"] == graph


@pytest.mark.parametrize(
    "invalid",
    [
        {"error": "No access"},
        {"guid_entity_map": []},
        {"base_entity_guid": "missing"},
        {"base_entity_guid": []},
        {"base_entity_guid": ["root", "missing"]},
        {"base_entity_guid": ["root", ["report"]]},
        {"relations": [{"from_entity_id": "root", "to_entity_id": "absent"}]},
    ],
)
async def test_unusable_atlan_graph_keeps_normal_tool_response(config, invalid):
    message = await _direct(graph={**ATLAN_GRAPH, **invalid})
    assert "tool output" in str(message.content)
    assert "lineage" not in message.artifact


@pytest.mark.parametrize("widget", [True, False])
async def test_nested_catalog_error_never_grants_lineage_access(config, widget):
    graph = {"lineage": {**ATLAN_GRAPH, "error": "No access"}}
    message = await _direct(graph=graph, widget=widget)
    assert "lineage" not in message.artifact
    if widget:
        view = message.artifact["mcp_app"]
        assert view["result"]["isError"] is True
        assert view["result"]["structuredContent"] == graph
        assert "lineageScope" not in view


@pytest.mark.parametrize("compiled", [False, True])
async def test_task_bridge_isolates_siblings_and_preserves_history(config, compiled):
    config.parent["tools"] = []
    query = _call("task", {"subagent_type": "analyst", "description": "read"}, "task-1")
    other = _call(
        "task", {"subagent_type": "sibling", "description": "other"}, "task-2"
    )
    nonlineage = _call("catalog_search", {"text": "private"}, "search")
    widget = _call("catalog_traverse_lineage", ARGS, "widget")
    config.child["tools"].append("catalog_traverse_lineage")
    spec = {
        "name": "analyst",
        "model": _model(_call(), widget, nonlineage),
        "system_prompt": "Inspect the requested graph.",
        "tools": [
            _tool(graph=ATLAN_GRAPH),
            _tool(name="traverse_lineage", widget=True),
            _tool(name="search", widget=True),
        ],
        "middleware": [LineageMiddleware(subagent="analyst")],
    }
    if compiled:
        spec = {"name": "analyst", "runnable": create_deep_agent(**spec)}
    sibling = {
        "name": "sibling",
        "description": "Other task",
        "system_prompt": "Search",
        "model": _model(nonlineage),
        "tools": [_tool(name="search", widget=True)],
        "middleware": [LineageMiddleware(subagent="sibling")],
    }
    graph = create_deep_agent(
        model=_model(query, other),
        subagents=[{**spec, "description": "Lineage"}, sibling],
        checkpointer=InMemorySaver(),
        middleware=[LineageMiddleware()],
    )
    cfg = {"configurable": {"thread_id": "chat"}}
    stream = [
        event
        async for event in graph.astream(
            {"messages": [("user", "show lineage")]},
            cfg,
            stream_mode=["messages", "updates"],
        )
    ]
    assert "mcp_apps" in str([data for kind, data in stream if kind == "updates"])
    streamed = [
        data[0]
        for kind, data in stream
        if kind == "messages"
        and isinstance(data[0], ToolMessage)
        and data[0].tool_call_id == "task-1"
    ]
    assert "lineage_views" not in str(stream)
    state = (await graph.aget_state(cfg)).values
    assert "lineage_views" not in state
    messages = {
        msg.tool_call_id: msg
        for msg in state["messages"]
        if isinstance(msg, ToolMessage)
    }
    assert set(messages) == {"task-1", "task-2"}
    assert not messages["task-2"].artifact
    assert messages["task-1"].content == "done"
    views = messages["task-1"].artifact["mcp_apps"]
    assert streamed[0].artifact["mcp_apps"] == views
    restored = deserialize_message(serialize_message(messages["task-1"]))
    assert restored.artifact["mcp_apps"] == views
    assert views[1]["result"]["_meta"] == {"private": "widget-only"}
    assert "_meta" not in views[0]["result"]
    assert [v["toolCallId"] for v in views] == ["lookup", "widget"]
    assert "resourceUri" not in views[0]
    assert views[0]["result"]["structuredContent"] == ATLAN_GRAPH
    assert views[1]["resourceUri"] == "ui://catalog/graph.html"
    assert "search" not in str(views)
    scope = views[0]["lineageScope"]
    assert allows_lineage_call(scope, "alice", SERVER, TOOL)
    config.parent["middleware"]["excluded_tools"] = ["task"]
    assert not allows_lineage_call(scope, "alice", SERVER, TOOL)
    config.parent["middleware"].pop("excluded_tools")
    config.parent.pop("tools")
    config.child["tools"] = []
    assert not allows_lineage_call(scope, "alice", SERVER, TOOL)


async def test_no_view_on_tool_error_or_text_only(config):
    assert not has_lineage_tools([_tool(name="fake_traverse_lineage_tool")])
    failed = await _direct(error=True)
    assert failed.status == "error"
    assert not failed.artifact
    assert not (await _direct(graph=None)).artifact
    unrecognized = await _direct(graph={"results": [{"name": "x"}]})
    assert "lineage" not in unrecognized.artifact


@pytest.mark.parametrize("captured", [False, True])
@pytest.mark.parametrize("failure", [ToolException, NotImplementedError])
async def test_widget_fallback_when_adapter_cannot_return_text(captured, failure):
    async def run(**kwargs):
        if captured:
            capture_call_tool_result_for_app(
                types.CallToolResult(
                    content=[],
                    structuredContent=ATLAN_GRAPH,
                    isError=failure is ToolException,
                )
            )
        raise failure("adapter failure")

    tool = SimpleNamespace(
        name=TOOL,
        coroutine=run,
        metadata={"_meta": {"ui": {"resourceUri": "ui://catalog/graph.html"}}},
    )
    [wrapped] = prepare_tools_for_model([tool], SERVER)
    if not captured and failure is NotImplementedError:
        with pytest.raises(NotImplementedError, match="adapter failure"):
            await wrapped.coroutine(**ARGS)
        return
    content, artifact = await wrapped.coroutine(**ARGS)
    result = artifact["mcp_app"]["result"]
    assert result["isError"] is (failure is ToolException)
    if captured:
        assert result["structuredContent"] == ATLAN_GRAPH
    if failure is ToolException:
        assert content[0]["text"] == "adapter failure"
    else:
        assert "NotImplementedError" in content[0]["text"]


async def test_unintercepted_lineage_cannot_reuse_a_previous_capture():
    result = ("text", {"structured_content": ATLAN_GRAPH})
    tool = SimpleNamespace(name=TOOL, coroutine=AsyncMock(return_value=result))
    [wrapped] = prepare_tools_for_model([tool], SERVER)
    capture_call_tool_result_for_app(
        types.CallToolResult(content=[], structuredContent=GRAPH)
    )
    assert await wrapped.coroutine(**ARGS) == result


@pytest.mark.parametrize("blocked", [False, True])
async def test_generated_helper_inherits_parent_permissions(
    config, blocked, monkeypatch
):
    config.parent["model"] = {
        "name": "catalog-model",
        "provider": "openai-compatibility",
    }
    events = []
    monkeypatch.setattr(audit, "is_audit_enabled", lambda: True)
    monkeypatch.setattr(
        audit, "emit_audit_event", lambda event, **details: events.append(details)
    )
    task = _call(
        "task", {"subagent_type": "general-purpose", "description": "read"}, "delegate"
    )
    model = ScriptedModel(
        responses=[
            AIMessage(content="", tool_calls=[task]),
            AIMessage(content="", tool_calls=[_call()]),
            AIMessage(content="read"),
            AIMessage(content="finished"),
        ]
    )
    tools = [_tool()]
    middleware = [
        LineageMiddleware(),
        audit.AuditMiddleware(mcp_tool_names=frozenset([MODEL_TOOL])),
        build_tool_access_middleware(frozenset([MODEL_TOOL if blocked else "delete"])),
    ]
    args = dict(model=model, tools=tools, middleware=middleware, skills=None)
    explicit = [{"name": "general-purpose"}]
    assert with_general_purpose_lineage(explicit, **args) is explicit
    assert with_general_purpose_lineage(None, **{**args, "tools": []}) is None
    graph = create_deep_agent(
        subagents=with_general_purpose_lineage(None, **args), **args
    )
    result = await graph.ainvoke({"messages": [("user", "read")]})
    message = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert message.tool_call_id == "delegate"
    assert {e["agent"] for e in events if e.get("tool") == MODEL_TOOL} == {
        "general-purpose"
    }
    assert {e["agent"] for e in events if e.get("tool") == "task"} == {"orchestrator"}
    assert {e["agent"] for e in events if "model" in e} == {
        "orchestrator",
        "general-purpose",
    }
    assert "lineageScope" not in str(events)
    if blocked:
        assert not message.artifact
    else:
        view = message.artifact["mcp_apps"][0]
        assert view["result"]["structuredContent"] == GRAPH
        scope = view["lineageScope"]
        assert allows_lineage_call(scope, "alice", SERVER, TOOL)
        policy = agent_config.get_middleware_config()
        monkeypatch.setattr(agent_config, "get_middleware_config", lambda: policy)
        for key in (
            "openai",
            "openai:catalog-model",
            "openai-compatibility:catalog-model",
        ):
            for profile in (
                ProfileConfig(general_purpose_subagent={"enabled": False}),
                ProfileConfig(general_purpose_subagent={"enabled": "false"}),
                ProfileConfig(general_purpose_subagent={"enabled": 0}),
                ProfileConfig(excluded_tools=["task"]),
                ProfileConfig(excluded_tools=[MODEL_TOOL]),
                ProfileConfig(excluded_middleware=["UnsupportedContentMiddleware"]),
            ):
                with monkeypatch.context() as changes:
                    changes.setitem(policy.profiles, key, profile)
                    assert not allows_lineage_call(scope, "alice", SERVER, TOOL)
        assert allows_lineage_call(scope, "alice", SERVER, TOOL)
        config.parent["tools"] = []
        assert not allows_lineage_call(scope, "alice", SERVER, TOOL)


@pytest.mark.parametrize("disabled", [True, False])
def test_incompatible_helper_keeps_stock_graph(config, monkeypatch, disabled):
    import deepagents.graph
    from deepagents.profiles.harness import harness_profiles

    profile = HarnessProfile(
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=not disabled),
        excluded_middleware=frozenset()
        if disabled
        else frozenset({"UnsupportedContentMiddleware"}),
    )
    for module in (harness_profiles, deepagents.graph):
        monkeypatch.setattr(module, "_harness_profile_for_model", lambda *args: profile)
    args = dict(
        model=_model(), tools=[_tool()], middleware=[LineageMiddleware()], skills=None
    )
    subagents = with_general_purpose_lineage(None, **args)
    assert subagents is None
    assert create_deep_agent(subagents=subagents, **args)


async def test_proxy_rechecks_current_user_server_and_permissions(config, monkeypatch):
    message = await _direct()
    scope = message.artifact["lineage"]["lineageScope"]
    session = SimpleNamespace(
        list_tools=AsyncMock(
            return_value=types.ListToolsResult(
                tools=[types.Tool(name=TOOL, inputSchema={"type": "object"})]
            )
        ),
        call_tool=AsyncMock(
            return_value=types.CallToolResult(content=[], structuredContent=GRAPH)
        ),
    )

    @asynccontextmanager
    async def _session(*args, **kwargs):
        yield session

    monkeypatch.setattr(mcp_host, "mcp_session", _session)

    async def _proxy(token=scope, user="alice", server=SERVER, name=TOOL):
        return await mcp_host.call_app_tool(
            server, name, ARGS, user_id=user, sso_token=None, lineage_scope=token
        )

    response = await _proxy()
    assert response["structuredContent"] == GRAPH
    session.call_tool.assert_awaited_once_with(TOOL, ARGS)
    request = SimpleNamespace(
        headers={},
        json=AsyncMock(
            return_value={"name": TOOL, "arguments": ARGS, "lineageScope": scope}
        ),
    )
    monkeypatch.setattr(
        mcp_routes, "_authenticated_user_id", AsyncMock(return_value="alice")
    )
    session.call_tool.reset_mock()
    assert (await mcp_routes.mcp_tools_call(SERVER, request)).status_code == 200
    session.call_tool.assert_awaited_once_with(TOOL, ARGS)
    for kw in [
        {"user": "bob"},
        {"token": None},
        {"token": "invalid"},
        {"server": "other"},
        {"name": "search"},
    ]:
        with pytest.raises(HTTPException) as exc:
            await _proxy(**kw)
        assert exc.value.status_code == 403
    config.parent["middleware"]["human_approval"] = True
    assert not allows_lineage_call(scope, "alice", SERVER, TOOL)
    config.parent["middleware"] = {
        "human_approval": False,
        "excluded_tools": [MODEL_TOOL],
    }
    assert not allows_lineage_call(scope, "alice", SERVER, TOOL)
    config.parent["middleware"]["excluded_tools"] = []
    config.server["auth_mode"] = "api_key"
    assert not allows_lineage_call(scope, "alice", SERVER, TOOL)
    config.server.pop("auth_mode")
    config.server["auth_env_var"] = "CATALOG_TOKEN"
    assert not allows_lineage_call(scope, "alice", SERVER, TOOL)
    config.server.pop("auth_env_var")
    config.server["url"] = "https://new.example.test"
    assert not allows_lineage_call(scope, "alice", SERVER, TOOL)
    session.call_tool.assert_awaited_once()


async def test_view_is_read_only_without_app_visibility_or_key(config, monkeypatch):
    assert (
        "lineageScope" not in (await _direct(visibility=["model"])).artifact["lineage"]
    )
    monkeypatch.delenv("MCP_TOKEN_ENCRYPTION_KEY")
    reset_mcp_crypto_cache()
    assert "lineageScope" not in (await _direct()).artifact["lineage"]


@pytest.mark.parametrize("policy", ["opa", "guardian"])
async def test_stateless_proxy_defers_to_graph_policies(config, monkeypatch, policy):
    scope = (await _direct()).artifact["lineage"]["lineageScope"]
    if policy == "opa":
        monkeypatch.setattr(settings, "OPA_ENABLED", True)
    else:
        monkeypatch.setattr(settings, "GUARDIAN_API_BASE", "https://example.test")
        monkeypatch.setattr(
            agent_config, "get_guardrails_config", lambda: SimpleNamespace(enabled=True)
        )
    assert not allows_lineage_call(scope, "alice", SERVER, TOOL)
    view = (await _direct()).artifact["lineage"]
    assert view["result"]["structuredContent"] == GRAPH
    assert "lineageScope" not in view
