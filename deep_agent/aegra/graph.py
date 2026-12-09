"""Graph factory for Aegra deployment.

This module exports an **async graph factory** that Aegra invokes
**per-request**.  The factory extracts the calling user's SSO token
from the ``ServerRuntime`` and passes it to MCP servers, so tool
calls are authenticated end-to-end with the user's own credentials.

``aegra.json`` references this as::

    "graphs": {"agent": "./deep_agent/aegra/graph.py:agent"}

Aegra detects the ``ServerRuntime`` parameter and classifies
``agent`` as a 1-param runtime factory.  On each request:

1. The auth handler validates the JWT and stores ``access_token``
   and ``refresh_token`` on the ``User`` model.
2. Aegra builds a ``ServerRuntime(user=user, …)`` and calls
   ``agent(runtime)`` → coroutine → ``await``-ed → compiled graph.
3. The graph is injected with Aegra's Postgres checkpointer/store
   before being used for the run.

For schema-only calls (LangGraph Studio, assistant listing) the
factory is invoked with ``user=None``; MCP tools are skipped and
the graph is built with only built-in tools.

Aegra automatically provides:

- Postgres-backed checkpointer (conversation persistence)
- Thread/run/assistant management API
- SSE streaming endpoint
- Worker architecture with Redis job queue
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from langgraph_sdk.runtime import ServerRuntime

from deep_agent.src.settings import settings
from deep_agent.utils.pylogger import get_python_logger

logger = get_python_logger()

_REPO_ROOT = Path(__file__).resolve().parent.parent

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

os.environ.setdefault("PYTHONPATH", str(_REPO_ROOT))

_startup_done = False  # noqa: E402

_graph_cache: dict[str, Any] = {}
_graph_cache_ts: dict[str, float] = {}
_MAX_GRAPH_CACHE_SIZE = 16

_SAFETY_STOP_INSTRUCTION = """
## Content Safety (Enforced by Framework)

If any tool, subagent, or skill response contains the phrase "blocked due to content safety policy issue":
- **STOP ALL WORK IMMEDIATELY.**
- Do NOT retry the tool or subagent.
- Do NOT rephrase the request and try again.
"""

_CAPABILITY_RESTRICTION_INSTRUCTION = """
## Capability Restrictions (Enforced by Platform)

Your available tools are restricted by a platform-enforced capability manifest.
You ONLY have access to the tools explicitly listed in your tool list.
If a user asks for something that requires a tool you do not have:
- Tell the user clearly: "I don't have access to that capability."
- Do NOT attempt to work around it using MCP resource reads or other tools.
- Do NOT retry or loop trying alternative approaches.
- Suggest the user contact the agent builder to update the tool permissions.
"""


def _append_safety_stop_instruction(system_prompt: str) -> str:
    """Append the framework-level content safety stop instruction to any system prompt.

    Appended unconditionally when Guardian is enabled so every agent built with
    this framework gets the hard-stop rule without requiring users to add it to
    their own PROMPT.md.
    """
    return system_prompt.rstrip() + "\n" + _SAFETY_STOP_INSTRUCTION


def _append_capability_restriction(system_prompt: str) -> str:
    """Append capability restriction instructions when manifest is explicit."""
    return system_prompt.rstrip() + "\n" + _CAPABILITY_RESTRICTION_INSTRUCTION


def _append_memory_instructions(system_prompt: str) -> str:
    """Append platform memory instructions (not from the config volume)."""
    from deep_agent.src.memory.instructions import append_memory_instructions

    return append_memory_instructions(system_prompt)


def invalidate_graph_cache() -> None:
    """Clear the compiled graph cache (e.g. after MCP OAuth connect)."""
    global _graph_cache, _graph_cache_ts  # noqa: PLW0603
    _graph_cache.clear()
    _graph_cache_ts.clear()


def _graph_fingerprint(
    model_name: str,
    system_prompt: str,
    tool_names: list[str],
    hitl_enabled: bool = False,
    hitl_mode: str = "all",
    hitl_exclude: list[str] | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    mcp_names: list[str] | None = None,
    resource_uris: list[str] | None = None,
    location: str | None = None,
    compaction_threshold: float = 0.85,
) -> str:
    """Stable fingerprint for graph cache keying."""
    hitl_flag = (
        f"hitl={int(hitl_enabled)}"
        f",mode={hitl_mode}"
        f",exclude={','.join(sorted(hitl_exclude or []))}"
    )
    model_flag = f"temp={temperature},max_tokens={max_tokens},location={location}"
    mcp_flag = ",".join(sorted(mcp_names or []))
    resources_flag = ",".join(sorted(resource_uris or []))
    raw = (
        f"{model_name}\0{system_prompt}\0{','.join(sorted(tool_names))}"
        f"\0{hitl_flag}\0{model_flag}\0{mcp_flag}\0{resources_flag}"
        f"\0compaction_threshold={compaction_threshold}"
    )
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


async def _ensure_startup() -> None:  # noqa: E402
    """Run startup orchestrator once (lazy, on first request)."""
    global _startup_done  # noqa: PLW0603
    if _startup_done:
        return
    from deep_agent.aegra.startup import run_startup

    await run_startup()
    _startup_done = True


def _resolve_personalization_uid(user: Any, token: str | None) -> str | None:
    """Extract the user ID the BFF uses for memory preferences.

    The BFF sends ``X-User-ID: preferred_username`` while the Aegra auth
    handler sets ``identity`` to the JWT ``sub`` (a UUID). Memory preferences
    are stored under the BFF value, so the graph builder must resolve the same ID.
    """
    if not token:
        return None
    try:
        import base64

        payload_b64 = token.split(".")[1]
        payload_b64 += "=" * (-len(payload_b64) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload_b64))
        return (
            claims.get("preferred_username")
            or claims.get("sub")
            or getattr(user, "identity", None)
        )
    except Exception:
        return None


def _personalization_uid(runtime: Any, user: Any, token: str | None) -> str | None:
    """Resolve memory-prefs user id: JWT (prod), then run metadata, then identity.

    Local Aegra has no JWT. The BFF still puts the session username on the
    run as ``config.metadata.user_id`` (same value as ``X-User-ID``).
    """
    from deep_agent.src.infrastructure.backend import _get_user_id_from_runtime
    from deep_agent.utils.pylogger import _user_id_var

    return (
        _resolve_personalization_uid(user, token)
        or _get_user_id_from_runtime(runtime)
        or _user_id_var.get()
        or (getattr(user, "identity", None) if user else None)
    )


def _rule_lookup_ids(
    user_identity: str | None, personalization_uid: str | None
) -> list[str]:
    """Same owner key Settings uses: BFF username / X-User-ID, not JWT sub."""
    uid = personalization_uid or user_identity
    return [uid] if uid else []


async def _active_rule_contents(user_ids: list[str]) -> list[str]:
    """Active rule texts for any of *user_ids*, de-duplicated by content."""
    if not user_ids:
        return []
    from deep_agent.src.cache.personalization_cache import get_rules, set_rules
    from deep_agent.src.personalization.repository import PersonalizationRepository
    from deep_agent.src.settings import settings as app_settings

    contents: list[str] = []
    seen: set[str] = set()
    repo: PersonalizationRepository | None = None
    for uid in user_ids:
        cached = await get_rules(uid)
        if cached is not None:
            batch = [r["content"] for r in cached if r.get("content")]
        else:
            if repo is None:
                repo = PersonalizationRepository(app_settings.database_uri)
            rules = await repo.list_rules(uid, active_only=True)
            batch = [r.content for r in rules]
            await set_rules(uid, [{"content": r.content} for r in rules])
        for text in batch:
            if text not in seen:
                seen.add(text)
                contents.append(text)
    return contents


def _exclude_resource_read_from_eviction() -> None:
    """Ensure ``mcp_read_resource`` is on the FilesystemMiddleware eviction skip list.

    The host tool already paginates and char-truncates its output, so
    FilesystemMiddleware eviction is redundant. Adding to the skip list
    prevents a double cap if deepagents ever lowers ``tool_token_limit_before_evict``.
    """
    from deepagents.middleware import filesystem as _fs

    from deep_agent.aegra.mcp_resource_tools import READ_TOOL

    if READ_TOOL not in _fs.TOOLS_EXCLUDED_FROM_EVICTION:
        _fs.TOOLS_EXCLUDED_FROM_EVICTION = (
            *_fs.TOOLS_EXCLUDED_FROM_EVICTION,
            READ_TOOL,
        )


def _user_credentials(user: Any) -> tuple[str | None, str | None, str | None]:
    """Return ``(sso_token, refresh_token, identity)`` from the runtime user."""
    sso_token = getattr(user, "access_token", None) if user else None
    refresh_token = getattr(user, "refresh_token", None) if user else None
    user_identity = getattr(user, "identity", None) if user else None
    return sso_token, refresh_token, user_identity


async def _refresh_user_tokens(
    sso_token: str | None, refresh_token: str | None, user_identity: str | None
) -> tuple[str | None, str | None]:
    """Refresh the SSO token and pick up a rotated refresh token from the cache."""
    if not sso_token:
        return sso_token, refresh_token
    from deep_agent.aegra.mcp import refresh_access_token

    sso_token = await refresh_access_token(
        sso_token, refresh_token, user_id=user_identity
    )
    from deep_agent.aegra.mcp import _user_token_cache

    cached = _user_token_cache.get(user_identity) if user_identity else None
    if cached:
        refresh_token = cached[1]
    return sso_token, refresh_token


def _set_request_user_info(
    user: Any, personalization_uid: str | None, user_identity: str | None
) -> None:
    """Publish the caller's id / display name / email to the middleware context."""
    from deep_agent.src.infrastructure.middleware import set_user_info

    _user_display_name = getattr(user, "display_name", None) if user else None
    _user_email = getattr(user, "email", None) if user else None
    set_user_info(
        user_id=personalization_uid or user_identity,
        display_name=_user_display_name,
        email=_user_email,
    )


async def _inject_personalization_rules(
    system_prompt: str, user_identity: str | None, personalization_uid: str | None
) -> str:
    """Return *system_prompt* with the user's active personalization rules."""
    if not user_identity and not personalization_uid:
        logger.info("No user identity — skipping personalization rules")
        return system_prompt
    try:
        from deep_agent.src.personalization.injector import inject_rules

        rule_contents = await _active_rule_contents(
            _rule_lookup_ids(user_identity, personalization_uid)
        )
        system_prompt = inject_rules(system_prompt, rule_contents)
        if rule_contents:
            logger.debug(
                "Personalization: injected %d rule(s) for user",
                len(rule_contents),
            )
        else:
            logger.debug("Personalization: no active rules found")
    except Exception:
        logger.warning(
            "Personalization unavailable, continuing without rules",
            exc_info=True,
        )
    return system_prompt


def _build_orchestrator_model(
    agent_config: Any, orch_model_raw: Any, agent_name: str, sso_token: str | None
) -> tuple[str, Any, Any, Any, Any]:
    """Return ``(model_name, model, temperature, max_tokens, location)``."""
    # Parse orchestrator model to support provider
    from deep_agent.src.agent.config.model import parse_model_config
    from deep_agent.src.cache.model_cache import get_or_create_model_from_spec

    orch_spec = parse_model_config(orch_model_raw)
    model_name = orch_spec.name  # For logging and cache key

    model_params = agent_config.get_model_params(orch_spec.name, orch_spec.provider)
    orch_temperature = model_params.get("temperature", 0.0)
    orch_max_tokens = model_params.get("max_tokens") or None
    orch_location = model_params.get("location")

    logger.info(
        "Building agent '%s' (model=%s, provider=%s, temp=%s, max_tokens=%s, mcp_auth=%s)",
        agent_name,
        orch_spec.name,
        orch_spec.provider.value,
        orch_temperature,
        orch_max_tokens or "default",
        bool(sso_token),
    )

    model = get_or_create_model_from_spec(
        orch_spec,
        temperature=float(orch_temperature),
        max_output_tokens=int(orch_max_tokens) if orch_max_tokens else None,
        location=orch_location,
    )
    return model_name, model, orch_temperature, orch_max_tokens, orch_location


def _resolve_agent_tools(
    tool_names: Any,
    mcp_tools: list[Any],
    mcp_server_names: list[str],
    agent_name: str,
    orchestrator_cfg: dict[str, Any],
) -> tuple[list[Any], Any, list[Any]]:
    """Apply the capability manifest; return ``(tools, manifest, resource_tools)``."""
    from deep_agent.aegra.mcp_resource_tools import get_mcp_resource_tools
    from deep_agent.aegra.mcp_tool_auth import wrap_mcp_tools_for_auth
    from deep_agent.src.capability import (
        enforce_capability,
        resolve_capability_manifest,
    )

    all_available_tools = list(mcp_tools)

    tools, capability_manifest = resolve_capability_manifest(
        tool_names, all_available_tools, mcp_server_names, agent_name=agent_name
    )

    resource_tools = wrap_mcp_tools_for_auth(
        get_mcp_resource_tools(
            server_names=mcp_server_names or None,
            allowed_uris=orchestrator_cfg.get("resources") or None,
        )
    )

    from deep_agent.src.capability.manifest import EXPLICIT as _EXPLICIT

    if resource_tools and capability_manifest.source != _EXPLICIT:
        # Resource-read tools enforce their own URI allowlist internally
        # (via `allowed_uris` above); authorize the tool family itself here.
        # When the manifest is EXPLICIT the builder opted into a specific
        # tool set — resource tools are excluded to prevent the LLM from
        # using them as a workaround for blocked MCP server tools.
        capability_manifest = capability_manifest.merged_with(
            t.name for t in resource_tools
        )
        tools.extend(resource_tools)

    tools = enforce_capability(tools, capability_manifest)
    return tools, capability_manifest, resource_tools


async def _user_memory_enabled(personalization_uid: str | None) -> bool:
    """Global MEMORY_ENABLED, overridden by the user's stored preference."""
    user_memory_enabled = settings.MEMORY_ENABLED
    if not (settings.MEMORY_ENABLED and personalization_uid):
        return user_memory_enabled
    try:
        from deep_agent.src.personalization.repository import (
            PersonalizationRepository,
        )
        from deep_agent.src.settings import settings as app_settings

        pref_repo = PersonalizationRepository(app_settings.database_uri)
        user_prefs = await pref_repo.get_preferences(personalization_uid)
        user_memory_enabled = user_prefs.memory_enabled
        if not user_memory_enabled:
            logger.info(
                "Memory disabled by user preference for %s", personalization_uid
            )
    except Exception:
        logger.debug(
            "Could not load user preferences, using global setting", exc_info=True
        )
    return user_memory_enabled


def _hitl_fingerprint_kwargs(hitl: Any) -> dict[str, Any]:
    """HITL keyword args for :func:`_graph_fingerprint`."""
    if not hitl:
        return {"hitl_enabled": False, "hitl_mode": "", "hitl_exclude": []}
    return {
        "hitl_enabled": hitl.enabled,
        "hitl_mode": hitl.mode,
        "hitl_exclude": hitl.exclude,
    }


def _get_cached_graph(agent_config: Any, cache_key: str) -> Any | None:
    """Return a fresh cached graph for *cache_key*, else ``None``."""
    now = time.time()
    graph_ttl = float(agent_config.get_cache_config().graph.ttl)
    cached = _graph_cache.get(cache_key)
    if cached is not None and (now - _graph_cache_ts.get(cache_key, 0)) < graph_ttl:
        age = now - _graph_cache_ts[cache_key]
        logger.warning("Graph cache HIT (age=%.1fs) — skipping rebuild", age)
        return cached
    return None


def _skills_param(skill_paths: list[str], resolved_mw: Any) -> Any:
    """Virtual skill paths when skills are enabled, else ``None``."""
    if skill_paths and resolved_mw.skills_enabled:
        from deep_agent.src.agent.config.resolver import to_virtual_skill_paths

        return to_virtual_skill_paths(skill_paths)
    return None


def _add_permissions(
    create_kwargs: dict[str, Any], create_sig: Any, agent_config: Any
) -> None:
    """Add filesystem ``permissions`` when ``create_deep_agent`` supports them."""
    if "permissions" not in create_sig.parameters:
        return
    try:
        from deep_agent.src.infrastructure.permissions import build_permissions

        permissions = build_permissions(agent_config.get_filesystem_config())
        if permissions:
            create_kwargs["permissions"] = permissions
    except (ImportError, TypeError):
        pass


def _add_interrupt_on(
    create_kwargs: dict[str, Any], create_sig: Any, hitl: Any, tools: list[Any]
) -> None:
    """Add HITL ``interrupt_on`` when enabled and supported."""
    if not (hitl and hitl.enabled and "interrupt_on" in create_sig.parameters):
        return
    try:
        from deep_agent.src.agent.config.hitl import build_interrupt_on

        interrupt_on = build_interrupt_on(hitl, tools)
        if interrupt_on:
            create_kwargs["interrupt_on"] = interrupt_on
        else:
            logger.warning(
                "HITL is enabled but interrupt_on is empty — "
                "no tool calls will be interrupted (all tools may be excluded)"
            )
    except ImportError:
        logger.warning(
            "HITL is enabled but hitl module not available — "
            "upgrade deepagents to activate human-in-the-loop approval"
        )


def _wrap_compiled_graph(compiled: Any, guardian_active: bool) -> Any:
    """Wrap the graph with PII and Guardian safety runnables as configured."""
    from deep_agent.src.pii import get_scrubber

    if get_scrubber() is not None:
        from deep_agent.src.pii.runnable import PIIAwareRunnable

        compiled = PIIAwareRunnable(compiled)
        logger.info("graph_pii_enabled: wrapped with PIIAwareRunnable")

    if guardian_active:
        from deep_agent.aegra.safety import SafetyAwareRunnable

        compiled = SafetyAwareRunnable(compiled, outermost=True)
        logger.info(
            "graph_guardian_enabled: wrapped with SafetyAwareRunnable and GuardianToolProxy"
        )
    return compiled


def _attach_lifecycle(
    compiled: Any,
    runtime: Any,
    *,
    model_name: str,
    cache_key: str,
    user_identity: str | None,
    refresh_token: str | None,
    mcp_server_names: list[str],
    orchestrator_cfg: dict[str, Any],
) -> None:
    """Hook lifecycle register/deregister attributes onto *compiled*."""
    try:
        from deep_agent.src.settings import settings as app_settings

        if app_settings.LIFECYCLE_PERSISTENCE_ENABLED:
            from deep_agent.aegra.lifecycle import build_execution_context

            user_id_val = str(user_identity) if user_identity else ""
            assistant_id_val = getattr(runtime, "assistant_id", None) or ""

            _exec_ctx = build_execution_context(
                model_name=model_name,
                config_hash=cache_key,
                assistant_id=assistant_id_val,
                user_id=user_id_val,
                refresh_token=refresh_token,
                mcp_server_names=mcp_server_names,
                orchestrator_config=orchestrator_cfg,
            )

            setattr(compiled, "_lifecycle_enabled", True)
            setattr(compiled, "_lifecycle_config_hash", cache_key)
            setattr(compiled, "_lifecycle_user_id", user_id_val)
            setattr(compiled, "_lifecycle_assistant_id", assistant_id_val)
            setattr(compiled, "_lifecycle_exec_ctx", _exec_ctx)

            logger.debug("Lifecycle persistence enabled")
    except ImportError:
        pass


def _store_graph(cache_key: str, compiled: Any) -> None:
    """Cache *compiled* under *cache_key*, evicting the oldest entry if full."""
    _graph_cache[cache_key] = compiled
    _graph_cache_ts[cache_key] = time.time()

    if len(_graph_cache) > _MAX_GRAPH_CACHE_SIZE:
        oldest_key = min(_graph_cache_ts, key=_graph_cache_ts.get)  # type: ignore[arg-type]
        _graph_cache.pop(oldest_key, None)
        _graph_cache_ts.pop(oldest_key, None)


async def agent(runtime: ServerRuntime) -> Any:
    """Async graph factory — invoked per-request by Aegra.

    Extracts the user's SSO token from the runtime and forwards it
    to MCP servers so external tool calls carry the user's identity.

    When ``runtime.user`` is ``None`` (schema-extraction calls), MCP
    tools are skipped and the graph is built with built-in tools only.

    Args:
        runtime: Aegra ``ServerRuntime`` containing the authenticated
            ``User`` with ``access_token`` / ``refresh_token`` extras.

    Returns:
        A compiled deep-agent graph (``CompiledStateGraph``).
    """
    await _ensure_startup()
    _exclude_resource_read_from_eviction()

    from deepagents import create_deep_agent

    from deep_agent.aegra.mcp import (
        get_mcp_tools,
        set_mcp_auth_context,
    )
    from deep_agent.aegra.mcp_tool_auth import wrap_mcp_tools_for_auth
    from deep_agent.src.agent.config import agent_config
    from deep_agent.src.infrastructure.async_tasks import build_async_middleware
    from deep_agent.src.infrastructure.backend import get_configured_backend
    from deep_agent.src.infrastructure.providers import (
        register_profiles_from_config,
    )
    from deep_agent.src.infrastructure.subagents import load_subagents

    user = getattr(runtime, "user", None)
    sso_token, refresh_token, user_identity = _user_credentials(user)
    sso_token, refresh_token = await _refresh_user_tokens(
        sso_token, refresh_token, user_identity
    )

    set_mcp_auth_context(sso_token, refresh_token, user_identity)
    orchestrator_cfg = agent_config.get_orchestrator_config()
    agent_name = orchestrator_cfg.get("name", "orchestrator")
    orch_model_raw = orchestrator_cfg.get("model", "gemini-3.1-pro-preview")
    system_prompt = orchestrator_cfg.get("body", "")
    skill_paths = orchestrator_cfg.get("skill_paths", [])
    tool_names = orchestrator_cfg.get("tools")
    mcp_server_names = orchestrator_cfg.get("mcps", [])

    # Resolve the personalization user ID to match what the BFF proxy
    # sends as X-User-ID (preferred_username from JWT, not sub UUID).
    # Local has no JWT — use run metadata / request context instead.
    personalization_uid = _personalization_uid(runtime, user, sso_token)

    _set_request_user_info(user, personalization_uid, user_identity)

    system_prompt = await _inject_personalization_rules(
        system_prompt, user_identity, personalization_uid
    )

    model_name, model, orch_temperature, orch_max_tokens, orch_location = (
        _build_orchestrator_model(agent_config, orch_model_raw, agent_name, sso_token)
    )

    providers_config = agent_config.get_providers_config()
    register_profiles_from_config(providers_config)

    mcp_tools = await get_mcp_tools(
        sso_token=sso_token,
        server_names=mcp_server_names or None,
        user_id=user_identity,
    )
    mcp_tools = wrap_mcp_tools_for_auth(mcp_tools)

    tools, capability_manifest, resource_tools = _resolve_agent_tools(
        tool_names, mcp_tools, mcp_server_names, agent_name, orchestrator_cfg
    )

    from deep_agent.src.capability.manifest import EXPLICIT as _EXPLICIT

    # When an explicit tools: list restricts capabilities, inject a system
    # instruction so the LLM knows not to loop through MCP resources as a
    # workaround for unavailable tools.
    if capability_manifest.source == _EXPLICIT:
        system_prompt = _append_capability_restriction(system_prompt)

    from deep_agent.src.infrastructure.middleware import (
        build_middleware_list,
        resolve_memory_param,
    )

    middleware_overrides = orchestrator_cfg.get("middleware")
    resolved_mw = agent_config.resolve_agent_middleware(
        model_name, middleware_overrides
    )

    user_memory_enabled = await _user_memory_enabled(personalization_uid)

    if user_memory_enabled:
        system_prompt = _append_memory_instructions(system_prompt)

    hitl = getattr(resolved_mw, "human_approval", None)

    cache_key = _graph_fingerprint(
        model_name,
        system_prompt,
        [t.name for t in tools],
        **_hitl_fingerprint_kwargs(hitl),
        temperature=float(orch_temperature),
        max_tokens=int(orch_max_tokens) if orch_max_tokens else None,
        mcp_names=mcp_server_names or None,
        resource_uris=orchestrator_cfg.get("resources") or None,
        location=orch_location,
        compaction_threshold=resolved_mw.compaction_threshold,
    )
    cached = _get_cached_graph(agent_config, cache_key)
    if cached is not None:
        return cached

    logger.warning("Graph cache MISS — full rebuild")

    subagents = load_subagents(tools=mcp_tools)
    backend = get_configured_backend()

    middleware = build_middleware_list(
        resolved_mw,
        model=model,
        backend=backend,
        mcp_tool_names=frozenset(t.name for t in mcp_tools)
        | frozenset(t.name for t in resource_tools),
    )
    memory = resolve_memory_param(resolved_mw) if user_memory_enabled else None

    skills_param = _skills_param(skill_paths, resolved_mw)

    async_mw = build_async_middleware(subagents, providers_config.async_tasks)
    if async_mw is not None:
        middleware.append(async_mw)

    from deep_agent.src.settings import settings as app_settings

    guardrail_cfg = agent_config.get_guardrails_config()
    guardian_active = guardrail_cfg.enabled and bool(app_settings.GUARDIAN_API_BASE)

    if guardian_active:
        from deep_agent.src.guardrails.tool_proxy import wrap_tools

        tools = wrap_tools(tools)
        system_prompt = _append_safety_stop_instruction(system_prompt)

    # After the guardian wrap: that wrapper catches every exception, and the
    # question pause is raised as an exception.
    from deep_agent.src.agent.clarify import attach_clarify

    tools = attach_clarify(tools)

    create_kwargs: dict[str, Any] = {
        "name": agent_name,
        "model": model,
        "system_prompt": system_prompt,
        "skills": skills_param,
        "tools": tools,
        "subagents": subagents,
        "backend": backend,
        "middleware": middleware,
        "memory": memory,
    }

    import inspect

    create_sig = inspect.signature(create_deep_agent)
    _add_permissions(create_kwargs, create_sig, agent_config)
    _add_interrupt_on(create_kwargs, create_sig, hitl, tools)

    _inner_graph = create_deep_agent(**create_kwargs)

    compiled = _wrap_compiled_graph(_inner_graph, guardian_active)

    # ── Lifecycle persistence: hook register/deregister around invocation ──
    _attach_lifecycle(
        compiled,
        runtime,
        model_name=model_name,
        cache_key=cache_key,
        user_identity=user_identity,
        refresh_token=refresh_token,
        mcp_server_names=mcp_server_names,
        orchestrator_cfg=orchestrator_cfg,
    )

    _store_graph(cache_key, compiled)

    tool_count = len(tools)
    sub_count = len(subagents) if subagents else 0
    logger.info(
        "Agent ready: %d tool(s), %d subagent(s), %d middleware, mcp_auth=%s",
        tool_count,
        sub_count,
        len(middleware),
        bool(sso_token),
    )

    return compiled
