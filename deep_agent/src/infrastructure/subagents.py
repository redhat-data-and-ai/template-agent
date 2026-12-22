"""Subagent loading from configuration files.

This module builds SubAgent instances from the markdown configuration files in
config/subagents/. It reads each subagent's config, resolves their tools
and skills, creates appropriate LLM instances, and returns ready-to-use SubAgent
objects for the orchestrator.

Supports three agent types via the ``type`` field in frontmatter:
    - ``default``: Standard SubAgent (in-process, synchronous delegation)
    - ``compiled``: CompiledSubAgent (pre-compiled graph, reused across requests)
    - ``async``: AsyncSubAgent (remote Agent Protocol server, background tasks)

Functions:
    load_subagents: Build all subagents from config/subagents/*.md
"""

from typing import Any, cast

from deepagents import SubAgent
from deepagents.middleware.subagents import CompiledSubAgent

try:
    from deepagents.middleware.async_subagents import AsyncSubAgent
except ImportError:
    AsyncSubAgent = None

from deep_agent.src.agent.config import agent_config
from deep_agent.src.agent.config.model import (
    ModelSpec,
    infer_provider,
    parse_model_config,
)
from deep_agent.src.agent.config.resolver import to_virtual_skill_paths
from deep_agent.src.cache.model_cache import get_or_create_model_from_spec
from deep_agent.src.exceptions import LLMError, SubAgentError
from deep_agent.src.infrastructure.middleware import (
    _mcp_tool_names_from_tools,
    build_audit_middleware,
    build_current_datetime_middleware,
    build_opa_middleware,
    build_restricted_filesystem_middleware,
    build_tool_access_middleware,
    build_user_identity_middleware,
)
from deep_agent.src.settings import settings
from deep_agent.utils.pylogger import get_python_logger

logger = get_python_logger(log_level=settings.PYTHON_LOG_LEVEL)

VALID_AGENT_TYPES = ("default", "compiled", "async")


def load_subagents(
    tools: list[Any],
) -> list[Any] | None:
    """Build subagents from pre-loaded configurations.

    Reads the ``type`` field from each subagent's frontmatter to determine
    which agent class to construct:
    - ``default`` / missing → SubAgent (standard in-process delegation)
    - ``compiled`` → CompiledSubAgent (pre-compiled graph as Runnable)
    - ``async`` → AsyncSubAgent (remote Agent Protocol server)

    Subagents that don't specify a ``model`` inherit the orchestrator's model.
    Subagents that don't specify ``mcps`` inherit the orchestrator's MCPs
    (which determines tool visibility).

    Args:
        tools: List of available MCP tools.

    Returns:
        List of configured subagent instances, or None if no subagents configured.

    Raises:
        SubAgentError: If a subagent fails to build (missing model, bad config).
    """
    all_subagent_configs: dict[str, dict[str, Any]] = (
        agent_config.get_all_subagent_configs()
    )

    if not all_subagent_configs:
        logger.warning("No subagent configurations found")
        return None

    orchestrator_cfg = agent_config.get_orchestrator_config()

    logger.info(f"Building {len(all_subagent_configs)} subagent(s)")

    subagents_list: list[Any] = []

    for name, agent_cfg in all_subagent_configs.items():
        _inherit_from_orchestrator(agent_cfg, orchestrator_cfg, name)
        try:
            sa = _build_single_subagent(name, agent_cfg, tools)
            subagents_list.append(sa)
        except (ValueError, LLMError) as e:
            raise SubAgentError(f"Failed to build subagent '{name}': {e}") from e
        except Exception as e:
            raise SubAgentError(
                f"Unexpected error building subagent '{name}': {e}"
            ) from e

    logger.info(f"Built {len(subagents_list)} subagent(s) successfully")
    return subagents_list


_DEFAULT_FALLBACK_MODEL = "gemini-3.1-pro-preview"


def _inherit_from_orchestrator(
    agent_cfg: dict[str, Any],
    orchestrator_cfg: dict[str, Any],
    name: str,
) -> None:
    """Fill in missing model/mcps from the parent orchestrator config.

    Mutates *agent_cfg* in place. Model inheritance follows these rules:
    1. If subagent has no model → use orchestrator model (no fallback)
    2. If subagent has model but no fallback → use orchestrator model as fallback
    3. If subagent has model with fallback → keep as-is

    Falls back to _DEFAULT_FALLBACK_MODEL when neither the subagent nor the
    orchestrator specifies a model.
    """
    parent_model = orchestrator_cfg.get("model")
    subagent_model = agent_cfg.get("model")

    if not subagent_model:
        # Case 1: No subagent model → inherit orchestrator model (no fallback)
        if parent_model:
            logger.info(
                "Subagent '%s' inheriting model from orchestrator: %s",
                name,
                parent_model,
            )
            agent_cfg["model"] = parent_model
        else:
            logger.warning(
                "Subagent '%s' has no model and orchestrator has no model — "
                "falling back to default: %s",
                name,
                _DEFAULT_FALLBACK_MODEL,
            )
            agent_cfg["model"] = _DEFAULT_FALLBACK_MODEL
    elif parent_model:
        # Case 2 & 3: Subagent has model → inject orchestrator as fallback if missing
        agent_cfg["model"] = _inject_fallback_if_missing(
            subagent_model, parent_model, name
        )

    if not agent_cfg.get("mcps"):
        parent_mcps = orchestrator_cfg.get("mcps", [])
        if parent_mcps:
            logger.info(
                "Subagent '%s' inheriting %d MCP(s) from orchestrator",
                name,
                len(parent_mcps),
            )
            agent_cfg["mcps"] = list(parent_mcps)

    if "resources" not in agent_cfg:
        parent_resources = orchestrator_cfg.get("resources")
        if parent_resources is not None:
            agent_cfg["resources"] = list(parent_resources)


def _normalize_model_to_dict(
    raw_model: Any,
    strip_fallback: bool = False,
) -> dict[str, Any] | Any:
    """Normalize model config (string or dict) to dict format.

    Args:
        raw_model: Model config in string or dict format.
        strip_fallback: If True, remove fallback key from dict configs.

    Returns:
        Normalized dict with provider and name keys, or original value if invalid type.
    """
    if isinstance(raw_model, str):
        return {
            "provider": infer_provider(raw_model).value,
            "name": raw_model,
        }
    elif isinstance(raw_model, dict):
        result = dict(raw_model)  # Copy to avoid mutation
        if strip_fallback and "fallback" in result:
            del result["fallback"]
        return result
    logger.warning(
        "Invalid model config type: %s, letting parse_model_config handle error",
        type(raw_model).__name__,
    )
    return raw_model


def _inject_fallback_if_missing(
    subagent_model: str | dict[str, Any],
    parent_model: str | dict[str, Any],
    name: str,
) -> str | dict[str, Any]:
    """Inject orchestrator model as fallback if subagent model has no fallback.

    Args:
        subagent_model: Subagent's model config (string or dict).
        parent_model: Orchestrator's model config.
        name: Subagent name (for logging).

    Returns:
        Normalized model config dict with fallback injected if needed,
        or original value if invalid type (will fail in parse_model_config).
    """
    # Normalize subagent model to dict
    model_dict = _normalize_model_to_dict(subagent_model)
    if not isinstance(model_dict, dict):
        return cast("str | dict[str, Any]", model_dict)

    # Case 3: Subagent already has fallback → keep as-is
    if "fallback" in model_dict:
        return model_dict

    # Case 2: Subagent has no fallback → inject orchestrator as fallback
    logger.debug(
        "Subagent '%s' inheriting orchestrator model as fallback: %s",
        name,
        parent_model,
    )

    # Normalize parent model to dict for fallback (strip nested fallback)
    fallback_dict = _normalize_model_to_dict(parent_model, strip_fallback=True)
    if not isinstance(fallback_dict, dict):
        # Invalid parent, skip fallback injection
        return model_dict

    model_dict["fallback"] = fallback_dict
    return model_dict


def _create_primary_model(
    spec: ModelSpec,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
    location: str | None = None,
) -> object:
    """Create only the primary BaseChatModel from a ModelSpec, without fallback wrapper.

    Uses the model cache for efficient reuse. Fallbacks should be handled via
    LangChain's ModelFallbackMiddleware.

    Args:
        spec: Parsed model specification (fallback config ignored).
        temperature: Override from model config file, or None for default.
        max_output_tokens: Override from model config file, or None for default.

    Returns:
        A BaseChatModel instance for the primary model only.
    """
    # Create a spec without fallback for the primary model
    primary_spec = ModelSpec(provider=spec.provider, name=spec.name, fallback=None)

    kwargs: dict[str, Any] = {}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_output_tokens is not None:
        kwargs["max_output_tokens"] = max_output_tokens
    if location is not None:
        kwargs["location"] = location

    return get_or_create_model_from_spec(primary_spec, **kwargs)


def _resolve_subagent_model(agent_cfg: dict[str, Any]) -> object:
    """Parse frontmatter model config and return only the primary BaseChatModel.

    Strips any fallback configuration since deepagents doesn't support RunnableWithFallbacks.
    Fallback handling should be done via LangChain's ModelFallbackMiddleware instead.
    """
    raw_model = agent_cfg.get("model")
    if raw_model is None:
        raise ValueError("missing required 'model' field in frontmatter")

    spec = parse_model_config(raw_model)

    model_params = agent_config.get_model_params(spec.name, spec.provider)
    temp = model_params.get("temperature")
    max_tok = model_params.get("max_tokens")
    loc = model_params.get("location")

    return _create_primary_model(
        spec,
        temperature=float(temp) if temp is not None else None,
        max_output_tokens=int(max_tok) if max_tok is not None else None,
        location=loc,
    )


def _format_model_log(spec: ModelSpec) -> str:
    """Format model spec for log messages."""
    return spec.display_name()


def _build_fallback_middleware(spec: ModelSpec) -> list[Any]:
    """Build ModelFallbackMiddleware with BaseChatModel if spec has fallback configured.

    Creates the fallback model using get_or_create_model_from_spec to preserve custom
    initialization logic (OpenAI-compatible base URLs, Vertex credentials, etc) and
    enable caching.

    Args:
        spec: Parsed model specification.

    Returns:
        List containing ModelFallbackMiddleware if fallback exists, empty list otherwise.
    """
    if spec.fallback is None:
        return []

    try:
        from langchain.agents.middleware import ModelFallbackMiddleware
    except ImportError:
        logger.warning(
            "ModelFallbackMiddleware not available, skipping fallback configuration"
        )
        return []

    # Create fallback model using the model cache
    fallback_model = _create_primary_model(spec.fallback)

    middleware = ModelFallbackMiddleware(fallback_model)
    logger.info(
        "Configured fallback middleware: %s -> %s",
        spec.display_name(),
        spec.fallback.display_name(),
    )
    return [middleware]


def _subagent_middleware(
    name: str,
    resolved_tools: list[Any],
    fallback_mw: list[Any],
    *,
    agent_cfg: dict[str, Any] | None = None,
) -> list[Any] | None:
    """Build the subagent's auth, policy, and model middleware."""
    from deep_agent.aegra.lineage import LineageMiddleware, has_lineage_tools
    from deep_agent.aegra.mcp_tool_auth import build_mcp_auth_resume_middleware

    middleware: list[Any] = []
    if has_lineage_tools(resolved_tools):
        middleware.append(LineageMiddleware(subagent=name))
    agent_cfg = agent_cfg or {}
    auth_resume = build_mcp_auth_resume_middleware(
        agent_cfg.get("mcps", []), agent_cfg.get("tools")
    )
    mcp_tool_names = _mcp_tool_names_from_tools(resolved_tools)
    if auth_resume:
        middleware.append(auth_resume)
        mcp_tool_names |= frozenset(auth_resume.tools_by_name)
    audit_mw = build_audit_middleware(
        mcp_tool_names=mcp_tool_names,
        agent=name,
    )
    if audit_mw is not None:
        middleware.append(audit_mw)
    opa_mw = build_opa_middleware()
    if opa_mw is not None:
        middleware.append(opa_mw)
    identity_mw = build_user_identity_middleware()
    if identity_mw is not None:
        middleware.append(identity_mw)
    datetime_mw = build_current_datetime_middleware()
    if datetime_mw is not None:
        middleware.append(datetime_mw)
    middleware.extend(fallback_mw)
    # excluded_tools is a global policy: a tool denied to the orchestrator must
    # be denied to every subagent too, or delegation becomes a way around it.
    blocked = _globally_blocked_tools()
    from deep_agent.src.infrastructure.backend import get_configured_backend

    fs_mw = build_restricted_filesystem_middleware(get_configured_backend(), blocked)
    if fs_mw is not None:
        middleware.append(fs_mw)
    access_mw = build_tool_access_middleware(blocked)
    if access_mw is not None:
        middleware.append(access_mw)
    return middleware or None


def _globally_blocked_tools() -> frozenset[str]:
    """Tool names excluded for every agent via ``middleware.excluded_tools``."""
    return frozenset(agent_config.get_middleware_config().defaults.excluded_tools)


def _build_single_subagent(
    name: str,
    agent_cfg: dict[str, Any],
    tools: list[Any],
) -> Any:
    """Build a single subagent from its configuration.

    Dispatches to the appropriate builder based on the ``type`` field.

    Args:
        name: Subagent name (from config filename).
        agent_cfg: Parsed frontmatter config for this subagent.
        tools: Available MCP tools for tool resolution.

    Returns:
        Configured subagent instance (SubAgent, CompiledSubAgent, or AsyncSubAgent).

    Raises:
        ValueError: If required fields are missing or type is invalid.
        LLMError: If model creation fails.
    """
    agent_type: str = agent_cfg.get("type", "default")
    if agent_type not in VALID_AGENT_TYPES:
        raise ValueError(
            f"Subagent '{name}' has invalid type '{agent_type}'. "
            f"Valid types: {VALID_AGENT_TYPES}"
        )

    if agent_type == "async":
        return _build_async_subagent(name, agent_cfg)
    if agent_type == "compiled":
        return _build_compiled_subagent(name, agent_cfg, tools)
    return _build_default_subagent(name, agent_cfg, tools)


def _filter_tools_by_mcp_names(
    tools: list[Any],
    mcp_names: list[str],
) -> list[Any]:
    """Scope the orchestrator-wide tool pool to this subagent's declared servers.

    ``tools`` comes from the orchestrator and may include tools from every
    MCP server it connected to. When a subagent only declares a subset of
    those servers, the pool must be narrowed before manifest resolution so
    the implicit-all-mcp grant does not authorize undeclared servers' tools.
    Tools without ``mcp_server`` metadata (non-MCP tools) pass through.
    """
    if not mcp_names:
        return tools
    allowed = set(mcp_names)
    return [
        t
        for t in tools
        if (getattr(t, "metadata", None) or {}).get("mcp_server") in allowed
        or not (getattr(t, "metadata", None) or {}).get("mcp_server")
    ]


def _resolve_and_enforce_subagent_tools(
    name: str,
    agent_cfg: dict[str, Any],
    tools: list[Any],
) -> list[Any]:
    """Resolve, manifest-authorize, and enforce this subagent's tool set.

    Builds the capability manifest from declared ``tools:``/``mcps:``,
    adds MCP resource-read tools, then wraps with the dispatch-time gate.
    """
    from deep_agent.aegra.mcp_resource_tools import get_mcp_resource_tools
    from deep_agent.aegra.mcp_tool_auth import wrap_mcp_tools_for_auth
    from deep_agent.src.capability import (
        enforce_capability,
        resolve_capability_manifest,
    )

    tool_names: list[str] | None = agent_cfg.get("tools")
    mcp_names: list[str] = agent_cfg.get("mcps", [])
    scoped_tools = _filter_tools_by_mcp_names(tools, mcp_names)

    resolved_tools, manifest = resolve_capability_manifest(
        tool_names, scoped_tools, mcp_names, agent_name=name
    )

    resource_tools = wrap_mcp_tools_for_auth(
        get_mcp_resource_tools(
            server_names=agent_cfg.get("mcps") or None,
            allowed_uris=agent_cfg.get("resources") or None,
        )
    )
    if resource_tools:
        manifest = manifest.merged_with(t.name for t in resource_tools)
        resolved_tools = [*resolved_tools, *resource_tools]

    return enforce_capability(resolved_tools, manifest)


def _build_default_subagent(
    name: str,
    agent_cfg: dict[str, Any],
    tools: list[Any],
) -> SubAgent:
    """Build a standard SubAgent (in-process delegation)."""
    if not agent_cfg.get("model"):
        raise ValueError(
            f"Subagent '{name}' is missing required 'model' field in frontmatter"
        )

    spec = parse_model_config(agent_cfg["model"])
    logger.info(
        "Subagent '%s' [default] using model: %s", name, _format_model_log(spec)
    )

    resolved_tools: list[Any] = _resolve_and_enforce_subagent_tools(
        name, agent_cfg, tools
    )

    skill_paths: list[str] = agent_cfg.get("skill_paths", [])

    # Build fallback middleware if spec has fallback configured
    fallback_mw = _build_fallback_middleware(spec)

    from deep_agent.src.settings import settings as app_settings

    guardrail_cfg = agent_config.get_guardrails_config()
    guardian_active = guardrail_cfg.enabled and bool(app_settings.GUARDIAN_API_BASE)

    if guardian_active:
        from deep_agent.src.guardrails.tool_proxy import wrap_tools

        resolved_tools = wrap_tools(resolved_tools)

    from deep_agent.src.agent.clarify import attach_clarify

    if resolved_tools:
        resolved_tools = attach_clarify(resolved_tools)

    subagent_params: dict[str, Any] = {
        "name": name,
        "model": _resolve_subagent_model(agent_cfg),
        "description": agent_cfg.get("description", ""),
        "system_prompt": agent_cfg.get("body", ""),
    }

    if resolved_tools:
        subagent_params["tools"] = resolved_tools
    if skill_paths:
        subagent_params["skills"] = to_virtual_skill_paths(skill_paths)
    middleware = _subagent_middleware(
        name, resolved_tools, fallback_mw, agent_cfg=agent_cfg
    )
    if middleware:
        subagent_params["middleware"] = middleware

    return SubAgent(**subagent_params)


def _build_compiled_subagent(
    name: str,
    agent_cfg: dict[str, Any],
    tools: list[Any],
) -> CompiledSubAgent:
    """Build a CompiledSubAgent (pre-compiled graph as Runnable).

    Creates a full deep agent graph for this subagent and wraps it as a
    CompiledSubAgent. The compiled graph is reused across requests,
    providing better performance for frequently-invoked subagents.
    """
    from deepagents import create_deep_agent

    from deep_agent.src.infrastructure.backend import get_configured_backend

    if not agent_cfg.get("model"):
        raise ValueError(
            f"Subagent '{name}' (compiled) is missing required 'model' field"
        )

    spec = parse_model_config(agent_cfg["model"])
    logger.info(
        "Subagent '%s' [compiled] using model: %s", name, _format_model_log(spec)
    )

    resolved_tools: list[Any] = _resolve_and_enforce_subagent_tools(
        name, agent_cfg, tools
    )
    skill_paths: list[str] = agent_cfg.get("skill_paths", [])

    # Build fallback middleware if spec has fallback configured
    fallback_mw = _build_fallback_middleware(spec)

    from deep_agent.src.settings import settings as app_settings

    guardrail_cfg = agent_config.get_guardrails_config()
    guardian_active = guardrail_cfg.enabled and bool(app_settings.GUARDIAN_API_BASE)

    if guardian_active:
        from deep_agent.src.guardrails.tool_proxy import wrap_tools

        resolved_tools = wrap_tools(resolved_tools)

    from deep_agent.src.agent.clarify import attach_clarify

    if resolved_tools:
        resolved_tools = attach_clarify(resolved_tools)

    create_kwargs = {
        "name": name,
        "model": _resolve_subagent_model(agent_cfg),
        "system_prompt": agent_cfg.get("body", ""),
        "tools": resolved_tools or None,
        "skills": to_virtual_skill_paths(skill_paths) if skill_paths else None,
        "backend": get_configured_backend(),
    }

    middleware = _subagent_middleware(
        name, resolved_tools, fallback_mw, agent_cfg=agent_cfg
    )
    if middleware:
        create_kwargs["middleware"] = middleware

    _inner = create_deep_agent(**create_kwargs)

    runnable = _inner

    from deep_agent.src.pii import get_scrubber

    if get_scrubber() is not None:
        from deep_agent.src.pii.runnable import PIIAwareRunnable

        runnable = PIIAwareRunnable(runnable)
        logger.info("subagent '%s' [compiled] wrapped with PIIAwareRunnable", name)

    if guardian_active:
        from deep_agent.aegra.safety import SafetyAwareRunnable

        runnable = SafetyAwareRunnable(runnable)
        logger.info("subagent '%s' [compiled] wrapped with SafetyAwareRunnable", name)

    return CompiledSubAgent(
        name=name,
        description=agent_cfg.get("description", ""),
        runnable=runnable,
    )


def _build_async_subagent(
    name: str,
    agent_cfg: dict[str, Any],
) -> Any:
    """Build an AsyncSubAgent (remote Agent Protocol server).

    Requires ``graph_id`` in frontmatter. Optionally accepts ``url``
    for the remote endpoint.

    Auth headers are resolved from environment variables (OpenShift Secrets),
    never from frontmatter config. The env var name follows the convention:
    ``ASYNC_SUBAGENT_<NAME>_TOKEN`` (uppercased, hyphens → underscores).
    """
    if AsyncSubAgent is None:
        raise ValueError(
            f"Subagent '{name}' (async) requires deepagents with async support. "
            "Upgrade deepagents or remove this subagent config."
        )

    graph_id: str | None = agent_cfg.get("graph_id")
    if not graph_id:
        raise ValueError(
            f"Subagent '{name}' (async) is missing required 'graph_id' field"
        )

    logger.info(f"Subagent '{name}' [async] connecting to graph: {graph_id}")

    params: dict[str, Any] = {
        "name": name,
        "description": agent_cfg.get("description", ""),
        "graph_id": graph_id,
    }

    url: str | None = agent_cfg.get("url")
    if url:
        params["url"] = url

    headers = _resolve_async_headers(name)
    if headers:
        params["headers"] = headers

    return AsyncSubAgent(**params)


def _resolve_async_headers(name: str) -> dict[str, str] | None:
    """Resolve auth headers for an async subagent from environment.

    Convention: ASYNC_SUBAGENT_<NAME>_TOKEN env var → Authorization header.
    Secrets come from OpenShift Secrets mounted as env vars.
    """
    import os

    env_key = f"ASYNC_SUBAGENT_{name.upper().replace('-', '_')}_TOKEN"
    token = os.environ.get(env_key)
    if token:
        return {"Authorization": f"Bearer {token}"}
    return None
