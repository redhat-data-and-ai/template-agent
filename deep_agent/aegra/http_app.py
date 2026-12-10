"""Aegra custom FastAPI application (``http.app`` entry point).

Registers route modules on a single app that Aegra loads as the base
application and merges core LangGraph Platform routes onto.
"""

from __future__ import annotations

import asyncio
import copy
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from deep_agent.aegra.auth_helpers import authenticated_user_id
from deep_agent.aegra.eval_routes import eval_mgmt_router
from deep_agent.aegra.eval_routes import router as eval_router
from deep_agent.aegra.feedback import feedback_router
from deep_agent.aegra.mcp_routes import router as mcp_router
from deep_agent.aegra.personalization_routes import router as personalization_router
from deep_agent.aegra.projects_routes import projects_router
from deep_agent.aegra.security_middleware import (
    RequestSizeLimitMiddleware,
    SecurityHeadersMiddleware,
    StreamingBodyLimitMiddleware,
)
from deep_agent.aegra.subagent_transcripts import router as subagent_transcripts_router
from deep_agent.aegra.thread_cleanup import thread_cleanup_router
from deep_agent.aegra.upload_routes import upload_router
from deep_agent.src.agent.config import agent_config
from deep_agent.src.settings import settings
from deep_agent.utils.pylogger import (
    bind_request_context,
    clear_request_context,
    get_python_logger,
)

logger = get_python_logger()


def _patch_aegra_persistence_if_inmemory() -> None:
    """Disable aegra_api database initialization when running in-memory mode.

    The aegra_api lifespan unconditionally calls db_manager.initialize() which
    opens a PostgreSQL connection pool. When deploying without a database
    (USE_INMEMORY_SAVER=true), this causes the pod to crash. This patch
    replaces initialize() with a no-op so the lifespan completes cleanly.
    """
    import os

    disable_persistence = os.environ.get("AEGRA_DISABLE_PERSISTENCE", "").lower() in (
        "true",
        "1",
    )
    use_inmemory = os.environ.get("USE_INMEMORY_SAVER", "").lower() in ("true", "1")

    if not (disable_persistence or use_inmemory):
        return

    try:
        from aegra_api.core.database import db_manager

        async def _noop_initialize() -> None:
            logger.info("aegra_db_initialize_skipped_inmemory_mode")

        db_manager.initialize = _noop_initialize
        logger.info("aegra_persistence_patched_for_inmemory_mode")
    except ImportError:
        pass


_patch_aegra_persistence_if_inmemory()

from deep_agent.aegra.interrupt_resume import install_resume_guard  # noqa: E402

install_resume_guard()

from deep_agent.aegra.shutdown import register_atexit  # noqa: E402

register_atexit()


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    from deep_agent.aegra.startup import run_startup
    from deep_agent.src.observability.otel_setup import (
        setup_otel_metrics,
        setup_otel_traces,
    )

    await run_startup()
    setup_otel_metrics(settings, logger)
    setup_otel_traces(_app, settings, logger)
    _verify_custom_thread_delete(_app)

    from deep_agent.temporal.config import temporal_config
    from deep_agent.temporal.identity import identity

    if temporal_config.enabled:
        await identity.reencrypt_on_startup()

    if temporal_config.enabled:
        from deep_agent.temporal.worker import start_worker

        start_worker()

    yield

    if temporal_config.enabled:
        from deep_agent.temporal.worker import stop_worker as _stop_worker

        await _stop_worker()


def _verify_custom_thread_delete(application: FastAPI) -> None:
    """Verify our custom DELETE /threads/{id} takes priority over Aegra's built-in.

    Aegra's _include_core_routers adds a threads_router after our custom
    app routes. FastAPI matches the first registered route, so ours wins.
    This check fails loudly if that assumption ever breaks.
    """
    from deep_agent.aegra.thread_cleanup import delete_thread_with_cleanup

    for route in application.routes:
        if (
            hasattr(route, "path")
            and route.path == "/threads/{thread_id}"
            and hasattr(route, "methods")
            and "DELETE" in route.methods
        ):
            if route.endpoint is delete_thread_with_cleanup:
                logger.info("custom_thread_delete_route_verified")
                return
            raise RuntimeError(
                "custom_thread_delete_route_overridden: "
                "Aegra's built-in DELETE /threads/{thread_id} is taking "
                "priority over our custom cleanup handler. "
                "Check router registration order in http_app.py."
            )
    logger.warning("thread_delete_route_not_found")


app = FastAPI(title="template-agent-custom", lifespan=_lifespan)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Global exception handler with PII scrubbing for production."""
    from deep_agent.src.pii_scrubber import scrub_error_response

    logger.error(
        "Unhandled exception: %s",
        exc,
        exc_info=True,
        extra={"path": request.url.path, "method": request.method},
    )

    error_response = scrub_error_response(
        detail="An unexpected error occurred. Please try again later.",
        exc=exc,
    )

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=error_response,
    )


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Extract correlation headers and bind them to the structured log context.

    Headers consumed:
    - ``X-Trace-ID``: UI-originated trace identifier
    - ``X-Request-ID``: gateway-originated request correlation ID
    - ``X-Org-ID``: organisation owning the agent
    - ``X-Agent-ID``: ``org/name`` agent identifier
    - ``X-User-ID``: BFF-forwarded session username (prefs/rules/store)
    """

    async def dispatch(self, request: Request, call_next: Any) -> Any:
        """Extract correlation headers and bind to structured log context."""
        trace_id = request.headers.get("x-trace-id") or uuid4().hex
        request_id = request.headers.get("x-request-id") or uuid4().hex
        org_id = request.headers.get("x-org-id")
        agent_id = request.headers.get("x-agent-id")
        user_id = request.headers.get("x-user-id")
        bind_request_context(
            trace_id=trace_id,
            request_id=request_id,
            org_id=org_id,
            agent_id=agent_id,
            user_id=user_id,
        )
        try:
            from opentelemetry import trace as otel_trace

            span = otel_trace.get_current_span()
            if span is not None and span.is_recording():
                span.set_attribute("app.trace_id", trace_id)
        except ImportError:
            pass
        try:
            response = await call_next(request)
            response.headers["X-Trace-ID"] = trace_id
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            clear_request_context()


app.add_middleware(RequestContextMiddleware)
app.add_middleware(SecurityHeadersMiddleware)
# Multipart framing (boundary, part headers) sits on top of the archive
# bytes; 64KB is ample for a handful of parts and keeps the body cap from
# rejecting an archive that is itself within UPLOAD_MAX_ARCHIVE_BYTES.
_MULTIPART_OVERHEAD_ALLOWANCE = 64 * 1024

# The optional `checksums` manifest is one text part holding a digest per
# published file -- roughly 100 bytes each, so ~50KB at UPLOAD_MAX_FILE_COUNT.
# Budgeted separately from the framing allowance above, which would otherwise
# be swallowed whole and start rejecting archives that are within their cap.
_CHECKSUM_FIELD_ALLOWANCE = 128 * 1024

# /upload legitimately carries more than the global cap, but it is never
# exempt: FastAPI parses and spools a multipart body before the route can
# check the feature flag or authorization, so an unlimited route would let
# an unauthenticated caller fill the disk. It gets a higher limit instead,
# with headroom over UPLOAD_MAX_ARCHIVE_BYTES for multipart framing and the
# checksum manifest -- the archive itself is still capped exactly while it is
# buffered.
_UPLOAD_BODY_LIMIT = (
    settings.UPLOAD_MAX_ARCHIVE_BYTES
    + _MULTIPART_OVERHEAD_ALLOWANCE
    + _CHECKSUM_FIELD_ALLOWANCE
)
_BODY_LIMITS = {"/upload": _UPLOAD_BODY_LIMIT}

# Counts bytes as they stream in, so an oversized body is cut off before
# the multipart parser ever sees it. Added first so it wraps outermost.
app.add_middleware(
    StreamingBodyLimitMiddleware,
    max_size_bytes=settings.REQUEST_BODY_MAX_SIZE,
    path_limits=_BODY_LIMITS,
)
# Cheap pre-check on the declared Content-Length, so a well-behaved client
# is rejected before sending anything at all.
app.add_middleware(
    RequestSizeLimitMiddleware,
    max_size_bytes=settings.REQUEST_BODY_MAX_SIZE,
    path_limits=_BODY_LIMITS,
)
app.include_router(subagent_transcripts_router)
app.include_router(thread_cleanup_router)
app.include_router(personalization_router)
app.include_router(projects_router)
app.include_router(mcp_router)
app.include_router(feedback_router)
app.include_router(eval_router)
app.include_router(eval_mgmt_router)
app.include_router(upload_router)

from deep_agent.temporal.config import temporal_config as _temporal_cfg  # noqa: E402

if _temporal_cfg.enabled:
    from deep_agent.aegra.service_account_routes import (  # noqa: E402
        identity_error_handler,
    )
    from deep_agent.aegra.service_account_routes import (  # noqa: E402
        router as service_account_router,
    )
    from deep_agent.aegra.workflow_routes import (  # noqa: E402
        router as workflow_router,
    )
    from deep_agent.temporal.identity.errors import IdentityError  # noqa: E402

    app.include_router(service_account_router)
    app.include_router(workflow_router)
    app.add_exception_handler(IdentityError, identity_error_handler)

if settings.HEADLESS_INVOKE_ENABLED:
    # Off: no route at all (absent from the API docs), not just a 404.
    from deep_agent.aegra.invoke_routes import router as invoke_router  # noqa: E402

    app.include_router(invoke_router)


@app.get("/version")
def version() -> dict[str, str]:
    """Return service name and version."""
    from deep_agent.aegra import __version__

    return {"service": "template-agent", "version": __version__}


@app.get("/config/agent-structure")
async def agent_structure(request: Request) -> dict:
    """Return the agent structure in a dict from config."""
    await authenticated_user_id(request)
    name: str = agent_config.get_name()

    orchestrator: dict[str, Any] = copy.deepcopy(agent_config.get_orchestrator_config())
    orchestrator.pop("skill_paths", None)

    subagents: dict[str, dict[str, Any]] = copy.deepcopy(
        agent_config.get_all_subagent_configs()
    )
    for key in subagents:
        subagents[key].pop("skill_paths", None)

    mcp_servers: dict[str, Any] = copy.deepcopy(agent_config.get_mcp_servers())
    for key in mcp_servers:
        mcp_servers[key].pop("ssl_verify", None)
        mcp_servers[key].pop("oauth", None)
        mcp_servers[key].pop("auth_env_var", None)

    skills = await asyncio.to_thread(agent_config.get_available_skills)

    return {
        "name": name,
        "orchestrator": orchestrator,
        "subagents": subagents,
        "mcp_servers": mcp_servers,
        "skills": skills,
    }


def _one_line(value: object) -> str:
    """Collapse a config string into a single line for the slash menu."""
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())


@app.get("/config/subagents")
async def list_subagents(request: Request) -> JSONResponse:
    """Return subagent names and descriptions for the slash menu.

    Reads the current config on each request so any pod can answer. The
    payload is names and descriptions only: prompts, tools, and models stay
    on the agent.
    """
    await authenticated_user_id(request)
    items = [
        {"name": name, "description": _one_line(cfg.get("description", ""))}
        for name, cfg in agent_config.get_all_subagent_configs().items()
    ]
    items.sort(key=lambda item: item["name"])
    return JSONResponse(
        {"subagents": items},
        headers={"Cache-Control": "no-store"},
    )
