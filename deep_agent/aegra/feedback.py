"""User feedback HTTP endpoints for Langfuse scores (B-1).

Registers ``POST /feedback`` and ``GET /feedback/{thread_id}`` on the
Aegra custom FastAPI app via :data:`feedback_router` (mounted from
``http_app.py``).

When Langfuse credentials are absent, submissions are logged and accepted
without contacting Langfuse.

When ``thread_id`` and ``message_id`` are present, feedback is also
persisted to Postgres for cross-session history.
"""

from __future__ import annotations

import json
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from deep_agent.aegra.auth_helpers import authenticated_user_id
from deep_agent.aegra.telemetry import get_langfuse_client
from deep_agent.src.agent.config import agent_config
from deep_agent.src.feedback.repository import FeedbackRepository
from deep_agent.src.schema import FeedbackRequest, FeedbackResponse
from deep_agent.src.settings import settings
from deep_agent.utils.pylogger import get_python_logger

logger = get_python_logger()

feedback_router = APIRouter(tags=["feedback"])


def _score_to_feedback_polarity(req: FeedbackRequest) -> Literal["up", "down"]:
    """Map request name/value to stored feedback polarity."""
    name_lower = (req.name or "").lower()
    if "down" in name_lower or "negative" in name_lower:
        return "down"
    if "up" in name_lower or "positive" in name_lower:
        return "up"
    return "up" if req.value >= 0.5 else "down"


async def _persist_feedback_to_postgres(req: FeedbackRequest) -> None:
    if not req.thread_id or not req.message_id:
        return
    if not settings.database_uri:
        logger.warning(
            "feedback_postgres_skipped_no_database_uri",
            thread_id=req.thread_id,
            message_id=req.message_id,
        )
        return
    polarity = _score_to_feedback_polarity(req)
    user_id = req.user_id if req.user_id else "anonymous"
    raw_comment = (req.kwargs or {}).get("comment") if req.kwargs else None
    comment = raw_comment if isinstance(raw_comment, str) else None
    repo = FeedbackRepository(settings.database_uri)
    await repo.upsert_feedback(
        req.thread_id,
        req.message_id,
        user_id,
        polarity,
        req.trace_id,
        comment=comment,
    )
    logger.info(
        "feedback_recorded_postgres",
        thread_id=req.thread_id,
        message_id=req.message_id,
        user_id=user_id,
        feedback=polarity,
    )


def _resolve_langfuse_trace_id(client: Any, thread_id: str | None) -> str | None:
    """Look up the real Langfuse trace_id by session_id (thread_id).

    The Langfuse SDK auto-generates trace IDs that differ from LangGraph run_ids.
    This queries the Langfuse API to find the latest trace in the session so
    feedback scores attach to the correct trace in the dashboard.
    """
    if not thread_id:
        return None
    try:
        traces = client.api.trace.list(session_id=thread_id, limit=1)
        if traces.data:
            return str(traces.data[0].id)
    except Exception as exc:
        logger.debug(
            "langfuse_trace_lookup_failed",
            session_id=thread_id,
            error=str(exc),
        )
    return None


async def record_feedback(request_data: dict[str, Any]) -> FeedbackResponse:
    """Validate feedback input, optionally record a Langfuse score, return success.

    Args:
        request_data: Raw JSON object (mapping) from the client.

    Returns:
        ``FeedbackResponse`` with status ``success``.

    Raises:
        ValidationError: If the payload does not satisfy ``FeedbackRequest``.
        RuntimeError: If Langfuse is configured but score submission fails.
    """
    req = FeedbackRequest.model_validate(request_data)

    logger.info(
        "feedback_received",
        trace_id=req.trace_id,
        name=req.name,
        value=req.value,
        kwargs_keys=sorted(req.kwargs.keys()) if req.kwargs else [],
    )

    langfuse_client = get_langfuse_client()
    if langfuse_client is None:
        logger.info(
            "feedback_skipped_langfuse_unconfigured",
            trace_id=req.trace_id,
            name=req.name,
        )
        await _persist_feedback_to_postgres(req)
        return FeedbackResponse()

    resolved_trace_id = _resolve_langfuse_trace_id(langfuse_client, req.thread_id)
    effective_trace_id = resolved_trace_id or req.trace_id

    if resolved_trace_id and resolved_trace_id != req.trace_id:
        logger.info(
            "feedback_trace_id_resolved",
            original=req.trace_id,
            resolved=resolved_trace_id,
            thread_id=req.thread_id,
        )

    try:
        langfuse_client.create_score(
            trace_id=effective_trace_id,
            name=req.name,
            value=req.value,
            data_type="BOOLEAN",
            **(req.kwargs or {}),
        )
        logger.info(
            "feedback_recorded_langfuse",
            trace_id=effective_trace_id,
            name=req.name,
        )
    except Exception as exc:
        logger.warning(
            "feedback_langfuse_score_failed",
            trace_id=effective_trace_id,
            name=req.name,
            error=str(exc),
        )

    await _persist_feedback_to_postgres(req)
    return FeedbackResponse()


async def feedback_handler(request: Request) -> JSONResponse:
    """ASGI/Starlette handler: read JSON, validate, record feedback."""
    try:
        body_bytes = await request.body()
        if not body_bytes.strip():
            return JSONResponse(
                status_code=422,
                content={"detail": [{"msg": "Empty body", "type": "value_error"}]},
            )
        payload = json.loads(body_bytes.decode("utf-8"))
    except json.JSONDecodeError:
        return JSONResponse(
            status_code=422,
            content={
                "detail": [{"msg": "Invalid JSON body", "type": "json_invalid"}],
            },
        )

    if not isinstance(payload, dict):
        return JSONResponse(
            status_code=422,
            content={
                "detail": [
                    {
                        "msg": "JSON body must be an object",
                        "type": "type_error",
                    },
                ],
            },
        )

    try:
        jwt_user_id = await authenticated_user_id(request)
    except Exception:
        logger.warning("JWT decode failed in feedback handler", exc_info=True)
        jwt_user_id = "anonymous"
    payload["user_id"] = jwt_user_id

    try:
        resp = await record_feedback(payload)
    except ValidationError as exc:
        return JSONResponse(
            status_code=422,
            content={"detail": exc.errors(include_url=False)},
        )
    except Exception:
        logger.exception("feedback_handler_error")
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

    return JSONResponse(
        status_code=200,
        content=resp.model_dump(),
    )


def _validate_thread_id(thread_id: str) -> str:
    """Validate that thread_id is a well-formed UUID."""
    try:
        return str(UUID(thread_id))
    except ValueError:
        raise HTTPException(
            status_code=400, detail="Invalid thread_id format (expected UUID)"
        ) from None


@feedback_router.get(
    "/feedback/{thread_id}", responses={400: {"description": "Bad Request"}}
)
async def get_thread_feedback(thread_id: str, request: Request) -> dict[str, Any]:
    """Return all feedback for a thread, scoped to the authenticated user."""
    thread_id = _validate_thread_id(thread_id)
    user_id = await authenticated_user_id(request, reject_anonymous=True)
    if not settings.database_uri:
        return {"feedback": []}
    repo = FeedbackRepository(settings.database_uri)
    items = await repo.list_feedback(thread_id, user_id)
    return {"feedback": items}


@feedback_router.get(
    "/threads/{thread_id}/token-usage",
    responses={
        400: {"description": "Bad Request"},
        404: {"description": "Not Found"},
        503: {"description": "Service Unavailable"},
    },
)
async def get_thread_token_usage_endpoint(
    thread_id: str, request: Request
) -> dict[str, Any]:
    """Return cumulative token usage for a thread (authenticated)."""
    thread_id = _validate_thread_id(thread_id)
    user_id = await authenticated_user_id(request, reject_anonymous=True)
    logger.info("token_usage_requested", thread_id=thread_id, user_id=user_id[:8])
    from dataclasses import asdict

    from deep_agent.src.token_budget.service import (
        TokenUsageNotFoundError,
        TokenUsageUnavailableError,
        get_thread_token_usage,
    )

    if not settings.POSTGRES_HOST:
        raise HTTPException(
            status_code=503,
            detail="Ownership verification unavailable",
        )

    import psycopg
    from psycopg.rows import dict_row

    try:
        async with await psycopg.AsyncConnection.connect(
            settings.database_uri, row_factory=dict_row
        ) as conn:
            cur = await conn.execute(
                "SELECT thread_id FROM thread WHERE thread_id = %s AND user_id = %s",
                (thread_id, user_id),
            )
            if not await cur.fetchone():
                raise HTTPException(
                    status_code=404,
                    detail=f"Thread '{thread_id}' not found",
                ) from None
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=503, detail="Database connection failed"
        ) from None

    try:
        usage = await get_thread_token_usage(thread_id)
    except TokenUsageNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"No token usage for thread {thread_id}",
        ) from None
    except TokenUsageUnavailableError:
        raise HTTPException(
            status_code=503,
            detail="Token usage storage unavailable",
        ) from None

    return asdict(usage)


@feedback_router.get("/info")
async def get_agent_info() -> dict[str, str]:
    """Return agent identity metadata from config."""
    return {"name": agent_config.get_name()}


feedback_router.add_api_route("/feedback", feedback_handler, methods=["POST"])
