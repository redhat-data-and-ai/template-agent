#!/usr/bin/env python
"""Serve the real MCP OAuth routes, for template-ui's live e2e suite.

Why this exists: every template-ui MCP test stubs the agent at the browser
network layer, so nothing verifies that the UI and the agent agree on the
wire format. This process closes that gap for the connections surface.

**What this is:** the production router (``deep_agent.aegra.mcp_routes``) with
the production handlers, backed by real Postgres and real Redis. The UI's BFF
proxies to it exactly as it proxies to a deployed agent.

**What this is not:** the whole agent. There is no LangGraph, no model and no
lifespan startup. That is deliberate and it is sufficient here, because
``handle_mcp_connections`` and its siblings touch none of them (verified: no
graph, model or LLM reference anywhere in that handler). Chat and tool-call
flows need the full app and a model provider; they are out of scope.

Run it:

    export MCP_TOKEN_ENCRYPTION_KEY=$(python -c \
      "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())")
    export ENABLE_AUTH=false ENVIRONMENT=local
    python -m tests.integration.mcp.run_mcp_api_server --port 5099

Then point the UI at it with ``AIF_REAL_AGENT_URL=http://127.0.0.1:5099``.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys


def _require_non_production() -> None:
    """Refuse to run with auth disabled anywhere that looks like production.

    ``_authenticated_user_id`` already blocks the dev-user bypass in
    production; this is a second gate so the process cannot even start there.
    """
    environment = os.environ.get("ENVIRONMENT", "local").lower()
    if environment in {"prod", "production"}:
        sys.exit("refusing to start: ENVIRONMENT is production")
    if os.environ.get("ENABLE_AUTH", "false").lower() in {"1", "true"}:
        sys.exit(
            "refusing to start: this server exists to run without auth, "
            "set ENABLE_AUTH=false"
        )


def build_app():
    """Mount the real MCP router on a bare FastAPI app."""
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware

    from deep_agent.aegra.mcp_routes import router

    app = FastAPI(title="template-agent-mcp-api (e2e)")
    # The BFF proxies server-side, but the OAuth popup is a browser context.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


_HERE = pathlib.Path(__file__).resolve().parent

# Agent config for template-ui's live e2e suite.
#
# It is committed on purpose. The live suite's assertions name "Live OAuth
# Service" and "Live DCR Service", and those strings used to exist only in a
# hand-edited file under /tmp, which meant the suite passed on exactly one
# machine and anyone following the runbook got five failures.
#
# The URLs point at 127.0.0.1:1 (a closed port) deliberately. The connections
# surface this suite exercises never dials the MCP server or the IdP: it reads
# config and the token store only. A connect attempt is *supposed* to fail,
# which is what the failure-path test asserts.
#
# The sso entry is load-bearing, not filler. /mcp/oauth/connections filters to
# {oauth, dcr}, so a live test asserts this server does NOT appear. That is the
# proof the UI genuinely has no SSO surface, rather than a claim read off the
# source.
#
# Kept as strict JSON, not JSONC, so the check-json pre-commit hook covers it.
_LIVE_MCP_JSON = _HERE / "live_agent_config" / "mcp.json"


def _materialise_config() -> pathlib.Path:
    """Build a config dir: the real one, with the live suite's mcp.json on top.

    The config loader needs the whole tree (PROMPT.md, runtime/, skills/), so
    committing a standalone directory would mean duplicating and then
    maintaining all of it. Copying the real one and overlaying a single
    committed file keeps the diff to the thing that actually differs.

    This exists because the live suite's fixture previously lived only in a
    hand-edited `/tmp` directory, so the suite passed on one machine and
    anyone following the runbook got five failures.
    """
    import shutil
    import tempfile

    source = _HERE.parent.parent.parent / "config" / "agent"
    if not source.is_dir():
        sys.exit(f"cannot find the agent config at {source}")

    target = pathlib.Path(tempfile.mkdtemp(prefix="aif-live-config-")) / "agent"
    shutil.copytree(source, target)
    shutil.copy(_LIVE_MCP_JSON, target / "mcp.json")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5099)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--config-path",
        default=None,
        help="Agent config dir. Default: the repo config with the live "
        "suite's mcp.json overlaid, materialised into a temp dir.",
    )
    args = parser.parse_args()

    _require_non_production()

    # Set before anything imports the config loader, which caches on first use.
    os.environ["CONFIG_PATH"] = str(
        pathlib.Path(args.config_path) if args.config_path else _materialise_config()
    )
    print(f"CONFIG_PATH={os.environ['CONFIG_PATH']}", flush=True)

    import uvicorn

    uvicorn.run(build_app(), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
