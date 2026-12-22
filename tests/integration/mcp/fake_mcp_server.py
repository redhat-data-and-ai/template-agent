"""A real MCP-protocol server for integration tests (RHITAIF-1478).

Why this exists: ``tests/mocks/mock_mcp_server.py`` is a plain REST stub on
``/mcp/tools/{name}``. The agent talks MCP over ``streamable_http`` via
``MultiServerMCPClient`` (``deep_agent/aegra/mcp.py``), so it can never connect
to that stub. This serves the real protocol.

Transport note, proven by spike: ``MultiServerMCPClient`` uses real ``httpx``,
so there is no ASGI transport to inject and the server must listen on a real
socket. It runs on an ephemeral port in a daemon thread.

Redirect note, also from the spike: the client posts to ``/mcp/`` and follows a
``307`` to ``/mcp``, so **every request reaches this server twice**. Assertions
that count requests must use :meth:`FakeMcpServer.request_count`, which
de-duplicates the redirect pair.
"""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import uvicorn
from mcp.server.fastmcp import FastMCP

AuthRequirement = Literal["none", "bearer", "scope"]


def _free_port() -> int:
    """Reserve an ephemeral port and release it for the server to bind."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@dataclass
class RecordedRequest:
    """One inbound HTTP request, captured before MCP framing is parsed."""

    method: str
    path: str
    headers: dict[str, str]

    @property
    def authorization(self) -> str | None:
        return self.headers.get("authorization")


@dataclass
class _AuthGate:
    """Controls whether the server accepts a request's credentials."""

    requirement: AuthRequirement = "none"
    accepted_tokens: set[str] = field(default_factory=set)
    required_scope: str | None = None
    granted_scopes: dict[str, set[str]] = field(default_factory=dict)

    def reject_reason(self, authorization: str | None) -> str | None:
        """Return an error description, or None when the request may proceed."""
        if self.requirement == "none":
            return None
        if not authorization or not authorization.startswith("Bearer "):
            return "missing_token"
        token = authorization.removeprefix("Bearer ").strip()
        if self.accepted_tokens and token not in self.accepted_tokens:
            return "invalid_token"
        if self.requirement == "scope" and self.required_scope:
            if self.required_scope not in self.granted_scopes.get(token, set()):
                return "insufficient_scope"
        return None


class _CaptureAndGate:
    """ASGI wrapper: records every request, then enforces the auth gate.

    A plain ASGI callable rather than Starlette middleware, so there is no
    middleware ordering to reason about and the wrapped app's lifespan passes
    through untouched.
    """

    def __init__(self, app: Any, server: FakeMcpServer) -> None:
        self._app = app
        self._server = server

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        # Record first. A request that is about to be stalled into a client
        # timeout is still a request the server received, and the retry test
        # counts exactly those. Recording after the stall would report zero
        # attempts for every timed-out connection.
        headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
        self._server.requests.append(
            RecordedRequest(
                method=scope.get("method", ""),
                path=scope.get("path", ""),
                headers=headers,
            )
        )

        # Stall before the MCP app sees the request, so the delay hits the
        # handshake and tool discovery. A delay inside a tool body would not,
        # which would let a connection-timeout test pass while the connection
        # actually succeeded quickly.
        if self._server.connect_delay_seconds:
            await asyncio.sleep(self._server.connect_delay_seconds)

        reason = self._server.auth.reject_reason(headers.get("authorization"))
        if reason is not None:
            await self._send_401(send, reason)
            return

        await self._app(scope, receive, send)

    @staticmethod
    async def _send_401(send: Any, reason: str) -> None:
        """Reply 401 with the RFC 6750 challenge header the agent expects."""
        body = f'{{"error":"{reason}"}}'.encode()
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"www-authenticate", f'Bearer error="{reason}"'.encode()),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


class _ThreadedServer(uvicorn.Server):
    """uvicorn.Server that does not touch signal handlers (not on main thread)."""

    def install_signal_handlers(self) -> None:
        return


class FakeMcpServer:
    """An MCP server on a real ephemeral port, with a controllable auth gate.

    Usage::

        with FakeMcpServer() as server:
            server.require_bearer({"tok-1"})
            ...                      # drive the agent
            assert server.last_authorization == "Bearer tok-1"
    """

    def __init__(self, name: str = "fake-mcp") -> None:
        self.name = name
        self.port = _free_port()
        self.requests: list[RecordedRequest] = []
        self.auth = _AuthGate()
        self.tool_calls: list[tuple[str, dict[str, Any]]] = []
        self._tool_delay_seconds = 0.0
        self.connect_delay_seconds = 0.0
        self._server: _ThreadedServer | None = None
        self._thread: threading.Thread | None = None

    # ---- configuration knobs -------------------------------------------

    def require_bearer(self, accepted: set[str] | None = None) -> None:
        """Reject requests without a Bearer token (optionally, a specific one)."""
        self.auth.requirement = "bearer"
        self.auth.accepted_tokens = set(accepted or ())

    def require_scope(self, scope: str, granted: dict[str, set[str]]) -> None:
        """Reject tokens that were not granted *scope*."""
        self.auth.requirement = "scope"
        self.auth.required_scope = scope
        self.auth.granted_scopes = granted
        self.auth.accepted_tokens = set(granted)

    def allow_all(self) -> None:
        """Drop the auth gate entirely."""
        self.auth = _AuthGate()

    def set_tool_delay(self, seconds: float) -> None:
        """Make every tool body sleep. Does NOT delay the handshake."""
        self._tool_delay_seconds = seconds

    def set_connect_delay(self, seconds: float) -> None:
        """Stall every HTTP request, including the handshake and discovery.

        This is what a connection-timeout test needs. ``set_tool_delay`` runs
        inside the tool body, by which point the connection already
        succeeded.
        """
        self.connect_delay_seconds = seconds

    # ---- assertions -----------------------------------------------------

    @property
    def url(self) -> str:
        """The URL to put in ``mcp.json``. Trailing slash matches production."""
        return f"http://127.0.0.1:{self.port}/mcp/"

    @property
    def last_authorization(self) -> str | None:
        """The Authorization header on the most recent request, if any."""
        for recorded in reversed(self.requests):
            if recorded.authorization:
                return recorded.authorization
        return None

    @property
    def seen_authorizations(self) -> set[str]:
        """Every distinct Authorization header value this server has received."""
        return {r.authorization for r in self.requests if r.authorization}

    def request_count(self, path: str = "/mcp") -> int:
        """Requests to *path*, counting a 307 redirect pair as one request.

        The client posts to ``/mcp/`` and is redirected to ``/mcp``; both reach
        this server. Counting only the un-slashed form gives the true number.
        """
        return sum(1 for r in self.requests if r.path == path)

    @property
    def connection_attempts(self) -> int:
        """Client-initiated attempts, counting stalled ones.

        The client always posts to the slashed ``/mcp/`` form first. On a
        successful call it then follows a 307 to ``/mcp``; on a timeout it
        never gets that far. Counting the slashed form therefore gives the
        number of attempts whether or not they completed, which is what a
        retry assertion needs.
        """
        return sum(1 for r in self.requests if r.path.endswith("/mcp/"))

    def reset(self) -> None:
        """Clear recorded traffic between phases of a single test."""
        self.requests.clear()
        self.tool_calls.clear()

    # ---- lifecycle ------------------------------------------------------

    def _build_app(self) -> Any:
        mcp = FastMCP(self.name, stateless_http=True)
        server = self

        @mcp.tool()
        def echo(text: str) -> str:
            """Return the input unchanged."""
            server.tool_calls.append(("echo", {"text": text}))
            if server._tool_delay_seconds:
                time.sleep(server._tool_delay_seconds)
            return f"echo:{text}"

        @mcp.tool()
        def add(a: int, b: int) -> int:
            """Add two integers."""
            server.tool_calls.append(("add", {"a": a, "b": b}))
            if server._tool_delay_seconds:
                time.sleep(server._tool_delay_seconds)
            return a + b

        return _CaptureAndGate(mcp.streamable_http_app(), self)

    def start(self, timeout: float = 20.0) -> FakeMcpServer:
        """Start uvicorn in a daemon thread and block until it is accepting."""
        config = uvicorn.Config(
            self._build_app(),
            host="127.0.0.1",
            port=self.port,
            log_level="error",
            # Without this, uvicorn's graceful shutdown waits forever for an
            # in-flight request (server.py:296-300 passes timeout=None to
            # asyncio.wait_for). A test that stalls a request for 30s then
            # calls stop() therefore blocks the full join timeout and leaks the
            # thread past its fixture. Cancelling after 1s is the low-risk fix;
            # raising on a failed join would instead turn a slow teardown into
            # a hard failure in the one test designed to stall the server.
            timeout_graceful_shutdown=1,
        )
        self._server = _ThreadedServer(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()

        deadline = time.time() + timeout
        while not self._server.started and time.time() < deadline:
            time.sleep(0.02)
        if not self._server.started:
            raise RuntimeError(f"fake MCP server did not start within {timeout}s")
        return self

    def stop(self) -> None:
        """Ask uvicorn to exit and join the thread."""
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=10)

    def __enter__(self) -> FakeMcpServer:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()
