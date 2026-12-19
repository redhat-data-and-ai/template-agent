"""Unit tests for MCP Apps host proxy (resources/read + tools/call)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException
from mcp import types

from deep_agent.aegra.mcp_host import (
    _find_mcp_tool,
    _resolve_bearer,
    call_app_tool,
    list_resource_templates,
    list_resources,
    list_tools,
    read_resource,
)


def _server_cfg(**overrides):
    cfg = {
        "url": "http://localhost:5003/mcp",
        "transport": "streamable_http",
        "enabled": True,
        "auth": False,
        "auth_mode": "sso",
        "ssl_verify": False,
        "timeout": 30,
    }
    cfg.update(overrides)
    return cfg


@asynccontextmanager
async def _fake_session(session):
    yield session


class TestReadResource:
    @pytest.mark.asyncio
    async def test_rejects_empty_uri(self):
        with pytest.raises(HTTPException) as exc:
            await read_resource(
                "charts",
                "",
                user_id="u1",
                sso_token=None,
            )
        assert exc.value.status_code == 400

    @pytest.mark.asyncio
    async def test_unknown_server_404(self):
        with (
            patch(
                "deep_agent.aegra.mcp_host._get_server_configs",
                return_value={},
            ),
            pytest.raises(HTTPException) as exc,
        ):
            await read_resource(
                "missing",
                "ui://charts/app.html",
                user_id="u1",
                sso_token=None,
            )
        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_reads_any_resource_uri(self):
        content = types.TextResourceContents.model_validate(
            {
                "uri": "showcase://sample.json",
                "mimeType": "application/json",
                "text": '{"ok": true}',
            }
        )
        session = MagicMock()
        session.read_resource = AsyncMock(
            return_value=types.ReadResourceResult(contents=[content])
        )

        with (
            patch(
                "deep_agent.aegra.mcp_host._get_server_configs",
                return_value={"charts": _server_cfg()},
            ),
            patch(
                "deep_agent.aegra.mcp_host._resolve_connection_token",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "deep_agent.aegra.mcp_host.MultiServerMCPClient",
            ) as mock_client_cls,
        ):
            client = MagicMock()
            client.session = lambda _name: _fake_session(session)
            mock_client_cls.return_value = client

            result = await read_resource(
                "charts",
                "showcase://sample.json",
                user_id="u1",
                sso_token=None,
            )

        session.read_resource.assert_awaited_once()
        assert result["contents"][0]["text"] == '{"ok": true}'


class TestListResources:
    @pytest.mark.asyncio
    async def test_lists_resources(self):
        session = MagicMock()
        session.list_resources = AsyncMock(
            return_value=types.ListResourcesResult(
                resources=[
                    types.Resource.model_validate(
                        {
                            "uri": "showcase://sample.json",
                            "name": "sample",
                            "mimeType": "application/json",
                        }
                    )
                ]
            )
        )

        with (
            patch(
                "deep_agent.aegra.mcp_host._get_server_configs",
                return_value={"charts": _server_cfg()},
            ),
            patch(
                "deep_agent.aegra.mcp_host._resolve_connection_token",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "deep_agent.aegra.mcp_host.MultiServerMCPClient",
            ) as mock_client_cls,
        ):
            client = MagicMock()
            client.session = lambda _name: _fake_session(session)
            mock_client_cls.return_value = client

            result = await list_resources(
                "charts",
                user_id="u1",
                sso_token=None,
            )

        session.list_resources.assert_awaited_once_with(cursor=None)
        assert result["resources"][0]["uri"] == "showcase://sample.json"


class TestListResourceTemplates:
    @pytest.mark.asyncio
    async def test_lists_resource_templates(self):
        session = MagicMock()
        session.list_resource_templates = AsyncMock(
            return_value=types.ListResourceTemplatesResult(
                resourceTemplates=[
                    types.ResourceTemplate.model_validate(
                        {
                            "uriTemplate": "showcase://{id}",
                            "name": "sample_template",
                        }
                    )
                ]
            )
        )

        with (
            patch(
                "deep_agent.aegra.mcp_host._get_server_configs",
                return_value={"charts": _server_cfg()},
            ),
            patch(
                "deep_agent.aegra.mcp_host._resolve_connection_token",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "deep_agent.aegra.mcp_host.MultiServerMCPClient",
            ) as mock_client_cls,
        ):
            client = MagicMock()
            client.session = lambda _name: _fake_session(session)
            mock_client_cls.return_value = client

            result = await list_resource_templates(
                "charts",
                user_id="u1",
                sso_token=None,
            )

        session.list_resource_templates.assert_awaited_once_with(cursor=None)
        templates = result.get("resourceTemplates") or result.get("resource_templates")
        assert templates[0]["name"] == "sample_template"


class TestCallAppTool:
    @pytest.mark.asyncio
    async def test_rejects_model_only_tool(self):
        tool = types.Tool.model_validate(
            {
                "name": "secret_admin",
                "inputSchema": {"type": "object"},
                "_meta": {"ui": {"visibility": ["model"]}},
            }
        )
        session = MagicMock()
        session.list_tools = AsyncMock(return_value=types.ListToolsResult(tools=[tool]))
        session.call_tool = AsyncMock()

        with (
            patch(
                "deep_agent.aegra.mcp_host._get_server_configs",
                return_value={"charts": _server_cfg()},
            ),
            patch(
                "deep_agent.aegra.mcp_host._resolve_connection_token",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "deep_agent.aegra.mcp_host.MultiServerMCPClient",
            ) as mock_client_cls,
            pytest.raises(HTTPException) as exc,
        ):
            client = MagicMock()
            client.session = lambda _name: _fake_session(session)
            mock_client_cls.return_value = client

            await call_app_tool(
                "charts",
                "secret_admin",
                {},
                user_id="u1",
                sso_token=None,
            )

        assert exc.value.status_code == 403
        assert exc.value.detail["error"] == "tool_not_app_callable"
        assert exc.value.detail["tool"] == "secret_admin"
        assert exc.value.detail["visibility"] == ["model"]
        session.call_tool.assert_not_called()

    @pytest.mark.asyncio
    async def test_calls_app_visible_tool(self):
        tool = types.Tool.model_validate(
            {
                "name": "refresh_showcase",
                "inputSchema": {"type": "object"},
                "_meta": {
                    "ui": {"visibility": ["app"], "resourceUri": "ui://x"},
                },
            }
        )
        session = MagicMock()
        session.list_tools = AsyncMock(return_value=types.ListToolsResult(tools=[tool]))
        session.call_tool = AsyncMock(
            return_value=types.CallToolResult(
                content=[types.TextContent(type="text", text="ok")],
                structuredContent={"status": "refreshed"},
            )
        )

        with (
            patch(
                "deep_agent.aegra.mcp_host._get_server_configs",
                return_value={"charts": _server_cfg()},
            ),
            patch(
                "deep_agent.aegra.mcp_host._resolve_connection_token",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "deep_agent.aegra.mcp_host.MultiServerMCPClient",
            ) as mock_client_cls,
        ):
            client = MagicMock()
            client.session = lambda _name: _fake_session(session)
            mock_client_cls.return_value = client

            result = await call_app_tool(
                "charts",
                "refresh_showcase",
                {"topic": "demo"},
                user_id="u1",
                sso_token=None,
            )

        session.call_tool.assert_awaited_once_with(
            "refresh_showcase", {"topic": "demo"}
        )
        assert result["structuredContent"]["status"] == "refreshed"

    @pytest.mark.asyncio
    async def test_default_visibility_allows_app_call(self):
        """Tools without visibility default to model+app and remain callable."""
        tool = types.Tool.model_validate(
            {
                "name": "show_chart",
                "inputSchema": {"type": "object"},
                "_meta": {"ui": {"resourceUri": "ui://charts/app.html"}},
            }
        )
        session = MagicMock()
        session.list_tools = AsyncMock(return_value=types.ListToolsResult(tools=[tool]))
        session.call_tool = AsyncMock(
            return_value=types.CallToolResult(
                content=[types.TextContent(type="text", text="ok")],
            )
        )

        with (
            patch(
                "deep_agent.aegra.mcp_host._get_server_configs",
                return_value={"charts": _server_cfg()},
            ),
            patch(
                "deep_agent.aegra.mcp_host._resolve_connection_token",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "deep_agent.aegra.mcp_host.MultiServerMCPClient",
            ) as mock_client_cls,
        ):
            client = MagicMock()
            client.session = lambda _name: _fake_session(session)
            mock_client_cls.return_value = client

            result = await call_app_tool(
                "charts",
                "show_chart",
                None,
                user_id="u1",
                sso_token=None,
            )

        session.call_tool.assert_awaited_once_with("show_chart", {})
        assert result["content"][0]["text"] == "ok"

    @pytest.mark.asyncio
    async def test_oauth_missing_token_returns_401(self):
        with (
            patch(
                "deep_agent.aegra.mcp_host._get_server_configs",
                return_value={
                    "preset": _server_cfg(auth=True, auth_mode="oauth"),
                },
            ),
            patch(
                "deep_agent.aegra.mcp_host._resolve_connection_token",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "deep_agent.aegra.mcp_auth.get_mcp_credential_resolver",
            ) as mock_resolver,
            pytest.raises(HTTPException) as exc,
        ):
            mock_resolver.return_value.connect_url.return_value = "/mcp/preset/connect"
            await call_app_tool(
                "preset",
                "refresh",
                {},
                user_id="u1",
                sso_token=None,
            )

        assert exc.value.status_code == 401
        assert exc.value.detail["error"] == "authorization_required"
        assert exc.value.detail["connect_url"] == "/mcp/preset/connect"


class TestRouteWiring:
    """Smoke-test FastAPI route handlers parse bodies and delegate."""

    @pytest.mark.asyncio
    async def test_resources_read_route(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.json = AsyncMock(return_value={"uri": "ui://x"})
        request.headers = {"authorization": "Bearer tok"}

        with (
            patch(
                "deep_agent.aegra.mcp_routes._authenticated_user_id",
                new_callable=AsyncMock,
                return_value="user-1",
            ),
            patch(
                "deep_agent.aegra.mcp_host.read_resource",
                new_callable=AsyncMock,
                return_value={"contents": []},
            ) as mock_read,
        ):
            response = await mcp_routes.mcp_resources_read("charts", request)

        assert response.status_code == 200
        mock_read.assert_awaited_once_with(
            "charts",
            "ui://x",
            user_id="user-1",
            sso_token="tok",
        )

    @pytest.mark.asyncio
    async def test_resources_list_route(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.json = AsyncMock(return_value={})
        request.headers = {"authorization": "Bearer tok"}

        with (
            patch(
                "deep_agent.aegra.mcp_routes._authenticated_user_id",
                new_callable=AsyncMock,
                return_value="user-1",
            ),
            patch(
                "deep_agent.aegra.mcp_host.list_resources",
                new_callable=AsyncMock,
                return_value={"resources": []},
            ) as mock_list,
        ):
            response = await mcp_routes.mcp_resources_list("charts", request)

        assert response.status_code == 200
        mock_list.assert_awaited_once_with(
            "charts",
            cursor=None,
            user_id="user-1",
            sso_token="tok",
        )

    @pytest.mark.asyncio
    async def test_tools_list_route(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.json = AsyncMock(return_value={})
        request.headers = {"authorization": "Bearer tok"}

        with (
            patch(
                "deep_agent.aegra.mcp_routes._authenticated_user_id",
                new_callable=AsyncMock,
                return_value="user-1",
            ),
            patch(
                "deep_agent.aegra.mcp_host.list_tools",
                new_callable=AsyncMock,
                return_value={
                    "tools": [
                        {
                            "name": "show_chart",
                            "inputSchema": {"type": "object"},
                        }
                    ]
                },
            ) as mock_list,
        ):
            response = await mcp_routes.mcp_tools_list("charts", request)

        assert response.status_code == 200
        mock_list.assert_awaited_once_with(
            "charts",
            cursor=None,
            user_id="user-1",
            sso_token="tok",
        )

    @pytest.mark.asyncio
    async def test_tools_call_route_returns_dict_http_errors_as_json(self):
        """Dict HTTPException.detail must not hit AgentProtocolError (string message)."""
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.json = AsyncMock(
            return_value={"name": "hostile_model_only", "arguments": {}}
        )
        request.headers = {"authorization": "Bearer tok"}

        with (
            patch(
                "deep_agent.aegra.mcp_routes._authenticated_user_id",
                new_callable=AsyncMock,
                return_value="user-1",
            ),
            patch(
                "deep_agent.aegra.mcp_host.call_app_tool",
                new_callable=AsyncMock,
                side_effect=HTTPException(
                    status_code=403,
                    detail={
                        "error": "tool_not_app_callable",
                        "tool": "hostile_model_only",
                        "visibility": ["model"],
                    },
                ),
            ),
        ):
            response = await mcp_routes.mcp_tools_call("mcp-app-test", request)

        assert response.status_code == 403
        assert response.body is not None
        import json

        body = json.loads(response.body)
        assert body["error"] == "tool_not_app_callable"
        assert body["tool"] == "hostile_model_only"

    @pytest.mark.asyncio
    async def test_resources_read_route_returns_dict_http_errors_as_json(self):
        """authorization_required dict detail must return 401 JSON, not 500."""
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.json = AsyncMock(return_value={"uri": "ui://charts/app.html"})
        request.headers = {"authorization": "Bearer tok"}

        with (
            patch(
                "deep_agent.aegra.mcp_routes._authenticated_user_id",
                new_callable=AsyncMock,
                return_value="user-1",
            ),
            patch(
                "deep_agent.aegra.mcp_host.read_resource",
                new_callable=AsyncMock,
                side_effect=HTTPException(
                    status_code=401,
                    detail={
                        "error": "authorization_required",
                        "mcp_name": "charts",
                        "connect_url": "/mcp/charts/connect",
                    },
                ),
            ),
        ):
            response = await mcp_routes.mcp_resources_read("charts", request)

        assert response.status_code == 401
        import json

        body = json.loads(response.body)
        assert body["error"] == "authorization_required"
        assert body["mcp_name"] == "charts"

    @pytest.mark.asyncio
    async def test_resources_list_route_returns_dict_http_errors_as_json(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.json = AsyncMock(return_value={})
        request.headers = {"authorization": "Bearer tok"}

        with (
            patch(
                "deep_agent.aegra.mcp_routes._authenticated_user_id",
                new_callable=AsyncMock,
                return_value="user-1",
            ),
            patch(
                "deep_agent.aegra.mcp_host.list_resources",
                new_callable=AsyncMock,
                side_effect=HTTPException(
                    status_code=401,
                    detail={
                        "error": "authorization_required",
                        "mcp_name": "charts",
                        "connect_url": "/mcp/charts/connect",
                    },
                ),
            ),
        ):
            response = await mcp_routes.mcp_resources_list("charts", request)

        assert response.status_code == 401
        import json

        assert json.loads(response.body)["error"] == "authorization_required"

    @pytest.mark.asyncio
    async def test_tools_call_route(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.json = AsyncMock(
            return_value={"name": "refresh_showcase", "arguments": {"a": 1}}
        )
        request.headers = {"authorization": "Bearer tok"}

        with (
            patch(
                "deep_agent.aegra.mcp_routes._authenticated_user_id",
                new_callable=AsyncMock,
                return_value="user-1",
            ),
            patch(
                "deep_agent.aegra.mcp_host.call_app_tool",
                new_callable=AsyncMock,
                return_value={"content": []},
            ) as mock_call,
        ):
            response = await mcp_routes.mcp_tools_call("charts", request)

        assert response.status_code == 200
        mock_call.assert_awaited_once_with(
            "charts",
            "refresh_showcase",
            {"a": 1},
            user_id="user-1",
            sso_token="tok",
        )

    @pytest.mark.asyncio
    async def test_tools_list_empty_body_when_json_fails(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.json = AsyncMock(side_effect=ValueError("empty"))
        request.headers = {"authorization": "Bearer tok"}

        with (
            patch(
                "deep_agent.aegra.mcp_routes._authenticated_user_id",
                new_callable=AsyncMock,
                return_value="user-1",
            ),
            patch(
                "deep_agent.aegra.mcp_host.list_tools",
                new_callable=AsyncMock,
                return_value={"tools": []},
            ) as mock_list,
        ):
            response = await mcp_routes.mcp_tools_list("charts", request)

        assert response.status_code == 200
        mock_list.assert_awaited_once_with(
            "charts",
            cursor=None,
            user_id="user-1",
            sso_token="tok",
        )

    @pytest.mark.asyncio
    async def test_tools_list_returns_dict_http_errors_as_json(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.json = AsyncMock(return_value={})
        request.headers = {"authorization": "Bearer tok"}

        with (
            patch(
                "deep_agent.aegra.mcp_routes._authenticated_user_id",
                new_callable=AsyncMock,
                return_value="user-1",
            ),
            patch(
                "deep_agent.aegra.mcp_host.list_tools",
                new_callable=AsyncMock,
                side_effect=HTTPException(
                    status_code=401,
                    detail={"error": "authorization_required", "mcp_name": "charts"},
                ),
            ),
        ):
            response = await mcp_routes.mcp_tools_list("charts", request)

        assert response.status_code == 401
        import json

        assert json.loads(response.body)["error"] == "authorization_required"

    @pytest.mark.asyncio
    async def test_resources_list_rejects_bad_cursor_and_body(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.headers = {}

        with patch(
            "deep_agent.aegra.mcp_routes._authenticated_user_id",
            new_callable=AsyncMock,
            return_value="user-1",
        ):
            request.json = AsyncMock(return_value=["x"])
            with pytest.raises(HTTPException) as exc:
                await mcp_routes.mcp_resources_list("charts", request)
            assert exc.value.status_code == 400

            request.json = AsyncMock(return_value={"cursor": 1})
            with pytest.raises(HTTPException) as exc2:
                await mcp_routes.mcp_resources_list("charts", request)
            assert exc2.value.status_code == 400

    @pytest.mark.asyncio
    async def test_templates_list_validation_and_dict_error(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.headers = {"authorization": "Bearer tok"}

        with patch(
            "deep_agent.aegra.mcp_routes._authenticated_user_id",
            new_callable=AsyncMock,
            return_value="user-1",
        ):
            request.json = AsyncMock(side_effect=ValueError("x"))
            with patch(
                "deep_agent.aegra.mcp_host.list_resource_templates",
                new_callable=AsyncMock,
                return_value={"resourceTemplates": []},
            ) as mock_list:
                response = await mcp_routes.mcp_resource_templates_list(
                    "charts", request
                )
            assert response.status_code == 200
            mock_list.assert_awaited_once()

            request.json = AsyncMock(return_value=["bad"])
            with pytest.raises(HTTPException):
                await mcp_routes.mcp_resource_templates_list("charts", request)

            request.json = AsyncMock(return_value={"cursor": False})
            with pytest.raises(HTTPException):
                await mcp_routes.mcp_resource_templates_list("charts", request)

            request.json = AsyncMock(return_value={})
            with patch(
                "deep_agent.aegra.mcp_host.list_resource_templates",
                new_callable=AsyncMock,
                side_effect=HTTPException(
                    status_code=401,
                    detail={"error": "authorization_required"},
                ),
            ):
                err = await mcp_routes.mcp_resource_templates_list("charts", request)
            assert err.status_code == 401

    @pytest.mark.asyncio
    async def test_resources_read_invalid_json_and_string_detail(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.headers = {}

        with patch(
            "deep_agent.aegra.mcp_routes._authenticated_user_id",
            new_callable=AsyncMock,
            return_value="user-1",
        ):
            request.json = AsyncMock(side_effect=ValueError("bad"))
            with pytest.raises(HTTPException) as exc:
                await mcp_routes.mcp_resources_read("charts", request)
            assert exc.value.status_code == 400

            request.json = AsyncMock(return_value={"uri": "ui://x"})
            with (
                patch(
                    "deep_agent.aegra.mcp_host.read_resource",
                    new_callable=AsyncMock,
                    side_effect=HTTPException(status_code=404, detail="missing"),
                ),
                pytest.raises(HTTPException) as exc2,
            ):
                await mcp_routes.mcp_resources_read("charts", request)
            assert exc2.value.detail == "missing"

    @pytest.mark.asyncio
    async def test_tools_call_defaults_arguments_and_rejects_non_object(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.headers = {"authorization": "Bearer tok"}

        with patch(
            "deep_agent.aegra.mcp_routes._authenticated_user_id",
            new_callable=AsyncMock,
            return_value="user-1",
        ):
            request.json = AsyncMock(return_value={"name": "t"})
            with patch(
                "deep_agent.aegra.mcp_host.call_app_tool",
                new_callable=AsyncMock,
                return_value={"content": []},
            ) as mock_call:
                response = await mcp_routes.mcp_tools_call("charts", request)
            assert response.status_code == 200
            mock_call.assert_awaited_once_with(
                "charts",
                "t",
                {},
                user_id="user-1",
                sso_token="tok",
            )

            request.json = AsyncMock(return_value=["nope"])
            with pytest.raises(HTTPException) as exc:
                await mcp_routes.mcp_tools_call("charts", request)
            assert exc.value.status_code == 400

    @pytest.mark.asyncio
    async def test_resource_templates_list_route(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.json = AsyncMock(return_value={"cursor": "c1"})
        request.headers = {"authorization": "Bearer tok"}

        with (
            patch(
                "deep_agent.aegra.mcp_routes._authenticated_user_id",
                new_callable=AsyncMock,
                return_value="user-1",
            ),
            patch(
                "deep_agent.aegra.mcp_host.list_resource_templates",
                new_callable=AsyncMock,
                return_value={"resourceTemplates": []},
            ) as mock_list,
        ):
            response = await mcp_routes.mcp_resource_templates_list("charts", request)

        assert response.status_code == 200
        mock_list.assert_awaited_once_with(
            "charts",
            cursor="c1",
            user_id="user-1",
            sso_token="tok",
        )

    @pytest.mark.asyncio
    async def test_tools_list_rejects_non_object_body(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.json = AsyncMock(return_value=["not", "an", "object"])
        request.headers = {}

        with (
            patch(
                "deep_agent.aegra.mcp_routes._authenticated_user_id",
                new_callable=AsyncMock,
                return_value="user-1",
            ),
            pytest.raises(HTTPException) as exc,
        ):
            await mcp_routes.mcp_tools_list("charts", request)

        assert exc.value.status_code == 400
        assert "object" in str(exc.value.detail)

    @pytest.mark.asyncio
    async def test_tools_list_rejects_non_string_cursor(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.json = AsyncMock(return_value={"cursor": 123})
        request.headers = {}

        with (
            patch(
                "deep_agent.aegra.mcp_routes._authenticated_user_id",
                new_callable=AsyncMock,
                return_value="user-1",
            ),
            pytest.raises(HTTPException) as exc,
        ):
            await mcp_routes.mcp_tools_list("charts", request)

        assert exc.value.status_code == 400

    @pytest.mark.asyncio
    async def test_tools_call_rejects_invalid_json(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.json = AsyncMock(side_effect=ValueError("bad json"))
        request.headers = {}

        with (
            patch(
                "deep_agent.aegra.mcp_routes._authenticated_user_id",
                new_callable=AsyncMock,
                return_value="user-1",
            ),
            pytest.raises(HTTPException) as exc,
        ):
            await mcp_routes.mcp_tools_call("charts", request)

        assert exc.value.status_code == 400

    @pytest.mark.asyncio
    async def test_tools_call_rejects_non_object_arguments(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.json = AsyncMock(return_value={"name": "t", "arguments": "nope"})
        request.headers = {}

        with (
            patch(
                "deep_agent.aegra.mcp_routes._authenticated_user_id",
                new_callable=AsyncMock,
                return_value="user-1",
            ),
            pytest.raises(HTTPException) as exc,
        ):
            await mcp_routes.mcp_tools_call("charts", request)

        assert exc.value.status_code == 400

    @pytest.mark.asyncio
    async def test_tools_call_reraises_string_http_detail(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.json = AsyncMock(return_value={"name": "t", "arguments": {}})
        request.headers = {"authorization": "Bearer tok"}

        with (
            patch(
                "deep_agent.aegra.mcp_routes._authenticated_user_id",
                new_callable=AsyncMock,
                return_value="user-1",
            ),
            patch(
                "deep_agent.aegra.mcp_host.call_app_tool",
                new_callable=AsyncMock,
                side_effect=HTTPException(status_code=404, detail="Tool not found"),
            ),
            pytest.raises(HTTPException) as exc,
        ):
            await mcp_routes.mcp_tools_call("charts", request)

        assert exc.value.status_code == 404
        assert exc.value.detail == "Tool not found"

    @pytest.mark.asyncio
    async def test_resources_read_rejects_non_object_body(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.json = AsyncMock(return_value="uri://x")
        request.headers = {}

        with (
            patch(
                "deep_agent.aegra.mcp_routes._authenticated_user_id",
                new_callable=AsyncMock,
                return_value="user-1",
            ),
            pytest.raises(HTTPException) as exc,
        ):
            await mcp_routes.mcp_resources_read("charts", request)

        assert exc.value.status_code == 400

    @pytest.mark.asyncio
    async def test_mcp_connect_route(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.headers = {}

        with (
            patch(
                "deep_agent.aegra.mcp_routes._authenticated_user_id",
                new_callable=AsyncMock,
                return_value="user-1",
            ),
            patch(
                "deep_agent.aegra.mcp_oauth_handlers.handle_mcp_connect",
                new_callable=AsyncMock,
                return_value={"authorization_url": "https://idp/auth"},
            ) as mock_connect,
        ):
            response = await mcp_routes.mcp_connect("charts", request)

        assert response.status_code == 200
        mock_connect.assert_awaited_once_with("user-1", "charts", caller_origin=None)

    @pytest.mark.asyncio
    async def test_mcp_status_route(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.headers = {}

        with (
            patch(
                "deep_agent.aegra.mcp_routes._authenticated_user_id",
                new_callable=AsyncMock,
                return_value="user-1",
            ),
            patch(
                "deep_agent.aegra.mcp_oauth_handlers.handle_mcp_status",
                new_callable=AsyncMock,
                return_value={"connected": True},
            ) as mock_status,
        ):
            response = await mcp_routes.mcp_status("charts", request)

        assert response.status_code == 200
        mock_status.assert_awaited_once_with("user-1", "charts")

    @pytest.mark.asyncio
    async def test_mcp_connections_route(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.headers = {}
        payload = {
            "connections": [
                {
                    "mcp_name": "charts",
                    "auth_mode": "oauth",
                    "description": "Charts",
                    "connected": True,
                }
            ]
        }

        with (
            patch(
                "deep_agent.aegra.mcp_routes._authenticated_user_id",
                new_callable=AsyncMock,
                return_value="user-1",
            ),
            patch(
                "deep_agent.aegra.mcp_oauth_handlers.handle_mcp_connections",
                new_callable=AsyncMock,
                return_value=payload,
            ) as mock_connections,
        ):
            response = await mcp_routes.mcp_connections(request)

        assert response.status_code == 200
        mock_connections.assert_awaited_once_with("user-1")

    @pytest.mark.asyncio
    async def test_mcp_disconnect_route(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.headers = {}

        with (
            patch(
                "deep_agent.aegra.mcp_routes._authenticated_user_id",
                new_callable=AsyncMock,
                return_value="user-1",
            ),
            patch(
                "deep_agent.aegra.mcp_oauth_handlers.handle_mcp_disconnect",
                new_callable=AsyncMock,
                return_value={"mcp_name": "charts", "connected": False},
            ) as mock_disconnect,
        ):
            response = await mcp_routes.mcp_disconnect("charts", request)

        assert response.status_code == 200
        mock_disconnect.assert_awaited_once_with("user-1", "charts")

    @pytest.mark.asyncio
    async def test_mcp_oauth_callback_route(self):
        from fastapi.responses import HTMLResponse

        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        html = HTMLResponse("<html>ok</html>")

        with patch(
            "deep_agent.aegra.mcp_oauth_handlers.handle_mcp_oauth_callback",
            new_callable=AsyncMock,
            return_value=html,
        ) as mock_cb:
            response = await mcp_routes.mcp_oauth_callback(request, code="c", state="s")

        assert response is html
        # error/error_description were added to the route so a declined
        # consent can be told apart from a malformed request (RFC 6749
        # 4.1.2.1). They are forwarded as None on the success path.
        mock_cb.assert_awaited_once_with(
            "c", "s", request, error=None, error_description=None
        )

    async def test_mcp_oauth_callback_route_forwards_an_idp_error(self):
        from fastapi.responses import HTMLResponse

        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        html = HTMLResponse("<html>cancelled</html>")

        with patch(
            "deep_agent.aegra.mcp_oauth_handlers.handle_mcp_oauth_callback",
            new_callable=AsyncMock,
            return_value=html,
        ) as mock_cb:
            response = await mcp_routes.mcp_oauth_callback(
                request, error="access_denied", error_description="user said no"
            )

        assert response is html
        mock_cb.assert_awaited_once_with(
            None, None, request, error="access_denied", error_description="user said no"
        )

    @pytest.mark.asyncio
    async def test_get_agent_info(self):
        from deep_agent.aegra import mcp_routes

        with (
            patch(
                "deep_agent.aegra.mcp_oauth_handlers.agent_config.get_mcp_servers",
                return_value={
                    "charts": {"enabled": True, "auth_mode": "oauth"},
                    "off": {"enabled": False, "auth_mode": "oauth"},
                    "sso": {"enabled": True, "auth_mode": "sso"},
                    "dcr": {"enabled": True, "auth_mode": "dcr"},
                },
            ),
            patch("deep_agent.aegra.mcp_oauth_handlers.settings") as mock_settings,
            patch(
                "deep_agent.aegra.mcp_routes.agent_config.get_name",
                return_value="demo-agent",
            ),
        ):
            mock_settings.MCP_DCR_ENABLED = True
            info = await mcp_routes.get_agent_info()

        assert info["name"] == "demo-agent"
        assert info["oauth_mcps"] == ["charts", "dcr"]


class TestRouteAuthHelpers:
    @pytest.mark.asyncio
    async def test_authenticated_user_id_bypasses_when_auth_disabled(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.headers = {}

        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
            patch("deep_agent.aegra.auth.ENVIRONMENT", "development"),
            patch("deep_agent.aegra.auth.DEV_USER_ID", "dev-user"),
        ):
            user_id = await mcp_routes._authenticated_user_id(request)

        assert user_id == "dev-user"

    @pytest.mark.asyncio
    async def test_authenticated_user_id_blocks_prod_bypass(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.headers = {}

        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", False),
            patch("deep_agent.aegra.auth.ENVIRONMENT", "production"),
            pytest.raises(HTTPException) as exc,
        ):
            await mcp_routes._authenticated_user_id(request)

        assert exc.value.status_code == 500

    @pytest.mark.asyncio
    async def test_authenticated_user_id_requires_bearer_when_auth_on(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.headers = {}

        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", True),
            patch("deep_agent.aegra.auth.ENVIRONMENT", "development"),
            pytest.raises(HTTPException) as exc,
        ):
            await mcp_routes._authenticated_user_id(request)

        assert exc.value.status_code == 401

    @pytest.mark.asyncio
    async def test_authenticated_user_id_decodes_bearer(self):
        from deep_agent.aegra import mcp_routes

        request = MagicMock()
        request.headers = {"authorization": "Bearer abc.def"}

        with (
            patch("deep_agent.aegra.auth.ENABLE_AUTH", True),
            patch("deep_agent.aegra.auth.ENVIRONMENT", "development"),
            patch(
                "deep_agent.aegra.auth._decode_token",
                return_value={"sub": "user-42"},
            ),
        ):
            user_id = await mcp_routes._authenticated_user_id(request)

        assert user_id == "user-42"

    def test_sso_bearer_from_request(self):
        from deep_agent.aegra import mcp_routes

        with_tok = MagicMock()
        with_tok.headers = {"authorization": "Bearer secret"}
        empty = MagicMock()
        empty.headers = {"authorization": "Bearer "}
        missing = MagicMock()
        missing.headers = {}

        assert mcp_routes._sso_bearer_from_request(with_tok) == "secret"
        assert mcp_routes._sso_bearer_from_request(empty) is None
        assert mcp_routes._sso_bearer_from_request(missing) is None

    def test_http_exception_response_only_for_dict_detail(self):
        from deep_agent.aegra import mcp_routes

        as_json = mcp_routes._http_exception_response(
            HTTPException(status_code=401, detail={"error": "authorization_required"})
        )
        assert as_json is not None
        assert as_json.status_code == 401

        assert (
            mcp_routes._http_exception_response(
                HTTPException(status_code=400, detail="plain")
            )
            is None
        )


class TestResolveBearer:
    @pytest.mark.asyncio
    async def test_needs_authorization_maps_to_401(self):
        from deep_agent.aegra.mcp_auth import NeedsAuthorization

        with (
            patch(
                "deep_agent.aegra.mcp_host._resolve_connection_token",
                new_callable=AsyncMock,
                side_effect=NeedsAuthorization("charts", "/mcp/charts/connect"),
            ),
            patch(
                "deep_agent.aegra.mcp_auth.get_mcp_credential_resolver",
            ) as mock_resolver,
            pytest.raises(HTTPException) as exc,
        ):
            mock_resolver.return_value.connect_url.return_value = "/mcp/charts/connect"
            await _resolve_bearer(
                "charts",
                _server_cfg(auth=True, auth_mode="oauth"),
                user_id="u1",
                sso_token=None,
            )

        assert exc.value.status_code == 401
        assert exc.value.detail["error"] == "authorization_required"

    @pytest.mark.asyncio
    async def test_auth_not_required_returns_bearer(self):
        with patch(
            "deep_agent.aegra.mcp_host._resolve_connection_token",
            new_callable=AsyncMock,
            return_value=None,
        ):
            bearer = await _resolve_bearer(
                "charts",
                _server_cfg(auth=False),
                user_id="u1",
                sso_token=None,
            )
        assert bearer is None

    @pytest.mark.asyncio
    async def test_sso_missing_bearer_raises(self):
        with (
            patch(
                "deep_agent.aegra.mcp_host._resolve_connection_token",
                new_callable=AsyncMock,
                return_value=None,
            ),
            pytest.raises(HTTPException) as exc,
        ):
            await _resolve_bearer(
                "charts",
                _server_cfg(auth=True, auth_mode="sso"),
                user_id="u1",
                sso_token=None,
            )
        assert exc.value.status_code == 401
        assert "SSO" in str(exc.value.detail)

    @pytest.mark.asyncio
    async def test_api_key_missing_raises_500(self):
        with (
            patch(
                "deep_agent.aegra.mcp_host._resolve_connection_token",
                new_callable=AsyncMock,
                return_value=None,
            ),
            pytest.raises(HTTPException) as exc,
        ):
            await _resolve_bearer(
                "charts",
                _server_cfg(auth=True, auth_mode="api_key"),
                user_id="u1",
                sso_token=None,
            )
        assert exc.value.status_code == 500

    @pytest.mark.asyncio
    async def test_oauth_dcr_missing_bearer_raises_401(self):
        with (
            patch(
                "deep_agent.aegra.mcp_host._resolve_connection_token",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "deep_agent.aegra.mcp_auth.get_mcp_credential_resolver",
            ) as mock_resolver,
            pytest.raises(HTTPException) as exc,
        ):
            mock_resolver.return_value.connect_url.return_value = "/mcp/dcr-mcp/connect"
            await _resolve_bearer(
                "dcr-mcp",
                _server_cfg(auth=True, auth_mode="dcr"),
                user_id="u1",
                sso_token=None,
            )
        assert exc.value.status_code == 401
        assert exc.value.detail["error"] == "authorization_required"
        assert exc.value.detail["connect_url"] == "/mcp/dcr-mcp/connect"


class TestMcpSession:
    @pytest.mark.asyncio
    async def test_session_timeout_returns_503(self):
        from deep_agent.aegra.mcp_host import mcp_session

        with (
            patch(
                "deep_agent.aegra.mcp_host._get_server_configs",
                return_value={"slow-mcp": _server_cfg(timeout=0.01)},
            ),
            patch(
                "deep_agent.aegra.mcp_host._resolve_bearer",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "deep_agent.aegra.mcp_host.MultiServerMCPClient",
            ) as mock_client_cls,
        ):

            @asynccontextmanager
            async def _hanging_session(_name):
                import asyncio

                await asyncio.sleep(10)
                yield MagicMock()  # pragma: no cover

            client = MagicMock()
            client.session = _hanging_session
            mock_client_cls.return_value = client

            with pytest.raises(HTTPException) as exc:
                async with mcp_session("slow-mcp", user_id="u1", sso_token=None):
                    pass  # pragma: no cover

        assert exc.value.status_code == 503

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("status", "expected"), [(429, 429), (502, 503)])
    async def test_nested_upstream_error_preserves_retry_after(self, status, expected):
        from deep_agent.aegra.mcp_host import mcp_session
        from deep_agent.aegra.mcp_routes import _http_exception_response

        request = httpx.Request("POST", "https://example.test/mcp")
        response = httpx.Response(
            status, request=request, headers={"Retry-After": "30"}
        )

        @asynccontextmanager
        async def failing_session(_name):
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise ExceptionGroup(
                    "outer", [ExceptionGroup("inner", [exc])]
                ) from None
            yield  # pragma: no cover

        with (
            patch(
                "deep_agent.aegra.mcp_host._get_server_configs",
                return_value={"rate-limited": _server_cfg()},
            ),
            patch(
                "deep_agent.aegra.mcp_host.MultiServerMCPClient",
                return_value=MagicMock(session=failing_session),
            ),
            pytest.raises(HTTPException) as exc,
        ):
            async with mcp_session("rate-limited", user_id="u1", sso_token=None):
                pytest.fail("Upstream initialization should fail")

        reply = _http_exception_response(exc.value)
        assert reply is not None
        assert reply.status_code == expected
        assert reply.headers["Retry-After"] == "30"

    @pytest.mark.asyncio
    async def test_session_generic_error_raises_and_logs(self, caplog):
        """mcp_session logs an error on generic Exception."""
        import logging

        from deep_agent.aegra.mcp_host import mcp_session

        with (
            patch(
                "deep_agent.aegra.mcp_host._get_server_configs",
                return_value={"bad-mcp": _server_cfg()},
            ),
            patch(
                "deep_agent.aegra.mcp_host._resolve_bearer",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "deep_agent.aegra.mcp_host.MultiServerMCPClient",
            ) as mock_client_cls,
            caplog.at_level(logging.ERROR),
        ):

            @asynccontextmanager
            async def _failing_session(_name):
                raise ConnectionError("transport failed")
                yield  # pragma: no cover

            client = MagicMock()
            client.session = _failing_session
            mock_client_cls.return_value = client

            with pytest.raises(ConnectionError, match="transport failed"):
                async with mcp_session("bad-mcp", user_id="u1", sso_token=None):
                    pass  # pragma: no cover

        error_records = [
            r
            for r in caplog.records
            if r.levelno == logging.ERROR and "session failed" in r.message
        ]
        assert len(error_records) == 1


class TestListToolsAndFindTool:
    @pytest.mark.asyncio
    async def test_list_tools_caches_per_credential_and_cursor(self):
        tool = types.Tool(
            name="show_chart",
            inputSchema={"type": "object"},
        )
        session = MagicMock()
        session.list_tools = AsyncMock(return_value=types.ListToolsResult(tools=[tool]))

        with (
            patch(
                "deep_agent.aegra.mcp_host._get_server_configs",
                return_value={"charts": _server_cfg()},
            ),
            patch(
                "deep_agent.aegra.mcp_host._resolve_connection_token",
                new_callable=AsyncMock,
                side_effect=["token-a", "token-a", "token-a", "token-b"],
            ),
            patch(
                "deep_agent.aegra.mcp_host.MultiServerMCPClient",
            ) as mock_client_cls,
        ):
            client = MagicMock()
            client.session = lambda _name: _fake_session(session)
            mock_client_cls.return_value = client

            result = await list_tools(
                "charts",
                cursor=None,
                user_id="u1",
                sso_token=None,
            )
            cached = await list_tools("charts", user_id="u1", sso_token=None)
            assert cached == result
            session.list_tools.assert_awaited_once_with(cursor=None)
            await list_tools("charts", cursor="next", user_id="u1", sso_token=None)
            await list_tools("charts", user_id="u1", sso_token=None)

        assert result["tools"][0]["name"] == "show_chart"
        assert [
            call.kwargs["cursor"] for call in session.list_tools.await_args_list
        ] == [None, "next", None]

    @pytest.mark.asyncio
    async def test_find_mcp_tool_paginates(self):
        page1 = types.ListToolsResult(
            tools=[types.Tool(name="a", inputSchema={"type": "object"})],
            nextCursor="page2",
        )
        page2 = types.ListToolsResult(
            tools=[types.Tool(name="target", inputSchema={"type": "object"})],
        )
        session = MagicMock()
        session.list_tools = AsyncMock(side_effect=[page1, page2])

        found = await _find_mcp_tool(session, "target")
        assert found is not None
        assert found.name == "target"
        assert session.list_tools.await_count == 2

    @pytest.mark.asyncio
    async def test_find_mcp_tool_returns_none(self):
        session = MagicMock()
        session.list_tools = AsyncMock(
            return_value=types.ListToolsResult(
                tools=[types.Tool(name="other", inputSchema={"type": "object"})]
            )
        )
        assert await _find_mcp_tool(session, "missing") is None

    @pytest.mark.asyncio
    async def test_find_mcp_tool_stops_after_max_pages(self):
        from deep_agent.aegra import mcp_host

        endless = types.ListToolsResult(
            tools=[types.Tool(name="other", inputSchema={"type": "object"})],
            nextCursor="again",
        )
        session = MagicMock()
        session.list_tools = AsyncMock(return_value=endless)

        assert await _find_mcp_tool(session, "missing") is None
        assert session.list_tools.await_count == mcp_host._MAX_TOOLS_LIST_PAGES


# ---------------------------------------------------------------------------
# Flexible API-key placement
# ---------------------------------------------------------------------------


class TestApiKeyPlacement:
    """_build_server_config honours api_key_name / api_key_location."""

    @staticmethod
    def _cfg(**extra):
        return {
            "url": "https://x.example.com/mcp",
            "transport": "streamable_http",
            "auth": True,
            "ssl_verify": True,
            **extra,
        }

    def test_defaults_to_authorization_bearer(self):
        from deep_agent.aegra.mcp import _build_server_config

        cfg = _build_server_config(self._cfg(auth_mode="api_key"), "tok-123")
        assert cfg["headers"]["Authorization"] == "Bearer tok-123"

    def test_sso_mode_unaffected(self):
        from deep_agent.aegra.mcp import _build_server_config

        cfg = _build_server_config(self._cfg(auth_mode="sso"), "tok-123")
        assert cfg["headers"]["Authorization"] == "Bearer tok-123"

    def test_custom_header_name_sends_raw_key(self):
        from deep_agent.aegra.mcp import _build_server_config

        cfg = _build_server_config(
            self._cfg(
                auth_mode="api_key",
                api_key_name="X-API-Key",
                api_key_location="header",
            ),
            "secret-key",
        )
        assert cfg["headers"]["X-API-Key"] == "secret-key"
        assert "Authorization" not in cfg["headers"]

    def test_query_location_appends_to_url(self):
        from deep_agent.aegra.mcp import _build_server_config

        cfg = _build_server_config(
            self._cfg(
                auth_mode="api_key",
                api_key_name="apikey",
                api_key_location="query",
            ),
            "secret-key",
        )
        assert cfg["url"] == "https://x.example.com/mcp?apikey=secret-key"
        assert "Authorization" not in cfg["headers"]
        assert "apikey" not in cfg["headers"]

    def test_query_location_preserves_existing_query(self):
        from deep_agent.aegra.mcp import _build_server_config

        cfg = _build_server_config(
            self._cfg(
                url="https://x.example.com/mcp?v=2",
                auth_mode="api_key",
                api_key_name="apikey",
                api_key_location="query",
            ),
            "k",
        )
        assert cfg["url"] == "https://x.example.com/mcp?v=2&apikey=k"

    def test_removed_body_location_falls_back_to_header(self):
        """Body was removed as an option; an old config must still work."""
        from deep_agent.aegra.mcp import _build_server_config

        cfg = _build_server_config(
            self._cfg(
                auth_mode="api_key",
                api_key_name="X-API-Key",
                api_key_location="body",
            ),
            "secret-key",
        )
        assert cfg["headers"]["X-API-Key"] == "secret-key"

    def test_unknown_location_falls_back_to_header(self):
        from deep_agent.aegra.mcp import _build_server_config

        cfg = _build_server_config(
            self._cfg(
                auth_mode="api_key",
                api_key_name="X-API-Key",
                api_key_location="cookie",
            ),
            "secret-key",
        )
        assert cfg["headers"]["X-API-Key"] == "secret-key"

    def test_no_token_means_no_auth_headers(self):
        from deep_agent.aegra.mcp import _build_server_config

        cfg = _build_server_config(
            self._cfg(auth_mode="api_key", api_key_name="X-API-Key"), None
        )
        assert "X-API-Key" not in cfg["headers"]
        assert "Authorization" not in cfg["headers"]
