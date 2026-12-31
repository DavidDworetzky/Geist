from __future__ import annotations

from collections.abc import Collection

from fastapi import HTTPException
from starlette.datastructures import MutableHeaders
from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.security.operator import authenticate_operator


DEFAULT_OPERATOR_AUTH_EXEMPT_PATHS = frozenset(
    {
        "/health",
        "/health/live",
        "/health/ready",
        "/docs",
        "/docs/oauth2-redirect",
        "/openapi.json",
        "/redoc",
        # This route validates single-use state and an HttpOnly browser cookie.
        "/api/v1/mcp/oauth/callback",
    }
)


class OperatorAuthenticationMiddleware:
    """Require a request principal across the HTTP and WebSocket surface."""

    def __init__(
        self,
        app: ASGIApp,
        exempt_paths: Collection[str] = DEFAULT_OPERATOR_AUTH_EXEMPT_PATHS,
    ) -> None:
        self.app = app
        self.exempt_paths = frozenset(exempt_paths)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return
        if scope.get("path") in self.exempt_paths:
            await self.app(scope, receive, send)
            return

        if scope["type"] == "http" and scope["path"].startswith("/api/v1/internal/memory-sync/"):
            send = _no_store(send)

        try:
            authenticate_operator(HTTPConnection(scope))
        except HTTPException as error:
            if scope["type"] == "http":
                response = JSONResponse(
                    {"detail": error.detail},
                    status_code=error.status_code,
                    headers=error.headers,
                )
                await response(scope, receive, send)
            else:
                await _close_websocket(send, error)
            return

        await self.app(scope, receive, send)


def _no_store(send: Send) -> Send:
    async def send_response(message: Message) -> None:
        if message["type"] == "http.response.start":
            MutableHeaders(scope=message)["Cache-Control"] = "no-store"
        await send(message)

    return send_response


async def _close_websocket(send: Send, error: HTTPException) -> None:
    code = 4401 if error.status_code == 401 else 4403 if error.status_code == 403 else 1011
    message: Message = {
        "type": "websocket.close",
        "code": code,
        "reason": str(error.detail),
    }
    await send(message)
