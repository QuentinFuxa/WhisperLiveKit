"""Admission control before WebSocket handlers allocate session resources."""

import logging
from typing import Mapping, Optional

from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.websockets import WebSocket

logger = logging.getLogger(__name__)


async def deny_upgrade(
    websocket: WebSocket,
    *,
    status_code: int,
    reason: str,
    close_code: int,
    headers: Optional[Mapping[str, str]] = None,
) -> None:
    """Refuse a WebSocket upgrade with an HTTP status that says why.

    A reverse proxy only sees the handshake response, so the status is what
    lets it tell a wrong token from a full server. Servers without the ASGI
    denial extension can only close before accept, which answers HTTP 403
    whatever the cause.
    """
    if "websocket.http.response" in websocket.scope.get("extensions", {}):
        await websocket.send_denial_response(
            PlainTextResponse(reason, status_code=status_code, headers=headers)
        )
    else:
        await websocket.close(code=close_code, reason=reason)


class WebSocketSessionLimitMiddleware:
    """Bound WebSocket handlers, including their cleanup, within one app/worker."""

    def __init__(self, app: ASGIApp, max_sessions: int, max_sessions_per_client: int = 0):
        self.app = app
        self.max_sessions = max_sessions
        # 0 leaves the per-client share unbounded.
        self.max_sessions_per_client = max_sessions_per_client
        self.active_sessions = 0
        self.active_by_client: dict[str, int] = {}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "websocket":
            await self.app(scope, receive, send)
            return
        # Uvicorn has already applied trusted proxy headers to the peer address.
        client = scope.get("client")
        host = client[0] if client else "unknown"
        # No await between admission and reservation: handlers on this event
        # loop cannot reserve the same capacity. Each app/worker owns its count.
        if self.active_sessions >= self.max_sessions:
            rejection, status_code = "maximum concurrent sessions reached", 503
        elif 0 < self.max_sessions_per_client <= self.active_by_client.get(host, 0):
            # One client must not be able to hold every slot of the worker.
            rejection, status_code = "maximum concurrent sessions per client reached", 429
        else:
            rejection = None
        if rejection is not None:
            logger.warning("WebSocket rejected: %s (client=%s)", rejection, host)
            await deny_upgrade(
                WebSocket(scope, receive, send),
                status_code=status_code,
                reason=rejection.capitalize(),
                close_code=1013,
            )
            return
        self.active_sessions += 1
        self.active_by_client[host] = self.active_by_client.get(host, 0) + 1
        try:
            await self.app(scope, receive, send)
        finally:
            self.active_sessions -= 1
            remaining = self.active_by_client[host] - 1
            if remaining:
                self.active_by_client[host] = remaining
            else:
                del self.active_by_client[host]
