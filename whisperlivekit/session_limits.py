"""Admission control before WebSocket handlers allocate session resources."""

import logging

from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger(__name__)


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
            rejection = "maximum concurrent sessions reached"
        elif 0 < self.max_sessions_per_client <= self.active_by_client.get(host, 0):
            # One client must not be able to hold every slot of the worker.
            rejection = "maximum concurrent sessions per client reached"
        else:
            rejection = None
        if rejection is not None:
            logger.warning("WebSocket rejected: %s (client=%s)", rejection, host)
            # Closing before accept rejects the HTTP upgrade (HTTP 403).
            await send({
                "type": "websocket.close", "code": 1013,
                "reason": rejection.capitalize(),
            })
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
