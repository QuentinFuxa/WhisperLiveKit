"""Shared authentication helpers for HTTP and WebSocket APIs."""

import logging
import re
from typing import Optional

from fastapi import WebSocket

_QUERY_TOKEN = re.compile(r"(?<=[?&]token=)[^&\s\"']+")


class _QueryTokenFilter(logging.Filter):
    """Replace the value of a ``token`` query parameter in a log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = _QUERY_TOKEN.sub("***", record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(
                _QUERY_TOKEN.sub("***", arg) if isinstance(arg, str) else arg
                for arg in record.args
            )
        return True


def keep_query_tokens_out_of_server_logs() -> None:
    """Uvicorn logs every request line with its query string, ``?token=`` included."""
    for name in ("uvicorn.error", "uvicorn.access"):
        server_logger = logging.getLogger(name)
        if not any(isinstance(item, _QueryTokenFilter) for item in server_logger.filters):
            server_logger.addFilter(_QueryTokenFilter())


def websocket_token(websocket: WebSocket) -> Optional[str]:
    """Read WLK query auth plus Bearer or Deepgram-style Token headers."""
    candidate = websocket.query_params.get("token")
    if candidate:
        return candidate
    auth = websocket.headers.get("authorization") or ""
    scheme, _, value = auth.partition(" ")
    if scheme.lower() in {"bearer", "token"}:
        return value.strip() or None
    return None
