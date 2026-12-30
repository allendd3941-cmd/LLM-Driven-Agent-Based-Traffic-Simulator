"""Per-connection logging context (session id).

Each WebSocket connection stores a short id in a contextvar, and a logging.Filter adds it to every log
record (``[sess xxxx]``). ``asyncio.to_thread`` copies the context, so logs from the engine thread carry
the same id.
"""

from __future__ import annotations

import contextvars
import logging

session_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("sid", default="----")


class SessionIdFilter(logging.Filter):
    """Set record.sid to the current session id, for %(sid)s in the formatter."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.sid = session_id_var.get()
        return True
