"""logctx.py — 連線層級的 logging 上下文（session id）。

每個 WebSocket 連線設一個短 id（contextvar），由 logging.Filter 注入每行 log（``[sess xxxx]``）。
``asyncio.to_thread`` 會帶著 context，故引擎執行緒的 log 也有同一個 sid。
"""

from __future__ import annotations

import contextvars
import logging

session_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("sid", default="----")


class SessionIdFilter(logging.Filter):
    """把目前連線的 session id 塞進 log record（供 formatter 的 %(sid)s 使用）。"""

    def filter(self, record: logging.LogRecord) -> bool:
        record.sid = session_id_var.get()
        return True
