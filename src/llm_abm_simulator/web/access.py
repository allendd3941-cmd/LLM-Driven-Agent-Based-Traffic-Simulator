"""access.py — 連線存取控制。

- Host / Origin（一律啟用）：Host 須在允許清單（預設只有本機名稱，``ALLOWED_HOSTS`` 逗號分隔加主機，
  ``*`` 關閉），擋 DNS rebinding；``/ws`` 的 Origin 須與 Host 同源，擋惡意網頁連進本機 WebSocket。
- Demo token（選用，``DEMO_TOKEN``）：``/ws`` 須帶 ``?token=``，修改型 HTTP 端點須帶
  ``X-Demo-Token`` header（或 ``?token=``）；唯讀 GET 不需要。未設＝不檢查。token 不寫進 log。
"""

from __future__ import annotations

import hmac
import logging
import os
import re
from urllib.parse import urlsplit

from fastapi import HTTPException, Request
from starlette.requests import HTTPConnection

# token 錯誤時 /ws 的 close code；前端收到此 code 不自動重連（重連也只會再被拒）
AUTH_CLOSE_CODE = 4003
TOKEN_HEADER = "X-Demo-Token"

# Host / Origin 不合時 /ws 的 close code（policy violation）
ORIGIN_CLOSE_CODE = 1008
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

_TOKEN_IN_URL = re.compile(r"([?&]token=)[^&\s\"']*", re.IGNORECASE)


def _hostname(netloc: str) -> str:
    """``host[:port]`` / ``[ipv6]:port`` → 小寫主機名。"""
    netloc = netloc.strip().lower()
    if netloc.startswith("["):
        return netloc[1:netloc.find("]")] if "]" in netloc else netloc
    return netloc.rsplit(":", 1)[0] if netloc.count(":") == 1 else netloc


def host_ok(conn: HTTPConnection) -> bool:
    """Host header 在允許清單內（本機名稱 + ``ALLOWED_HOSTS``；含 ``*`` 則不檢查）。"""
    extra = {h.strip().lower() for h in os.getenv("ALLOWED_HOSTS", "").split(",") if h.strip()}
    if "*" in extra:
        return True
    return _hostname(conn.headers.get("host", "")) in (_LOOPBACK_HOSTS | extra)


def origin_ok(conn: HTTPConnection) -> bool:
    """瀏覽器連線的 Origin 須與 Host 同源；沒有 Origin（非瀏覽器客戶端）放行。"""
    origin = conn.headers.get("origin")
    if origin is None:
        return True
    return urlsplit(origin).netloc.lower() == conn.headers.get("host", "").strip().lower()


def configured_token() -> str:
    """目前設定的 token（每次讀環境變數；空字串＝未啟用）。"""
    return os.getenv("DEMO_TOKEN", "").strip()


def token_ok(conn: HTTPConnection) -> bool:
    """未啟用 → True；啟用時 header 或 query 的 token 須相符（hmac.compare_digest，常數時間比較）。"""
    expected = configured_token()
    if not expected:
        return True
    provided = conn.headers.get(TOKEN_HEADER) or conn.query_params.get("token") or ""
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


async def require_token(request: Request) -> None:
    """FastAPI dependency：給修改型 HTTP 端點用。未帶 token → 401、帶錯 → 403（訊息不含 token）。"""
    if token_ok(request):
        return
    if not (request.headers.get(TOKEN_HEADER) or request.query_params.get("token")):
        raise HTTPException(status_code=401, detail="demo token required")
    raise HTTPException(status_code=403, detail="invalid demo token")


class _RedactTokenFilter(logging.Filter):
    """把 log 參數/訊息中的 ``token=...`` 換成 ``token=***``。

    uvicorn 的 access log / WebSocket accepted 行會印出含 query string 的路徑；
    逐一替換 record.args 的字串參數、保留 tuple 結構（formatter 會解包它）。
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(_TOKEN_IN_URL.sub(r"\1***", a) if isinstance(a, str) else a
                                for a in record.args)
        if isinstance(record.msg, str):
            record.msg = _TOKEN_IN_URL.sub(r"\1***", record.msg)
        return True


def redact_token_filter() -> logging.Filter:
    return _RedactTokenFilter()


def install_log_redaction() -> None:
    """在 uvicorn 的 logger 掛上遮蔽 filter（可重複呼叫，不重複掛）。"""
    for name in ("uvicorn.access", "uvicorn.error"):
        lg = logging.getLogger(name)
        if not any(isinstance(f, _RedactTokenFilter) for f in lg.filters):
            lg.addFilter(_RedactTokenFilter())
