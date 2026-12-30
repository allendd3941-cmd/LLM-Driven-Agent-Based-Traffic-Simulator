"""Access control for incoming connections.

- Host / Origin (always on): Host must be on the allow-list (loopback names plus the comma-separated
  ``ALLOWED_HOSTS``; ``*`` disables the check), which blocks DNS rebinding. The Origin of ``/ws`` must
  match Host, which blocks other web pages from connecting to a local WebSocket.
- Demo token (optional, ``DEMO_TOKEN``): ``/ws`` requires ``?token=`` and mutating HTTP endpoints
  require the ``X-Demo-Token`` header (or ``?token=``); read-only GETs are open. The token is never
  logged.
"""

from __future__ import annotations

import hmac
import logging
import os
import re
from urllib.parse import urlsplit

from fastapi import HTTPException, Request
from starlette.requests import HTTPConnection

# /ws close code for a bad token; the frontend does not reconnect, as it would be rejected again
AUTH_CLOSE_CODE = 4003
TOKEN_HEADER = "X-Demo-Token"

# /ws close code for a Host / Origin mismatch (policy violation)
ORIGIN_CLOSE_CODE = 1008
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

_TOKEN_IN_URL = re.compile(r"([?&]token=)[^&\s\"']*", re.IGNORECASE)


def _hostname(netloc: str) -> str:
    """Return the lowercase host name from ``host[:port]`` or ``[ipv6]:port``."""
    netloc = netloc.strip().lower()
    if netloc.startswith("["):
        return netloc[1:netloc.find("]")] if "]" in netloc else netloc
    return netloc.rsplit(":", 1)[0] if netloc.count(":") == 1 else netloc


def host_ok(conn: HTTPConnection) -> bool:
    """Return whether Host is a loopback name or listed in ``ALLOWED_HOSTS`` (``*`` allows any host)."""
    extra = {h.strip().lower() for h in os.getenv("ALLOWED_HOSTS", "").split(",") if h.strip()}
    if "*" in extra:
        return True
    return _hostname(conn.headers.get("host", "")) in (_LOOPBACK_HOSTS | extra)


def origin_ok(conn: HTTPConnection) -> bool:
    """Return whether Origin matches Host; a missing Origin (non-browser client) is allowed."""
    origin = conn.headers.get("origin")
    if origin is None:
        return True
    return urlsplit(origin).netloc.lower() == conn.headers.get("host", "").strip().lower()


def configured_token() -> str:
    """Return the current token, read from the environment on every call; empty means disabled."""
    return os.getenv("DEMO_TOKEN", "").strip()


def token_ok(conn: HTTPConnection) -> bool:
    """Return whether the header or query token matches (constant-time comparison); True if disabled."""
    expected = configured_token()
    if not expected:
        return True
    provided = conn.headers.get(TOKEN_HEADER) or conn.query_params.get("token") or ""
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


async def require_token(request: Request) -> None:
    """FastAPI dependency for mutating HTTP endpoints: 401 without a token, 403 for a wrong one."""
    if token_ok(request):
        return
    if not (request.headers.get(TOKEN_HEADER) or request.query_params.get("token")):
        raise HTTPException(status_code=401, detail="demo token required")
    raise HTTPException(status_code=403, detail="invalid demo token")


class _RedactTokenFilter(logging.Filter):
    """Replace ``token=...`` with ``token=***`` in log messages and arguments.

    uvicorn's access and "WebSocket accepted" lines print the path with its query string. String
    arguments are replaced one by one and record.args stays a tuple, because the formatter unpacks it.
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
    """Attach the redaction filter to the uvicorn loggers (idempotent)."""
    for name in ("uvicorn.access", "uvicorn.error"):
        lg = logging.getLogger(name)
        if not any(isinstance(f, _RedactTokenFilter) for f in lg.filters):
            lg.addFilter(_RedactTokenFilter())
