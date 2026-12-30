"""Optional access token (DEMO_TOKEN), log redaction and Host/Origin checks.

Without a token everything stays open. With one, /ws rejects a missing or wrong token with a dedicated
close code before any session is created (so the active connection is not taken over), state-changing POST
endpoints return 401 or 403, and read-only GET endpoints stay open.
SimulationSession is replaced by a fake; no engine is initialized.
"""

from __future__ import annotations

import importlib
import logging

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

# The web package exports a FastAPI object also named app, so import the module explicitly.
app_mod = importlib.import_module("llm_abm_simulator.web.app")

WS = "ws://localhost:8080"  # TestClient websockets ignore base_url; the full URL sets the Host header
TOKEN = "s3cret-Token_123"
AUTH_CLOSE_CODE = 4003  # token rejected; app.js does not reconnect on this code

# State-changing HTTP endpoints. The requests sent here change nothing (see _body and the client fixture).
MUTATING = ["/api/rag/add", "/api/rag/clear", "/api/rag/toggle", "/api/scenario/upload"]


class _FakeSession:
    """Stand-in for SimulationSession: accept, send one message, close; counts the instances created."""

    created = 0

    def __init__(self, websocket, base_cfg=None) -> None:
        type(self).created += 1
        self.ws = websocket

    async def handle(self) -> None:
        await self.ws.accept()
        await self.ws.send_json({"type": "status", "message": "fake session"})
        await self.ws.close()


@pytest.fixture
def client(monkeypatch):
    from llm_server import rag_store
    # Handlers that do run must not touch the global knowledge base.
    monkeypatch.setattr(rag_store, "clear", lambda: None)
    monkeypatch.setattr(rag_store, "add_text", lambda *a, **k: None)
    monkeypatch.setattr(rag_store, "enabled", rag_store.enabled)
    monkeypatch.setattr(app_mod, "SimulationSession", _FakeSession)
    _FakeSession.created = 0
    monkeypatch.delenv("DEMO_TOKEN", raising=False)
    # No "with" block: skipping the lifespan leaves the package logger configuration alone.
    monkeypatch.delenv("ALLOWED_HOSTS", raising=False)
    return TestClient(app_mod.create_app(), base_url="http://localhost:8080")


def _body(path: str) -> dict:
    # Empty text or key makes the handler answer 400 without writing anything.
    return {"/api/rag/add": {"text": ""}, "/api/scenario/upload": {"key": ""}}.get(path, {})


# Token not set (default)
def test_ws_without_token_unchanged_when_unset(client):
    with client.websocket_connect(WS + "/ws") as ws:
        assert ws.receive_json()["message"] == "fake session"
    assert _FakeSession.created == 1


@pytest.mark.parametrize("path", MUTATING)
def test_mutating_endpoints_open_when_unset(client, path):
    r = client.post(path, json=_body(path))
    assert r.status_code in (200, 400), r.text  # the handler was reached, not 401/403


def test_blank_token_env_means_disabled(client, monkeypatch):
    monkeypatch.setenv("DEMO_TOKEN", "   ")
    with client.websocket_connect(WS + "/ws") as ws:
        assert ws.receive_json()["message"] == "fake session"
    assert client.post("/api/rag/clear", json={}).status_code == 200


# Token set
@pytest.mark.parametrize("url", ["/ws", "/ws?token=", "/ws?token=wrong", f"/ws?token={TOKEN}x"])
def test_ws_rejected_without_or_with_wrong_token(client, monkeypatch, url):
    monkeypatch.setenv("DEMO_TOKEN", TOKEN)
    with pytest.raises(WebSocketDisconnect) as ei:
        with client.websocket_connect(WS + url) as ws:
            ws.receive_json()
    assert ei.value.code == AUTH_CLOSE_CODE
    # A rejected connection must not create a session: it would take over the active one and build an engine.
    assert _FakeSession.created == 0


def test_ws_accepted_with_token(client, monkeypatch):
    monkeypatch.setenv("DEMO_TOKEN", TOKEN)
    with client.websocket_connect(WS + f"/ws?token={TOKEN}") as ws:
        assert ws.receive_json()["message"] == "fake session"
    assert _FakeSession.created == 1


def test_ws_accepts_url_encoded_token(client, monkeypatch):
    monkeypatch.setenv("DEMO_TOKEN", "a b&c")
    with client.websocket_connect(WS + "/ws?token=a%20b%26c") as ws:
        assert ws.receive_json()["message"] == "fake session"


@pytest.mark.parametrize("path", MUTATING)
def test_mutating_endpoints_401_without_token(client, monkeypatch, path):
    monkeypatch.setenv("DEMO_TOKEN", TOKEN)
    r = client.post(path, json=_body(path))
    assert r.status_code == 401
    assert TOKEN not in r.text


@pytest.mark.parametrize("path", MUTATING)
def test_mutating_endpoints_403_with_wrong_token(client, monkeypatch, path):
    monkeypatch.setenv("DEMO_TOKEN", TOKEN)
    r = client.post(path, json=_body(path), headers={"X-Demo-Token": "nope"})
    assert r.status_code == 403
    assert TOKEN not in r.text


@pytest.mark.parametrize("path", MUTATING)
def test_mutating_endpoints_ok_with_token(client, monkeypatch, path):
    monkeypatch.setenv("DEMO_TOKEN", TOKEN)
    r = client.post(path, json=_body(path), headers={"X-Demo-Token": TOKEN})
    assert r.status_code in (200, 400), r.text
    # The query parameter works too (handy with curl).
    r = client.post(f"{path}?token={TOKEN}", json=_body(path))
    assert r.status_code in (200, 400), r.text


def test_read_only_endpoints_stay_open(client, monkeypatch):
    monkeypatch.setenv("DEMO_TOKEN", TOKEN)
    assert client.get("/healthz").status_code == 200
    assert client.get("/api/llm/models").status_code == 200
    assert client.get("/api/rag/status").status_code == 200
    assert client.get("/").status_code == 200
    assert client.get("/app.js").status_code == 200


# The token stays out of the logs
def test_uvicorn_log_redacts_token():
    from llm_abm_simulator.web.access import redact_token_filter

    flt = redact_token_filter()
    # uvicorn.access: AccessFormatter unpacks args = (client, method, full_path, http_version, status).
    rec = logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d',
                            ("1.2.3.4:5", "GET", f"/?token={TOKEN}&x=1", "1.1", 200), None)
    assert flt.filter(rec) is True
    assert len(rec.args) == 5 and rec.args[4] == 200
    assert TOKEN not in rec.getMessage() and "x=1" in rec.getMessage()
    # uvicorn.error: the "WebSocket ... accepted" line
    rec = logging.LogRecord("uvicorn.error", logging.INFO, __file__, 1, '%s - "WebSocket %s" [accepted]',
                            ("1.2.3.4:5", f"/ws?token={TOKEN}"), None)
    flt.filter(rec)
    assert TOKEN not in rec.getMessage() and "/ws?token=" in rec.getMessage()


# Host and Origin checks (DNS rebinding, cross-site WebSocket)
ORIGIN_CLOSE = 1008


def test_http_rejects_unlisted_host(client):
    assert client.get("/healthz", headers={"host": "evil.example"}).status_code == 400
    assert client.get("/healthz", headers={"host": "127.0.0.1:8080"}).status_code == 200


def test_allowed_hosts_env_adds_hosts(client, monkeypatch):
    monkeypatch.setenv("ALLOWED_HOSTS", "demo.lan, 10.0.0.5")
    assert client.get("/healthz", headers={"host": "demo.lan:8080"}).status_code == 200
    assert client.get("/healthz", headers={"host": "10.0.0.5"}).status_code == 200
    assert client.get("/healthz", headers={"host": "evil.example"}).status_code == 400


def test_allowed_hosts_star_disables_check(client, monkeypatch):
    monkeypatch.setenv("ALLOWED_HOSTS", "*")
    assert client.get("/healthz", headers={"host": "anything.example"}).status_code == 200


@pytest.mark.parametrize("origin", ["http://evil.example", "http://localhost:3000", "null"])
def test_ws_rejects_cross_origin(client, origin):
    with pytest.raises(WebSocketDisconnect) as ei:
        with client.websocket_connect(WS + "/ws", headers={"origin": origin}) as ws:
            ws.receive_json()
    assert ei.value.code == ORIGIN_CLOSE
    assert _FakeSession.created == 0


def test_ws_rejects_unlisted_host(client):
    with pytest.raises(WebSocketDisconnect) as ei:
        with client.websocket_connect(WS + "/ws", headers={"host": "evil.example", "origin": "http://evil.example"}) as ws:
            ws.receive_json()
    assert ei.value.code == ORIGIN_CLOSE
    assert _FakeSession.created == 0


@pytest.mark.parametrize("origin", [None, "http://localhost:8080"])
def test_ws_accepts_same_origin_or_no_origin(client, origin):
    headers = {"origin": origin} if origin else {}
    with client.websocket_connect(WS + "/ws", headers=headers) as ws:
        assert ws.receive_json()["message"] == "fake session"
