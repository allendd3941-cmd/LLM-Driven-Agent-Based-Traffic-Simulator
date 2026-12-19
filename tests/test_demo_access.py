"""選用 demo 存取 token（DEMO_TOKEN）測試。

涵蓋：未設 token → 行為不變（/ws 照常交給 session、修改型 API 照常處理）；
設了 token → /ws 未帶 / 帶錯 token 以專用 close code 拒絕（且不建立 session、不接手作用中連線）、
帶對 token 才交給 session；修改型 POST 未帶 401、帶錯 403、帶對才進 handler；
唯讀 GET 不受影響；uvicorn log 中的 ?token= 會被遮蔽。

全程不連網、不初始化引擎：SimulationSession 以假物件替換。
"""

from __future__ import annotations

import importlib
import logging

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

# web/__init__ 匯出同名 FastAPI 物件 app，故以 import_module 取「模組」
app_mod = importlib.import_module("llm_abm_simulator.web.app")

WS = "ws://localhost:8080"   # TestClient 的 websocket 不吃 base_url，要給完整網址（Host 才是 localhost）
TOKEN = "s3cret-Token_123"
AUTH_CLOSE_CODE = 4003   # 與前端 app.js 約定的「token 錯誤」close code（前端收到不自動重連）

# 會改變伺服器狀態的 HTTP 端點（body 皆刻意給「會被 handler 以 400 擋下」的空內容，不會真的改狀態）
MUTATING = ["/api/rag/add", "/api/rag/clear", "/api/rag/toggle", "/api/scenario/upload"]


class _FakeSession:
    """取代 SimulationSession：不建引擎，accept 後回一則訊息即關閉。記錄被建立的次數。"""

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
    # 修改型 handler 若真的被執行，也不能動到全域知識庫
    monkeypatch.setattr(rag_store, "clear", lambda: None)
    monkeypatch.setattr(rag_store, "add_text", lambda *a, **k: None)
    monkeypatch.setattr(rag_store, "enabled", rag_store.enabled)
    monkeypatch.setattr(app_mod, "SimulationSession", _FakeSession)
    _FakeSession.created = 0
    monkeypatch.delenv("DEMO_TOKEN", raising=False)
    # 不用 with（不跑 lifespan）→ 不改動套件 logger 設定
    monkeypatch.delenv("ALLOWED_HOSTS", raising=False)
    return TestClient(app_mod.create_app(), base_url="http://localhost:8080")


def _body(path: str) -> dict:
    # rag/add 空 text、scenario/upload 空 key → handler 回 400，不寫檔不改狀態
    return {"/api/rag/add": {"text": ""}, "/api/scenario/upload": {"key": ""}}.get(path, {})


# ---------------------------------------------------------------- token 未設（預設）
def test_ws_without_token_unchanged_when_unset(client):
    with client.websocket_connect(WS + "/ws") as ws:
        assert ws.receive_json()["message"] == "fake session"
    assert _FakeSession.created == 1


@pytest.mark.parametrize("path", MUTATING)
def test_mutating_endpoints_open_when_unset(client, path):
    r = client.post(path, json=_body(path))
    assert r.status_code in (200, 400), r.text   # 進到 handler（不是 401/403）


def test_blank_token_env_means_disabled(client, monkeypatch):
    monkeypatch.setenv("DEMO_TOKEN", "   ")
    with client.websocket_connect(WS + "/ws") as ws:
        assert ws.receive_json()["message"] == "fake session"
    assert client.post("/api/rag/clear", json={}).status_code == 200


# ---------------------------------------------------------------- token 已設
@pytest.mark.parametrize("url", ["/ws", "/ws?token=", "/ws?token=wrong", f"/ws?token={TOKEN}x"])
def test_ws_rejected_without_or_with_wrong_token(client, monkeypatch, url):
    monkeypatch.setenv("DEMO_TOKEN", TOKEN)
    with pytest.raises(WebSocketDisconnect) as ei:
        with client.websocket_connect(WS + url) as ws:
            ws.receive_json()
    assert ei.value.code == AUTH_CLOSE_CODE
    # 被拒的連線不可建立 session（不能接手/踢掉講者的作用中連線，也不建引擎）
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
    r = client.post(f"{path}?token={TOKEN}", json=_body(path))   # query 參數亦可（curl 方便）
    assert r.status_code in (200, 400), r.text


def test_read_only_endpoints_stay_open(client, monkeypatch):
    monkeypatch.setenv("DEMO_TOKEN", TOKEN)
    assert client.get("/healthz").status_code == 200
    assert client.get("/api/llm/models").status_code == 200
    assert client.get("/api/rag/status").status_code == 200
    assert client.get("/").status_code == 200
    assert client.get("/app.js").status_code == 200


# ---------------------------------------------------------------- log 不外洩 token
def test_uvicorn_log_redacts_token():
    from llm_abm_simulator.web.access import redact_token_filter

    flt = redact_token_filter()
    # uvicorn.access 格式：args = (client, method, full_path, http_version, status)；AccessFormatter 會解包 args
    rec = logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d',
                            ("1.2.3.4:5", "GET", f"/?token={TOKEN}&x=1", "1.1", 200), None)
    assert flt.filter(rec) is True
    assert len(rec.args) == 5 and rec.args[4] == 200
    assert TOKEN not in rec.getMessage() and "x=1" in rec.getMessage()
    # uvicorn.error 的 WebSocket accepted 行
    rec = logging.LogRecord("uvicorn.error", logging.INFO, __file__, 1, '%s - "WebSocket %s" [accepted]',
                            ("1.2.3.4:5", f"/ws?token={TOKEN}"), None)
    flt.filter(rec)
    assert TOKEN not in rec.getMessage() and "/ws?token=" in rec.getMessage()


# ---------------------------------------------------------------- Host / Origin（DNS rebinding、跨站 WebSocket）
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
