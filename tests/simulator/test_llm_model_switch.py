"""前端 LLM 模型下拉「真的切換」測試（兩個 vLLM：7B@:8001、1.5B@:8002）。

背景：vLLM 一個 process 只服務一個模型；以前切模型只改送出的模型名、URL 不變，
選 1.5B 會打到 7B 的 server → 404，每批靜默退回規則式、UI 卻仍顯示 LLM。

涵蓋（全部不連網：requests.get/post 以 fake 取代）：
  - 登錄表只剩 7B/1.5B 兩個，各自帶 endpoint（預設 :8001/:8002）；
  - llm_client 依「使用中的模型」（或 model= 覆寫）送到對應 URL；
  - /v1/models 探測的解析（列在清單才算可用；連線錯誤/非 200/壞 JSON → 不可用）；
  - init info 標示各模型 available，且讀快取、不在事件迴圈裡發 HTTP；
  - set_llm：不可用 → 拒絕並保留原模型；可用 → 切換並回 'LLM model: <label>'；
  - 驗證 CSV 的 llm_model 仍記錄目前模型。
"""

from __future__ import annotations

import asyncio
import dataclasses

import pytest
import requests

from llm_abm_simulator.config import DEFAULT_CONFIG
from llm_abm_simulator.simulation.engine import SimulationEngine
from llm_server import llm_client, llm_config, model_registry

BIG = "Qwen/Qwen2.5-7B-Instruct"
SMALL = "Qwen/Qwen2.5-1.5B-Instruct"
BIG_URL = "http://big.test:8001"
SMALL_URL = "http://small.test:8002"


class _Resp:
    def __init__(self, status_code=200, payload=None, bad_json=False):
        self.status_code = status_code
        self._payload = payload
        self._bad_json = bad_json
        self.text = ""

    def json(self):
        if self._bad_json:
            raise ValueError("not json")
        return self._payload


def _fake_get(served: dict[str, str], calls: list | None = None):
    """served: {base_url: model_id}；其他 URL → ConnectionError（模擬該埠沒開）。"""
    def get(url, timeout=None, **_kw):
        if calls is not None:
            calls.append((url, timeout))
        for base, mid in served.items():
            if url == f"{base}/v1/models":
                return _Resp(200, {"object": "list", "data": [{"id": mid, "object": "model"}]})
        raise requests.ConnectionError(f"refused: {url}")
    return get


@pytest.fixture(autouse=True)
def _llm_state(monkeypatch):
    """每個測試獨立的 LLM 連線狀態（URL/目前模型/可用性快取），結束自動還原。"""
    monkeypatch.setattr(llm_config, "VLLM_URL", BIG_URL)
    monkeypatch.setattr(llm_config, "VLLM_SMALL_URL", SMALL_URL, raising=False)
    monkeypatch.setattr(llm_config, "VLLM_MODEL", BIG)
    if hasattr(model_registry, "_AVAILABLE"):
        monkeypatch.setattr(model_registry, "_AVAILABLE", {})
    yield


# ---------------------------------------------------------------- 登錄表 / 路由
def test_registry_has_exactly_two_models_with_endpoints():
    ids = [m["id"] for m in model_registry.VLLM_MODELS]
    assert ids == [BIG, SMALL]
    by_id = {m["id"]: m for m in model_registry.VLLM_MODELS}
    assert by_id[BIG]["url_env"] == "VLLM_URL"            # 向後相容：VLLM_URL 仍是 7B/預設
    assert by_id[BIG]["default_url"] == "http://127.0.0.1:8001"
    assert by_id[SMALL]["url_env"] == "VLLM_SMALL_URL"
    assert by_id[SMALL]["default_url"] == "http://127.0.0.1:8002"


def test_url_for_routes_each_model_to_its_server():
    assert llm_config.url_for(BIG) == BIG_URL
    assert llm_config.url_for(SMALL) == SMALL_URL
    assert llm_config.url_for("some/unknown-model") == BIG_URL   # 不在登錄表 → 預設 VLLM_URL
    assert llm_config.url_for() == BIG_URL                       # 預設＝目前模型
    llm_config.set_runtime_llm(SMALL)
    assert llm_config.url_for() == SMALL_URL


def test_default_model_resolution():
    assert model_registry.resolve_default_model("") == BIG
    assert model_registry.resolve_default_model(SMALL) == SMALL
    assert model_registry.resolve_default_model(BIG) == BIG
    assert model_registry.resolve_default_model("Qwen/Qwen2.5-14B-Instruct") == BIG


def test_generate_posts_to_url_of_model_in_use(monkeypatch):
    posted: list[tuple[str, str]] = []

    def fake_post(url, json=None, timeout=None, **_kw):
        posted.append((url, json["model"]))
        return _Resp(200, {"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(requests, "post", fake_post)

    assert llm_client.generate("hi") == "ok"                      # 目前＝7B
    llm_client.generate("hi", model=SMALL)                         # 明確覆寫 → 1.5B 的 server
    llm_config.set_runtime_llm(SMALL)
    llm_client.generate("hi")                                      # 切到 1.5B 後 → 1.5B 的 server
    llm_client.generate("hi", model=BIG)                           # 覆寫回 7B
    assert posted == [
        (f"{BIG_URL}/v1/chat/completions", BIG),
        (f"{SMALL_URL}/v1/chat/completions", SMALL),
        (f"{SMALL_URL}/v1/chat/completions", SMALL),
        (f"{BIG_URL}/v1/chat/completions", BIG),
    ]


def test_generate_url_and_model_consistent_when_switch_lands_mid_call(monkeypatch):
    """切換剛好落在「算 URL」與「填 payload 模型名」之間：兩者仍須一致（同一個模型）。"""
    posted: list[tuple[str, str]] = []

    def fake_post(url, json=None, timeout=None, **_kw):
        posted.append((url, json["model"]))
        return _Resp(200, {"choices": [{"message": {"content": "ok"}}]})

    real_url_for = llm_config.url_for

    def url_for_then_switch(model=None):
        url = real_url_for(model)
        llm_config.set_runtime_llm(SMALL)                          # 模擬另一個 thread 此刻切換
        return url

    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setattr(llm_config, "url_for", url_for_then_switch)
    llm_client.generate("hi")
    assert posted == [(f"{BIG_URL}/v1/chat/completions", BIG)]


# ---------------------------------------------------------------- 可用性探測
def test_probe_parses_v1_models(monkeypatch):
    calls: list = []
    monkeypatch.setattr(requests, "get", _fake_get({BIG_URL: BIG}, calls))
    assert model_registry.probe(BIG_URL, BIG) is True
    assert model_registry.probe(BIG_URL + "/", BIG) is True        # 結尾斜線容忍
    assert model_registry.probe(BIG_URL, SMALL) is False           # server 在但不是這個模型
    assert model_registry.probe(SMALL_URL, SMALL) is False         # 連不上
    assert calls and all(t is not None and t <= 2.0 for _, t in calls)   # 短逾時，不會久卡


@pytest.mark.parametrize("resp", [_Resp(500, {}), _Resp(200, None, bad_json=True),
                                  _Resp(200, {"data": "oops"}), _Resp(200, ["x"])])
def test_probe_bad_responses_are_unavailable(monkeypatch, resp):
    monkeypatch.setattr(requests, "get", lambda *a, **k: resp)
    assert model_registry.probe(BIG_URL, BIG) is False


def test_init_info_marks_availability_without_http(monkeypatch):
    monkeypatch.setattr(requests, "get", _fake_get({BIG_URL: BIG}))
    model_registry.refresh_availability()

    def boom(*_a, **_k):   # init_payload 在事件迴圈上呼叫 → 只能讀快取、不可發 HTTP
        raise AssertionError("init info must not probe over HTTP")
    monkeypatch.setattr(requests, "get", boom)

    eng = SimulationEngine(dataclasses.replace(DEFAULT_CONFIG, use_llm=False))
    info = eng._llm_init_info()
    assert info["current_model"] == BIG
    models = {m["id"]: m for m in info["vllm_models"]}
    assert set(models) == {BIG, SMALL}
    assert models[BIG]["available"] is True
    assert models[SMALL]["available"] is False
    assert models[SMALL]["url"] == SMALL_URL


def test_init_info_unknown_before_first_probe(monkeypatch):
    monkeypatch.setattr(requests, "get",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("no HTTP")))
    eng = SimulationEngine(dataclasses.replace(DEFAULT_CONFIG, use_llm=False))
    models = eng._llm_init_info()["vllm_models"]
    assert [m["available"] for m in models] == [None, None]   # 未探測＝未知（前端不鎖）


# ---------------------------------------------------------------- set_llm（websocket）
def _session():
    from llm_abm_simulator.web.websocket import SimulationSession
    s = SimulationSession.__new__(SimulationSession)   # 不跑 __init__（不載 GIS/偵測器）
    s.cfg = dataclasses.replace(DEFAULT_CONFIG, use_llm=True)
    s.engine = SimulationEngine(s.cfg)
    s.sent = []

    async def send(msg):
        s.sent.append(msg)
    s.send = send
    return s


def test_set_llm_rejects_offline_model_and_keeps_previous(monkeypatch):
    monkeypatch.setattr(requests, "get", _fake_get({BIG_URL: BIG}))
    s = _session()
    asyncio.run(s._set_llm({"model": SMALL}))

    assert llm_config.current_model() == BIG                       # 保留原模型
    statuses = [m["message"] for m in s.sent if m["type"] == "status"]
    assert len(statuses) == 1
    assert "offline" in statuses[0] and "8002" in statuses[0] and "1.5B" in statuses[0]
    assert "unable" in statuses[0].lower()                         # 前端以 warn 等級顯示
    upd = [m for m in s.sent if m["type"] == "llm_models"]
    assert upd and upd[-1]["llm"]["current_model"] == BIG          # 前端據此把下拉切回原模型
    avail = {m["id"]: m["available"] for m in upd[-1]["llm"]["vllm_models"]}
    assert avail == {BIG: True, SMALL: False}


def test_set_llm_switches_when_available(monkeypatch):
    monkeypatch.setattr(requests, "get", _fake_get({BIG_URL: BIG, SMALL_URL: SMALL}))
    s = _session()
    asyncio.run(s._set_llm({"model": SMALL}))

    assert llm_config.current_model() == SMALL
    assert llm_config.url_for() == SMALL_URL
    statuses = [m["message"] for m in s.sent if m["type"] == "status"]
    label = next(m["label"] for m in model_registry.VLLM_MODELS if m["id"] == SMALL)
    assert statuses == [f"LLM model: {label}"]
    upd = [m for m in s.sent if m["type"] == "llm_models"]
    assert upd and upd[-1]["llm"]["current_model"] == SMALL


def test_set_llm_rejects_unknown_model(monkeypatch):
    monkeypatch.setattr(requests, "get", _fake_get({BIG_URL: BIG, SMALL_URL: SMALL}))
    s = _session()
    asyncio.run(s._set_llm({"model": "Qwen/Qwen2.5-14B-Instruct"}))
    assert llm_config.current_model() == BIG
    statuses = [m["message"] for m in s.sent if m["type"] == "status"]
    assert len(statuses) == 1 and "unknown" in statuses[0].lower()


# ---------------------------------------------------------------- 驗證 CSV
def test_validation_params_record_current_model():
    llm_config.set_runtime_llm(SMALL)
    eng = SimulationEngine(dataclasses.replace(DEFAULT_CONFIG, use_llm=True))
    params = dict(eng._validation_run_params("weekend", 1, 0, 1))
    assert params["llm_model"] == SMALL
    assert params["llm_backend"] == "vllm"
