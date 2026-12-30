"""Switching the LLM model from the frontend (one vLLM server per model: 7B on :8001, 1.5B on :8002).

A vLLM process serves a single model, so the request URL must follow the selected model. A mismatch returns
404 and every batch silently falls back to the rule-based policy while the UI still shows LLM.
No network access: requests.get/post are replaced by fakes.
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
    """Fake requests.get for {base_url: model_id}; any other URL raises ConnectionError (port not open)."""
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
    """Give each test its own LLM connection state (URLs, current model, availability cache)."""
    monkeypatch.setattr(llm_config, "VLLM_URL", BIG_URL)
    monkeypatch.setattr(llm_config, "VLLM_SMALL_URL", SMALL_URL, raising=False)
    monkeypatch.setattr(llm_config, "VLLM_MODEL", BIG)
    if hasattr(model_registry, "_AVAILABLE"):
        monkeypatch.setattr(model_registry, "_AVAILABLE", {})
    yield


# Registry and routing
def test_registry_has_exactly_two_models_with_endpoints():
    ids = [m["id"] for m in model_registry.VLLM_MODELS]
    assert ids == [BIG, SMALL]
    by_id = {m["id"]: m for m in model_registry.VLLM_MODELS}
    assert by_id[BIG]["url_env"] == "VLLM_URL"  # VLLM_URL is the 7B server and the default
    assert by_id[BIG]["default_url"] == "http://127.0.0.1:8001"
    assert by_id[SMALL]["url_env"] == "VLLM_SMALL_URL"
    assert by_id[SMALL]["default_url"] == "http://127.0.0.1:8002"


def test_url_for_routes_each_model_to_its_server():
    assert llm_config.url_for(BIG) == BIG_URL
    assert llm_config.url_for(SMALL) == SMALL_URL
    assert llm_config.url_for("some/unknown-model") == BIG_URL  # not registered: default VLLM_URL
    assert llm_config.url_for() == BIG_URL  # default is the current model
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

    assert llm_client.generate("hi") == "ok"  # current model: 7B
    llm_client.generate("hi", model=SMALL)  # explicit override
    llm_config.set_runtime_llm(SMALL)
    llm_client.generate("hi")  # current model: 1.5B
    llm_client.generate("hi", model=BIG)
    assert posted == [
        (f"{BIG_URL}/v1/chat/completions", BIG),
        (f"{SMALL_URL}/v1/chat/completions", SMALL),
        (f"{SMALL_URL}/v1/chat/completions", SMALL),
        (f"{BIG_URL}/v1/chat/completions", BIG),
    ]


def test_generate_url_and_model_consistent_when_switch_lands_mid_call(monkeypatch):
    """A switch landing between building the URL and filling in the model name must not mix two models."""
    posted: list[tuple[str, str]] = []

    def fake_post(url, json=None, timeout=None, **_kw):
        posted.append((url, json["model"]))
        return _Resp(200, {"choices": [{"message": {"content": "ok"}}]})

    real_url_for = llm_config.url_for

    def url_for_then_switch(model=None):
        url = real_url_for(model)
        llm_config.set_runtime_llm(SMALL)  # another thread switches right now
        return url

    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setattr(llm_config, "url_for", url_for_then_switch)
    llm_client.generate("hi")
    assert posted == [(f"{BIG_URL}/v1/chat/completions", BIG)]


# Availability probing
def test_probe_parses_v1_models(monkeypatch):
    calls: list = []
    monkeypatch.setattr(requests, "get", _fake_get({BIG_URL: BIG}, calls))
    assert model_registry.probe(BIG_URL, BIG) is True
    assert model_registry.probe(BIG_URL + "/", BIG) is True  # trailing slash tolerated
    assert model_registry.probe(BIG_URL, SMALL) is False  # server is up but serves another model
    assert model_registry.probe(SMALL_URL, SMALL) is False  # unreachable
    assert calls and all(t is not None and t <= 2.0 for _, t in calls)  # short timeout


@pytest.mark.parametrize("resp", [_Resp(500, {}), _Resp(200, None, bad_json=True),
                                  _Resp(200, {"data": "oops"}), _Resp(200, ["x"])])
def test_probe_bad_responses_are_unavailable(monkeypatch, resp):
    monkeypatch.setattr(requests, "get", lambda *a, **k: resp)
    assert model_registry.probe(BIG_URL, BIG) is False


def test_init_info_marks_availability_without_http(monkeypatch):
    monkeypatch.setattr(requests, "get", _fake_get({BIG_URL: BIG}))
    model_registry.refresh_availability()

    def boom(*_a, **_k):  # init_payload runs on the event loop: cache reads only, no HTTP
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
    # None means not probed yet; the frontend keeps such models selectable.
    assert [m["available"] for m in models] == [None, None]


# set_llm (websocket)
def _session():
    from llm_abm_simulator.web.websocket import SimulationSession
    s = SimulationSession.__new__(SimulationSession)  # skip __init__, which loads GIS data and detectors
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

    assert llm_config.current_model() == BIG
    statuses = [m["message"] for m in s.sent if m["type"] == "status"]
    assert len(statuses) == 1
    assert "offline" in statuses[0] and "8002" in statuses[0] and "1.5B" in statuses[0]
    assert "unable" in statuses[0].lower()  # makes the frontend show it as a warning
    upd = [m for m in s.sent if m["type"] == "llm_models"]
    assert upd and upd[-1]["llm"]["current_model"] == BIG  # the frontend resets its dropdown from this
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


# Validation CSV
def test_validation_params_record_current_model():
    llm_config.set_runtime_llm(SMALL)
    eng = SimulationEngine(dataclasses.replace(DEFAULT_CONFIG, use_llm=True))
    params = dict(eng._validation_run_params("weekend", 1, 0, 1))
    assert params["llm_model"] == SMALL
    assert params["llm_backend"] == "vllm"
