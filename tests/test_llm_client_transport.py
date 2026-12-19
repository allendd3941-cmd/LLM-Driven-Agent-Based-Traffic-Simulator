"""llm_client transport 測試（不連網：monkeypatch requests.post 攔截 payload）。

涵蓋：
- 結構化輸出走 vLLM 0.23 認得的頂層 ``structured_outputs={"json": schema}``（不是只對 OpenAI SDK 有意義的 extra_body）。
- top_k 放頂層；其餘 options 映射不變。
- 呼叫端沒給 timeout 時一定套 (connect, read) 預設值（不再無限等待），依用途調整 read；呼叫端有給則照用。
- finish_reason=length（輸出被截斷）→ 記 warning，內容照回（由上層 salvage 解析）。
- 4xx/5xx、逾時 → 丟例外；各呼叫端既有 except 接住 → 降級（規則式 / 原 query / keyword / 附狀態文字）。
- 送出的 schema 與 response_parser 期待的 key/enum 一致。
"""

from __future__ import annotations

import json
import logging
import math

import pytest
import requests

from llm_server import llm_client, llm_config


class _FakeResp:
    def __init__(self, status_code=200, content="{}", finish_reason="stop", text=None):
        self.status_code = status_code
        self._content = content
        self._finish = finish_reason
        self.text = text if text is not None else json.dumps(self._body())

    def _body(self):
        return {"choices": [{"index": 0, "finish_reason": self._finish,
                             "message": {"role": "assistant", "content": self._content}}]}

    def json(self):
        return self._body()


@pytest.fixture
def capture(monkeypatch):
    """把 requests.post 換成假實作，記錄每次呼叫的 url / json / timeout。"""
    calls: list[dict] = []
    state = {"resp": _FakeResp(content='{"ok": true}'), "exc": None}

    def fake_post(url, json=None, timeout=None, **kw):  # noqa: A002
        calls.append({"url": url, "json": json, "timeout": timeout, "kw": kw})
        if state["exc"] is not None:
            raise state["exc"]
        return state["resp"]

    monkeypatch.setattr(llm_client.requests, "post", fake_post)
    monkeypatch.setattr(llm_config, "VLLM_MODEL", "test-model")
    return calls, state


_SCHEMA = {"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}},
           "required": ["color"]}


# ---------------------------------------------------------------------------
# payload 形狀
# ---------------------------------------------------------------------------
def test_fmt_goes_to_top_level_structured_outputs(capture):
    calls, _ = capture
    llm_client.generate("hi", fmt=_SCHEMA)
    p = calls[0]["json"]
    assert p["structured_outputs"] == {"json": _SCHEMA}
    # 舊寫法（raw HTTP 下 vLLM 會忽略）不可再出現
    assert "extra_body" not in p
    assert "guided_json" not in p


def test_no_fmt_means_no_structured_outputs(capture):
    calls, _ = capture
    llm_client.generate("hi")
    assert "structured_outputs" not in calls[0]["json"]
    assert "extra_body" not in calls[0]["json"]


def test_top_k_top_level_and_other_options_unchanged(capture):
    calls, _ = capture
    llm_client.generate("hi", system="sys", options={"seed": 7, "temperature": 0.2,
                                                     "num_predict": 64, "top_k": 20})
    p = calls[0]["json"]
    assert p["top_k"] == 20
    assert "extra_body" not in p
    assert p["seed"] == 7 and p["temperature"] == 0.2 and p["max_tokens"] == 64
    assert p["model"] == "test-model" and p["stream"] is False
    assert p["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    assert calls[0]["url"].endswith("/v1/chat/completions")


# ---------------------------------------------------------------------------
# timeout
# ---------------------------------------------------------------------------
def _assert_finite_pair(t):
    assert isinstance(t, tuple) and len(t) == 2, f"timeout 應為 (connect, read)，實得 {t!r}"
    assert all(isinstance(x, (int, float)) and x > 0 and math.isfinite(x) for x in t)


def test_default_timeout_applied_when_caller_passes_none(capture):
    calls, _ = capture
    llm_client.generate("hi", label="decision_making")
    t = calls[0]["timeout"]
    _assert_finite_pair(t)
    assert t == (llm_config.LLM_CONNECT_TIMEOUT, llm_config.LLM_READ_TIMEOUT)


def test_timeout_per_use(capture):
    """persona 生成（長輸出）給較長 read；互動（chat / intervene）給較短 read；其餘（決策、hyde）用預設。"""
    calls, _ = capture
    for label in ("agent_profile", "sim_chat", "intervene", "decision_making", "hyde", "llm"):
        llm_client.generate("hi", label=label)
    got = {c_label: c["timeout"] for c_label, c in zip(
        ("agent_profile", "sim_chat", "intervene", "decision_making", "hyde", "llm"), calls)}
    for t in got.values():
        _assert_finite_pair(t)
    c = llm_config.LLM_CONNECT_TIMEOUT
    assert got["agent_profile"] == (c, llm_config.LLM_READ_TIMEOUT_LONG)
    assert got["sim_chat"] == (c, llm_config.LLM_READ_TIMEOUT_SHORT)
    assert got["intervene"] == (c, llm_config.LLM_READ_TIMEOUT_SHORT)
    assert got["decision_making"] == (c, llm_config.LLM_READ_TIMEOUT)
    assert got["hyde"] == (c, llm_config.LLM_READ_TIMEOUT)
    assert got["llm"] == (c, llm_config.LLM_READ_TIMEOUT)
    assert llm_config.LLM_READ_TIMEOUT_SHORT <= llm_config.LLM_READ_TIMEOUT <= llm_config.LLM_READ_TIMEOUT_LONG


def test_timeout_reads_config_at_call_time(capture, monkeypatch):
    """設定值於呼叫時讀取（runtime 改 llm_config 立即生效，與 VLLM_MODEL 同一慣例）。"""
    calls, _ = capture
    monkeypatch.setattr(llm_config, "LLM_CONNECT_TIMEOUT", 1.5)
    monkeypatch.setattr(llm_config, "LLM_READ_TIMEOUT", 42.0)
    llm_client.generate("hi", label="decision_making")
    assert calls[0]["timeout"] == (1.5, 42.0)


def test_explicit_timeout_is_respected(capture):
    calls, _ = capture
    llm_client.generate("hi", timeout=3.0)
    llm_client.generate("hi", timeout=(1.0, 2.0))
    assert calls[0]["timeout"] == 3.0
    assert calls[1]["timeout"] == (1.0, 2.0)


def test_timeout_env_override(monkeypatch):
    """可用環境變數覆寫（.env）；壞值/非正數 → 回退預設，不讓 import 失敗。"""
    import importlib
    monkeypatch.setenv("LLM_CONNECT_TIMEOUT", "2.5")
    monkeypatch.setenv("LLM_READ_TIMEOUT", "99")
    monkeypatch.setenv("LLM_READ_TIMEOUT_LONG", "abc")      # 壞值
    monkeypatch.setenv("LLM_READ_TIMEOUT_SHORT", "-1")      # 非正數
    try:
        importlib.reload(llm_config)
        assert llm_config.LLM_CONNECT_TIMEOUT == 2.5
        assert llm_config.LLM_READ_TIMEOUT == 99.0
        assert llm_config.LLM_READ_TIMEOUT_LONG > 0 and math.isfinite(llm_config.LLM_READ_TIMEOUT_LONG)
        assert llm_config.LLM_READ_TIMEOUT_SHORT > 0 and math.isfinite(llm_config.LLM_READ_TIMEOUT_SHORT)
    finally:
        for k in ("LLM_CONNECT_TIMEOUT", "LLM_READ_TIMEOUT", "LLM_READ_TIMEOUT_LONG", "LLM_READ_TIMEOUT_SHORT"):
            monkeypatch.delenv(k, raising=False)
        importlib.reload(llm_config)


# ---------------------------------------------------------------------------
# 回應處理
# ---------------------------------------------------------------------------
def test_finish_reason_length_warns_but_returns_content(capture, caplog):
    _, state = capture
    state["resp"] = _FakeResp(content='{"agents": [{"a": 1}, {"a"', finish_reason="length")
    with caplog.at_level(logging.WARNING, logger=llm_client.__name__):
        out = llm_client.generate("hi", label="decision_making")
    assert out == '{"agents": [{"a": 1}, {"a"'
    warns = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert warns, "finish_reason=length 應記 warning"
    assert "decision_making" in warns[0].getMessage()


def test_finish_reason_stop_no_warning(capture, caplog):
    with caplog.at_level(logging.WARNING, logger=llm_client.__name__):
        llm_client.generate("hi")
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.parametrize("code", [400, 404, 500, 503])
def test_http_error_raises_with_status(capture, code):
    _, state = capture
    state["resp"] = _FakeResp(status_code=code, text=f"backend says {code}")
    with pytest.raises(RuntimeError) as ei:
        llm_client.generate("hi", fmt=_SCHEMA)
    assert str(code) in str(ei.value)


@pytest.mark.parametrize("exc", [requests.exceptions.ReadTimeout("read timed out"),
                                 requests.exceptions.ConnectTimeout("connect timed out"),
                                 requests.exceptions.ConnectionError("refused")])
def test_transport_errors_propagate(capture, exc):
    _, state = capture
    state["exc"] = exc
    with pytest.raises(type(exc)):
        llm_client.generate("hi")


# ---------------------------------------------------------------------------
# 逾時 → 各呼叫端既有 except 降級（不卡死、不往上炸）
# ---------------------------------------------------------------------------
def test_timeout_falls_back_in_decision_adapter(capture, monkeypatch):
    from llm_abm_simulator.config import DEFAULT_CONFIG
    from llm_abm_simulator.decisions import profile_pool
    from llm_abm_simulator.decisions.llm_adapter import LLMDecisionPolicy
    from llm_abm_simulator.domain.agent import VehicleAgent
    from llm_server import rag_store

    _, state = capture
    state["exc"] = requests.exceptions.ReadTimeout("read timed out")
    monkeypatch.setattr(rag_store, "enabled", False)
    monkeypatch.setattr(profile_pool, "load_pool",
                        lambda: [{"identity": {"name": "A", "vehicle_ownership": "car"}, "traits": {}}])
    pol = LLMDecisionPolicy(DEFAULT_CONFIG)
    agents = [VehicleAgent.from_config(f"v{i}", DEFAULT_CONFIG) for i in range(2)]
    decisions, prov = pol.decide_step_traced(agents, {"overall_traffic": "壅塞"}, 3)
    assert decisions == {} and prov == []
    assert pol.last_call_ok is False
    assert len(capture[0]) == 1   # 真的有送出（而非更早就失敗）


def test_timeout_falls_back_in_intervene(capture):
    from llm_server.sim_intervene import run_intervene
    _, state = capture
    state["exc"] = requests.exceptions.ReadTimeout("read timed out")
    act = run_intervene("嗯嗯嗯", ["東區", "安南區"])   # 關鍵字判不出 → 走 LLM → 逾時 → none
    assert act["action"] == "none"


def test_timeout_falls_back_in_hyde(capture):
    from llm_server import rag_query
    _, state = capture
    state["exc"] = requests.exceptions.ReadTimeout("read timed out")
    assert rag_query.hyde_expand("塞車", llm_client.generate) == "塞車"


def test_timeout_falls_back_in_persona_batch(capture, monkeypatch):
    from llm_abm_simulator.decisions import profile_pool
    _, state = capture
    state["exc"] = requests.exceptions.ReadTimeout("read timed out")
    monkeypatch.setattr("llm_server.agent_profile.build_profile_rag_context", lambda: ("", []))
    assert profile_pool._generate(3) == []


# ---------------------------------------------------------------------------
# schema ↔ parser 一致性（送出的 schema 產生的合法輸出，parser 一定吃得下）
# ---------------------------------------------------------------------------
def test_decision_schema_matches_parser_and_config():
    from llm_abm_simulator.config import ACTION_MODES, VEHICLE_TYPES
    from llm_abm_simulator.decisions import response_parser as rp
    from llm_server.decision_making import DECISION_SCHEMA

    item = DECISION_SCHEMA["properties"]["agents"]["items"]
    props = item["properties"]
    assert set(props["action mode"]["enum"]) == set(ACTION_MODES)
    assert set(props["vehicle_type"]["enum"]) == set(VEHICLE_TYPES)
    assert set(item["required"]) <= set(props)
    sample = {"agents": [{"agent name": "王小明", "action mode": m, "vehicle_type": v, "reason": "r"}
                         for m in ACTION_MODES for v in VEHICLE_TYPES]}
    rows = rp.parse_rows(json.dumps(sample, ensure_ascii=False), ["東區"], "東區")
    assert [(r["action_mode"], r["vehicle_type"]) for r in rows] == \
        [(m, v) for m in ACTION_MODES for v in VEHICLE_TYPES]
    assert all(r["profile_name"] == "王小明" and r["reason"] == "r" for r in rows)


# ---------------------------------------------------------------------------
# 緊急開關：LLM_STRUCTURED_OUTPUTS=0 → 不送 structured_outputs（vLLM 拒收 schema 時免改碼回退）
# ---------------------------------------------------------------------------
def test_structured_outputs_kill_switch(capture, monkeypatch):
    calls, _ = capture
    monkeypatch.setattr(llm_config, "LLM_STRUCTURED_OUTPUTS", False)
    llm_client.generate("hi", fmt=_SCHEMA)
    assert "structured_outputs" not in calls[0]["json"]
    assert "extra_body" not in calls[0]["json"]


@pytest.mark.parametrize("val,expected", [("0", False), ("false", False), ("off", False),
                                          ("1", True), ("", True)])
def test_structured_outputs_env(monkeypatch, val, expected):
    import importlib
    monkeypatch.setenv("LLM_STRUCTURED_OUTPUTS", val)
    try:
        importlib.reload(llm_config)
        assert llm_config.LLM_STRUCTURED_OUTPUTS is expected
    finally:
        monkeypatch.delenv("LLM_STRUCTURED_OUTPUTS", raising=False)
        importlib.reload(llm_config)
