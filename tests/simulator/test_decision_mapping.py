"""決策 ↔ agent 對應測試：同名 agent、回應重排、簡體名、缺列/多列、批次組裝、persona 查找。

persona 池只有 ~350 個不重複名字（500 個 persona），同名 agent 很常見；模型只看得到名字，
所以：(1) 同一批不可有同名 agent；(2) 回應對應不可互相覆寫；(3) persona 依 agent 自己的指派取，
不可依名字取到別人的 persona。全部離線（假 LLM、合成 persona 池），不碰網路、不建路網。
"""

from __future__ import annotations

import json
import math
import random
import threading

import pytest

from llm_abm_simulator.config import DEFAULT_CONFIG
from llm_abm_simulator.decisions import profile_pool
from llm_abm_simulator.decisions import response_parser as rp
from llm_abm_simulator.decisions.llm_adapter import LLMDecisionPolicy
from llm_abm_simulator.domain.agent import VehicleAgent
from llm_abm_simulator.simulation.engine import SimulationEngine

TOWNS = ["東區", "安南區", "永康區"]


def _agent(aid: str, name: str) -> VehicleAgent:
    a = VehicleAgent.from_config(aid, DEFAULT_CONFIG)
    a.profile_name = name
    return a


def _rows(items: list[tuple[str, str]]) -> list[dict]:
    """[(agent name, action mode)] → 走真正的 response_parser（與線上路徑一致）。"""
    body = json.dumps({"agents": [
        {"agent name": n, "action mode": m, "vehicle_type": "car", "reason": f"r-{n}-{m}"}
        for n, m in items
    ]}, ensure_ascii=False)
    return rp.parse_rows(body, TOWNS, "東區")


def _map(agents, rows):
    return LLMDecisionPolicy(DEFAULT_CONFIG)._rows_to_step(rows, agents)


def _modes(result) -> dict[str, str]:
    return {aid: d.action_mode for aid, d in result.items()}


# ---------------------------------------------------------------------------
# _rows_to_step：回應 row → agent
# ---------------------------------------------------------------------------
def test_duplicate_names_in_batch_each_get_own_row():
    agents = [_agent("v1", "林靜宜"), _agent("v2", "林靜宜"), _agent("v3", "王小明")]
    rows = _rows([("林靜宜", "fast"), ("林靜宜", "avoid_congestion"), ("王小明", "tolerate_congestion")])
    assert _modes(_map(agents, rows)) == {
        "v1": "fast", "v2": "avoid_congestion", "v3": "tolerate_congestion"}


def test_reordered_rows_map_by_name():
    agents = [_agent("v1", "甲"), _agent("v2", "乙"), _agent("v3", "丙")]
    rows = _rows([("丙", "fast"), ("甲", "avoid_congestion"), ("乙", "tolerate_congestion")])
    assert _modes(_map(agents, rows)) == {
        "v1": "avoid_congestion", "v2": "tolerate_congestion", "v3": "fast"}


def test_simplified_variant_row_does_not_overwrite_name_match():
    # 模型把「林靜宜」寫成簡體「林静宜」且順序對調：不可蓋掉已依名字對到的 v2。
    agents = [_agent("v1", "林靜宜"), _agent("v2", "王小明")]
    rows = _rows([("王小明", "fast"), ("林静宜", "avoid_congestion")])
    assert _modes(_map(agents, rows)) == {"v1": "avoid_congestion", "v2": "fast"}


def test_missing_rows_leave_unmatched_agents_without_decision():
    # 列數 ≠ 批量時，不做依序對應：對不到名字的 row 丟棄、沒有 row 的 agent 不給決策（交由既有 fallback）。
    agents = [_agent("v1", "甲"), _agent("v2", "乙"), _agent("v3", "丙")]
    rows = _rows([("乙", "fast"), ("不存在", "avoid_congestion")])
    assert _modes(_map(agents, rows)) == {"v2": "fast"}


def test_extra_rows_never_overwrite_assigned_agent():
    agents = [_agent("v1", "甲"), _agent("v2", "乙")]
    rows = _rows([("甲", "fast"), ("乙", "avoid_congestion"),
                  ("甲", "tolerate_congestion"), ("陌生人", "fast")])
    res = _map(agents, rows)
    assert _modes(res) == {"v1": "fast", "v2": "avoid_congestion"}
    assert res["v1"].reason == "r-甲-fast"


def test_repeated_row_is_not_given_to_skipped_agent():
    # 模型重複寫了甲、漏掉乙（列數仍＝批量）：重複列屬於已對到的甲，不可依序塞給乙。
    agents = [_agent("v1", "甲"), _agent("v2", "乙"), _agent("v3", "丙")]
    rows = _rows([("甲", "fast"), ("甲", "avoid_congestion"), ("丙", "tolerate_congestion")])
    res = _map(agents, rows)
    assert _modes(res) == {"v1": "fast", "v3": "tolerate_congestion"}
    assert res["v1"].reason == "r-甲-fast"


def test_repeated_agent_id_is_not_given_to_skipped_agent():
    agents = [_agent("v1", "甲"), _agent("v2", "乙")]
    rows = rp.parse_rows({"agents": [
        {"agent_id": "v1", "action_mode": "fast"},
        {"agent_id": "v1", "action_mode": "avoid_congestion"},
    ]}, TOWNS, "東區")
    assert _modes(_map(agents, rows)) == {"v1": "fast"}


def test_exact_agent_id_takes_precedence():
    agents = [_agent("v1", "甲"), _agent("v2", "甲")]
    rows = rp.parse_rows({"agents": [
        {"agent_id": "v2", "action_mode": "fast"},
        {"agent name": "甲", "action mode": "avoid_congestion"},
    ]}, TOWNS, "東區")
    assert _modes(_map(agents, rows)) == {"v2": "fast", "v1": "avoid_congestion"}


# ---------------------------------------------------------------------------
# 批次組裝：同一批不得有同名 agent；每台恰好一次；批數不多於必要
# ---------------------------------------------------------------------------
class _RecordingLLM:
    def __init__(self):
        self.batches: list[list[str]] = []
        self._lock = threading.Lock()

    def decide_step_traced(self, agents, env, cycle):
        with self._lock:
            self.batches.append([a.agent_id for a in agents])
        return {}, []


def _run_batches(names: list[str], bsize: int):
    eng = SimulationEngine(DEFAULT_CONFIG)
    rec = _RecordingLLM()
    eng._llm = rec
    agents = [_agent(f"v{i:03d}", n) for i, n in enumerate(names)]
    eng._llm_decide_batched(agents, {}, 1, bsize)
    return agents, rec.batches


def _check_batches(agents, batches, bsize):
    name_of = {a.agent_id: a.profile_name or a.agent_id for a in agents}
    flat = [aid for b in batches for aid in b]
    assert sorted(flat) == sorted(a.agent_id for a in agents)          # 每台恰好一次
    for b in batches:
        assert 1 <= len(b) <= bsize
        names = [name_of[aid] for aid in b]
        assert len(names) == len(set(names)), f"同批同名：{names}"
    mult = max((sum(1 for a in agents if (a.profile_name or a.agent_id) == n)
                for n in set(name_of.values())), default=0)
    assert len(batches) == max(math.ceil(len(agents) / bsize), mult)    # 批數＝下界（不多切）


def test_batches_split_duplicate_names_single_batch_case():
    agents, batches = _run_batches(["林靜宜", "王小明", "林靜宜"], bsize=30)
    _check_batches(agents, batches, 30)


def test_batches_split_duplicate_names_multi_batch_case():
    names = ["A", "A", "B", "A", "C", "D", "E", "B", "F", "G"]
    agents, batches = _run_batches(names, bsize=4)
    _check_batches(agents, batches, 4)


def test_batches_minimal_when_greedy_would_overshoot():
    # 依序塞會變 [A,B] [C] [C] 三批；下界是 2 批 → 必須是 2 批且同名分開
    agents, batches = _run_batches(["A", "B", "C", "C"], bsize=2)
    _check_batches(agents, batches, 2)


def test_batches_unchanged_when_no_duplicates():
    names = [f"n{i}" for i in range(10)]
    agents, batches = _run_batches(names, bsize=4)
    assert sorted(batches) == [["v000", "v001", "v002", "v003"],
                               ["v004", "v005", "v006", "v007"], ["v008", "v009"]]


@pytest.mark.parametrize("seed", range(40))
def test_batches_random_duplicate_names(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 60)
    pool = [f"p{k}" for k in range(rng.randint(1, 25))]
    names = [rng.choice(pool) if rng.random() < 0.9 else "" for _ in range(n)]   # "" → 以 agent_id 當名
    bsize = rng.randint(1, 12)
    agents, batches = _run_batches(names, bsize)
    _check_batches(agents, batches, bsize)


# ---------------------------------------------------------------------------
# persona 查找：依 agent 自己被指派的 persona，而不是依名字
# ---------------------------------------------------------------------------
def _persona(name: str, job: str) -> dict:
    return {"identity": {"name": name, "occupation": job, "vehicle_ownership": "car"},
            "traits": {"note": job}}


@pytest.fixture
def dup_pool(monkeypatch):
    pool = [_persona("林靜宜", "teacher"), _persona("王小明", "driver"), _persona("林靜宜", "nurse")]
    monkeypatch.setattr(profile_pool, "_POOL_CACHE", pool)
    return pool


def _jobs(js: str) -> list[str]:
    return [p["identity"]["occupation"] for p in json.loads(js)["agents"]]


def test_personas_json_uses_own_persona_when_names_collide(dup_pool):
    agents = [VehicleAgent.from_config(f"v{i}", DEFAULT_CONFIG) for i in range(5)]
    assert profile_pool.assign_to_agents(agents, pool_size=3)
    assert [a.profile_name for a in agents] == ["林靜宜", "王小明", "林靜宜", "林靜宜", "王小明"]
    assert _jobs(profile_pool.personas_json([agents[0]])) == ["teacher"]
    assert _jobs(profile_pool.personas_json([agents[2]])) == ["nurse"]
    assert _jobs(profile_pool.personas_json([agents[2], agents[0], agents[1]])) == ["nurse", "teacher", "driver"]
    assert _jobs(profile_pool.personas_json([agents[3]])) == ["teacher"]   # 車多於池 → pool[i % len] 循環


def test_personas_json_ignores_stale_assignment(dup_pool, monkeypatch):
    agents = [VehicleAgent.from_config(f"v{i}", DEFAULT_CONFIG) for i in range(3)]
    assert profile_pool.assign_to_agents(agents, pool_size=3)
    # 池被換掉（例如重新生成人物、但這批 agent 尚未重新指派）→ 索引對應的名字不符，不可錯配
    monkeypatch.setattr(profile_pool, "_POOL_CACHE",
                        [_persona("陳大文", "chef"), _persona("林靜宜", "pilot"), _persona("王小明", "baker")])
    assert _jobs(profile_pool.personas_json([agents[0]])) == ["pilot"]


def test_personas_json_falls_back_to_name_without_assignment(dup_pool):
    a = _agent("v9", "王小明")   # 沒經過 assign_to_agents（例如規則式人物）→ 仍依名字找
    assert _jobs(profile_pool.personas_json([a])) == ["driver"]
