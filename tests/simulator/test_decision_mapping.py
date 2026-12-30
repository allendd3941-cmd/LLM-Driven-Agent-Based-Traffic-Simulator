"""Mapping LLM decisions back to agents, batch assembly and persona lookup.

The persona pool holds only about 350 distinct names for 500 personas, so agents often share a name, and the
model sees names only. Hence a batch must not contain two agents with the same name, a row must not overwrite
another agent's match, and personas are looked up by the agent's own assignment rather than by name.
Runs offline with a fake LLM and a synthetic pool; no road network is built.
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
    """Build rows from (agent name, action mode) pairs through the real response parser."""
    body = json.dumps({"agents": [
        {"agent name": n, "action mode": m, "vehicle_type": "car", "reason": f"r-{n}-{m}"}
        for n, m in items
    ]}, ensure_ascii=False)
    return rp.parse_rows(body, TOWNS, "東區")


def _map(agents, rows):
    return LLMDecisionPolicy(DEFAULT_CONFIG)._rows_to_step(rows, agents)


def _modes(result) -> dict[str, str]:
    return {aid: d.action_mode for aid, d in result.items()}


# _rows_to_step: response row to agent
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
    # The model wrote 林靜宜 in simplified form (林静宜) and swapped the order; v2 already matched by name.
    agents = [_agent("v1", "林靜宜"), _agent("v2", "王小明")]
    rows = _rows([("王小明", "fast"), ("林静宜", "avoid_congestion")])
    assert _modes(_map(agents, rows)) == {"v1": "avoid_congestion", "v2": "fast"}


def test_missing_rows_leave_unmatched_agents_without_decision():
    # With fewer rows than agents there is no positional matching: unknown names are dropped and agents
    # without a row get no decision, leaving them to the caller's fallback.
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
    # The model repeated 甲 and skipped 乙, so the row count still equals the batch size. The extra row belongs
    # to 甲 and must not be assigned to 乙 by position.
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


# Batch assembly: unique names per batch, every agent exactly once, no more batches than necessary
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
    assert sorted(flat) == sorted(a.agent_id for a in agents)  # every agent exactly once
    for b in batches:
        assert 1 <= len(b) <= bsize
        names = [name_of[aid] for aid in b]
        assert len(names) == len(set(names)), f"同批同名：{names}"
    mult = max((sum(1 for a in agents if (a.profile_name or a.agent_id) == n)
                for n in set(name_of.values())), default=0)
    assert len(batches) == max(math.ceil(len(agents) / bsize), mult)  # exactly the lower bound


def test_batches_split_duplicate_names_single_batch_case():
    agents, batches = _run_batches(["林靜宜", "王小明", "林靜宜"], bsize=30)
    _check_batches(agents, batches, 30)


def test_batches_split_duplicate_names_multi_batch_case():
    names = ["A", "A", "B", "A", "C", "D", "E", "B", "F", "G"]
    agents, batches = _run_batches(names, bsize=4)
    _check_batches(agents, batches, 4)


def test_batches_minimal_when_greedy_would_overshoot():
    # Filling in order would give [A,B] [C] [C]; the lower bound is two batches.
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
    # An empty name falls back to agent_id
    names = [rng.choice(pool) if rng.random() < 0.9 else "" for _ in range(n)]
    bsize = rng.randint(1, 12)
    agents, batches = _run_batches(names, bsize)
    _check_batches(agents, batches, bsize)


# Persona lookup: by the agent's own assignment, not by name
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
    # More agents than personas wrap around: pool[i % len].
    assert _jobs(profile_pool.personas_json([agents[3]])) == ["teacher"]


def test_personas_json_ignores_stale_assignment(dup_pool, monkeypatch):
    agents = [VehicleAgent.from_config(f"v{i}", DEFAULT_CONFIG) for i in range(3)]
    assert profile_pool.assign_to_agents(agents, pool_size=3)
    # The pool was replaced (e.g. personas regenerated) before these agents were reassigned, so the name at
    # the stored index no longer matches and the lookup must fall back to the name.
    monkeypatch.setattr(profile_pool, "_POOL_CACHE",
                        [_persona("陳大文", "chef"), _persona("林靜宜", "pilot"), _persona("王小明", "baker")])
    assert _jobs(profile_pool.personas_json([agents[0]])) == ["pilot"]


def test_personas_json_falls_back_to_name_without_assignment(dup_pool):
    a = _agent("v9", "王小明")  # never went through assign_to_agents, e.g. a rule-based persona
    assert _jobs(profile_pool.personas_json([a])) == ["driver"]
