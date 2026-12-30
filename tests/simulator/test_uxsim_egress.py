"""Egress on the UXsim engine: routing home, run extension and the declarable state.

Two properties need care:
- Egress vehicles are added after the declaration, towards home nodes no vehicle was heading to at the last
  route_search. Sparse routing must fill those route_pref rows immediately; all-zero rows make every vehicle
  take the first outgoing link under hard_deterministic until the next search (duo_update_time, 1800 s).
- The World's horizon is fixed at initialization, so time for a late egress must be reserved up front.

Runs the real engine on a small crop (as test_uxsim_reset.py does) instead of the full-city World.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from llm_abm_simulator import config
from llm_abm_simulator.config import DEFAULT_CONFIG
from llm_abm_simulator.domain.events import RouteStatus

pytest.importorskip("uxsim")

CROP_KM = 1.5
MAX_STEPS = 60  # 60 steps of 1 minute, as in config/simulation.toml
DECLARE_AT = 39  # minute 39: between the route searches at 1800 s and 3600 s, where missing rows matter most
EXTEND_MIN = 60


@pytest.fixture
def make_engine(monkeypatch):
    """Build an initialized engine on a small crop, ignoring UXSIM_* environment overrides."""
    from llm_abm_simulator.simulation import uxsim_sparse_routing
    from llm_abm_simulator.simulation.uxsim_engine import UXsimEngine
    monkeypatch.delenv("UXSIM_DEV_CROP_KM", raising=False)
    monkeypatch.delenv("UXSIM_DELTAN", raising=False)
    monkeypatch.setattr(config, "_RUNTIME_EGRESS", None)

    def make(*, n=200, max_steps=MAX_STEPS, extend=EXTEND_MIN, sparse=True, destination="residence"):
        monkeypatch.setattr(config, "UXSIM_CONFIG", dataclasses.replace(
            config.UXSIM_CONFIG, dev_crop_km=CROP_KM, sparse_route_search=sparse))
        monkeypatch.setattr(config, "EGRESS_CONFIG", dataclasses.replace(
            config.EGRESS_CONFIG, extend_minutes=extend, destination=destination))
        cfg = dataclasses.replace(DEFAULT_CONFIG, nb_agents=n, max_steps=max_steps, step_minutes=1,
                                  use_llm=False, seed=42)
        eng = UXsimEngine(cfg)
        eng.initialize()
        return eng

    yield make
    uxsim_sparse_routing.disable_sparse_routing()  # the patch is process-wide


def _run_until(eng, cycle: int) -> None:
    while eng.scheduler.cycle < cycle and not eng.scheduler.finished:
        eng.step()


def _run_to_end(eng, limit: int = 400) -> None:
    for _ in range(limit):
        if eng.scheduler.finished:
            return
        eng.step()
    raise AssertionError("run did not finish")


def _pref_sum(veh) -> float:
    rp = veh.route_pref
    return float(sum(rp.values())) if isinstance(rp, dict) else float(np.sum(rp))


def _dwell_ids(eng) -> set[str]:
    return {a.agent_id for a in eng._event_agents() if a.phase == "dwell"}


def _home_share(eng, ids: set[str]) -> float:
    by_id = {a.agent_id: a for a in eng._event_agents()}
    return sum(1 for i in ids if by_id[i].phase == "home") / max(1, len(ids))


# Routing
def test_egress_cars_launch_with_a_route_home(make_engine):
    eng = make_engine()
    _run_until(eng, DECLARE_AT)
    assert len(_dwell_ids(eng)) > 50, "前置：大多數事件車已抵達球場"
    eng.declare_egress()
    eng.step()
    launched = [a for a in eng._event_agents() if a.phase == "egress"]
    assert launched, "散場宣告後的下一步應有車離場"
    zero = [a.agent_id for a in launched if _pref_sum(eng._veh[a.agent_id]) == 0]
    assert zero == [], f"{len(zero)}/{len(launched)} 台散場車出發時沒有往家的路徑偏好（全 0）"


def test_egress_routing_matches_native_all_pairs_exactly(make_engine):
    """Sparse routing plus filled-in rows gets every vehicle home in the same cycle as native all-pairs."""
    results = []
    for sparse in (True, False):
        eng = make_engine(sparse=sparse)
        _run_until(eng, DECLARE_AT)
        dwell = _dwell_ids(eng)
        eng.declare_egress()
        _run_to_end(eng)
        results.append({a.agent_id: (a.phase, a.egress_arrival_cycle) for a in eng._event_agents()})
        assert _home_share(eng, dwell) >= 0.95, f"sparse={sparse}: 散場車大多應返家"
    assert results[0] == results[1]


# Run extension
def test_late_declaration_extends_run_until_everyone_is_home(make_engine):
    eng = make_engine()
    _run_until(eng, MAX_STEPS - 5)
    dwell = _dwell_ids(eng)
    eng.declare_egress()
    assert eng.scheduler.max_steps > MAX_STEPS, "宣告散場應延長本次 run"
    _run_to_end(eng)
    assert eng.scheduler.cycle > MAX_STEPS
    assert _home_share(eng, dwell) >= 0.95
    # The run ends once everyone is home (or stuck) instead of using the whole reserved extension.
    assert eng.scheduler.cycle < MAX_STEPS + EXTEND_MIN
    assert eng.scheduler.max_steps == eng.scheduler.cycle


def test_declare_after_simulation_complete_resumes_egress(make_engine):
    eng = make_engine()
    _run_to_end(eng)
    assert eng.scheduler.cycle == MAX_STEPS
    dwell = _dwell_ids(eng)
    assert dwell and eng.egress_declarable()
    msg = eng.declare_egress()
    assert not msg.startswith("Reached max steps"), msg
    assert eng.egress_declared
    assert not eng.scheduler.finished, "已跑完再宣告：要能繼續跑散場"
    snap = eng.snapshot_now()
    assert snap.max_steps == eng.scheduler.max_steps > MAX_STEPS  # extended total for the frontend counter
    _run_to_end(eng)
    assert _home_share(eng, dwell) >= 0.95


def test_extend_zero_refuses_declaration_after_complete(make_engine):
    """With extend_minutes=0 a finished run cannot declare egress, since no vehicle could move any more."""
    eng = make_engine(extend=0)
    _run_to_end(eng)
    assert not eng.egress_declarable()
    assert eng.declare_egress() == "Reached max steps; reset first."
    assert not eng.egress_declared
    assert eng.scheduler.finished


def test_reserved_egress_horizon_does_not_change_ingress(make_engine):
    """Reserving egress time in the World leaves ingress unchanged, step by step and vehicle by vehicle."""
    traces = []
    for extend in (0, EXTEND_MIN):
        eng = make_engine(extend=extend)
        trace = []
        for _ in range(45):
            eng.step()
            trace.append([(a.agent_id, a.x, a.y, a.route_status, a.phase) for a in eng.agents])
        traces.append(trace)
    assert traces[0] == traces[1]


def test_reset_restores_max_steps_and_egress_state(make_engine):
    eng = make_engine()
    _run_to_end(eng)
    eng.declare_egress()
    assert eng.scheduler.max_steps > MAX_STEPS
    eng.reset()
    assert eng.scheduler.max_steps == MAX_STEPS
    assert eng.scheduler.cycle == 0 and not eng.scheduler.finished
    assert not eng.egress_declared


# Declarable state (drives the frontend button)
def test_egress_declarable_reflects_state(make_engine):
    eng = make_engine()
    assert not eng.egress_declarable(), "還沒有車抵達球場 → 不可宣告"
    assert eng.snapshot_now().metrics["egress_declarable"] is False
    _run_until(eng, DECLARE_AT)
    assert eng.egress_declarable()
    assert eng.snapshot_now().metrics["egress_declarable"] is True
    eng.declare_egress()
    assert not eng.egress_declarable(), "已宣告 → 不可再宣告"
    assert eng.snapshot_now().metrics["egress_declarable"] is False


def test_early_finish_waits_for_moving_cars_but_not_for_stuck_ones(make_engine):
    """Past the original max_steps, the run waits for vehicles still on the road but not for stuck ones.

    A vehicle aborted by UXsim becomes ERROR; waiting for it would run to the reserved limit.
    """
    eng = make_engine()
    _run_until(eng, MAX_STEPS - 5)
    eng.declare_egress()
    _run_until(eng, MAX_STEPS + 1)
    if eng.scheduler.finished:
        pytest.skip("所有車已在原 max_steps 內返家，無法構造延長期間的情境")
    cycle = eng.scheduler.cycle
    agents = eng._event_agents()
    last = agents[0]
    for a in agents[1:]:
        a.phase = "home"
    last.phase, last.route_status = "egress", RouteStatus.MOVING
    eng._maybe_finish_egress(cycle)
    assert not eng.scheduler.finished, "還有車在散場途中 → 不可提早結束"
    last.route_status = RouteStatus.ERROR
    eng._maybe_finish_egress(cycle)
    assert eng.scheduler.finished and eng.scheduler.max_steps == cycle


def test_declare_requiring_arrivals_is_noop_until_cars_reach_the_stadium(make_engine):
    eng = make_engine()
    assert eng.declare_egress(require_arrivals=True) is None
    assert not eng.egress_declared
    _run_until(eng, DECLARE_AT)
    msg = eng.declare_egress(require_arrivals=True)
    assert msg and msg.startswith("Egress declared")
    assert eng.egress_declared
