"""UXsimEngine.reset(): the engine must be able to step again afterwards.

super().reset() calls initialize(), which builds the new World, so backend state (_world, _veh, _link_by_road,
_roads_by_id) must not be cleared after it. Frontend reset, persona regeneration and scenario switches all use
reset().

Runs the real engine on a small crop; the full-city World needs about 9 GB and several minutes to build.
"""

from __future__ import annotations

import dataclasses

import pytest

from llm_abm_simulator import config
from llm_abm_simulator.config import DEFAULT_CONFIG

pytest.importorskip("uxsim")

CROP_KM = 1.5  # fast to build, yet with enough nodes to place the event vehicles


@pytest.fixture
def ux_engine(monkeypatch):
    """Return an uninitialized engine on a small crop, ignoring UXSIM_* environment overrides."""
    from llm_abm_simulator.simulation.uxsim_engine import UXsimEngine
    monkeypatch.delenv("UXSIM_DEV_CROP_KM", raising=False)
    monkeypatch.delenv("UXSIM_DELTAN", raising=False)
    monkeypatch.setattr(config, "UXSIM_CONFIG",
                        dataclasses.replace(config.UXSIM_CONFIG, dev_crop_km=CROP_KM))
    cfg = dataclasses.replace(DEFAULT_CONFIG, nb_agents=8, max_steps=6, step_minutes=5,
                              use_llm=False, seed=42)
    return UXsimEngine(cfg)


def test_reset_then_step_does_not_raise(ux_engine):
    eng = ux_engine
    eng.initialize()
    assert eng._world is not None and eng._veh, "前置：小網路上應有建好的 World 與車"
    eng.step()
    eng.step()
    old_world = eng._world

    eng.reset()

    # The backend must be a new World, neither cleared nor carried over.
    assert eng.is_initialized
    assert eng._world is not None, "reset 後 _world 不可為 None（否則下一步 step 會丟 RuntimeError）"
    assert eng._world is not old_world
    assert eng._link_by_road and eng._roads_by_id
    assert eng._veh, "reset 後應為新 agents 重新建車"
    # No vehicle handle may belong to the old World.
    assert all(v.W is eng._world for v in eng._veh.values())
    # Per-run state starts empty.
    assert eng._veh_prog == {}
    assert eng._injected == {}
    assert eng._reroute_cycle == {}
    assert eng._respawn_count == {}

    snap = eng.step()
    assert snap.cycle == 1, "reset 後週期應從 1 重新開始"


def test_reset_twice_then_step(ux_engine):
    eng = ux_engine
    eng.initialize()
    eng.step()
    eng.reset()
    eng.reset()  # e.g. Reset pressed twice in the frontend
    assert eng.is_initialized and eng._world is not None
    assert eng.step().cycle == 1
    assert eng.step().cycle == 2


def test_reset_is_deterministic(ux_engine):
    """After a reset with the same seed, the first step matches that of the first run."""
    eng = ux_engine
    eng.initialize()
    first = [(a.agent_id, round(a.x, 2), round(a.y, 2), str(a.route_status))
             for a in eng.step().agents]
    eng.step()
    eng.reset()
    again = [(a.agent_id, round(a.x, 2), round(a.y, 2), str(a.route_status))
             for a in eng.step().agents]
    assert first == again


def test_reset_clears_previous_decision_log(ux_engine):
    """A snapshot between reset and the first step (e.g. set_view) must not show the old decision log."""
    eng = ux_engine
    eng.initialize()
    eng.step()
    eng._decision_log = [{"agent_id": "stale", "cycle": 99}]
    eng._decision_health = {"triggered": 1, "decided": 1, "fallback": 0, "source": "llm"}
    eng._rag_provenance = [{"source": "stale"}]
    eng.reset()
    assert eng._decision_log == []
    assert eng._decision_health == {}
    assert eng._rag_provenance == []



def test_reset_releases_previous_world_before_building_new(ux_engine, monkeypatch):
    """The old World (about 9 GiB at city scale) is released before the new one is built."""
    import gc
    import weakref
    eng = ux_engine
    eng.initialize()
    eng.step()
    old_ref = weakref.ref(eng._world)
    seen = []
    orig_build = type(eng)._build_world_and_vehicles

    def _spy(self):
        seen.append(old_ref() is None)  # no gc here: the engine itself must have released the old World
        orig_build(self)

    monkeypatch.setattr(type(eng), "_build_world_and_vehicles", _spy)
    # Automatic gc often happens to run in time on a small network but not at city scale (few, huge arrays).
    # The World has reference cycles, so the engine must collect it explicitly before building the new one.
    gc.disable()
    try:
        eng.reset()
    finally:
        gc.enable()
    assert seen == [True], "建新 World 時舊 World 仍存活（_veh / _link_by_road 未清或未回收）"
    assert eng.step().cycle == 1


def test_legacy_reset_clears_previous_decision_log(small_config):
    """The legacy engine shares SimulationEngine.initialize, so the same guarantee holds."""
    from llm_abm_simulator.simulation.engine import SimulationEngine
    eng = SimulationEngine(small_config)
    eng.initialize()
    eng.step()
    eng._decision_log = [{"agent_id": "stale", "cycle": 99}]
    eng._decision_health = {"triggered": 1, "decided": 1, "fallback": 0, "source": "llm"}
    eng._rag_provenance = [{"source": "stale"}]
    eng.reset()
    assert (eng._decision_log, eng._decision_health, eng._rag_provenance) == ([], {}, [])
    assert eng.step().cycle == 1
