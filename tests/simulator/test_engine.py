"""Engine integration tests: lifecycle, determinism, metrics and payloads.

They load the real GIS data and the bundled OSM network (data/tainan_roads.graphml).
"""

from __future__ import annotations

from llm_abm_simulator.simulation.engine import SimulationEngine


def _run(cfg):
    eng = SimulationEngine(cfg)
    eng.initialize()
    states = eng.run_to_completion()
    return eng, states


def test_lifecycle_and_max_steps(small_config):
    eng, states = _run(small_config)
    assert eng.is_initialized
    assert len(states) == small_config.max_steps
    assert states[-1].cycle == small_config.max_steps
    assert states[-1].finished is True
    assert len(eng.agents) == small_config.nb_agents


def test_determinism_same_seed(small_config):
    _, s1 = _run(small_config)
    _, s2 = _run(small_config)
    f1 = [(a.agent_id, a.lat, a.lng, a.route_status) for a in s1[-1].agents]
    f2 = [(a.agent_id, a.lat, a.lng, a.route_status) for a in s2[-1].agents]
    assert f1 == f2


def test_agents_make_progress(small_config):
    # 20 vehicles, because a detour can temporarily increase the straight-line distance of a few.
    import dataclasses
    cfg = dataclasses.replace(small_config, nb_agents=20)
    _, states = _run(cfg)
    first = {a.agent_id: a.distance_to_destination for a in states[0].agents}
    last = {a.agent_id: a.distance_to_destination for a in states[-1].agents}
    assert any(k in last and last[k] < first[k] for k in first)


def test_snapshot_shape(small_config):
    _, states = _run(small_config)
    msg = states[-1].to_message()
    assert msg["type"] == "state_update"
    for key in ("cycle", "agents", "roads", "metrics", "mode_distribution", "status_distribution"):
        assert key in msg
    a = msg["agents"][0]
    for key in ("agent_id", "lat", "lng", "route_status", "action_mode", "vehicle_type"):
        assert key in a


def test_metrics_history_recorded(small_config):
    eng, _ = _run(small_config)
    # History lives in memory only; the frontend charts and build_analysis both read it.
    assert len(eng.recorder.history) == small_config.max_steps
    entry = eng.recorder.history[-1]
    for key in ("cycle", "elapsed_minutes", "active_road_count", "average_congestion_proxy"):
        assert key in entry


def test_init_payload_geojson(small_config):
    eng, _ = _run(small_config)
    payload = eng.init_payload()
    assert payload["towns_geojson"]["type"] == "FeatureCollection"
    assert payload["roads_geojson"]["type"] == "FeatureCollection"
    assert len(payload["towns_geojson"]["features"]) == 37  # Tainan has 37 districts
    assert "lat" in payload["stadium"] and "lng" in payload["stadium"]


def test_reset_reinitializes(small_config):
    eng, _ = _run(small_config)
    eng.reset()
    assert eng.scheduler.cycle == 0
    assert eng.is_initialized
    assert len(eng.agents) == small_config.nb_agents


# Declaring egress extends the run. The logic is shared in SimulationEngine; UXsim is additionally limited
# by the horizon reserved in its World.
def _egress_cfg(monkeypatch, extend: int) -> None:
    import dataclasses

    from llm_abm_simulator import config
    monkeypatch.setattr(config, "_RUNTIME_EGRESS", None)
    monkeypatch.setattr(config, "EGRESS_CONFIG",
                        dataclasses.replace(config.EGRESS_CONFIG, extend_minutes=extend))


def test_declare_egress_after_complete_extends_run(small_config, monkeypatch):
    _egress_cfg(monkeypatch, extend=30)
    eng, _ = _run(small_config)
    assert eng.scheduler.finished
    msg = eng.declare_egress()
    assert not msg.startswith("Reached max steps"), msg
    assert eng.egress_declared
    assert eng.scheduler.max_steps > small_config.max_steps
    assert not eng.scheduler.finished
    eng.step()
    assert eng.scheduler.cycle == small_config.max_steps + 1
    eng.reset()
    assert eng.scheduler.max_steps == small_config.max_steps
    assert not eng.egress_declared


def test_declare_egress_after_complete_without_extension_is_refused(small_config, monkeypatch):
    _egress_cfg(monkeypatch, extend=0)
    eng, _ = _run(small_config)
    assert eng.declare_egress() == "Reached max steps; reset first."
    assert not eng.egress_declared
    assert eng.scheduler.finished


def test_declare_requiring_arrivals_is_noop_before_any_arrival(small_config, monkeypatch):
    """The WebSocket passes require_arrivals=True: with no vehicle at the stadium the call returns None."""
    _egress_cfg(monkeypatch, extend=30)
    eng = SimulationEngine(small_config)
    eng.initialize()
    assert eng.declare_egress(require_arrivals=True) is None
    assert not eng.egress_declared
    assert eng.scheduler.max_steps == small_config.max_steps


def test_dwell_cars_scheduled_after_the_run_ends_do_not_block_early_finish(small_config, monkeypatch):
    """The run does not wait for vehicles whose departure falls after its end.

    This happens when the departure window outlasts the extension; such vehicles cannot move any more.
    """
    from llm_abm_simulator.domain.events import RouteStatus
    _egress_cfg(monkeypatch, extend=30)
    eng = SimulationEngine(small_config)
    eng.initialize()
    a = eng._event_agents()[0]
    a.phase, a.route_status = "dwell", RouteStatus.ARRIVED
    a.egress_cycle = None
    assert eng._may_still_move(a)
    a.egress_cycle = eng.scheduler.max_steps
    assert eng._may_still_move(a)
    a.egress_cycle = eng.scheduler.max_steps + 1
    assert not eng._may_still_move(a)
