"""Domain models: action modes, vehicle type normalization and link updates."""

from __future__ import annotations

from llm_abm_simulator.config import ACTION_MODE_PROFILES, DEFAULT_CONFIG
from llm_abm_simulator.domain.agent import VehicleAgent
from llm_abm_simulator.domain.road import Road
from llm_abm_simulator.domain.events import RouteStatus


def test_apply_action_mode_dict_partial_update():
    a = VehicleAgent.from_config("v1", DEFAULT_CONFIG)
    a.apply_action_mode({"mode_name": "avoid_congestion", "time_weight": 0.6})
    assert a.action_mode == "avoid_congestion"
    # Applying a mode loads its whole profile first (see docs/AGENT_DECISIONS.md); fields given explicitly in
    # the dict then override it, and the rest keep the profile's values.
    assert a.time_weight == 0.6
    assert a.comfort_weight == ACTION_MODE_PROFILES["avoid_congestion"].comfort_weight


def test_apply_action_mode_string():
    a = VehicleAgent.from_config("v1", DEFAULT_CONFIG)
    a.apply_action_mode("fast")
    assert a.action_mode == "fast"


def test_apply_vehicle_type():
    a = VehicleAgent.from_config("v1", DEFAULT_CONFIG)
    a.apply_vehicle_type("一輛機車")  # Chinese input maps to the canonical English value
    assert a.vehicle_type == "motorcycle"
    a.apply_vehicle_type("")  # an empty string leaves the type unchanged
    assert a.vehicle_type == "motorcycle"
    a.apply_vehicle_type("a family car")
    assert a.vehicle_type == "car"


def test_road_update_flow_congestion_and_weight():
    r = Road(road_id="r1", node_a="a", node_b="b", length=200, speed_car=50,
             speed_moto=40, capacity=10)
    r.update_flow(10, capacity_fallback=10.0, flow_multiplier=2.0)
    assert r.congestion_proxy == 1.0  # 10/10, clipped to 1
    assert r.weight == 200 * (1 + 10 * 2.0)  # same formula as the GAML model
    assert r.speed_limit_for("motorcycle") == 40


def test_route_status_serializes_to_value():
    assert str(RouteStatus.ARRIVED) == "arrived"
