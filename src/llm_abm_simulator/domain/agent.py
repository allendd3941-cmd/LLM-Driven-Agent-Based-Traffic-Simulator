"""Vehicle agent data model.

Holds state and state transitions (applying an action_mode, updating memory, building payloads). Routing
and movement are driven by ``simulation``, and there is no networkx dependency, so the domain layer can
be unit tested alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..config import MemoryConfig, PerceptionContextConfig, SimulationConfig
from .events import RouteStatus

# Qualitative labels for trip memory. The prompt relies on these values, so they are not
# configurable in TOML; only the numeric thresholds in MemoryConfig are. See
# docs/AGENT_DECISIONS.md.
FEEL_SMOOTH = "smooth"
FEEL_NORMAL = "normal"
FEEL_CONGESTED = "congested"

MOVED_FORWARD = "前進中"
MOVED_SLOW = "緩慢"
MOVED_STALLED = "停滯"

SMOOTH_GOOD = "順暢"
SMOOTH_MID = "中等"
SMOOTH_ROUGH = "不順"

# trip_summary phrase for each overall smoothness label
_SMOOTHNESS_PHRASE = {
    SMOOTH_GOOD: "mostly smooth",
    SMOOTH_MID: "stop-and-go throughout",
    SMOOTH_ROUGH: "congested for most of the trip",
}

# Labels for the current environment sent to the LLM; the prompt relies on them. Thresholds are in
# PerceptionContextConfig.
SPEED_FREE = "自由流"
SPEED_SLOW = "略慢"
SPEED_JAM = "壅塞緩行"
SPEED_ARRIVED = "已抵達"
AHEAD_CLEAR = "前方順暢"


def _traffic_feel(proxy: float, is_crowded: bool, cfg: MemoryConfig) -> str:
    """Return the congestion feel of the current step from congestion_proxy or the is_crowded flag."""
    if proxy >= cfg.feel_congested_proxy or is_crowded:
        return FEEL_CONGESTED
    if proxy >= cfg.feel_normal_proxy:
        return FEEL_NORMAL
    return FEEL_SMOOTH


def _moved_label(dist_moved_m: float, step_minutes: int, cfg: MemoryConfig) -> str:
    """Classify movement in the current step by effective speed (displacement / cycle time, in km/h).

    Using speed instead of metres per step makes the label independent of the step length. A vehicle
    held at a red light or stuck in a jam (displacement near 0) counts as stalled.
    """
    eff_kmh = (dist_moved_m / 1000.0) / (step_minutes / 60.0) if step_minutes > 0 else 0.0
    if eff_kmh < cfg.moved_stalled_kmh:
        return MOVED_STALLED
    if eff_kmh < cfg.moved_slow_kmh:
        return MOVED_SLOW
    return MOVED_FORWARD


def _smoothness_label(avg_proxy: float, cfg: MemoryConfig) -> str:
    """Classify the smoothness of the whole trip by its average congestion_proxy."""
    if avg_proxy >= cfg.smoothness_rough_proxy:
        return SMOOTH_ROUGH
    if avg_proxy >= cfg.smoothness_mid_proxy:
        return SMOOTH_MID
    return SMOOTH_GOOD


def _where_label(town: str, road_name: str, road_id: str) -> str:
    """Return ``district・road``, falling back to the district, the road name or road_id alone."""
    if town and road_name:
        return f"{town}・{road_name}"
    if town:
        return town
    return road_name or road_id or "未知位置"


def _km_label(distance_m: float, decimals: int) -> str:
    return f"約 {distance_m / 1000:.{decimals}f} 公里"


def speed_status_label(speed_kmh: float, limit_kmh: float, cfg: PerceptionContextConfig) -> str:
    """Classify speed relative to the limit, so that the LLM can tell whether the vehicle is crawling."""
    if limit_kmh <= 0:
        return SPEED_FREE
    ratio = speed_kmh / limit_kmh
    if ratio >= cfg.speed_free_ratio:
        return SPEED_FREE
    if ratio >= cfg.speed_slow_ratio:
        return SPEED_SLOW
    return SPEED_JAM


def road_ahead_label(distance_m: float, road_name: str) -> str:
    """Describe congestion ``distance_m`` metres ahead (legacy engine, which scans along the path)."""
    where = road_name or "前方路段"
    return f"前方約 {distance_m / 1000:.1f} 公里後壅塞（{where}）"


def road_ahead_next_label(road_name: str) -> str:
    """Describe congestion on the next OSM link (UXsim engine, which only looks one link ahead)."""
    return f"下一條路壅塞（{road_name or '前方路段'}）"


def clean_highway(highway: str) -> str:
    """Return the first keyword of an OSM highway tag, which may be a stringified list."""
    return highway.split(",")[0].strip().strip("[]'\" ") if highway else ""


@dataclass
class VehicleAgent:
    """State of one vehicle agent."""

    # Identity
    agent_id: str
    profile_name: str = ""
    # Index into the persona pool, set at init by profile_pool.assign_to_agents. Personas are looked
    # up by index, not by name, because names in the pool can repeat
    persona_index: int | None = None
    # event: heads for the event venue (stadium) and may use the LLM core. ambient: background
    # traffic without an event destination, always rule-based and without memory (see
    # docs/DEMAND.md)
    role: str = "event"

    # Origin and destination
    origin_town: str = ""
    destination_town: str = ""
    vehicle_type: str = "car"

    # action_mode: name plus movement preferences (weights and flags: legacy engine only)
    action_mode: str = "fast"
    desired_speed: float = 40.0  # km/h
    speed_car_preference: float = 45.0
    speed_moto_preference: float = 35.0
    road_type_preference: list[str] = field(default_factory=list)
    route_randomness: float = 0.15
    comfort_weight: float = 0.20
    time_weight: float = 0.45
    distance_weight: float = 0.25
    capacity_weight: float = 0.10
    # Routing flags set from ACTION_MODE_PROFILES; the defaults mean plain shortest path
    congestion_penalty: float = 0.0
    avoid_threshold: float = 1.0
    road_class_bias: float = 0.0
    recompute_on_crowded: bool = True
    custom_params: dict[str, Any] = field(default_factory=dict)

    # Trip state
    route_status: RouteStatus = RouteStatus.CREATED
    waiting_for_origin: bool = False  # not departed yet: does not move, not counted in flows, not shown
    departure_cycle: int = 0  # departure cycle (staged departure); 0 = at the start

    # Egress (see docs/DEMAND.md)
    # phase: ingress (to the stadium) -> dwell (parked there) -> egress (heading home) -> home
    phase: str = "ingress"
    home_node: str | None = None  # egress destination, set at creation: residence or origin
    home_town: str = ""  # district of home_node (display/analysis)
    egress_cycle: int | None = None  # scheduled departure, staggered after egress is declared
    egress_start_cycle: int | None = None  # cycle in which the egress leg starts, for its travel time
    egress_arrival_cycle: int | None = None  # cycle of arrival at home
    # Nodes visited over the whole trip, ingress then egress; event vehicles only
    visited_nodes: list[str] = field(default_factory=list)
    egress_path_split: int = 0  # index in visited_nodes where egress starts (frontend path colours)

    # Position on the road network (metres, EPSG:3826)
    x: float = 0.0
    y: float = 0.0
    current_node: str | None = None
    destination_node: str | None = None
    current_path: list[str] = field(default_factory=list)
    path_index: int = 0
    edge_progress: float = 0.0  # metres travelled on the current edge, kept across steps
    current_road_id: str = ""
    current_road_name: str = ""  # from Road.road_name (OSM name, may be empty)
    current_road_class: str = ""  # from Road.highway, cleaned (primary/secondary/...)
    current_town: str = ""

    # Perception and movement
    speed_kmh: float = 40.0
    perception_radius: float = 300.0
    is_crowded: bool = False
    waiting_at_signal: bool = False  # waiting at a signalized intersection in this step
    arrival_cycle: int | None = None  # cycle of the first arrival, for travel time analysis
    distance_moved_last_step: float = 0.0
    distance_to_destination: float = 0.0
    nearby_agent_count: int = 0
    congestion_proxy: float = 0.0
    selected_action: str = "none"
    decision_reason: str = ""  # why the decision core chose this action_mode (shown in the frontend)
    last_decision_cycle: int | None = None  # cycle of the last new decision (inspector, decision log)
    last_reroute_cycle: int = -(10**9)  # last path recomputation; default: no cooldown for the first one

    # Perception labels for the LLM, set by the engine every step (see docs/AGENT_DECISIONS.md)
    traffic_here: str = ""  # congestion on the current link: smooth / normal / congested
    speed_status: str = ""  # speed relative to the limit (SPEED_* labels)
    road_ahead: str = ""  # congestion on the next link (legacy engine: within a fixed lookahead)

    # Memory of a single trip: a running ``summary`` from a deterministic template plus a few
    # aggregates, recomputed every step from the accumulators below. See docs/AGENT_DECISIONS.md.
    memory: dict[str, Any] = field(default_factory=dict)

    # Event-triggered decision state
    _prev_congestion_signal: bool = field(default=False, repr=False)  # previous step, for edge detection
    _decision_cooldown_until: int = field(default=0, repr=False)  # no new trigger before this cycle

    # Memory accumulators, not sent to the LLM
    _start_cycle: int | None = field(default=None, repr=False)
    _prev_mode: str = field(default="", repr=False)
    _prev_distance: float | None = field(default=None, repr=False)
    _mode_switch_count: int = field(default=0, repr=False)
    _congested_spots: list[str] = field(default_factory=list, repr=False)
    _smoothness_sum: float = field(default=0.0, repr=False)
    _smoothness_n: int = field(default=0, repr=False)

    @classmethod
    def from_config(cls, agent_id: str, cfg: SimulationConfig) -> "VehicleAgent":
        return cls(
            agent_id=agent_id,
            vehicle_type=cfg.default_vehicle_type,
            destination_town=cfg.destination_town_name,
            desired_speed=cfg.default_desired_speed_kmh,
            speed_car_preference=cfg.default_speed_car_kmh,
            speed_moto_preference=cfg.default_speed_moto_kmh,
            road_type_preference=list(cfg.default_road_type_preference),
            route_randomness=cfg.default_route_randomness,
            comfort_weight=cfg.default_comfort_weight,
            time_weight=cfg.default_time_weight,
            distance_weight=cfg.default_distance_weight,
            capacity_weight=cfg.default_capacity_weight,
            perception_radius=cfg.perception_radius_m,
            speed_kmh=cfg.default_desired_speed_kmh,
        )

    def apply_action_mode(self, payload: dict[str, Any] | str | None) -> None:
        """Apply an action_mode from a decision response; missing fields keep their value.

        A string is a mode name (e.g. "fast") and applies the matching ACTION_MODE_PROFILES entry. A
        dict holds mode_name (or mode), move_speed, weights and so on: the named profile is applied
        first, then explicit numeric fields override it, which lets the LLM fine-tune.
        """
        if payload is None:
            return
        if isinstance(payload, str):
            self.action_mode = payload or self.action_mode
            self._apply_named_profile(self.action_mode)
            return

        if "mode_name" in payload:
            self.action_mode = str(payload["mode_name"])
            self._apply_named_profile(self.action_mode)
        elif "mode" in payload:
            self.action_mode = str(payload["mode"])
            self._apply_named_profile(self.action_mode)

        _set = self._maybe_set_float
        _set(payload, "move_speed", "desired_speed")
        _set(payload, "speed_car", "speed_car_preference")
        _set(payload, "speed_moto", "speed_moto_preference")
        _set(payload, "route_randomness", "route_randomness")
        _set(payload, "comfort_weight", "comfort_weight")
        _set(payload, "time_weight", "time_weight")
        _set(payload, "distance_weight", "distance_weight")
        _set(payload, "capacity_weight", "capacity_weight")
        if "custom_params" in payload and isinstance(payload["custom_params"], dict):
            self.custom_params = dict(payload["custom_params"])

    def _maybe_set_float(self, payload: dict[str, Any], key: str, attr: str) -> None:
        if key in payload:
            try:
                setattr(self, attr, float(payload[key]))
            except (TypeError, ValueError):
                pass

    def _apply_named_profile(self, mode_name: str) -> None:
        """Apply the numbers and routing flags of a named profile; unknown names are ignored."""
        from ..config import ACTION_MODE_PROFILES

        prof = ACTION_MODE_PROFILES.get(mode_name)
        if prof is None:
            return
        self.desired_speed = prof.desired_speed_kmh
        self.time_weight = prof.time_weight
        self.distance_weight = prof.distance_weight
        self.comfort_weight = prof.comfort_weight
        self.capacity_weight = prof.capacity_weight
        self.congestion_penalty = prof.congestion_penalty
        self.avoid_threshold = prof.avoid_threshold
        self.road_class_bias = prof.road_class_bias
        self.recompute_on_crowded = prof.recompute_on_crowded
        self.route_randomness = prof.route_randomness

    def apply_vehicle_type(self, requested: str) -> None:
        """Set the vehicle type, normalized to "car" or "motorcycle".

        Accepts English terms and the Chinese values 機車 / 汽車; anything else is ignored.
        """
        if not requested:
            return
        low = requested.lower()
        if "機車" in requested or any(k in low for k in ("motorcycle", "motorbike", "scooter", "moped")):
            self.vehicle_type = "motorcycle"
        elif "汽車" in requested or any(k in low for k in ("car", "automobile", "sedan")):
            self.vehicle_type = "car"

    def routing_weights(self) -> dict[str, float]:
        """Return the time/distance/comfort/capacity weights for path planning."""
        return {
            "time": self.time_weight,
            "distance": self.distance_weight,
            "comfort": self.comfort_weight,
            "capacity": self.capacity_weight,
        }

    def routing_strategy(self) -> dict[str, Any]:
        """Return the find_path strategy: weights, action_mode flags and a per-agent salt to spread routes."""
        return {
            **self.routing_weights(),
            "congestion_penalty": self.congestion_penalty,
            "avoid_threshold": self.avoid_threshold,
            "road_class_bias": self.road_class_bias,
            "randomness": self.route_randomness,
            "salt": self.agent_id,
        }

    def build_action_mode_payload(self) -> dict[str, Any]:
        return {
            "mode_name": self.action_mode,
            "move_speed": self.desired_speed,
            "speed_car": self.speed_car_preference,
            "speed_moto": self.speed_moto_preference,
            "road_type_preference": list(self.road_type_preference),
            "route_randomness": self.route_randomness,
            "comfort_weight": self.comfort_weight,
            "time_weight": self.time_weight,
            "distance_weight": self.distance_weight,
            "capacity_weight": self.capacity_weight,
            "custom_params": dict(self.custom_params),
        }

    def build_environment_payload(self) -> dict[str, Any]:
        """Return the vehicle's local environment as qualitative labels for the LLM.

        Only assembles fields that the engine sets every step and leaves out the raw congestion_proxy.
        See docs/AGENT_DECISIONS.md.
        """
        return {
            "current_town": self.current_town,
            "current_road": self._current_road_label(),
            "route_status": str(self.route_status),
            "traffic_here": self.traffic_here,
            "speed_status": self.speed_status,
            "road_ahead": self.road_ahead,
            "nearby_agent_count": self.nearby_agent_count,
            "distance_to_destination_m": round(self.distance_to_destination),
        }

    def _current_road_label(self) -> str:
        """Return the road name with its class, or whichever is available, or road_id."""
        name, cls = self.current_road_name, self.current_road_class
        if name and cls:
            return f"{name}（{cls}）"
        if name:
            return name
        if cls:
            return f"（{cls}）"
        return self.current_road_id or "—"

    def build_api_payload(self) -> dict[str, Any]:
        """Return the per-step state passed in-process to the llm_server decision pipeline."""
        return {
            "agent_id": self.agent_id,
            "agent_name": self.profile_name,
            "origin_town": self.origin_town,
            "destination_town": self.destination_town,
            "action_mode": self.action_mode,
            "vehicle_type": self.vehicle_type,
            "environment": self.build_environment_payload(),
            "memory": self.memory,
        }

    def update_memory(self, cycle: int, step_minutes: int, cfg: MemoryConfig) -> None:
        """Recompute ``memory`` from the accumulators; called once per step, for event vehicles only.

        It uses no randomness, so the same seed gives the same trajectory.
        """
        feel = _traffic_feel(self.congestion_proxy, self.is_crowded, cfg)
        where = _where_label(self.current_town, self.current_road_name, self.current_road_id)
        closer = (
            self._prev_distance is not None
            and self.distance_to_destination < self._prev_distance - 1e-6
        )
        arrived = self.route_status == RouteStatus.ARRIVED

        # Update the accumulators
        if self._start_cycle is None:
            self._start_cycle = cycle
        if self._prev_mode and self.action_mode != self._prev_mode:
            self._mode_switch_count += 1
        if feel == FEEL_CONGESTED and where not in self._congested_spots \
                and len(self._congested_spots) < cfg.congested_spots_max:
            self._congested_spots.append(where)
        self._smoothness_sum += self.congestion_proxy
        self._smoothness_n += 1
        self._prev_mode = self.action_mode
        self._prev_distance = self.distance_to_destination

        elapsed_steps = cycle - self._start_cycle + 1
        avg_proxy = self._smoothness_sum / max(self._smoothness_n, 1)
        summary = self._compose_summary(elapsed_steps, step_minutes, avg_proxy, closer, arrived, cfg)

        # Fixed size: running summary, latest impressions and aggregates
        self.memory = {
            "summary": summary,
            "step": cycle,
            "where": where,
            "traffic_feel": feel,
            "mode_used": self.action_mode,
            "moved": _moved_label(self.distance_moved_last_step, step_minutes, cfg),
            "getting_closer": bool(closer),
            "remaining": _km_label(self.distance_to_destination, cfg.distance_decimals),
            "elapsed": f"約 {elapsed_steps * step_minutes} 分鐘（{elapsed_steps} 步）",
            "congested_spots": list(self._congested_spots),
            "mode_switches": self._mode_switch_count,
            "overall_smoothness": _smoothness_label(avg_proxy, cfg),
        }

    def begin_egress_leg(self, cycle: int, carry_memory: bool = False) -> None:
        """Switch to the egress leg.

        ``egress_start_cycle`` and ``egress_path_split`` are always set (egress travel time, splitting
        the path). With ``carry_memory`` the ingress memory and accumulators are kept, so egress
        decisions can draw on them. Without it they are cleared and the two legs are measured
        independently (ablation baseline).
        """
        self.egress_start_cycle = cycle
        self.egress_path_split = len(self.visited_nodes)
        if carry_memory:
            return
        self._start_cycle = None
        self._prev_distance = None
        self._prev_mode = ""
        self._mode_switch_count = 0
        self._congested_spots = []
        self._smoothness_sum = 0.0
        self._smoothness_n = 0
        self.memory = {}

    def _compose_summary(
        self, elapsed_steps: int, step_minutes: int, avg_proxy: float,
        closer: bool, arrived: bool, cfg: MemoryConfig,
    ) -> str:
        """Build the English trip summary from the accumulators with a fixed template."""
        parts = [f"From {self.origin_town or 'origin'} to {self.destination_town or 'destination'}"]
        parts.append(_SMOOTHNESS_PHRASE[_smoothness_label(avg_proxy, cfg)])
        if self._congested_spots:
            parts.append("hit congestion around " + ", ".join(self._congested_spots))
        if self._mode_switch_count > 0:
            parts.append(f"switched strategy {self._mode_switch_count} time(s), now using \"{self.action_mode}\"")
        if arrived:
            parts.append("now arrived at the destination")
        else:
            parts.append("approaching the destination" if closer else "progress is slow")
        parts.append(f"traveled ~{elapsed_steps * step_minutes} min")
        return "; ".join(parts) + "."
