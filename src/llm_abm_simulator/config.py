"""Typed schema and loader for the simulator parameters.

``config/simulation.toml`` is the single source of truth for tunable parameters. The dataclasses below
define the schema and the fallback defaults used when a TOML key (or the whole file) is missing; TOML
key names match the dataclass field names.
"""

from __future__ import annotations

import dataclasses
import logging
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Project paths
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent

DATA_DIR = PROJECT_ROOT / "data"
GIS_DIR = DATA_DIR / "gis"  # source shapefiles and population data
OUTPUT_DIR = PROJECT_ROOT / "output"  # runtime artifacts such as the persona pool (gitignored)
FRONTEND_DIR = PROJECT_ROOT / "simulation_web" / "frontend"
CONFIG_TOML = PROJECT_ROOT / "config" / "simulation.toml"

# District boundaries for all of Taiwan; the union of the selected county also bounds the OSM download.
TOWN_SHP = GIS_DIR / "TOWN_MOI_1140318_3826.shp"
STADIUM_SHP = GIS_DIR / "亞太棒球場_accurate.shp"  # event destination point
TOWN_POPULATION_CSV = GIS_DIR / "town_population.csv"  # approximate district populations (gravity model)
ROAD_GRAPHML = DATA_DIR / "tainan_roads.graphml"  # OSM network cache; built with OSMnx when missing
VALIDATION_CAMERAS_CSV = DATA_DIR / "validation_cameras.csv"  # real camera locations (default detectors)

# All distance and spatial computations use EPSG:3826 (TWD97 / TM2 Taiwan, metres), the CRS of the source
# shapefiles; the frontend map uses WGS84.
CRS_METRIC = "EPSG:3826"
CRS_WGS84 = "EPSG:4326"

# Action modes, matching the llm_server decision prompt. Only modes that map onto UXsim's own route-choice
# parameters are offered: UXsim routes on shortest travel time and has no road-class or distance cost.
ACTION_MODES = ("fast", "tolerate_congestion", "avoid_congestion")
VEHICLE_TYPES = ("car", "motorcycle")


@dataclass(frozen=True)
class SimulationConfig:
    """Immutable parameter set for one simulation run."""

    # Simulated time
    max_steps: int = 36
    step_minutes: int = 5

    # Agents, origins and destination
    nb_agents: int = 10
    destination_town_name: str = "安定區"  # destination district label when the scenario sets none
    default_origin_town: str = "東區"  # origin district when none can be parsed
    county_name: str = "臺南市"  # county label when the shapefile has no county column

    # Perception, movement and arrival
    perception_radius_m: float = 300.0
    arrival_distance_threshold_m: float = 50.0  # legacy engine only; UXsim arrives at the destination node
    # Arrival circle: event-vehicle destinations are spread over the nodes within this radius (metres) of the
    # stadium, so traffic does not converge on one node. With no node inside, the stadium node is used.
    arrival_radius_m: float = 800.0
    # Each vehicle picks one of the K circle nodes nearest its origin by a stable hash; 1 = the nearest.
    arrival_gates_per_car: int = 5
    crowded_speed_factor: float = 0.55  # speed multiplier in congestion; legacy engine only
    missing_road_speed_cap_kmh: float = 40.0  # cap on links without a speed limit; legacy engine only
    # congestion_proxy at or above this counts as congested: triggers re-decisions and rerouting, and defines
    # the links avoid_congestion avoids on UXsim.
    crowded_road_threshold: float = 0.5
    nearby_mode: str = "grid"  # nearby-vehicle count: "grid" (approximate, O(n)) | "exact" (pairwise, O(n²))
    town_mode: str = "node"  # current district: "node" (lookup, O(1)) | "exact" (O(vehicles × districts))

    # Default movement preferences
    default_vehicle_type: str = "car"
    default_desired_speed_kmh: float = 40.0
    default_speed_car_kmh: float = 45.0
    default_speed_moto_kmh: float = 35.0
    default_route_randomness: float = 0.15
    default_comfort_weight: float = 0.20
    default_time_weight: float = 0.45
    default_distance_weight: float = 0.25
    default_capacity_weight: float = 0.10
    default_road_type_preference: tuple[str, ...] = ("primary", "secondary", "tertiary", "residential")

    # Road metrics
    active_road_min_flow: int = 1

    # Decision core: True = LLM (llm_server pipeline, called in-process), False = rule-based
    use_llm: bool = False

    # Reproducibility
    seed: int = 42

    # Road network source, tried in order: graphml, OSM download, synthetic grid
    allow_osm_download: bool = True  # download with OSMnx and save when the graphml is missing
    synthetic_grid_size: int = 12  # nodes per side of the synthetic grid


@dataclass(frozen=True)
class UIConfig:
    """Control ranges (TOML ``[ui]``), used for both the frontend sliders and backend clamping."""

    speed_min: float = 0.5
    speed_max: float = 5.0
    speed_step: float = 0.5
    speed_default: float = 1.0
    agents_min: int = 5
    agents_max: int = 80
    agents_step: int = 5
    # Above render_individual_max vehicles, only those in the viewport are sent (see engine._visible_agents).
    render_individual_max: int = 1500
    agent_min_zoom: int = 14
    queue_render: bool = True  # spread vehicles stopped at a node along the approach link (display only)
    # Time controls; changes apply after a reset
    steps_min: int = 6
    steps_max: int = 240
    steps_step: int = 6
    step_minutes_options: tuple[int, ...] = (1, 2, 5, 10)

    def to_payload(self) -> dict[str, Any]:
        """Return the init payload for the frontend; keys match its slider attributes."""
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class MemoryConfig:
    """Trip-memory thresholds (TOML ``[memory]``) that map measured values to qualitative labels.

    The label texts live in domain/agent.py because they are tied to the prompts. See docs/AGENT_DECISIONS.md.
    """

    # traffic_feel: congestion felt in the current step (congestion_proxy, 0..1)
    feel_congested_proxy: float = 0.6  # at or above this (or is_crowded): congested
    feel_normal_proxy: float = 0.3  # at or above this: normal; below: smooth

    # moved: effective speed (displacement / step duration), independent of step_minutes
    moved_stalled_kmh: float = 5.0  # below this: stalled (includes waiting at a red light)
    moved_slow_kmh: float = 15.0  # below this: slow; otherwise moving

    # overall_smoothness: mean congestion_proxy over the whole trip
    smoothness_rough_proxy: float = 0.6  # at or above this: rough
    smoothness_mid_proxy: float = 0.3  # at or above this: medium; below: smooth

    # Memory size
    congested_spots_max: int = 5  # congested places remembered per trip
    distance_decimals: int = 1  # decimals of the remaining distance (km)


@dataclass(frozen=True)
class PerceptionContextConfig:
    """Parameters of the perception text sent to the LLM (TOML ``[perception_context]``).

    Congestion labels reuse the MemoryConfig ``feel_*`` thresholds. See docs/AGENT_DECISIONS.md.
    """

    hotspots_top_k: int = 5  # most congested districts listed in congestion_hotspots
    lookahead_distance_m: float = 2000.0  # road_ahead scan distance along the path; legacy engine only
    speed_free_ratio: float = 0.8  # speed / speed limit at or above this: free flow
    speed_slow_ratio: float = 0.5  # at or above this: slightly slow; below: congested


@dataclass(frozen=True)
class ProfileConfig:
    """Persona pool settings (TOML ``[profile]``).

    The pool size is independent of the vehicle count: larger fleets reuse personas as ``pool[i % len]``.
    """

    pool_size: int = 30


@dataclass(frozen=True)
class ScalingConfig:
    """Scaling of LLM decisions (TOML ``[scaling]``). See docs/AGENT_DECISIONS.md.

    With the LLM core, a vehicle re-decides its action_mode only when it meets congestion on or ahead of its
    link; triggered vehicles are sent to the LLM in parallel batches.
    """

    event_triggered_decisions: bool = True  # False = decide for every event vehicle in every step
    cooldown_minutes: float = 10.0  # simulated minutes before the same vehicle can trigger another decision
    reroute_cooldown_minutes: float = 10.0  # simulated minutes before the same vehicle can reroute again
    batch_size: int = 30  # max agents per batch, further reduced by the token budget
    concurrency: int = 4  # batches sent in parallel
    cache_network: bool = True  # share the parsed network and node index across connections and resets
    init_workers: int = 0  # processes for initial routing, <= 1 = single process; legacy engine only
    parallel_init_min_agents: int = 200  # min vehicles for parallel initial routing; legacy engine only
    # Legacy engine only: route with reverse shortest-path trees. Changes results (no per-vehicle jitter);
    # False = find_path per vehicle.
    route_trees: bool = True
    profile_steps: bool = True  # log per-phase timings for every step; does not change results


@dataclass(frozen=True)
class UXsimConfig:
    """UXsim backend settings (TOML ``[uxsim]``). See docs/ARCHITECTURE.md.

    UXsim is the default engine; these are ignored with ``LLM_ABM_ENGINE=legacy``. The environment variables
    ``UXSIM_DELTAN`` and ``UXSIM_DEV_CROP_KM`` override deltan and dev_crop_km.
    """

    deltan: int = 1  # vehicles per platoon; per-vehicle LLM decisions need 1 (cost scales with 1/deltan²)
    jam_density: float = 0.2  # veh/m/lane
    dev_crop_km: float = 0.0  # crop radius around the stadium for development, km; 0 = whole city
    reaction_time: float = 1.0  # car-following reaction time, s; sets the fundamental diagram and time step
    route_choice_principle: str = "homogeneous_DUO"
    duo_update_time: float = 600.0  # route update interval, s
    duo_update_weight: float = 0.5  # weight of the new shortest path in each update
    duo_noise: float = 0.01  # route-choice noise; unused in hard_deterministic_mode
    route_choice_update_gradual: bool = False  # update route-choice ratios gradually
    instantaneous_TT_timestep_interval: int = 5  # time steps between link travel-time updates for routing
    no_cyclic_routing: bool = False  # forbid visiting the same node twice
    hard_deterministic_mode: bool = True  # always take the shortest path, no randomness (reproducible)
    # Search routes only to destinations in use, with the same result as UXsim's all-pairs search (False).
    # See simulation/uxsim_sparse_routing.py.
    sparse_route_search: bool = True
    # -1 disables per-step trajectory logging, which runs out of memory at city scale. The link-change log
    # (log_t_link) needed for readback is kept.
    vehicle_logging_interval: int = -1
    reduce_memory_route_pref: bool = True  # delete a vehicle's route_pref when its trip ends


@dataclass(frozen=True)
class LLMBudgetConfig:
    """LLM token budget (TOML ``[llm_budget]``), used to size decision batches so prompts never overflow.

    Tokens per batch = prompt overhead + batch size x tokens per agent + output. The engine derives the safe
    batch size, capped by ``[scaling].batch_size``. See docs/AGENT_DECISIONS.md.
    """

    max_model_len: int = 8192  # prompt + output tokens per request; match vLLM --max-model-len
    reserve_output_tokens: int = 1024
    prompt_overhead_tokens: int = 800  # estimated fixed cost (template and global state)
    chars_per_token: float = 2.0  # conservative estimate for mixed Chinese/English JSON


@dataclass(frozen=True)
class DemandConfig:
    """Event-trip origins (TOML ``[demand]``). See mobility/demand.py and docs/DEMAND.md.

    An attraction-constrained gravity model assigns origins from district population and distance decay to
    the venue, overriding the persona origin. When disabled or without population data, the persona or
    rule-based origin is kept.
    """

    enabled: bool = True
    beta: float = 0.08  # distance decay; larger concentrates origins near the venue
    decay: str = "exp"  # "exp": exp(-beta * d_km) | "power": d_km^(-beta)
    min_distance_km: float = 0.5  # distance floor, so the venue's own district does not dominate
    # Destination pool: ceil(population / this) nodes per district for background and egress destinations,
    # which keeps sparse_route_search small; <= 0 disables the pool.
    dest_pool_per_capita: int = 1000


@dataclass(frozen=True)
class AmbientConfig:
    """Background traffic not heading to the stadium (TOML ``[ambient]``). See docs/DEMAND.md.

    Trips are drawn from a production-constrained gravity model. Background vehicles are always rule-based,
    keep no memory, and respawn with a new trip on arrival. Disabled without population data.
    """

    enabled: bool = True
    count: int = 40  # steady-state number of vehicles
    respawn: bool = True  # False = vehicles stop on arrival
    max_count: int = 600  # upper limit for the UI and interventions


@dataclass(frozen=True)
class DepartureConfig:
    """Staggered departures of event vehicles (TOML ``[departure]``). See docs/DEMAND.md.

    Each event vehicle draws a seeded ``departure_cycle`` within the window. Until then it does not move,
    count towards flow, or appear on the map. Background vehicles are not staggered.
    """

    window_minutes: int = 0  # 0 = all depart at once
    profile: str = "uniform"  # "uniform" | "front_loaded" (mostly early) | "peak" (mostly near game time)


@dataclass(frozen=True)
class EgressConfig:
    """Egress after the event (TOML ``[egress]``). See docs/DEMAND.md.

    Once the operator declares egress, event vehicles at the stadium leave for home at seeded times within
    the window. Background vehicles are unaffected.
    """

    destination: str = "residence"  # "residence" (home district) | "origin" (back to the origin)
    window_minutes: int = 5
    profile: str = "peak"  # "peak" (mostly at the start) | "uniform" | "gradual" (mostly late)
    extend_minutes: int = 60  # max run extension after egress is declared; ends early once all are home
    carry_ingress_memory: bool = True  # False = egress starts with empty memory (ablation)


@dataclass(frozen=True)
class RagConfig:
    """RAG knowledge base (TOML ``[rag]``).

    ``preload`` lists files loaded at server start, absolute or relative to the project root; a missing file
    only logs a warning.
    """

    preload: tuple[str, ...] = ()


@dataclass(frozen=True)
class SignalConfig:
    """Traffic signals (TOML ``[signals]``). See spatial/signals.py.

    ``cycle_s`` and ``yellow_s`` are synthetic because no real timing plans are published. Signal nodes,
    phase axes and offsets come from ``data/tainan_signals.json``, written by ``build_signals.py``. Without
    that file, or when disabled, there are no signals.
    """

    enabled: bool = True
    cycle_s: float = 90.0  # cycle length; each of the two phases gets half
    yellow_s: float = 3.0  # all-red clearance at the end of each phase; not applied by UXsim physics


# Fallback speed limits (km/h) and lanes per direction by OSM highway type, used without TOML [highway_specs].
_DEFAULT_HIGHWAY_SPECS: dict[str, dict[str, float]] = {
    "motorway": {"speed_car": 90, "speed_moto": 70, "lanes": 3},
    "trunk": {"speed_car": 80, "speed_moto": 65, "lanes": 2},
    "primary": {"speed_car": 60, "speed_moto": 50, "lanes": 2},
    "secondary": {"speed_car": 50, "speed_moto": 40, "lanes": 2},
    "tertiary": {"speed_car": 40, "speed_moto": 35, "lanes": 1},
    "residential": {"speed_car": 30, "speed_moto": 30, "lanes": 1},
    "unclassified": {"speed_car": 30, "speed_moto": 30, "lanes": 1},
    "service": {"speed_car": 25, "speed_moto": 25, "lanes": 1},
}
_DEFAULT_HIGHWAY_SPEC = {"speed_car": 40, "speed_moto": 35, "lanes": 1}


@dataclass(frozen=True)
class ActionModeProfile:
    """Speed, routing weights and routing flags of one action mode (TOML ``[action_modes.<name>]``).

    Read only by the legacy engine. UXsim maps the mode name to its own route-choice parameters and uses
    ``crowded_road_threshold`` for avoidance. See docs/AGENT_DECISIONS.md.
    """

    desired_speed_kmh: float = 40.0
    time_weight: float = 0.45
    distance_weight: float = 0.25
    comfort_weight: float = 0.20
    capacity_weight: float = 0.10
    # Routing flags; the defaults give a plain weighted shortest path
    congestion_penalty: float = 0.0  # multiplies link cost by (1 + penalty * congestion); 0 = off
    avoid_threshold: float = 1.0  # links with congestion_proxy above this are nearly closed; >= 1 = off
    road_class_bias: float = 0.0  # > 0 favours major roads over minor ones; 0 = off
    recompute_on_crowded: bool = True  # reroute in congestion; False = keep the initial path
    route_randomness: float = 0.0  # seeded per-link cost jitter of +/- this fraction, to spread traffic


# Built-in action modes, used when the TOML omits a value; legacy engine only.
_DEFAULT_ACTION_MODE_PROFILES: dict[str, ActionModeProfile] = {
    # Shortest time; reroutes in congestion
    "fast": ActionModeProfile(
        desired_speed_kmh=55.0, time_weight=0.70, distance_weight=0.20,
        comfort_weight=0.05, capacity_weight=0.05, route_randomness=0.05),
    # Time first, but never reroutes
    "tolerate_congestion": ActionModeProfile(
        desired_speed_kmh=45.0, time_weight=0.55, distance_weight=0.30,
        comfort_weight=0.10, capacity_weight=0.05,
        recompute_on_crowded=False, route_randomness=0.05),
    # Penalizes congestion, nearly closes heavily congested links, and spreads traffic with high jitter
    "avoid_congestion": ActionModeProfile(
        desired_speed_kmh=38.0, time_weight=0.20, distance_weight=0.10,
        comfort_weight=0.25, capacity_weight=0.45,
        congestion_penalty=3.0, avoid_threshold=0.6, route_randomness=0.20),
}


def _load_toml(path: Path) -> dict[str, Any]:
    """Read a TOML file; return {} if it is missing and raise ValueError with the path if it is invalid."""
    if not path.exists():
        logger.info("找不到 %s，改用程式碼內建預設值。", path)
        return {}
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"設定檔解析失敗 {path}：{e}") from e


def _overrides_for(cls: type, raw: dict[str, Any], skip_sections: set[str]) -> dict[str, Any]:
    """Flatten all sections except ``skip_sections`` into keyword overrides for ``cls``.

    Unknown keys are logged and ignored; lists become tuples for tuple-typed fields.
    """
    field_types = {f.name: f.type for f in fields(cls)}
    defaults = {f.name: f.default for f in fields(cls)}
    overrides: dict[str, Any] = {}
    for section, body in raw.items():
        if section in skip_sections or not isinstance(body, dict):
            continue
        for key, value in body.items():
            if key not in field_types:
                logger.warning("設定檔出現未知參數 [%s].%s，已忽略。", section, key)
                continue
            if isinstance(defaults.get(key), tuple) and isinstance(value, list):
                value = tuple(value)
            overrides[key] = value
    return overrides


def _build_simulation_config(raw: dict[str, Any]) -> SimulationConfig:
    overrides = _overrides_for(SimulationConfig, raw, skip_sections={"ui", "highway_specs", "action_modes", "memory", "perception_context", "profile", "scaling", "signals", "llm_budget", "demand", "ambient", "departure", "egress", "uxsim", "rag"})
    cfg = dataclasses.replace(SimulationConfig(), **overrides)
    if cfg.max_steps <= 0 or cfg.step_minutes <= 0:
        raise ValueError("設定檔 [time].max_steps / step_minutes 必須為正整數")
    if cfg.nearby_mode not in ("grid", "exact"):
        raise ValueError("設定檔 [perception].nearby_mode 必須為 'grid' 或 'exact'")
    if cfg.town_mode not in ("node", "exact"):
        raise ValueError("設定檔 [perception].town_mode 必須為 'node' 或 'exact'")
    return cfg


def _build_memory_config(raw: dict[str, Any]) -> MemoryConfig:
    overrides = {k: v for k, v in raw.get("memory", {}).items()
                 if k in {f.name for f in fields(MemoryConfig)}}
    mem = dataclasses.replace(MemoryConfig(), **overrides)
    if not (mem.feel_normal_proxy <= mem.feel_congested_proxy):
        raise ValueError("設定檔 [memory].feel_normal_proxy 不可大於 feel_congested_proxy")
    if not (mem.moved_stalled_kmh <= mem.moved_slow_kmh):
        raise ValueError("設定檔 [memory].moved_stalled_kmh 不可大於 moved_slow_kmh")
    if mem.congested_spots_max < 0 or mem.distance_decimals < 0:
        raise ValueError("設定檔 [memory].congested_spots_max / distance_decimals 不可為負")
    return mem


def _build_perception_context(raw: dict[str, Any]) -> PerceptionContextConfig:
    overrides = {k: v for k, v in raw.get("perception_context", {}).items()
                 if k in {f.name for f in fields(PerceptionContextConfig)}}
    pc = dataclasses.replace(PerceptionContextConfig(), **overrides)
    if pc.hotspots_top_k < 0 or pc.lookahead_distance_m < 0:
        raise ValueError("設定檔 [perception_context].hotspots_top_k / lookahead_distance_m 不可為負")
    if not (pc.speed_slow_ratio <= pc.speed_free_ratio):
        raise ValueError("設定檔 [perception_context].speed_slow_ratio 不可大於 speed_free_ratio")
    return pc


def _build_profile_config(raw: dict[str, Any]) -> ProfileConfig:
    overrides = {k: v for k, v in raw.get("profile", {}).items()
                 if k in {f.name for f in fields(ProfileConfig)}}
    pc = dataclasses.replace(ProfileConfig(), **overrides)
    if pc.pool_size < 1:
        raise ValueError("設定檔 [profile].pool_size 必須 ≥ 1")
    return pc


def _build_scaling_config(raw: dict[str, Any]) -> ScalingConfig:
    overrides = {k: v for k, v in raw.get("scaling", {}).items()
                 if k in {f.name for f in fields(ScalingConfig)}}
    sc = dataclasses.replace(ScalingConfig(), **overrides)
    if sc.cooldown_minutes < 0 or sc.reroute_cooldown_minutes < 0:
        raise ValueError("設定檔 [scaling]：cooldown_minutes / reroute_cooldown_minutes 不可為負")
    if sc.batch_size < 1 or sc.concurrency < 1:
        raise ValueError("設定檔 [scaling]：batch_size≥1、concurrency≥1")
    if sc.init_workers < 0 or sc.parallel_init_min_agents < 1:
        raise ValueError("設定檔 [scaling]：init_workers≥0、parallel_init_min_agents≥1")
    return sc


def _build_uxsim_config(raw: dict[str, Any]) -> UXsimConfig:
    overrides = {k: v for k, v in raw.get("uxsim", {}).items()
                 if k in {f.name for f in fields(UXsimConfig)}}
    uc = dataclasses.replace(UXsimConfig(), **overrides)
    if uc.deltan < 1:
        raise ValueError("設定檔 [uxsim]：deltan≥1")
    if uc.jam_density <= 0:
        raise ValueError("設定檔 [uxsim]：jam_density>0")
    if uc.duo_update_time <= 0 or uc.duo_update_weight < 0 or uc.duo_noise < 0:
        raise ValueError("設定檔 [uxsim]：duo_update_time>0、duo_update_weight≥0、duo_noise≥0")
    return uc


def _build_demand_config(raw: dict[str, Any]) -> DemandConfig:
    overrides = {k: v for k, v in raw.get("demand", {}).items()
                 if k in {f.name for f in fields(DemandConfig)}}
    d = dataclasses.replace(DemandConfig(), **overrides)
    if d.decay not in ("exp", "power"):
        raise ValueError("設定檔 [demand].decay 必須為 'exp' 或 'power'")
    if d.beta < 0 or d.min_distance_km <= 0:
        raise ValueError("設定檔 [demand].beta 不可為負、min_distance_km 必須為正")
    return d


def _build_ambient_config(raw: dict[str, Any]) -> AmbientConfig:
    overrides = {k: v for k, v in raw.get("ambient", {}).items()
                 if k in {f.name for f in fields(AmbientConfig)}}
    a = dataclasses.replace(AmbientConfig(), **overrides)
    if a.count < 0 or a.max_count < 0:
        raise ValueError("設定檔 [ambient].count / max_count 不可為負")
    return a


def _build_departure_config(raw: dict[str, Any]) -> DepartureConfig:
    overrides = {k: v for k, v in raw.get("departure", {}).items()
                 if k in {f.name for f in fields(DepartureConfig)}}
    d = dataclasses.replace(DepartureConfig(), **overrides)
    if d.window_minutes < 0:
        raise ValueError("設定檔 [departure].window_minutes 不可為負")
    if d.profile not in ("uniform", "front_loaded", "peak"):
        raise ValueError("設定檔 [departure].profile 必須為 'uniform' / 'front_loaded' / 'peak'")
    return d


def _build_llm_budget_config(raw: dict[str, Any]) -> LLMBudgetConfig:
    overrides = {k: v for k, v in raw.get("llm_budget", {}).items()
                 if k in {f.name for f in fields(LLMBudgetConfig)}}
    b = dataclasses.replace(LLMBudgetConfig(), **overrides)
    if b.max_model_len <= 0 or b.chars_per_token <= 0:
        raise ValueError("設定檔 [llm_budget].max_model_len / chars_per_token 必須為正數")
    if b.reserve_output_tokens < 0 or b.prompt_overhead_tokens < 0:
        raise ValueError("設定檔 [llm_budget].reserve_output_tokens / prompt_overhead_tokens 不可為負")
    if b.reserve_output_tokens + b.prompt_overhead_tokens >= b.max_model_len:
        raise ValueError("設定檔 [llm_budget]：reserve_output_tokens + prompt_overhead_tokens 必須 < max_model_len")
    return b


def _build_egress_config(raw: dict[str, Any]) -> EgressConfig:
    overrides = {k: v for k, v in raw.get("egress", {}).items()
                 if k in {f.name for f in fields(EgressConfig)}}
    e = dataclasses.replace(EgressConfig(), **overrides)
    if e.destination not in ("residence", "origin"):
        raise ValueError("設定檔 [egress].destination 必須為 'residence' 或 'origin'")
    if e.window_minutes < 0:
        raise ValueError("設定檔 [egress].window_minutes 不可為負")
    if e.extend_minutes < 0:
        raise ValueError("設定檔 [egress].extend_minutes 不可為負")
    if e.profile not in ("peak", "uniform", "gradual"):
        raise ValueError("設定檔 [egress].profile 必須為 'peak' / 'uniform' / 'gradual'")
    return e


def _build_rag_config(raw: dict[str, Any]) -> RagConfig:
    preload = raw.get("rag", {}).get("preload", [])
    if not isinstance(preload, list) or not all(isinstance(p, str) and p.strip() for p in preload):
        raise ValueError("設定檔 [rag].preload 必須是檔案路徑字串的陣列（可為 []）")
    return RagConfig(preload=tuple(preload))


def _build_signal_config(raw: dict[str, Any]) -> SignalConfig:
    overrides = {k: v for k, v in raw.get("signals", {}).items()
                 if k in {f.name for f in fields(SignalConfig)}}
    sc = dataclasses.replace(SignalConfig(), **overrides)
    if sc.cycle_s <= 0:
        raise ValueError("設定檔 [signals].cycle_s 必須為正數")
    if not (0 <= sc.yellow_s < sc.cycle_s / 2):
        raise ValueError("設定檔 [signals].yellow_s 必須 ≥0 且 < cycle_s/2")
    return sc


def _build_ui_config(raw: dict[str, Any]) -> UIConfig:
    overrides = {k: v for k, v in raw.get("ui", {}).items()
                 if k in {f.name for f in fields(UIConfig)}}
    ui = dataclasses.replace(UIConfig(), **overrides)
    if ui.agents_min > ui.agents_max:
        raise ValueError("設定檔 [ui].agents_min 不可大於 agents_max")
    if ui.speed_min > ui.speed_max:
        raise ValueError("設定檔 [ui].speed_min 不可大於 speed_max")
    if ui.render_individual_max < 0 or ui.agent_min_zoom < 0:
        raise ValueError("設定檔 [ui].render_individual_max / agent_min_zoom 不可為負")
    if ui.steps_min > ui.steps_max or ui.steps_min < 1:
        raise ValueError("設定檔 [ui].steps_min 須 ≥1 且不可大於 steps_max")
    if not ui.step_minutes_options:
        raise ValueError("設定檔 [ui].step_minutes_options 不可為空")
    return ui


def _build_highway_specs(raw: dict[str, Any]) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    specs = raw.get("highway_specs")
    if not isinstance(specs, dict) or not specs:
        return dict(_DEFAULT_HIGHWAY_SPECS), dict(_DEFAULT_HIGHWAY_SPEC)
    table = {k: dict(v) for k, v in specs.items() if isinstance(v, dict) and k != "default"}
    default_spec = dict(specs.get("default", _DEFAULT_HIGHWAY_SPEC))
    return (table or dict(_DEFAULT_HIGHWAY_SPECS)), default_spec


def _build_action_mode_profiles(raw: dict[str, Any]) -> dict[str, ActionModeProfile]:
    """Overlay TOML ``[action_modes.<name>]`` on the built-in profiles; missing modes keep the defaults."""
    section = raw.get("action_modes")
    profiles = dict(_DEFAULT_ACTION_MODE_PROFILES)
    if isinstance(section, dict):
        valid = {f.name for f in fields(ActionModeProfile)}
        for name, body in section.items():
            if not isinstance(body, dict):
                continue
            overrides = {k: v for k, v in body.items() if k in valid}
            base = profiles.get(name, ActionModeProfile())
            profiles[name] = dataclasses.replace(base, **overrides)
    return profiles


# Module-level configuration, loaded once at import; callers derive variants with dataclasses.replace.
_RAW = _load_toml(CONFIG_TOML)

DEFAULT_CONFIG = _build_simulation_config(_RAW)
UI_CONFIG = _build_ui_config(_RAW)
MEMORY_CONFIG = _build_memory_config(_RAW)
PERCEPTION_CONTEXT = _build_perception_context(_RAW)
PROFILE_CONFIG = _build_profile_config(_RAW)
SCALING_CONFIG = _build_scaling_config(_RAW)
DEMAND_CONFIG = _build_demand_config(_RAW)
AMBIENT_CONFIG = _build_ambient_config(_RAW)
DEPARTURE_CONFIG = _build_departure_config(_RAW)
EGRESS_CONFIG = _build_egress_config(_RAW)
RAG_CONFIG = _build_rag_config(_RAW)
LLM_BUDGET = _build_llm_budget_config(_RAW)
SIGNAL_CONFIG = _build_signal_config(_RAW)
UXSIM_CONFIG = _build_uxsim_config(_RAW)
HIGHWAY_SPECS, DEFAULT_HIGHWAY_SPEC = _build_highway_specs(_RAW)
ACTION_MODE_PROFILES = _build_action_mode_profiles(_RAW)

# Runtime override set when the UI selects a model, from that model's context size; None = [llm_budget].
_RUNTIME_MAX_MODEL_LEN: int | None = None


def set_runtime_max_model_len(n: int | None) -> None:
    global _RUNTIME_MAX_MODEL_LEN
    _RUNTIME_MAX_MODEL_LEN = n


def effective_max_model_len() -> int:
    """Return the max_model_len used for batch sizing: the runtime override or ``[llm_budget]``."""
    return _RUNTIME_MAX_MODEL_LEN or LLM_BUDGET.max_model_len


def rag_preload_paths(cfg: RagConfig | None = None) -> list[Path]:
    """Resolve ``[rag].preload`` against the project root; ``cfg=None`` reads the current RAG_CONFIG."""
    cfg = cfg or RAG_CONFIG
    return [PROJECT_ROOT / p for p in cfg.preload]


# Runtime override set by the UI slider or a natural-language intervention; None = [ambient].count.
_RUNTIME_AMBIENT_COUNT: int | None = None


def set_runtime_ambient_count(n: int | None) -> None:
    global _RUNTIME_AMBIENT_COUNT
    _RUNTIME_AMBIENT_COUNT = n


def effective_ambient_count() -> int:
    """Return the number of background vehicles (override or ``[ambient].count``), clamped; 0 if disabled."""
    if not AMBIENT_CONFIG.enabled:
        return 0
    n = AMBIENT_CONFIG.count if _RUNTIME_AMBIENT_COUNT is None else _RUNTIME_AMBIENT_COUNT
    return max(0, min(int(n), AMBIENT_CONFIG.max_count))


# Runtime override of the departure profile and window, set from the UI; None = [departure].
_RUNTIME_DEPARTURE: dict | None = None


def set_runtime_departure(profile: str | None = None, window_minutes: int | None = None) -> None:
    global _RUNTIME_DEPARTURE
    if profile is None and window_minutes is None:
        _RUNTIME_DEPARTURE = None
        return
    _RUNTIME_DEPARTURE = {"profile": profile, "window_minutes": window_minutes}


def effective_departure() -> DepartureConfig:
    """Return ``[departure]`` with runtime overrides applied; an invalid profile is ignored."""
    d = DEPARTURE_CONFIG
    o = _RUNTIME_DEPARTURE
    if not o:
        return d
    profile = o.get("profile") if o.get("profile") in ("uniform", "front_loaded", "peak") else d.profile
    win = o.get("window_minutes")
    win = d.window_minutes if win is None else max(0, int(win))
    return dataclasses.replace(d, profile=profile, window_minutes=win)


# Runtime override of the egress settings, set from the UI; None = [egress].
_RUNTIME_EGRESS: dict | None = None


def set_runtime_egress(profile: str | None = None, window_minutes: int | None = None,
                       destination: str | None = None, carry_memory: bool | None = None) -> None:
    global _RUNTIME_EGRESS
    if profile is None and window_minutes is None and destination is None and carry_memory is None:
        _RUNTIME_EGRESS = None
        return
    _RUNTIME_EGRESS = {"profile": profile, "window_minutes": window_minutes,
                       "destination": destination, "carry_memory": carry_memory}


def effective_egress() -> EgressConfig:
    """Return ``[egress]`` with runtime overrides applied; an invalid profile or destination is ignored."""
    e = EGRESS_CONFIG
    o = _RUNTIME_EGRESS
    if not o:
        return e
    profile = o.get("profile") if o.get("profile") in ("peak", "uniform", "gradual") else e.profile
    dest = o.get("destination") if o.get("destination") in ("residence", "origin") else e.destination
    win = o.get("window_minutes")
    win = e.window_minutes if win is None else max(0, int(win))
    carry = o.get("carry_memory")
    carry = e.carry_ingress_memory if carry is None else bool(carry)
    return dataclasses.replace(e, profile=profile, window_minutes=win, destination=dest,
                               carry_ingress_memory=carry)
