"""Traffic ABM engine: full simulation state, decision dispatch, metrics and snapshots.

SimulationEngine implements the legacy hand-written physics; UXsimEngine subclasses it and replaces
movement and routing. Decisions come from the LLM or the rule-based core. When an LLM call fails,
agents keep their current mode if decisions are event-triggered (default) and use the rules
otherwise. All randomness is seeded: with the rule-based core, the same seed gives the same run.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any

from .. import config
from .. import scenarios
from ..config import SimulationConfig
from ..domain import agent as agent_mod
from ..domain.agent import VehicleAgent
from ..domain.events import RouteStatus
from ..domain.state import AgentSnapshot, RoadSnapshot, SimulationState
from ..decisions import registry as core_registry
from ..decisions.llm_adapter import LLMDecisionPolicy
from ..decisions.mock_policy import MockDecisionPolicy
from ..mobility import demand as demand_mod
from ..spatial import gis_loader, geojson, routing
from ..spatial import signals as signals_mod
from ..spatial.road_network import RoadNetwork, load_road_network
from . import metrics
from .profiling import StepProfiler
from .random_seed import make_rng
from .scheduler import Scheduler

logger = logging.getLogger(__name__)

# Per-run cap on vehicles added by interventions; a single request is capped at 1000.
MAX_SURGE_AGENTS = 5000

# Node-to-district index shared across connections and resets, keyed by graphml path and mtime.
# Read-only; independent of vehicle count and seed.
_SPATIAL_INDEX_CACHE: dict[tuple[str, float], tuple[dict[str, list[str]], dict[str, str]]] = {}

# Detectors snap to the nearest road; a point with no road within this distance (metres) is
# rejected.
_DETECTOR_SNAP_M = 1500.0


# Parallel initial routing (legacy engine only). Workers are module-level so they also work with the
# spawn start method, and each loads the graph once in its initializer. Results match the sequential
# path: congestion is 0 at init and find_path is a pure function (its crc32 jitter is stable across
# processes).
_ROUTE_WORKER_NET = None  # RoadNetwork owned by this worker process
_ROUTE_WORKER_SEED = 0


def _init_route_worker(graphml_path: str, seed: int) -> None:
    global _ROUTE_WORKER_NET, _ROUTE_WORKER_SEED
    from pathlib import Path
    from ..spatial import road_network
    _ROUTE_WORKER_NET = road_network._from_graphml(Path(graphml_path))
    _ROUTE_WORKER_SEED = seed


def _route_worker(task: tuple[str, str, dict]) -> list[str]:
    from ..spatial import routing
    origin, dest, strategy = task
    return routing.find_path(_ROUTE_WORKER_NET, origin, dest, strategy,
                             seed=_ROUTE_WORKER_SEED, avoid_circles=None)


def _parallel_init_routes(tasks: list[tuple[str, str, dict]], graphml_path: str,
                          seed: int, workers: int) -> list[list[str]]:
    import multiprocessing as mp
    ctx = mp.get_context()  # platform default start method
    chunk = max(1, len(tasks) // (workers * 4))
    with ctx.Pool(processes=workers, initializer=_init_route_worker,
                  initargs=(graphml_path, seed)) as pool:
        # pool.map keeps input order, so results map back to agents by index.
        return pool.map(_route_worker, tasks, chunksize=chunk)


def congestion_color(proxy: float) -> str:
    if proxy < 0.3:
        return "#00C853"
    if proxy < 0.7:
        return "#FFD600"
    if proxy < 0.9:
        return "#FF6D00"
    return "#D50000"


def _dedupe_provenance(provenance: list[dict], cap: int = 6) -> list[dict]:
    """Dedupe RAG provenance by (source, idx), keeping the best rrf; return the top cap by rrf."""
    best: dict[tuple, dict] = {}
    for h in provenance or []:
        key = (h.get("source"), h.get("idx"))
        if key not in best or h.get("rrf", 0) > best[key].get("rrf", 0):
            best[key] = h
    return sorted(best.values(), key=lambda h: h.get("rrf", 0), reverse=True)[:cap]


def _split_batches(agents: list[VehicleAgent], bsize: int) -> list[list[VehicleAgent]]:
    """Split agents into batches of at most bsize, never with two same-named agents in one batch.

    The model's replies are matched by name only, and names repeat when agents outnumber personas.
    Each agent goes, in order, into the first batch with room and no namesake. If that needs more
    batches than the lower bound max(ceil(n/bsize), largest namesake group), agents are dealt
    round-robin by name instead.
    """
    bsize = max(1, bsize)
    keys = [(a.profile_name or "").strip() or a.agent_id for a in agents]
    batches: list[list[VehicleAgent]] = []
    names: list[set[str]] = []
    start = 0  # first batch with room; all earlier ones are full
    for a, k in zip(agents, keys):
        j = start
        while j < len(batches) and (len(batches[j]) >= bsize or k in names[j]):
            j += 1
        if j == len(batches):
            batches.append([])
            names.append(set())
        batches[j].append(a)
        names[j].add(k)
        while start < len(batches) and len(batches[start]) >= bsize:
            start += 1
    if not agents:
        return batches
    groups: dict[str, list[int]] = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    need = max(math.ceil(len(agents) / bsize), max(len(g) for g in groups.values()))
    if len(batches) > need:
        dealt: list[list[int]] = [[] for _ in range(need)]
        for j, i in enumerate(i for g in groups.values() for i in g):
            dealt[j % need].append(i)
        batches = [[agents[i] for i in sorted(b)] for b in dealt]
    return batches


class SimulationEngine:
    """One simulation run; each WebSocket connection owns one."""

    def __init__(self, cfg: SimulationConfig | None = None) -> None:
        self.cfg = cfg or config.DEFAULT_CONFIG
        self.rng = make_rng(self.cfg.seed)
        self.scheduler = Scheduler(self.cfg.max_steps, self.cfg.step_minutes)
        self.recorder = metrics.MetricsRecorder(self.cfg)
        self._profiler = StepProfiler(config.SCALING_CONFIG.profile_steps)  # opt-in per-step timing

        self.network: RoadNetwork | None = None
        self.signals: signals_mod.SignalSystem = signals_mod.SignalSystem({}, 90.0, 3.0, enabled=False)
        self._elapsed_seconds: float = 0.0  # simulated seconds, drives signal phases
        self.agents: list[VehicleAgent] = []
        self.towns: list = []
        self._stadium_xy: tuple[float, float] = (0.0, 0.0)
        self._stadium_latlng: tuple[float, float] = (0.0, 0.0)
        self._dest_node: str | None = None
        self._dest_town: str = self.cfg.destination_town_name  # overridden by the scenario in initialize()
        self._arrival_nodes: list[str] = []  # network nodes inside the arrival circle (event destinations)
        self._arrival_coords = None  # (N, 2) array of their metric coordinates
        self._available_towns: list[str] = []
        self._prev_avg_congestion: float | None = None  # city-wide mean of the previous step, for the trend
        self._avoid_circles: list[tuple[float, float, float]] = []  # from interventions: (x, y, radius_m)
        self._egress_declared_cycle: int | None = None  # None until egress is declared
        self._persona_residence: dict[str, str] = {}  # persona name -> home district

        # Background vehicles and network-layer accumulators
        self._ambient_count: int = 0
        self._road_peak: dict[str, dict[str, Any]] = {}  # road_id -> peak congestion record
        self._event_vehsteps: int = 0  # event vehicle-steps, for the network load share
        self._ambient_vehsteps: int = 0  # background vehicle-steps

        # Spatial indexes, nearby-vehicle grid and frontend viewport
        self._town_nodes: dict[str, list[str]] = {}  # district -> nodes it covers, in graph order
        self._node_town: dict[str, str] = {}  # node -> district (inverse index)
        self._town_rep_cache: dict[str, str | None] = {}  # district -> representative node (route trees)
        self._dest_pool: dict[str, list[str]] | None = None  # district -> destination nodes, built lazily
        self._nearby_grid: dict[tuple[int, int], int] | None = None  # vehicles per cell, per step
        self._nearby_cell: float = 1.0
        self._view: dict[str, float] | None = None  # viewport reported by the frontend: metric bounds + zoom
        self._to_metric = None  # lazy pyproj transformer, WGS84 -> metric
        self._to_wgs = None  # lazy pyproj transformer, metric -> WGS84

        # Detectors: passive counters on roads that never affect the physics. The GIS volume layer
        # uses the same counts.
        self._detector_specs: list[dict[str, Any]] = []  # requested {lat, lng} points
        self._detectors: list[dict[str, Any]] = []  # snapped to a link and registered
        self._detector_series: dict[str, list[int]] = {}  # detector id -> passages per step, all vehicles
        self._detector_series_event: dict[str, list[int]] = {}  # same, event vehicles only
        self._road_volume: dict[str, dict[str, int]] = {}  # directed road_id -> passages by class
        self._agent_prev_road: dict[str, str] = {}  # agent_id -> last counted road_id
        self._step_entered_edges: dict[str, list[str]] = {}  # agent_id -> road_ids travelled this step
        self._edge_ids: list[str] = []  # road_ids, index for detector snapping
        self._edge_uv: list[tuple[str, str]] = []  # matching (u, v) pairs
        self._edge_xy = None  # (N, 4) array of link endpoints ax, ay, bx, by in metres

        # Decision log and parse health of the current step, sent to the frontend
        self._decision_log: list[dict[str, Any]] = []
        self._decision_health: dict[str, Any] = {}
        self._rag_provenance: list[dict[str, Any]] = []  # RAG sources used this step, deduplicated

        # Decision cores, see decisions/registry.py
        self._mock = MockDecisionPolicy(self.cfg, self.rng)  # also drives background vehicles
        self._llm = LLMDecisionPolicy(self.cfg)
        self.last_decision_source = "rule"

        self.running = False
        self.is_initialized = False

    # Initialization

    def initialize(self) -> None:
        logger.info("初始化模擬引擎…")
        self.towns = gis_loader.load_towns(self.cfg)
        self._available_towns = [t.town_name for t in self.towns]
        stadium_pt, self._stadium_latlng = gis_loader.load_stadium_point()
        self._stadium_xy = (stadium_pt.x, stadium_pt.y)

        self._dest_town = scenarios.active().dest_town or self.cfg.destination_town_name
        self._avoid_circles = []
        self.network = load_road_network(self.cfg)
        self.signals = signals_mod.load_signal_system()
        self._dest_node = self.network.nearest_node(*self._stadium_xy)
        self._build_arrival_nodes()
        self._build_town_node_index()
        self._build_edge_index()

        self._road_peak = {}
        self._event_vehsteps = 0
        self._ambient_vehsteps = 0
        self._road_volume = {}
        self._agent_prev_road = {}
        self._step_entered_edges = {}
        self._decision_log = []  # do not carry the last step of the previous run into this one
        self._decision_health = {}
        self._rag_provenance = []
        self._register_detectors()

        self._build_agents()
        self._initial_decisions()
        # Gravity model (population + distance decay) overrides event origins; if [demand] is
        # disabled or population data is missing, the origins assigned above stay.
        demand_mod.assign_origin_towns(self.agents, self.towns, self._stadium_xy,
                                       self.rng, config.DEMAND_CONFIG)
        self._build_ambient_agents()
        self._egress_declared_cycle = None
        self._build_persona_residence()
        self._place_all_agents()  # draws from rng in agent order
        self._assign_departures()

        self.scheduler.max_steps = self.cfg.max_steps  # undo any egress extension from the previous run
        self.scheduler.reset()
        self.is_initialized = True
        logger.info("初始化完成：%d 事件車 + %d 背景車，事件目的地節點 %s",
                    len(self.agents) - self._ambient_count, self._ambient_count, self._dest_node)

    def _build_agents(self) -> None:
        self.agents = [
            VehicleAgent.from_config(f"vehicle_{i + 1:03d}", self.cfg)
            for i in range(self.cfg.nb_agents)
        ]

    def _initial_decisions(self) -> None:
        """Assign profile, origin, vehicle type and initial mode.

        With event-triggered decisions (default) the rule-based core sets a deterministic baseline,
        so startup does not query the LLM for every vehicle. Otherwise the LLM decides, falling back
        to the rules on failure. In LLM mode the persona pool then overrides name, vehicle type and
        origin.
        """
        sc = config.SCALING_CONFIG

        assignments = {}
        if self.cfg.use_llm and not sc.event_triggered_decisions:
            assignments = self._llm.initialize_agents(self.agents, self._available_towns)
            if assignments and self._llm.last_call_ok:
                self.last_decision_source = "llm"
            else:
                logger.warning("LLM init 不可用，改用 mock")
                assignments = {}
        if not assignments:
            assignments = self._mock.initialize_agents(self.agents, self._available_towns)
            self.last_decision_source = "rule"

        for agent in self.agents:
            a = assignments.get(agent.agent_id)
            if a is None:
                continue
            agent.profile_name = a.profile_name or agent.agent_id
            agent.origin_town = a.origin_town or self.cfg.default_origin_town
            agent.apply_vehicle_type(a.vehicle_type)
            if a.action_mode:
                agent.apply_action_mode(a.action_mode)  # also sets the mode's parameters and routing strategy
            if getattr(a, "reason", ""):
                agent.decision_reason = a.reason  # gives the inspector a reason before the first decision

        # Persona origins only survive when the gravity model in initialize() is disabled or has no
        # population data. action_mode keeps the value set above.
        if self.cfg.use_llm:
            from ..decisions import profile_pool
            if profile_pool.assign_to_agents(self.agents, config.PROFILE_CONFIG.pool_size,
                                             self._available_towns, self.cfg.default_origin_town):
                self.last_decision_source = "llm"
            else:
                logger.warning("persona 池不可用（vLLM 未啟動？），沿用既有人物")

    def _build_town_node_index(self) -> None:
        """Index the nodes covered by each district, and the inverse node-to-district map.

        An STRtree prefilters by bounding box and geom.covers confirms. Members keep graph node
        order, because seeded draws index into these lists.
        """
        from shapely.geometry import Point
        from shapely import STRtree
        assert self.network is not None

        cache_key = self._spatial_cache_key()
        if cache_key is not None:
            cached = _SPATIAL_INDEX_CACHE.get(cache_key)
            if cached is not None:
                self._town_nodes, self._node_town = cached
                logger.info("節點→行政區索引命中快取（跳過建表）")
                return

        nodes = list(self.network.graph.nodes())
        pts = [Point(*self.network.node_xy(n)) for n in nodes]
        tree = STRtree(pts)
        idx: dict[str, list[str]] = {}
        node_town: dict[str, str] = {}
        for t in self.towns:
            geom = t.geometry_metric
            if geom is None:
                idx[t.town_name] = []
                continue
            # Sorting the candidate indices restores graph node order.
            cand = sorted(int(i) for i in tree.query(geom))
            covered = [nodes[i] for i in cand if geom.covers(pts[i])]
            idx[t.town_name] = covered
            for n in covered:  # a border node covered by several districts belongs to the first
                node_town.setdefault(n, t.town_name)
        self._town_nodes = idx
        self._node_town = node_town
        self._dest_pool = None  # built from the node index, so rebuild it on next use
        if cache_key is not None:
            _SPATIAL_INDEX_CACHE.clear()  # keep only the latest scenario
            _SPATIAL_INDEX_CACHE[cache_key] = (idx, node_town)
        logger.info("節點→行政區索引完成：%d 節點 / %d 區", len(nodes), len(idx))

    def _spatial_cache_key(self) -> tuple[str, float] | None:
        """Return (graphml path, mtime), or None to skip caching (disabled or no graphml file)."""
        if not config.SCALING_CONFIG.cache_network:
            return None
        from .. import scenarios
        path = scenarios.active().road_graphml
        try:
            return (str(path), path.stat().st_mtime)
        except OSError:
            return None

    def _node_in_town(self, town_name: str) -> str:
        """Draw a random node in the district, else the node nearest its centroid, else any node."""
        assert self.network is not None
        nodes = self._town_nodes.get(town_name)
        if nodes:
            return nodes[self.rng.randrange(len(nodes))]
        t = self._town_by_name(town_name)
        if t is not None and t.centroid_metric is not None:
            return self.network.nearest_node(t.centroid_metric.x, t.centroid_metric.y)
        return self.network._node_ids[self.rng.randrange(len(self.network._node_ids))]

    def _dest_node_in_town(self, town_name: str) -> str:
        """Draw a trip destination from the district's destination pool.

        See docs/DEMAND.md, Destination pool. Few distinct destinations keep UXsim's DUO route
        search affordable, see simulation/uxsim_sparse_routing.py. Falls back to _node_in_town when
        the pool is disabled or empty; both paths consume exactly one draw from the main rng.
        Origins always use _node_in_town.
        """
        pool = self._dest_pool_for(town_name)
        if pool:
            return pool[self.rng.randrange(len(pool))]
        return self._node_in_town(town_name)

    def _dest_pool_for(self, town_name: str) -> list[str]:
        if config.DEMAND_CONFIG.dest_pool_per_capita <= 0:
            return []
        if self._dest_pool is None:
            self._build_dest_pool(config.DEMAND_CONFIG.dest_pool_per_capita)
        return self._dest_pool.get(town_name, [])

    def _build_dest_pool(self, per_capita: int) -> None:
        """Sample ceil(population / per_capita) distinct nodes per district, 1 if unknown."""
        import math
        import random
        prng = random.Random((self.cfg.seed or 0) ^ 0x5E5D)  # separate rng, leaves self.rng untouched
        pool: dict[str, list[str]] = {}
        for t in self.towns:
            nodes = self._town_nodes.get(t.town_name) or []
            if not nodes:
                continue
            k = math.ceil(t.population / per_capita) if t.population and t.population > 0 else 1
            pool[t.town_name] = prng.sample(nodes, min(max(1, k), len(nodes)))
        self._dest_pool = pool
        logger.info("稀疏終點池建立：%d 區、共 %d 個終點節點（每 %d 人一個）",
                    len(pool), sum(len(v) for v in pool.values()), per_capita)

    def _build_arrival_nodes(self) -> None:
        """Collect the nodes within arrival_radius_m of the stadium, used as event destinations.

        Falls back to the single stadium node if there are none.
        """
        import numpy as np
        if self.network is None:
            self._arrival_nodes, self._arrival_coords = [], None
            return
        r = max(0.0, float(self.cfg.arrival_radius_m))
        sx, sy = self._stadium_xy
        coords = self.network._xy  # (N, 2) metres
        d2 = (coords[:, 0] - sx) ** 2 + (coords[:, 1] - sy) ** 2
        idx = np.where(d2 <= r * r)[0] if r > 0 else np.array([], dtype=int)
        if len(idx) == 0:
            self._arrival_nodes = [self._dest_node] if self._dest_node else []
            self._arrival_coords = coords[[self.network._id_to_idx[self._dest_node]]] \
                if self._dest_node else None
            logger.info("球場抵達圈：半徑 %.0fm 內無節點 → 回退單一球場終點節點", r)
            return
        self._arrival_nodes = [self.network._node_ids[i] for i in idx]
        self._arrival_coords = coords[idx]
        logger.info("球場抵達圈：半徑 %.0fm 內 %d 個節點（事件車終點分散於此，解單點 funnel）",
                    r, len(self._arrival_nodes))

    def _nearest_arrival_node(self, origin_node: str) -> str:
        """Return the arrival-circle node nearest the origin, or the stadium node if there is none."""
        import numpy as np
        if not self._arrival_nodes or self._arrival_coords is None:
            return self._dest_node
        ox, oy = self.network.node_xy(origin_node)
        d2 = (self._arrival_coords[:, 0] - ox) ** 2 + (self._arrival_coords[:, 1] - oy) ** 2
        return self._arrival_nodes[int(np.argmin(d2))]

    def _assign_arrival_node(self, origin_node: str, agent: VehicleAgent) -> str:
        """Pick an event vehicle's destination among the K arrival-circle nodes nearest its origin.

        K is arrival_gates_per_car. The pick uses crc32(agent_id|seed), which is reproducible across
        processes and spreads vehicles coming from the same direction. K=1 matches
        _nearest_arrival_node; an empty circle falls back to the stadium node.
        """
        import zlib

        import numpy as np
        if not self._arrival_nodes or self._arrival_coords is None:
            return self._dest_node
        k = max(1, int(self.cfg.arrival_gates_per_car))
        ox, oy = self.network.node_xy(origin_node)
        d2 = (self._arrival_coords[:, 0] - ox) ** 2 + (self._arrival_coords[:, 1] - oy) ** 2
        k_eff = min(k, len(self._arrival_nodes))
        # Sort by distance: argpartition leaves the K nearest in no particular order.
        if k_eff < len(d2):
            cand = np.argpartition(d2, k_eff - 1)[:k_eff]
        else:
            cand = np.arange(len(d2))
        cand = cand[np.argsort(d2[cand])]
        pick = zlib.crc32(f"{agent.agent_id}|{self.cfg.seed}".encode()) % k_eff
        return self._arrival_nodes[int(cand[pick])]

    def _place_agent(self, agent: VehicleAgent) -> None:
        """Place one agent and route it (vehicles added at runtime; init uses _place_all_agents)."""
        self._place_agent_setup(agent)
        path = self._route(agent.current_node, agent.destination_node, agent.routing_strategy())
        self._finalize_agent_route(agent, path)

    def _place_agent_setup(self, agent: VehicleAgent) -> None:
        """Set origin, destination, phase and egress home; this is the part that draws from rng.

        Event vehicles head for the arrival circle, background vehicles for a random node in their
        destination district. Keeping the draws apart from the rng-free routing lets initial routing
        run in parallel.
        """
        assert self.network is not None
        town = self._town_by_name(agent.origin_town)
        if town is not None:
            origin_node = self._node_in_town(agent.origin_town)
        else:
            origin_node = self.network.nearest_node(*self._stadium_xy)

        if agent.role == "ambient":
            dtown = self._town_by_name(agent.destination_town)
            dest_node = (self._dest_node_in_town(agent.destination_town)
                         if dtown is not None else self._dest_node)
        else:
            agent.destination_town = self._dest_town
            dest_node = self._assign_arrival_node(origin_node, agent)
            agent.phase = "ingress"
            self._assign_home(agent, origin_node)

        agent.current_node = origin_node
        if agent.role == "event":
            agent.visited_nodes = [origin_node]  # starts the travelled path
        agent.destination_node = dest_node
        agent.x, agent.y = self.network.node_xy(origin_node)

    def _finalize_agent_route(self, agent: VehicleAgent, path: list[str]) -> None:
        """Apply a computed path (no rng draws) and refresh perception."""
        agent.current_path = path
        agent.path_index = 0
        agent.edge_progress = 0.0
        if path and len(path) > 1:
            agent.route_status = RouteStatus.MOVING
        else:
            agent.route_status = RouteStatus.ARRIVED if path else RouteStatus.ERROR
        self._refresh_agent_perception(agent, pre_move=True)

    def _place_all_agents(self) -> None:
        """Place all agents, then route them.

        Placement draws from rng and stays sequential for determinism; routing may run in parallel
        ([scaling].init_workers).
        """
        for agent in self.agents:
            self._place_agent_setup(agent)
        if self._use_route_trees():
            self._place_routes_via_trees()
            return
        tasks = [(a.current_node, a.destination_node, a.routing_strategy()) for a in self.agents]
        paths = self._compute_init_routes(tasks)
        for agent, path in zip(self.agents, paths):
            self._finalize_agent_route(agent, path)

    def _compute_init_routes(self, tasks: list[tuple[str, str, dict]]) -> list[list[str]]:
        """Compute the initial paths, in worker processes when enabled and worthwhile.

        Parallelism does not change the results: congestion is 0 at init, path cost is a pure
        function with a crc32 jitter, and every rng draw already happened in _place_agent_setup.
        """
        sc = config.SCALING_CONFIG
        seq = lambda: [self._route(o, d, s) for (o, d, s) in tasks]
        if sc.init_workers <= 1 or len(tasks) < sc.parallel_init_min_agents or self._avoid_circles:
            return seq()
        from .. import scenarios
        graphml = scenarios.active().road_graphml
        if not graphml.exists():  # the synthetic network has no file for workers to load
            return seq()
        try:
            return _parallel_init_routes(tasks, str(graphml), self.cfg.seed, sc.init_workers)
        except Exception as e:  # noqa: BLE001  any parallel failure falls back to one process
            logger.warning("並行 init 路由失敗（%s），改用單程序", e)
            return seq()

    # Destination-tree routing (legacy engine only, [scaling].route_trees)

    def _use_route_trees(self) -> bool:
        """Return whether to route with reverse destination trees instead of per-vehicle find_path."""
        return config.SCALING_CONFIG.route_trees and self.network is not None

    def _town_rep_node(self, town_name: str) -> str | None:
        """Return the node nearest the district centroid (no rng draw).

        Background destinations collapse to it, which bounds the number of trees.
        """
        rep = self._town_rep_cache.get(town_name, "__miss__")
        if rep != "__miss__":
            return rep
        t = self._town_by_name(town_name)
        node: str | None = None
        if t is not None and t.centroid_metric is not None and self.network is not None:
            node = self.network.nearest_node(t.centroid_metric.x, t.centroid_metric.y)
        self._town_rep_cache[town_name] = node
        return node

    def _tree_routes(self, agents: list[VehicleAgent], avoid_circles=None) -> dict[str, list[str]]:
        """Route agents to their destinations with reverse trees; return {agent_id: path}.

        Costs include current congestion and avoid_circles. Agents sharing a strategy share one cost
        matrix, and only the destinations in use get a tree. Avoid zones add cost without removing
        links, so an empty path means the destination is unreachable and a per-vehicle retry is
        pointless.
        """
        from ..spatial import routing
        groups: dict[tuple, tuple[dict[str, Any], list[VehicleAgent]]] = {}
        for a in agents:
            strategy = a.routing_strategy()
            groups.setdefault(routing.strategy_signature(strategy), (strategy, []))[1].append(a)
        out: dict[str, list[str]] = {}
        for _sig, (strategy, members) in groups.items():
            trees = routing.DestinationTrees(self.network, strategy, self.cfg.seed,
                                             avoid_circles=avoid_circles)
            by_dest: dict[str, list[VehicleAgent]] = {}
            for a in members:
                by_dest.setdefault(a.destination_node, []).append(a)
            for dest, das in by_dest.items():
                paths = trees.paths_to(dest, [a.current_node for a in das])
                for a in das:
                    out[a.agent_id] = paths.get(a.current_node) or []
        return out

    def _place_routes_via_trees(self) -> None:
        """Route all agents at init, collapsing background destinations to district representatives."""
        for a in self.agents:
            if a.role == "ambient":
                rep = self._town_rep_node(a.destination_town)
                if rep is not None:
                    a.destination_node = rep
        paths = self._tree_routes(self.agents, avoid_circles=None)
        for a in self.agents:
            self._finalize_agent_route(a, paths.get(a.agent_id) or [])
        logger.info("終點樹 init 路由：%d 台車", len(self.agents))

    def _reroute_via_trees(self, cycle: int) -> None:
        """Re-route crowded vehicles in one batch, using current congestion and avoid zones.

        Covers event and background vehicles that allow recomputation and are past the reroute
        cooldown.
        """
        sc = config.SCALING_CONFIG
        cool = max(1, round(sc.reroute_cooldown_minutes / max(1, self.cfg.step_minutes)))
        cands = [
            a for a in self.agents
            if not a.waiting_for_origin
            and a.route_status == RouteStatus.MOVING
            and a.is_crowded and a.recompute_on_crowded
            and a.current_node and a.destination_node
            and (cycle - a.last_reroute_cycle) >= cool
        ]
        if not cands:
            return
        with self._profiler.phase("reroute"):
            paths = self._tree_routes(cands, avoid_circles=self._avoid_circles or None)
        for a in cands:
            p = paths.get(a.agent_id) or []
            if len(p) > 1:
                a.current_path, a.path_index, a.edge_progress = p, 0, 0.0
                a.selected_action = "goto_destination_recompute_path"
            a.last_reroute_cycle = cycle
        self._profiler.count("reroute_n", len(cands))

    # Egress: home assignment and phase transitions

    def _build_persona_residence(self) -> None:
        """Map persona names to home districts, only needed for [egress].destination = "residence".

        Residences that match no district are skipped; _assign_home then draws one by population.
        """
        self._persona_residence = {}
        if config.effective_egress().destination != "residence":
            return
        from ..decisions import profile_pool, response_parser
        towns = self._available_towns
        for p in profile_pool.load_pool():
            ident = p.get("identity") or {}
            name = str(ident.get("name") or "").strip()
            res = ident.get("residential_location")
            if not name or res is None:
                continue
            t = response_parser.normalize_town_name(res, towns, "")
            if t:
                self._persona_residence[name] = t

    def _assign_home(self, agent: VehicleAgent, origin_node: str) -> None:
        """Set the egress destination (home_town, home_node) of an event vehicle.

        - "origin": the node it departed from.
        - "residence": the persona's home district, or one drawn by population if there is none.
        """
        if config.effective_egress().destination == "origin":
            agent.home_town = agent.origin_town
            agent.home_node = origin_node
            return
        town = self._persona_residence.get(agent.profile_name)
        if not town:
            town = demand_mod.sample_residence(self.towns, self.rng) or agent.origin_town
        agent.home_town = town
        agent.home_node = (self._dest_node_in_town(town)
                           if self._town_by_name(town) is not None else origin_node)

    @property
    def egress_declared(self) -> bool:
        return self._egress_declared_cycle is not None

    def _egress_extend_steps(self) -> int:
        """Return how many steps declaring egress may add ([egress].extend_minutes, rounded up)."""
        sm = max(1, self.cfg.step_minutes)
        return max(0, -(-int(config.effective_egress().extend_minutes) // sm))

    def _egress_cap_steps(self) -> int:
        """Return the step limit after egress is declared."""
        return self.cfg.max_steps + self._egress_extend_steps()

    def egress_declarable(self) -> bool:
        """Return whether egress can be declared: not yet declared, steps left, vehicles parked."""
        return (self.is_initialized and self._egress_declared_cycle is None
                and self.scheduler.cycle < self._egress_cap_steps()
                and any(a.phase == "dwell" for a in self._event_agents()))

    def declare_egress(self, require_arrivals: bool = False) -> str | None:
        """Declare the start of egress: parked event vehicles leave for home over the egress window.

        Extends max_steps up to the egress cap; _maybe_finish_egress ends the run early once
        everyone is home. Returns a status message. With require_arrivals (used by the frontend
        button) nothing is declared and None is returned while no vehicle is parked: a click that
        lands during a reset would otherwise turn the new run's vehicles around as soon as they
        arrive.
        """
        if self._egress_declared_cycle is not None:
            return "Egress already declared; vehicles are leaving."
        cap = self._egress_cap_steps()
        if self.scheduler.cycle >= cap:
            return "Reached max steps; reset first."
        if require_arrivals and not any(a.phase == "dwell" for a in self._event_agents()):
            logger.info("宣告散場略過 @ cycle %d：沒有車停在球場", self.scheduler.cycle)
            return None
        self._egress_declared_cycle = self.scheduler.cycle
        self.scheduler.max_steps = max(self.scheduler.max_steps,
                                       min(cap, self.scheduler.cycle + self._egress_extend_steps()))
        dwell = sum(1 for a in self._event_agents() if a.phase == "dwell")
        logger.info("宣告散場 @ cycle %d：%d 台停留中車輛將陸續離場（本次 run 至多 %d 步）",
                    self.scheduler.cycle, dwell, self.scheduler.max_steps)
        return f"Egress declared (step {self.scheduler.cycle}): {dwell} arrived vehicles will head home."

    def _maybe_finish_egress(self, cycle: int) -> None:
        """End an extended run once no event vehicle can still move.

        Vehicles in ERROR are not waited for; otherwise the run would always use the whole
        extension.
        """
        if self._egress_declared_cycle is None or cycle < self.cfg.max_steps:
            return
        if not any(self._may_still_move(a) for a in self._event_agents()):
            self.scheduler.max_steps = cycle

    def _may_still_move(self, agent: VehicleAgent) -> bool:
        if agent.phase == "dwell" and agent.egress_cycle is not None and agent.egress_cycle > self.scheduler.max_steps:
            return False  # scheduled to leave after the run ends
        return agent.phase in ("ingress", "dwell", "egress") and agent.route_status != RouteStatus.ERROR

    def _handle_egress(self, cycle: int) -> None:
        """Schedule staggered departures after the declaration and start the ones that are due."""
        if self._egress_declared_cycle is None:
            return
        eg = config.effective_egress()
        window = max(0, round(eg.window_minutes / max(1, self.cfg.step_minutes)))
        declared = self._egress_declared_cycle
        for a in self._event_agents():
            if a.phase != "dwell":
                continue
            if a.egress_cycle is None:  # schedule once
                base = max(declared, a.arrival_cycle if a.arrival_cycle is not None else declared)
                if window <= 0:
                    a.egress_cycle = base
                else:
                    u = self.rng.random()
                    if eg.profile == "peak":
                        u = u * u  # surge right after the declaration
                    elif eg.profile == "gradual":
                        u = 1.0 - (1.0 - u) * (1.0 - u)  # skewed late
                    a.egress_cycle = base + int(round(u * window))
            if cycle >= a.egress_cycle and a.home_node:
                path = self._route(a.current_node, a.home_node, a.routing_strategy())
                if len(path) > 1:
                    a.begin_egress_leg(cycle, carry_memory=eg.carry_ingress_memory)
                    a.phase = "egress"
                    a.destination_town = a.home_town
                    a.destination_node = a.home_node
                    a.current_path, a.path_index, a.edge_progress = path, 0, 0.0
                    a.route_status = RouteStatus.MOVING
                else:  # already at the home node, or no route: count as home
                    a.phase = "home"
                    a.egress_arrival_cycle = cycle

    # Background vehicles

    def _event_agents(self) -> list[VehicleAgent]:
        return [a for a in self.agents if a.role == "event"]

    def _ambient_agents(self) -> list[VehicleAgent]:
        return [a for a in self.agents if a.role == "ambient"]

    def _build_ambient_agents(self) -> None:
        """Generate background vehicles from the production-constrained gravity OD (not placed yet).

        Vehicle type and action mode are drawn from the seeded rng. Without population data there is
        no background traffic.
        """
        n = config.effective_ambient_count()
        if n <= 0:
            self._ambient_count = 0
            return
        pairs = demand_mod.sample_od_pairs(self.towns, n, self.rng, config.DEMAND_CONFIG)
        if not pairs:
            logger.warning("無人口資料，背景常態車流停用（fallback）。")
            self._ambient_count = 0
            return
        for i, (origin, dest) in enumerate(pairs):
            a = VehicleAgent.from_config(f"ambient_{i + 1:04d}", self.cfg)
            a.role = "ambient"
            a.profile_name = f"Background {i + 1:04d}"
            a.origin_town = origin
            a.destination_town = dest
            a.apply_vehicle_type(self.rng.choice(config.VEHICLE_TYPES))
            a.apply_action_mode(self.rng.choice(config.ACTION_MODES))
            self.agents.append(a)
        self._ambient_count = len(pairs)
        logger.info("背景常態車流：生成 %d 台（生產約束重力 OD，規則式核心）", self._ambient_count)

    def _respawn_arrived_ambient(self) -> None:
        """Give arrived background vehicles a new trip, keeping the background load steady.

        The new trip starts where the last one ended, with a distance-decayed destination draw. With
        [ambient].respawn off, vehicles stay where they arrive.
        """
        if not config.AMBIENT_CONFIG.respawn or self.network is None:
            return
        for a in self._ambient_agents():
            if a.route_status != RouteStatus.ARRIVED or not a.current_node:
                continue
            dest = demand_mod.sample_dest_town(self.towns, (a.x, a.y), self.rng, config.DEMAND_CONFIG)
            dtown = self._town_by_name(dest) if dest else None
            dnode = (self._dest_node_in_town(dest)
                     if dtown is not None else self._dest_node)
            _t0 = time.perf_counter() if self._profiler.enabled else 0.0
            path = self._route(a.current_node, dnode, a.routing_strategy())
            if self._profiler.enabled:
                self._profiler.add("respawn", time.perf_counter() - _t0)
                self._profiler.count("respawn_n")
            if len(path) <= 1:
                continue
            a.origin_town = a.current_town or a.origin_town
            a.destination_town = dest or a.destination_town
            a.destination_node = dnode
            a.current_path, a.path_index, a.edge_progress = path, 0, 0.0
            a.route_status = RouteStatus.MOVING
            a.arrival_cycle = None

    def _dest_xy(self, agent: VehicleAgent) -> tuple[float, float]:
        """Return the coordinates of the agent's own destination node, or the stadium if it has none."""
        if agent.destination_node and self.network is not None:
            return self.network.node_xy(agent.destination_node)
        return self._stadium_xy

    def _assign_departures(self) -> None:
        """Draw a departure_cycle for each event vehicle within the [departure] window.

        Vehicles not yet due are marked waiting_for_origin: they do not move, count as flow or
        appear on the map. The window is clamped to max_steps - 1 so every vehicle departs. A window
        of 0 departs all at once; background vehicles are never staggered.
        """
        dc = config.effective_departure()
        window = max(0, round(dc.window_minutes / max(1, self.cfg.step_minutes)))
        window = min(window, max(0, self.cfg.max_steps - 1))
        for a in self._event_agents():
            if window <= 0:
                a.departure_cycle = 0
                continue
            u = self.rng.random()
            if dc.profile == "front_loaded":
                u = u * u  # skewed early
            elif dc.profile == "peak":
                u = 1.0 - (1.0 - u) * (1.0 - u)  # skewed late, towards the start of the event
            a.departure_cycle = int(round(u * window))
            if a.departure_cycle > 0 and a.route_status == RouteStatus.MOVING:
                a.waiting_for_origin = True
                a.route_status = RouteStatus.CREATED

    def _activate_due_departures(self, cycle: int) -> None:
        """Release the event vehicles whose departure_cycle has come."""
        for a in self.agents:
            if a.waiting_for_origin and a.departure_cycle <= cycle:
                a.waiting_for_origin = False
                if a.route_status == RouteStatus.CREATED:
                    a.route_status = RouteStatus.MOVING

    # Step

    def step(self) -> SimulationState:
        if not self.is_initialized or self.network is None:
            raise RuntimeError("引擎尚未初始化")

        cycle = self.scheduler.advance()
        self._elapsed_seconds = cycle * self.cfg.step_minutes * 60.0
        self._activate_due_departures(cycle)
        self._handle_egress(cycle)
        prof = self._profiler

        # 1. Perception, using the congestion left by the previous step
        with prof.phase("perceive"):
            if self.cfg.nearby_mode == "grid":
                self._build_nearby_grid()
            for agent in self.agents:
                if not agent.waiting_for_origin:
                    self._refresh_agent_perception(agent, pre_move=True)

        # 2. Decisions
        env = self._environment_summary(cycle)
        _t_decide = time.perf_counter()
        with prof.phase("decide"):
            self._apply_step_decisions(env, cycle)
        llm_s = time.perf_counter() - _t_decide

        # 3. Speed and movement; arrived background vehicles start a new trip
        with prof.phase("move"):
            self._step_entered_edges = {}  # filled by _advance_along_path
            # All speeds and is_crowded flags come first: the batched reroute needs them.
            for agent in self.agents:
                if not agent.waiting_for_origin:
                    self._perceive_speed(agent)
            # With route trees every crowded vehicle is rerouted here, not in _move_agent.
            if self._use_route_trees():
                self._reroute_via_trees(cycle)
            for agent in self.agents:
                if agent.waiting_for_origin:
                    continue
                self._move_agent(agent)
            self._respawn_arrived_ambient()

        # 4. Link flow, congestion and weight, event and background vehicles together
        with prof.phase("flow"):
            self._recompute_flows()

        # 5. Perception after movement, for memory and output
        with prof.phase("perceive"):
            if self.cfg.nearby_mode == "grid":
                self._build_nearby_grid()
            for agent in self.agents:
                if not agent.waiting_for_origin:
                    self._refresh_agent_perception(agent, pre_move=False)

        # 6. Detector and link counts
        with prof.phase("detect"):
            self._update_detectors(cycle)

        # 7. Metrics: event KPIs count event vehicles only, the network layer counts all
        event_agents = self._event_agents()
        ambient_agents = self._ambient_agents()
        env = self._environment_summary(cycle)
        # Phase transitions; each arrival cycle is recorded once.
        for a in event_agents:
            if a.route_status != RouteStatus.ARRIVED:
                continue
            if a.phase == "ingress":
                a.phase = "dwell"
                if a.arrival_cycle is None:
                    a.arrival_cycle = cycle
            elif a.phase == "egress":
                a.phase = "home"
                if a.egress_arrival_cycle is None:
                    a.egress_arrival_cycle = cycle
        env["signal_waiting"] = sum(1 for a in event_agents if a.waiting_at_signal)
        env["event_on_network"] = sum(1 for a in event_agents if a.route_status == RouteStatus.MOVING)
        env["ambient_on_network"] = sum(1 for a in ambient_agents if a.route_status == RouteStatus.MOVING)
        self._event_vehsteps += env["event_on_network"]
        self._ambient_vehsteps += env["ambient_on_network"]
        mode_dist, status_dist = metrics.distributions(event_agents)
        self.recorder.record_cycle(cycle, env, mode_dist, status_dist)
        self._prev_avg_congestion = env["average_congestion_proxy"]

        # One greppable INFO line per step.
        dh = self._decision_health
        logger.info(
            "step=%d t=%dmin on_net=%d(evt=%d,amb=%d) llm=%s/trig%d/dec%d/fb%d llm_s=%.0f congest=%.2f sig_wait=%d",
            cycle, cycle * self.cfg.step_minutes,
            env["event_on_network"] + env["ambient_on_network"],
            env["event_on_network"], env["ambient_on_network"],
            dh.get("source", "?"), dh.get("triggered", 0), dh.get("decided", 0), dh.get("fallback", 0),
            llm_s, env["average_congestion_proxy"], env.get("signal_waiting", 0),
        )

        # 8. Memory: event vehicles only, template-based summary
        for agent in event_agents:
            if not agent.waiting_for_origin:
                agent.update_memory(cycle, self.cfg.step_minutes, config.MEMORY_CONFIG)

        self._maybe_finish_egress(cycle)  # before the snapshot, whose finished flag depends on it
        with prof.phase("snap"):
            result = self._snapshot(cycle, env, mode_dist, status_dist)
        prof.flush(cycle)
        return result

    def _llm_environment(self, env: dict[str, Any]) -> dict[str, Any]:
        """Reduce the environment to the qualitative fields the LLM needs (docs/AGENT_DECISIONS.md).

        Raw statistics such as average_congestion_proxy go to the recorder and frontend only.
        """
        return {
            "cycle": env["cycle"],
            "destination_town": env["destination_town"],
            "overall_traffic": agent_mod._traffic_feel(
                env["average_congestion_proxy"], False, config.MEMORY_CONFIG),
            "congestion_trend": env["congestion_trend"],
            "congestion_hotspots": env["congestion_hotspots"],
        }

    def _apply_step_decisions(self, env: dict[str, Any], cycle: int) -> None:
        """Decide and apply action modes for this step (docs/AGENT_DECISIONS.md, docs/DEMAND.md).

        - Background vehicles: always the rule-based core.
        - Event vehicles, rule-based core: all of them, every step.
        - Event vehicles, LLM core: only those hitting congestion underfoot or ahead, in parallel
          batches. With event-triggered decisions off, all of them every step.
        """
        sc = config.SCALING_CONFIG
        self._decision_log = []
        self._decision_health = {"triggered": 0, "decided": 0, "fallback": 0, "source": "rule"}
        self._rag_provenance = []
        # Vehicles that have not departed yet do not decide.
        event_agents = [a for a in self._event_agents() if not a.waiting_for_origin]
        ambient_agents = self._ambient_agents()

        if ambient_agents:
            self._apply_decisions(self._mock.decide_step(ambient_agents, env, cycle))

        if not self.cfg.use_llm:
            self.last_decision_source = "rule"
            self._apply_decisions(self._mock.decide_step(event_agents, env, cycle))
            return

        if not sc.event_triggered_decisions:
            decisions, provenance = self._llm.decide_step_traced(event_agents, self._llm_environment(env), cycle)
            if decisions and self._llm.last_call_ok:
                self.last_decision_source = "llm"
                self._rag_provenance = _dedupe_provenance(provenance)
            else:
                decisions = self._mock.decide_step(event_agents, env, cycle)
                self.last_decision_source = "rule"
            self._apply_decisions(decisions)
            self._record_decision_log(event_agents, decisions, cycle)
            return

        # Vehicles in free flow keep their current mode.
        self.last_decision_source = "llm"
        triggered = self._triggered_agents(cycle, event_agents)
        if not triggered:
            return
        bsize = self._budget_batch_size(triggered, sc.batch_size)  # capped by the token budget
        n_batches = math.ceil(len(triggered) / bsize)
        logger.info("step %d · LLM 重決 %d 台（壅塞觸發）→ %d 批 ×%d 並行（batch≤%d）",
                    cycle, len(triggered), n_batches, min(sc.concurrency, n_batches), bsize)
        decisions, provenance = self._llm_decide_batched(triggered, self._llm_environment(env), cycle, bsize)
        self._rag_provenance = _dedupe_provenance(provenance)
        self._apply_decisions(decisions)
        self._record_decision_log(triggered, decisions, cycle)

    def _apply_decisions(self, decisions: dict[str, Any]) -> None:
        """Apply decisions in self.agents order, independent of the order in which batches returned."""
        for agent in self.agents:
            d = decisions.get(agent.agent_id)
            if d is None:
                continue
            if d.action_mode:
                agent.apply_action_mode(d.action_mode)
            if d.vehicle_type:
                agent.apply_vehicle_type(d.vehicle_type)
            if d.reason:
                agent.decision_reason = d.reason

    def _record_decision_log(self, targeted: list[VehicleAgent],
                             decisions: dict[str, Any], cycle: int) -> None:
        """Record the decision log and parse health for the frontend.

        Targeted agents whose decision lacks an action_mode count as fallback and keep their mode.
        The log is capped at 50 entries to bound the payload.
        """
        log: list[dict[str, Any]] = []
        decided = 0
        for a in targeted:
            d = decisions.get(a.agent_id)
            if d is not None and getattr(d, "action_mode", ""):
                decided += 1
                a.last_decision_cycle = cycle
                if len(log) < 50:
                    log.append({"name": a.profile_name or a.agent_id,
                                "mode": a.action_mode, "reason": a.decision_reason})
        self._decision_log = log
        self._decision_health = {
            "triggered": len(targeted), "decided": decided,
            "fallback": len(targeted) - decided, "source": self.last_decision_source,
        }

    def _triggered_agents(self, cycle: int, agents: list[VehicleAgent]) -> list[VehicleAgent]:
        """Return the agents whose congestion signal just turned on and whose cooldown has expired."""
        sc = config.SCALING_CONFIG
        cool = max(1, round(sc.cooldown_minutes / max(1, self.cfg.step_minutes)))  # minutes to steps
        thr = self.cfg.crowded_road_threshold
        out: list[VehicleAgent] = []
        for a in agents:
            if a.waiting_for_origin:
                continue
            if a.route_status in (RouteStatus.ARRIVED, RouteStatus.ERROR):
                a._prev_congestion_signal = False
                continue
            # Congestion on the current link or on the path ahead.
            signal = (a.congestion_proxy >= thr) or (a.road_ahead not in ("", agent_mod.AHEAD_CLEAR))
            if signal and not a._prev_congestion_signal and cycle >= a._decision_cooldown_until:
                out.append(a)
                a._decision_cooldown_until = cycle + cool
            a._prev_congestion_signal = signal
        return out

    def _budget_batch_size(self, agents: list[VehicleAgent], hard_cap: int) -> int:
        """Derive the batch size that keeps a decision prompt within max_model_len ([llm_budget]).

        Available tokens are max_model_len minus the output reserve, prompt overhead and RAG context
        cap. Tokens per agent are estimated from persona and status JSON length (up to 5 sampled
        agents) over chars_per_token. Returns between 1 and hard_cap.
        """
        b = config.LLM_BUDGET
        if not agents:
            return hard_cap
        max_len = config.effective_max_model_len()  # the model selected at runtime may override it
        from llm_server import rag_store
        avail = (max_len - b.reserve_output_tokens - b.prompt_overhead_tokens
                 - rag_store.max_context_chars() / b.chars_per_token)
        if avail <= 0:
            return 1
        import json as _json
        from ..decisions import profile_pool
        pool = profile_pool.load_pool()
        persona_chars = (sum(len(_json.dumps(p, ensure_ascii=False)) for p in pool) / len(pool)) if pool else 320.0
        sample = agents[: min(len(agents), 5)]
        status_chars = sum(len(_json.dumps(a.build_api_payload(), ensure_ascii=False)) for a in sample) / len(sample)
        per_agent_tok = max(1.0, (persona_chars + status_chars) / b.chars_per_token)
        fit = int(avail // per_agent_tok)
        return max(1, min(hard_cap, fit))

    def _llm_decide_batched(self, agents: list[VehicleAgent], env: dict[str, Any],
                            cycle: int, batch_size: int | None = None
                            ) -> tuple[dict[str, Any], list[dict]]:
        """Query the LLM in parallel batches; return the merged decisions and RAG provenance.

        batch_size defaults to the token-budget estimate. Each batch returns its provenance and the
        calling thread merges it, which keeps this thread-safe.
        """
        sc = config.SCALING_CONFIG
        bsize = batch_size or self._budget_batch_size(agents, sc.batch_size)
        batches = _split_batches(agents, bsize)
        if len(batches) > math.ceil(len(agents) / bsize):
            logger.info("step %d · 同名 agent 分開送：%d 批（原 %d 批）",
                        cycle, len(batches), math.ceil(len(agents) / bsize))
        merged: dict[str, Any] = {}
        prov_all: list[dict] = []
        if len(batches) <= 1:
            if batches:
                d, p = self._llm.decide_step_traced(batches[0], env, cycle)
                merged.update(d)
                prov_all.extend(p)
            return merged, prov_all
        # Watchdog thread: log aggregate progress periodically while batches run.
        import threading
        from concurrent.futures import ThreadPoolExecutor, as_completed
        total = len(batches)
        done = 0
        t_start = time.perf_counter()
        stop = threading.Event()

        def _watch(interval: float = 30.0) -> None:
            while not stop.wait(interval):
                logger.info("step %d · LLM 進行中… 完成 %d/%d 批、已 %.0fs",
                            cycle, done, total, time.perf_counter() - t_start)

        watcher = threading.Thread(target=_watch, daemon=True)
        watcher.start()
        try:
            with ThreadPoolExecutor(max_workers=min(sc.concurrency, total)) as ex:
                futures = [ex.submit(self._llm.decide_step_traced, b, env, cycle) for b in batches]
                for f in as_completed(futures):
                    try:
                        d, p = f.result()
                        merged.update(d)
                        prov_all.extend(p)
                    except Exception as e:  # noqa: BLE001  a failed batch keeps its agents' current modes
                        logger.warning("批次決策失敗：%s", e)
                    done += 1
        finally:
            stop.set()
            watcher.join(timeout=1)
        return merged, prov_all

    # Speed and movement (legacy engine only)

    def _perceive_speed(self, agent: VehicleAgent) -> None:
        """Set the speed from the desired speed, the road's limit and congestion."""
        if agent.route_status in (RouteStatus.ARRIVED, RouteStatus.ERROR):
            agent.speed_kmh = 0.0
            return
        base = agent.desired_speed
        road = self._current_road(agent)
        if road is not None:
            limit = road.speed_limit_for(agent.vehicle_type)
            if limit > 0.0 and base > limit:
                base = limit
            elif limit <= 0.0 and base > self.cfg.missing_road_speed_cap_kmh:
                base = self.cfg.missing_road_speed_cap_kmh
        agent.is_crowded = agent.congestion_proxy >= self.cfg.crowded_road_threshold
        agent.speed_kmh = base * (self.cfg.crowded_speed_factor if agent.is_crowded else 1.0)

    def _move_agent(self, agent: VehicleAgent) -> None:
        """Move the agent along its path for one step, rerouting first if it is crowded."""
        assert self.network is not None
        if agent.route_status in (RouteStatus.ARRIVED, RouteStatus.ERROR):
            agent.distance_moved_last_step = 0.0
            agent.selected_action = "arrived" if agent.route_status == RouteStatus.ARRIVED else "error"
            return
        agent.waiting_at_signal = False  # set again by _advance_along_path at a red light

        # Per-vehicle reroute, only without route trees (otherwise _reroute_via_trees did it). Modes
        # that tolerate congestion have recompute_on_crowded=False.
        if (not config.SCALING_CONFIG.route_trees and agent.is_crowded and agent.recompute_on_crowded
                and agent.current_node and agent.destination_node):
            _prof = self._profiler
            _t0 = time.perf_counter() if _prof.enabled else 0.0
            new_path = self._route(agent.current_node, agent.destination_node, agent.routing_strategy())
            if _prof.enabled:
                _prof.add("reroute", time.perf_counter() - _t0)
                _prof.count("reroute_n")
            if len(new_path) > 1:
                agent.current_path = new_path
                agent.path_index = 0
                agent.edge_progress = 0.0
                agent.selected_action = "goto_destination_recompute_path"
            else:
                agent.selected_action = "goto_destination"
        else:
            agent.selected_action = "goto_destination"

        before = (agent.x, agent.y)
        remaining = agent.speed_kmh * (self.cfg.step_minutes / 60.0) * 1000.0  # metres
        self._advance_along_path(agent, remaining)
        agent.distance_moved_last_step = math.hypot(agent.x - before[0], agent.y - before[1])

        # Arrived when the path is finished or the agent's own destination is within the threshold.
        dx, dy = self._dest_xy(agent)
        dist = math.hypot(agent.x - dx, agent.y - dy)
        path_done = agent.path_index >= len(agent.current_path) - 1
        if path_done or dist < self.cfg.arrival_distance_threshold_m:
            agent.route_status = RouteStatus.ARRIVED
            agent.selected_action = "arrived"
        else:
            agent.route_status = RouteStatus.MOVING

    def _advance_along_path(self, agent: VehicleAgent, distance_m: float) -> None:
        """Advance distance_m metres along the path, interpolating the position on the last link."""
        assert self.network is not None
        path = agent.current_path
        remaining = distance_m
        while remaining > 0 and agent.path_index < len(path) - 1:
            # Signals are checked at a node, before entering the next link. The approach direction
            # (previous node to this node) selects the phase; on red the agent stops for the rest of
            # the step.
            if agent.edge_progress == 0.0 and agent.path_index > 0:
                node = path[agent.path_index]
                if self.signals.is_signalized(node):
                    bearing = self._bearing(path[agent.path_index - 1], node)
                    if not self.signals.is_green(node, bearing, self._elapsed_seconds):
                        agent.waiting_at_signal = True
                        agent.selected_action = "wait_at_signal"
                        break
            u = path[agent.path_index]
            v = path[agent.path_index + 1]
            road = self.network.road_between(u, v)
            if road is not None:
                # Record every link travelled, so counts stay complete when a step spans several.
                self._step_entered_edges.setdefault(agent.agent_id, []).append(road.road_id)
            edge_len = max(road.length if road else 1.0, 1.0)
            left_in_edge = edge_len - agent.edge_progress  # metres left on this link
            if left_in_edge <= remaining:
                remaining -= left_in_edge
                agent.path_index += 1
                agent.edge_progress = 0.0
                agent.current_node = v
                if agent.role == "event":
                    agent.visited_nodes.append(v)  # whole trip, including reroutes and egress
                agent.x, agent.y = self.network.node_xy(v)
            else:
                agent.edge_progress += remaining
                frac = agent.edge_progress / edge_len
                ux, uy = self.network.node_xy(u)
                vx, vy = self.network.node_xy(v)
                agent.x = ux + (vx - ux) * frac
                agent.y = uy + (vy - uy) * frac
                remaining = 0.0

    def _bearing(self, u: str, v: str) -> float:
        """Return the angle of u->v in degrees [0, 360), counterclockwise from the +x axis (east)."""
        ux, uy = self.network.node_xy(u)
        vx, vy = self.network.node_xy(v)
        return math.degrees(math.atan2(vy - uy, vx - ux)) % 360.0

    def _recompute_flows(self) -> None:
        """Count moving agents per link and update link flow and congestion (legacy engine only)."""
        assert self.network is not None
        self.network.reset_flows()
        counts: dict[tuple[str, str], int] = {}
        for agent in self.agents:
            if agent.route_status != RouteStatus.MOVING:
                continue
            if agent.path_index < len(agent.current_path) - 1:
                u = agent.current_path[agent.path_index]
                v = agent.current_path[agent.path_index + 1]
                counts[(u, v)] = counts.get((u, v), 0) + 1
        for (u, v), flow in counts.items():
            road = self.network.road_between(u, v)
            if road is not None:
                road.update_flow(flow, 10.0, 2.0)  # capacity fallback, weight multiplier
                # Keep each link's peak congestion over the run for the bottleneck ranking.
                rec = self._road_peak.get(road.road_id)
                if rec is None or road.congestion_proxy > rec["peak_proxy"]:
                    self._road_peak[road.road_id] = {
                        "road_id": road.road_id,
                        "name": road.road_name or road.road_id,
                        "peak_proxy": round(road.congestion_proxy, 4),
                        "peak_flow": int(road.current_flow),
                        "capacity": round(road.capacity, 1),
                    }

    # Perception

    def _current_road(self, agent: VehicleAgent):
        if self.network is None:
            return None
        if agent.path_index < len(agent.current_path) - 1:
            return self.network.road_between(
                agent.current_path[agent.path_index], agent.current_path[agent.path_index + 1]
            )
        return None

    def _refresh_agent_perception(self, agent: VehicleAgent, pre_move: bool) -> None:
        """Refresh the agent's road, district, congestion, nearby count, distance and labels."""
        assert self.network is not None
        road = self._current_road(agent)
        agent.current_road_id = road.road_id if road else ""
        agent.current_road_name = road.road_name if road else ""
        agent.current_road_class = agent_mod.clean_highway(road.highway) if road else ""
        agent.congestion_proxy = road.congestion_proxy if road else 0.0
        agent.current_town = self._current_town(agent)
        dx, dy = self._dest_xy(agent)
        agent.distance_to_destination = math.hypot(agent.x - dx, agent.y - dy)
        agent.nearby_agent_count = self._count_nearby(agent)
        self._refresh_env_labels(agent, road)

    def _refresh_env_labels(self, agent: VehicleAgent, road) -> None:
        """Set the qualitative labels sent to the LLM: traffic_here, speed_status, road_ahead."""
        mem = config.MEMORY_CONFIG
        pc = config.PERCEPTION_CONTEXT
        crowded = agent.congestion_proxy >= self.cfg.crowded_road_threshold
        agent.traffic_here = agent_mod._traffic_feel(agent.congestion_proxy, crowded, mem)
        if agent.route_status == RouteStatus.ARRIVED:
            agent.speed_status = agent_mod.SPEED_ARRIVED
        else:
            limit = road.speed_limit_for(agent.vehicle_type) if road else agent.desired_speed
            agent.speed_status = agent_mod.speed_status_label(agent.speed_kmh, limit, pc)
        agent.road_ahead = self._road_ahead(agent, mem.feel_congested_proxy, pc.lookahead_distance_m)

    def _road_ahead(self, agent: VehicleAgent, congested_proxy: float, lookahead_m: float) -> str:
        """Describe the first congested link within lookahead_m along the path.

        The current link is excluded because traffic_here covers it. Returns AHEAD_CLEAR if there is
        none and "" once the agent has arrived or failed.
        """
        if agent.route_status in (RouteStatus.ARRIVED, RouteStatus.ERROR):
            return ""
        path = agent.current_path
        i = agent.path_index
        if not path or i >= len(path) - 1:
            return agent_mod.AHEAD_CLEAR
        # Start with the distance left on the current link.
        cur = self.network.road_between(path[i], path[i + 1]) if self.network else None
        acc = max((cur.length if cur else 0.0) - agent.edge_progress, 0.0)
        for k in range(i + 1, len(path) - 1):
            seg = self.network.road_between(path[k], path[k + 1])
            if seg is None:
                continue
            if seg.congestion_proxy >= congested_proxy:
                return agent_mod.road_ahead_label(acc, seg.road_name)
            acc += seg.length
            if acc >= lookahead_m:
                break
        return agent_mod.AHEAD_CLEAR

    def _build_nearby_grid(self) -> None:
        """Count en-route vehicles per grid cell of side perception_radius_m, for O(1) lookups."""
        cell = max(1.0, self.cfg.perception_radius_m)
        grid: dict[tuple[int, int], int] = {}
        for a in self.agents:
            if a.route_status == RouteStatus.ARRIVED or a.waiting_for_origin:
                continue
            key = (int(a.x // cell), int(a.y // cell))
            grid[key] = grid.get(key, 0) + 1
        self._nearby_grid = grid
        self._nearby_cell = cell

    def _count_nearby(self, agent: VehicleAgent) -> int:
        """Count the vehicles near the agent.

        nearby_mode "grid" sums the agent's cell and its 8 neighbours, an O(1) approximation of the
        radius. "exact" compares every pair, O(n^2) per step.
        """
        if self.cfg.nearby_mode == "exact":
            r2 = agent.perception_radius ** 2
            count = 0
            for other in self.agents:
                if other is agent or other.route_status == RouteStatus.ARRIVED or other.waiting_for_origin:
                    continue
                if (other.x - agent.x) ** 2 + (other.y - agent.y) ** 2 <= r2:
                    count += 1
            return count
        grid = self._nearby_grid
        if not grid:
            return 0  # no grid yet during initial placement
        cell = self._nearby_cell
        cx, cy = int(agent.x // cell), int(agent.y // cell)
        total = sum(grid.get((cx + dx, cy + dy), 0) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
        if agent.route_status != RouteStatus.ARRIVED:
            total -= 1  # exclude the agent itself
        return max(0, total)

    def _current_town(self, agent: VehicleAgent) -> str:
        """Return the district the agent is in.

        town_mode "node" looks up the district of current_node and falls back to the exact test if
        the node has none. "exact" tests the position against every district polygon.
        """
        if self.cfg.town_mode == "node":
            t = self._node_town.get(agent.current_node)
            if t:
                return t
        return self._town_of_point(agent.x, agent.y)

    def _town_of_point(self, x: float, y: float) -> str:
        from shapely.geometry import Point
        pt = Point(x, y)
        for town in self.towns:
            if town.contains_point(pt):
                return town.town_name
        # Outside every district: use the nearest centroid.
        best = ""
        best_d = float("inf")
        for town in self.towns:
            if town.centroid_metric is None:
                continue
            d = (town.centroid_metric.x - x) ** 2 + (town.centroid_metric.y - y) ** 2
            if d < best_d:
                best_d, best = d, town.town_name
        return best

    def _town_by_name(self, name: str):
        for town in self.towns:
            if town.town_name == name:
                return town
        return None

    # Summaries and snapshots

    def _environment_summary(self, cycle: int) -> dict[str, Any]:
        assert self.network is not None
        env = metrics.overall_environment(self.network.all_roads(), self.cfg, len(self.agents))
        env["destination_town"] = self._dest_town
        env["cycle"] = cycle
        env["elapsed_minutes"] = cycle * self.cfg.step_minutes
        # Tell the LLM where congestion is and whether it is getting worse.
        env["congestion_trend"] = self._congestion_trend(env["average_congestion_proxy"])
        env["congestion_hotspots"] = self._congestion_hotspots()
        return env

    def _congestion_trend(self, current_avg: float) -> str:
        """Compare city-wide mean congestion with the previous step: improving, steady or worsening."""
        prev = self._prev_avg_congestion
        if prev is None:
            return "steady"
        delta = current_avg - prev
        if delta > 0.02:
            return "worsening"
        if delta < -0.02:
            return "improving"
        return "steady"

    def _congestion_hotspots(self) -> list[dict[str, Any]]:
        """Return the top-K districts by number of crowded links.

        Aggregates over agents rather than links, O(agents): links without agents are never
        congested.
        """
        from collections import defaultdict
        thr = self.cfg.crowded_road_threshold
        crowded_roads: dict[str, set] = defaultdict(set)
        cong_by_town: dict[str, list] = defaultdict(list)
        for a in self.agents:
            if not a.current_town or a.route_status == RouteStatus.ARRIVED:
                continue
            cong_by_town[a.current_town].append(a.congestion_proxy)
            if a.congestion_proxy >= thr and a.current_road_id:
                crowded_roads[a.current_town].add(a.current_road_id)
        mem = config.MEMORY_CONFIG
        rows: list[dict[str, Any]] = []
        for town, congs in cong_by_town.items():
            crowded = len(crowded_roads.get(town, ()))
            if crowded == 0:
                continue
            avg = sum(congs) / len(congs)
            rows.append({
                "town": town,
                "level": agent_mod._traffic_feel(avg, False, mem),
                "crowded_roads": crowded,
            })
        rows.sort(key=lambda r: r["crowded_roads"], reverse=True)
        return rows[:config.PERCEPTION_CONTEXT.hotspots_top_k]

    def _visible_agents(self) -> list[VehicleAgent]:
        """Return the vehicles to send to the frontend this step.

        - Up to [ui].render_individual_max vehicles: all of them, at any zoom.
        - Above that, with no viewport yet or zoom < agent_min_zoom: none, the map shows road
          congestion only.
        - Above that and zoomed in: those inside the viewport.
        """
        ui = config.UI_CONFIG
        active = [a for a in self.agents if not a.waiting_for_origin]
        if len(self.agents) <= ui.render_individual_max:
            return active
        v = self._view
        if v is None or v.get("zoom", 0.0) < ui.agent_min_zoom:
            return []
        return [a for a in active
                if v["minx"] <= a.x <= v["maxx"] and v["miny"] <= a.y <= v["maxy"]]

    def _snapshot(self, cycle: int, env: dict[str, Any],
                  mode_dist: dict[str, int], status_dist: dict[str, int]) -> SimulationState:
        assert self.network is not None
        queue_disp = self._queue_layout_positions()  # display only
        agents_snap = []
        for a in self._visible_agents():
            qd = queue_disp.get(a.agent_id)
            lat, lng = qd if qd else self._xy_to_latlng(a.x, a.y)
            agents_snap.append(AgentSnapshot(
                agent_id=a.agent_id, profile_name=a.profile_name, lat=lat, lng=lng,
                route_status=str(a.route_status), action_mode=a.action_mode,
                vehicle_type=a.vehicle_type, speed_kmh=round(a.speed_kmh, 2),
                congestion_proxy=round(a.congestion_proxy, 4),
                distance_to_destination=round(a.distance_to_destination, 1),
                nearby_agent_count=a.nearby_agent_count,
                origin_town=a.origin_town, destination_town=a.destination_town,
                current_town=a.current_town, current_road_id=a.current_road_id,
                waiting_at_signal=a.waiting_at_signal,
                selected_action=a.selected_action,
                trip_summary=a.memory.get("summary", ""),
                decision_reason=a.decision_reason,
                role=a.role,
                phase=a.phase,
                last_decision_cycle=a.last_decision_cycle,
            ))
        # Send only roads with traffic to bound the payload. Coordinates are included because the
        # frontend basemap layer holds major roads only.
        roads_snap = []
        for r in self.network.all_roads():
            if r.current_flow <= 0:
                continue
            coords = []
            if r.geometry_wgs84 is not None:
                coords = [[round(x, 6), round(y, 6)] for x, y in r.geometry_wgs84.coords]
            roads_snap.append(RoadSnapshot(
                road_id=r.road_id, flow=r.current_flow, capacity=r.capacity,
                congestion_proxy=round(r.congestion_proxy, 4),
                color=congestion_color(r.congestion_proxy), coords=coords))
        return SimulationState(
            cycle=cycle, elapsed_minutes=env["elapsed_minutes"], max_steps=self.scheduler.max_steps,
            running=self.running, finished=self.scheduler.finished,
            decision_source=self.last_decision_source,
            agents=agents_snap, roads=roads_snap,
            metrics={
                "active_road_count": env["active_road_count"],
                "crowded_road_count": env["crowded_road_count"],
                "average_congestion_proxy": env["average_congestion_proxy"],
                "ambient_count": self._ambient_count,
                "event_count": len(self.agents) - self._ambient_count,
                "arrived_event": sum(1 for a in self.agents if a.role == "event" and a.arrival_cycle is not None),
                "returned_home": sum(1 for a in self.agents if a.role == "event" and a.phase == "home"),
                "egress_declared": self._egress_declared_cycle is not None,
                "egress_declarable": self.egress_declarable(),  # enables the egress button
                "history": self.recorder.history,
            },
            mode_distribution=mode_dist, status_distribution=status_dist,
            decisions=self._decision_log, decision_health=self._decision_health,
            rag_provenance=self._rag_provenance,
        )

    def _xy_to_latlng(self, x: float, y: float) -> tuple[float, float]:
        # Nearest-node approximation, avoids one projection per vehicle.
        node = self.network.nearest_node(x, y) if self.network else None
        if node is None:
            return (0.0, 0.0)
        return self.network.node_latlng(node)

    def _metric_to_latlng(self, x: float, y: float) -> tuple[float, float]:
        """Project EPSG:3826 metres to (lat, lng); exact, unlike the nearest-node _xy_to_latlng."""
        from pyproj import Transformer
        if self._to_wgs is None:
            self._to_wgs = Transformer.from_crs(config.CRS_METRIC, config.CRS_WGS84, always_xy=True)
        lng, lat = self._to_wgs.transform(x, y)
        return (lat, lng)

    def _queue_layout_positions(self) -> dict[str, tuple[float, float]]:
        """Return display positions that spread vehicles stacked on a node into a queue.

        Only vehicles stopped at a node are spread, in agent_id order, along their approach link
        from the stop line and never past the upstream node. It changes snapshot coordinates only,
        not agent.x/y or the physics, and the queue length is illustrative, not spillback. Toggle
        with [ui].queue_render.
        """
        if not config.UI_CONFIG.queue_render or self.network is None:
            return {}
        SPACING = 7.0  # jam spacing in metres
        groups: dict[tuple[str, str], list[VehicleAgent]] = {}
        for a in self.agents:
            # Not departed, or partway along a link where positions do not overlap.
            if a.waiting_for_origin or a.edge_progress > 0.0:
                continue
            path = a.current_path
            i = a.path_index
            if not path or i <= 0 or i >= len(path):  # no upstream node
                continue
            groups.setdefault((path[i - 1], path[i]), []).append(a)
        out: dict[str, tuple[float, float]] = {}
        for (u, v), members in groups.items():
            members.sort(key=lambda ag: ag.agent_id)
            vx, vy = self.network.node_xy(v)
            ux, uy = self.network.node_xy(u)
            dx, dy = ux - vx, uy - vy  # from the stop line (v) upstream (u)
            length = math.hypot(dx, dy)
            if length <= 1e-6:
                continue
            nx, ny = dx / length, dy / length
            for k, ag in enumerate(members):
                back = min(k * SPACING, max(0.0, length - 1.0))  # stay short of the upstream node
                out[ag.agent_id] = self._metric_to_latlng(vx + nx * back, vy + ny * back)
        return out

    # Control

    def pause(self) -> None:
        self.running = False

    def resume(self) -> None:
        self.running = True

    def set_view(self, zoom: float, bounds: dict) -> None:
        """Store the frontend viewport as a metric box; bounds holds lat/lng under s, w, n, e."""
        try:
            from pyproj import Transformer
            if self._to_metric is None:
                self._to_metric = Transformer.from_crs(config.CRS_WGS84, config.CRS_METRIC, always_xy=True)
            x1, y1 = self._to_metric.transform(float(bounds["w"]), float(bounds["s"]))
            x2, y2 = self._to_metric.transform(float(bounds["e"]), float(bounds["n"]))
            self._view = {"zoom": float(zoom),
                          "minx": min(x1, x2), "maxx": max(x1, x2),
                          "miny": min(y1, y2), "maxy": max(y1, y2)}
        except Exception as e:  # noqa: BLE001
            logger.warning("set_view 失敗：%s", e)

    def reset(self) -> None:
        """Re-initialize; the same seed gives the same initial state."""
        self.running = False
        self.rng = make_rng(self.cfg.seed)
        self._mock = MockDecisionPolicy(self.cfg, self.rng)
        self.recorder.reset()
        self.agents = []
        self._prev_avg_congestion = None
        self.is_initialized = False
        self.initialize()

    def run_to_completion(self) -> list[SimulationState]:
        """Run synchronously to the end and return every snapshot (tests and CLI)."""
        states = []
        while not self.scheduler.finished:
            states.append(self.step())
        return states

    # Detectors

    def set_detectors(self, specs: list[dict[str, Any]] | None) -> None:
        """Store detector points [{lat, lng}, ...]; the next initialize() snaps them to links."""
        self._detector_specs = list(specs or [])

    def _build_edge_index(self) -> None:
        """Build the array of link endpoints (ax, ay, bx, by in metres) used for detector snapping."""
        import numpy as np
        assert self.network is not None
        ids: list[str] = []
        uv: list[tuple[str, str]] = []
        rows: list[tuple[float, float, float, float]] = []
        for (u, v), road in self.network.roads.items():
            ax, ay = self.network.node_xy(u)
            bx, by = self.network.node_xy(v)
            ids.append(road.road_id)
            uv.append((u, v))
            rows.append((ax, ay, bx, by))
        self._edge_ids = ids
        self._edge_uv = uv
        self._edge_xy = np.array(rows, dtype=float) if rows else np.zeros((0, 4))

    def _snap_to_road(self, x: float, y: float):
        """Return the nearest link as (road_id, (u, v), dist_m, snapped (x, y)), or None if no links."""
        import numpy as np
        if self._edge_xy is None or len(self._edge_xy) == 0:
            return None
        ax, ay = self._edge_xy[:, 0], self._edge_xy[:, 1]
        bx, by = self._edge_xy[:, 2], self._edge_xy[:, 3]
        dx, dy = bx - ax, by - ay
        seg2 = dx * dx + dy * dy
        seg2_safe = np.where(seg2 > 0, seg2, 1.0)
        t = np.clip(((x - ax) * dx + (y - ay) * dy) / seg2_safe, 0.0, 1.0)
        t = np.where(seg2 > 0, t, 0.0)  # zero-length link: project onto endpoint a
        px, py = ax + t * dx, ay + t * dy
        d = np.hypot(x - px, y - py)
        i = int(np.argmin(d))
        return self._edge_ids[i], self._edge_uv[i], float(d[i]), (float(px[i]), float(py[i]))

    def _register_detectors(self) -> None:
        """Snap the requested points to links and register them with zeroed counts.

        Points farther than _DETECTOR_SNAP_M from every road are skipped.
        """
        from pyproj import Transformer
        self._detectors = []
        self._detector_series = {}
        self._detector_series_event = {}
        if not self._detector_specs or self.network is None:
            return
        to_m = Transformer.from_crs(config.CRS_WGS84, config.CRS_METRIC, always_xy=True)
        to_wgs = Transformer.from_crs(config.CRS_METRIC, config.CRS_WGS84, always_xy=True)
        for i, spec in enumerate(self._detector_specs):
            try:
                lat, lng = float(spec["lat"]), float(spec["lng"])
            except (KeyError, TypeError, ValueError):
                continue
            x, y = to_m.transform(lng, lat)
            snapped = self._snap_to_road(x, y)
            if snapped is None:
                continue
            rid, (u, v), dist, (px, py) = snapped
            if dist > _DETECTOR_SNAP_M:
                logger.info("監測器 #%d 附近無道路（最近 %.0fm），略過", i + 1, dist)
                continue
            road = self.network.road_between(u, v)
            plng, plat = to_wgs.transform(px, py)
            self._detectors.append({
                "id": f"D{len(self._detectors) + 1}",
                "ext_id": spec.get("ext_id"),  # real camera UUID (device_group_id)
                "ext_name": spec.get("ext_name"),  # name of the real camera
                "label": (road.road_name if road and road.road_name else rid),
                "lat": round(plat, 6), "lng": round(plng, 6),
                "dir_a": rid, "dir_b": f"{v}_{u}",
                "a": {"ce": 0, "ca": 0, "me": 0, "ma": 0},
                "b": {"ce": 0, "ca": 0, "me": 0, "ma": 0},
            })
        for d in self._detectors:
            self._detector_series[d["id"]] = []
            self._detector_series_event[d["id"]] = []
        if self._detectors:
            logger.info("已註冊 %d 個車流監測器", len(self._detectors))

    @staticmethod
    def _vehicle_leaf(agent: VehicleAgent) -> str:
        """Return the count key: c/m (car/motorcycle) followed by e/a (event/background)."""
        return ("m" if agent.vehicle_type == "motorcycle" else "c") + ("a" if agent.role == "ambient" else "e")

    def _update_detectors(self, cycle: int) -> None:
        """Count the links each vehicle travelled this step, for the network volumes and the detectors.

        Passive and deterministic. Replaying _step_entered_edges includes links crossed mid-step,
        and _agent_prev_road avoids recounting a vehicle that stays on one link, so counts do not
        depend on step_minutes. The directed road_id gives the direction (dir_a is u->v, dir_b is
        v->u); detectors sharing a link each count.
        """
        step_counts = {d["id"]: 0 for d in self._detectors}  # all vehicles
        step_event = {d["id"]: 0 for d in self._detectors}  # event vehicles
        det_a: dict[str, list[dict[str, Any]]] = {}
        det_b: dict[str, list[dict[str, Any]]] = {}
        for d in self._detectors:
            det_a.setdefault(d["dir_a"], []).append(d)
            det_b.setdefault(d["dir_b"], []).append(d)
        for agent in self.agents:
            if agent.waiting_for_origin:
                continue
            edges = self._step_entered_edges.get(agent.agent_id)
            if not edges:
                continue
            leaf = self._vehicle_leaf(agent)
            is_event = leaf.endswith("e")
            prev = self._agent_prev_road.get(agent.agent_id)
            for rid in edges:
                if rid == prev:  # still on the same link, possibly since the previous step
                    continue
                prev = rid
                rv = self._road_volume.get(rid)
                if rv is None:
                    rv = {"ce": 0, "ca": 0, "me": 0, "ma": 0}
                    self._road_volume[rid] = rv
                rv[leaf] += 1
                for d in det_a.get(rid, ()):
                    d["a"][leaf] += 1
                    step_counts[d["id"]] += 1
                    if is_event:
                        step_event[d["id"]] += 1
                for d in det_b.get(rid, ()):
                    d["b"][leaf] += 1
                    step_counts[d["id"]] += 1
                    if is_event:
                        step_event[d["id"]] += 1
            self._agent_prev_road[agent.agent_id] = prev
        for d in self._detectors:
            self._detector_series[d["id"]].append(step_counts[d["id"]])
            self._detector_series_event[d["id"]].append(step_event[d["id"]])

    @staticmethod
    def _expand_counts(c: dict[str, int]) -> dict[str, int]:
        """Expand the four base counts into subtotals by vehicle type and role, plus the total."""
        ce, ca, me, ma = c["ce"], c["ca"], c["me"], c["ma"]
        return {"car_event": ce, "car_ambient": ca, "moto_event": me, "moto_ambient": ma,
                "car": ce + ca, "moto": me + ma, "event": ce + me, "ambient": ca + ma,
                "total": ce + ca + me + ma}

    def _detector_payload(self, d: dict[str, Any]) -> dict[str, Any]:
        both = {k: d["a"][k] + d["b"][k] for k in ("ce", "ca", "me", "ma")}
        return {"id": d["id"], "label": d["label"], "lat": d["lat"], "lng": d["lng"],
                "dir_a": self._expand_counts(d["a"]),
                "dir_b": self._expand_counts(d["b"]),
                "both": self._expand_counts(both),
                "series": list(self._detector_series.get(d["id"], []))}

    def detectors_payload(self) -> list[dict[str, Any]]:
        """Return the registered detectors' positions for the frontend markers."""
        return [{"id": d["id"], "ext_id": d.get("ext_id"), "ext_name": d.get("ext_name"),
                 "label": d["label"], "lat": d["lat"], "lng": d["lng"]}
                for d in self._detectors]

    def snap_point(self, lat: float, lng: float) -> dict[str, Any]:
        """Snap a point while the user places a detector; ok is False if no road is close enough."""
        from pyproj import Transformer
        if self.network is None:
            return {"ok": False}
        to_m = Transformer.from_crs(config.CRS_WGS84, config.CRS_METRIC, always_xy=True)
        to_wgs = Transformer.from_crs(config.CRS_METRIC, config.CRS_WGS84, always_xy=True)
        x, y = to_m.transform(float(lng), float(lat))
        snapped = self._snap_to_road(x, y)
        if snapped is None:
            return {"ok": False}
        rid, (u, v), dist, (px, py) = snapped
        if dist > _DETECTOR_SNAP_M:
            return {"ok": False, "dist": round(dist, 1)}
        road = self.network.road_between(u, v)
        plng, plat = to_wgs.transform(px, py)
        return {"ok": True, "lat": round(plat, 6), "lng": round(plng, 6),
                "label": (road.road_name if road and road.road_name else rid), "dist": round(dist, 1)}

    # GIS layer export

    def gis_road_records(self) -> list[dict[str, Any]]:
        """Return one record per undirected link: WGS84 geometry, LOS, flow and congestion.

        Peaks are the higher of the two directions, volumes the sum; both include background
        vehicles. Links without traffic are included (peak 0, LOS A). Field names stay within the
        10-character DBF limit.
        """
        from shapely.geometry import LineString
        assert self.network is not None
        recs: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for (u, v), road in self.network.roads.items():
            key = tuple(sorted((u, v)))
            if key in seen:
                continue
            seen.add(key)
            rid_a, rid_b = f"{u}_{v}", f"{v}_{u}"
            pa, pb = self._road_peak.get(rid_a, {}), self._road_peak.get(rid_b, {})
            peak = max(pa.get("peak_proxy", 0.0), pb.get("peak_proxy", 0.0))
            pflow = max(pa.get("peak_flow", 0), pb.get("peak_flow", 0))
            va, vb = self._road_volume.get(rid_a, {}), self._road_volume.get(rid_b, {})
            ce = va.get("ce", 0) + vb.get("ce", 0)
            ca = va.get("ca", 0) + vb.get("ca", 0)
            me = va.get("me", 0) + vb.get("me", 0)
            ma = va.get("ma", 0) + vb.get("ma", 0)
            cap = road.capacity
            geom = road.geometry_wgs84
            if geom is None:
                latu, lngu = self.network.node_latlng(u)
                latv, lngv = self.network.node_latlng(v)
                geom = LineString([(lngu, latu), (lngv, latv)])
            recs.append({
                "geometry": geom,
                "road_id": road.road_id, "name": road.road_name, "highway": road.highway,
                "lanes": float(road.lanes), "capacity": round(cap, 1),
                "peak_prox": round(peak, 3),
                "peak_vc": round(pflow / cap, 3) if cap else 0.0,
                "peak_flow": int(pflow), "peak_los": self._los_grade(peak),
                "tot_vol": ce + ca + me + ma, "car_vol": ce + ca, "moto_vol": me + ma,
                "evt_vol": ce + me, "amb_vol": ca + ma,
            })
        return recs

    def gis_detector_records(self) -> list[dict[str, Any]]:
        """Return one point record per detector with its passage counts (DBF-safe names)."""
        from shapely.geometry import Point
        recs: list[dict[str, Any]] = []
        for d in self._detectors:
            both = self._expand_counts({k: d["a"][k] + d["b"][k] for k in ("ce", "ca", "me", "ma")})
            recs.append({
                "geometry": Point(d["lng"], d["lat"]),
                "det_id": d["id"], "name": d["label"],
                "tot_vol": both["total"], "car_vol": both["car"], "moto_vol": both["moto"],
                "evt_vol": both["event"], "amb_vol": both["ambient"],
                "dir_a_vol": self._expand_counts(d["a"])["total"],
                "dir_b_vol": self._expand_counts(d["b"])["total"],
            })
        return recs

    def export_gis_layer(self, layer: str, out_dir) -> "Any":
        """Write a thematic layer as a zipped Shapefile and return the zip path."""
        from ..spatial import gis_export
        return gis_export.export_layer_zip(self, layer, out_dir)

    # Validation CSV export

    def _validation_run_params(self, case: str, n_bins: int, camera_count: int,
                               steps_per_bin: int) -> list[tuple[str, object]]:
        """Collect the run parameters written to <case>_run_params.csv."""
        from datetime import datetime
        dep = config.effective_departure()
        params: list[tuple[str, object]] = [
            ("export_time", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            ("case", case),
            ("scenario", scenarios.active().name),
            ("event_cars_nb_agents", self.cfg.nb_agents),
            ("ambient_count", config.effective_ambient_count()),
            ("seed", self.cfg.seed),
            ("step_minutes", self.cfg.step_minutes),
            ("max_steps", self.cfg.max_steps),
            ("cycles_run", self.scheduler.cycle),
            ("steps_per_5min_bin", steps_per_bin),
            ("time_bins_5min", n_bins),
            ("departure_profile", dep.profile),
            ("departure_window_minutes", dep.window_minutes),
            ("use_llm", self.cfg.use_llm),
            ("demand_beta", config.DEMAND_CONFIG.beta),
            ("demand_decay", config.DEMAND_CONFIG.decay),
            ("crowded_road_threshold", self.cfg.crowded_road_threshold),
            ("validation_cameras_exported", camera_count),
        ]
        try:  # LLM model, if available
            from llm_server import llm_config
            params.append(("llm_backend", "vllm"))
            getter = getattr(llm_config, "current_model", None)
            params.append(("llm_model", getter() if callable(getter) else ""))
        except Exception:  # noqa: BLE001
            pass
        return params

    def export_validation_csv(self, case: str, out_dir) -> "Any":
        """Export detector counts as a zip of CSVs for an external validation script (not in this repo).

        case ("weekend" or "weekday") sets the window start, 14:00 or 16:30, and the file names.
        Contents:

        - <case>_gameday.csv: passages per camera and 5-minute bin; doc_count is event vehicles,
          total_count all vehicles and background_count the difference.
        - <case>_nogameday.csv: same layout, all zeros, since the model has no event traffic without
          a game.
        - <case>_run_params.csv: parameters of this run.

        The first six columns must match the observed report in name and order. Only detectors with
        an ext_id (camera UUID) are exported, paired with the real cameras through device_group_id.
        """
        import csv as _csv
        import uuid as _uuid
        import zipfile
        from datetime import datetime, timedelta
        from pathlib import Path
        from tempfile import TemporaryDirectory

        if case not in ("weekend", "weekday"):
            raise ValueError("case 必須為 'weekend' 或 'weekday'")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Must match the time slots of the external script; the dates are the observed game days.
        window_start = (datetime(2026, 3, 29, 14, 0, 0) if case == "weekend"
                        else datetime(2026, 4, 22, 16, 30, 0))

        # Sum steps into 5-minute bins, at most 24 (2 hours).
        step_min = max(1, int(self.cfg.step_minutes))
        steps_per_bin = max(1, round(5 / step_min))
        n_steps = int(self.scheduler.cycle)
        n_bins = min(24, -(-n_steps // steps_per_bin)) if n_steps else 0

        def binned(series: list[int]) -> list[int]:
            return [int(sum(series[k * steps_per_bin:(k + 1) * steps_per_bin])) for k in range(n_bins)]

        cams = [d for d in self._detectors if d.get("ext_id")]
        # The external script reads doc_count (event vehicles only). Append new columns at the end.
        fields = ["camera_name", "device_group_id", "stream_id", "time_start",
                  "doc_count", "avg_speed", "total_count", "background_count"]

        def build_rows(zero: bool) -> list[dict[str, object]]:
            rows: list[dict[str, object]] = []
            for d in cams:
                ev = binned(self._detector_series_event.get(d["id"], []))
                tot = binned(self._detector_series.get(d["id"], []))
                for k in range(n_bins):
                    ts = window_start + timedelta(minutes=5 * k)
                    ev_k = 0 if zero else ev[k]
                    tot_k = 0 if zero else tot[k]
                    rows.append({
                        "camera_name": d.get("ext_name") or d.get("label", ""),
                        "device_group_id": d["ext_id"],
                        "stream_id": "",
                        "time_start": ts.strftime("%Y-%m-%d %H:%M:%S"),
                        "doc_count": ev_k,
                        "avg_speed": "",
                        "total_count": tot_k,
                        "background_count": max(0, tot_k - ev_k),
                    })
            return rows

        params = self._validation_run_params(case, n_bins, len(cams), steps_per_bin)
        token = _uuid.uuid4().hex[:8]
        zip_path = out_dir / f"validation_{case}_{token}.zip"

        def _write(tdp: Path, name: str, rows: list[dict], fnames: list[str]) -> None:
            with (tdp / name).open("w", encoding="utf-8-sig", newline="") as f:
                w = _csv.DictWriter(f, fieldnames=fnames)
                w.writeheader()
                w.writerows(rows)

        with TemporaryDirectory() as td:
            tdp = Path(td)
            _write(tdp, f"{case}_gameday.csv", build_rows(zero=False), fields)
            _write(tdp, f"{case}_nogameday.csv", build_rows(zero=True), fields)
            _write(tdp, f"{case}_run_params.csv",
                   [{"param": k, "value": v} for k, v in params], ["param", "value"])
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for p in sorted(tdp.glob("*.csv")):
                    zf.write(p, p.name)
        return zip_path

    # Frontend payloads

    def init_payload(self) -> dict[str, Any]:
        assert self.network is not None
        return {
            "type": "init",
            "towns_geojson": gis_loader.load_towns_geojson(),
            "roads_geojson": geojson.roads_to_geojson(self.network, only_major=True),
            "signals": self.signals.phase_payload(),
            "scenario": {
                "active": scenarios._ACTIVE_KEY,
                "name": scenarios.active().name,
                "list": scenarios.all_summaries(),
                "center": [scenarios.active().center_lat, scenarios.active().center_lng],
                "zoom": scenarios.active().zoom,
            },
            "stadium": {"lat": self._stadium_latlng[0], "lng": self._stadium_latlng[1]},
            "arrival_radius_m": float(self.cfg.arrival_radius_m),  # for drawing the arrival circle
            "detectors": self.detectors_payload(),
            "agent_profiles": self._load_agent_profiles(),
            "config": {
                "max_steps": self.cfg.max_steps,
                "step_minutes": self.cfg.step_minutes,
                "nb_agents": self.cfg.nb_agents,
                "decision_source": self.last_decision_source,
                "decision_cores": core_registry.summaries(),
                "current_core": "llm" if self.cfg.use_llm else "rule",
                "ambient": {
                    "enabled": config.AMBIENT_CONFIG.enabled,
                    "count": config.effective_ambient_count(),
                    "active": self._ambient_count,
                    "max": config.AMBIENT_CONFIG.max_count,
                },
                "departure": {
                    "profile": config.effective_departure().profile,
                    "window_minutes": config.effective_departure().window_minutes,
                },
                "egress": {
                    "profile": config.effective_egress().profile,
                    "window_minutes": config.effective_egress().window_minutes,
                    "destination": config.effective_egress().destination,
                    "carry_ingress_memory": config.effective_egress().carry_ingress_memory,
                },
                "ui": config.UI_CONFIG.to_payload(),
                "llm": self._llm_init_info(),
            },
        }

    def _route(self, origin: str, dest: str, strategy: dict) -> list[str]:
        """Compute a path that respects the active avoid zones."""
        return routing.find_path(self.network, origin, dest, strategy, seed=self.cfg.seed,
                                 avoid_circles=self._avoid_circles or None)

    # Interventions (avoid zones and demand surges only)

    def _surge_quota(self, count: int) -> int:
        """Return how many vehicles this request may add.

        A request adds 1 to 1000 vehicles; <= 0 means the cap for the whole run is reached.
        """
        used = sum(1 for a in self.agents if a.agent_id.startswith("surge_"))
        return min(max(1, min(int(count or 0), 1000)), MAX_SURGE_AGENTS - used)

    def apply_intervention(self, action: str, town: str = "", count: int = 0) -> str:
        """Apply one intervention and return a readable result."""
        if action == "avoid_area":
            t = self._town_by_name(town)
            if t is None or t.centroid_metric is None:
                return f"District \"{town}\" not found; not applied."
            self._avoid_circles.append((t.centroid_metric.x, t.centroid_metric.y, 2500.0))
            rerouted = 0
            for a in self.agents:
                if a.route_status == RouteStatus.MOVING and a.current_node and a.destination_node:
                    p = self._route(a.current_node, a.destination_node, a.routing_strategy())
                    if len(p) > 1:
                        a.current_path, a.path_index, a.edge_progress = p, 0, 0.0
                        rerouted += 1
            logger.info("介入：避開 %s，%d 台重算路徑", town, rerouted)
            return f"Now avoiding \"{town}\"; {rerouted} vehicles rerouted."
        if action == "demand_surge":
            n = self._surge_quota(count)
            if n <= 0:
                return f"Vehicle-add limit reached ({MAX_SURGE_AGENTS} per run); not applied."
            base = len(self.agents)
            new: list[VehicleAgent] = []
            for i in range(n):
                ag = VehicleAgent.from_config(f"surge_{base + i + 1:04d}", self.cfg)
                ag.origin_town = town or (self._available_towns[self.rng.randrange(len(self._available_towns))]
                                          if self._available_towns else self.cfg.default_origin_town)
                self._place_agent(ag)
                new.append(ag)
            self.agents.extend(new)
            logger.info("介入：新增 %d 台車（來自 %s）", n, town or "各區")
            return f"Added {n} vehicles{(' (from ' + town + ')') if town else ''} to the simulation."
        return f"Unrecognized intervention: {action}"

    def clear_interventions(self) -> str:
        """Clear all avoid zones and reroute moving vehicles; added vehicles stay."""
        if not self._avoid_circles:
            return "No active avoid-zones."
        self._avoid_circles = []
        for a in self.agents:
            if a.route_status == RouteStatus.MOVING and a.current_node and a.destination_node:
                p = self._route(a.current_node, a.destination_node, a.routing_strategy())
                if len(p) > 1:
                    a.current_path, a.path_index, a.edge_progress = p, 0, 0.0
        return "Avoid-zones cleared; vehicles back to normal routing."

    def snapshot_now(self) -> SimulationState:
        """Return a snapshot of the current state without advancing, to refresh the frontend."""
        cyc = self.scheduler.cycle
        env = self._environment_summary(cyc)
        mode_dist, status_dist = metrics.distributions(self._event_agents())
        return self._snapshot(cyc, env, mode_dist, status_dist)

    def get_agent_path(self, agent_id: str) -> dict[str, Any]:
        """Return a vehicle's travelled nodes as lat/lng, split into ingress and egress.

        The segments share the junction node and are empty without data. Called when a vehicle is
        clicked, so paths stay out of the per-step snapshot.
        """
        empty = {"agent_id": agent_id, "ingress": [], "egress": []}
        if self.network is None:
            return empty
        agent = next((a for a in self.agents if a.agent_id == agent_id), None)
        if agent is None or not agent.visited_nodes:
            return empty
        latlng: list[list[float]] = []
        for n in agent.visited_nodes:
            try:
                lat, lng = self.network.node_latlng(n)
            except KeyError:
                continue
            latlng.append([lat, lng])
        split = agent.egress_path_split
        if split <= 0 or split >= len(latlng):
            return {"agent_id": agent_id, "ingress": latlng, "egress": []}
        return {"agent_id": agent_id, "ingress": latlng[:split], "egress": latlng[split - 1:]}

    def chat_context(self) -> str:
        """Describe the current state as short text, the LLM context for paused-chat questions."""
        cyc = self.scheduler.cycle
        env = self._llm_environment(self._environment_summary(cyc))
        event = self._event_agents()
        _, status = metrics.distributions(event)
        hotspots = env.get("congestion_hotspots") or []
        hs = ", ".join(f"{h['town']} ({h['level']}, {h['crowded_roads']} congested)" for h in hotspots) or "none"
        waiting = sum(1 for a in event if a.waiting_at_signal)
        return "\n".join([
            f"Sim time: step {cyc} (~{cyc * self.cfg.step_minutes} min)",
            f"Event vehicles {len(event)}: arrived {status.get('arrived', 0)}, moving {status.get('moving', 0)}",
            f"Background traffic: {self._ambient_count} (rule-based core; base network load)",
            f"Overall traffic (incl. background): {env.get('overall_traffic') or 'unknown'}; congestion trend: {env.get('congestion_trend')}",
            f"Congestion hotspots: {hs}",
            f"Event vehicles at red lights: {waiting}",
            f"Event destination: {self._dest_town} ({scenarios.active().name})",
        ])

    def build_analysis(self) -> dict[str, Any]:
        """Return chart-ready data for the frontend analysis panel.

        The event layer (event vehicles only) covers arrivals, travel times, OD against the gravity
        expectation and signal waits. The network layer covers all vehicles: volume, LOS,
        bottlenecks and load shares. See docs/DEMAND.md.
        """
        from collections import Counter
        hist = self.recorder.history
        cycles = [h["cycle"] for h in hist]
        cum_arrived = [h.get("arrived", 0) for h in hist]
        # New arrivals per step.
        rate = [cum_arrived[0] if cum_arrived else 0]
        for i in range(1, len(cum_arrived)):
            rate.append(max(0, cum_arrived[i] - cum_arrived[i - 1]))
        sm = self.cfg.step_minutes
        event = self._event_agents()
        # Event departures per step; departure_cycle 0 counts towards the first step.
        first_cycle = cycles[0] if cycles else 1
        dep_counter = Counter(max(a.departure_cycle, first_cycle) for a in event)
        departures = [dep_counter.get(c, 0) for c in cycles]
        travel_min = [a.arrival_cycle * sm for a in event if a.arrival_cycle is not None]
        od_actual = Counter(a.origin_town for a in event if a.origin_town).most_common(12)
        od_expected = demand_mod.expected_distribution(self.towns, self._stadium_xy,
                                                       config.DEMAND_CONFIG, 12)
        total = len(event)
        arrived = len(travel_min)
        return {
            "cycles": cycles,
            "elapsed_minutes": [h["elapsed_minutes"] for h in hist],
            "cumulative_arrived": cum_arrived,
            "arrival_rate": rate,
            "departures": departures,
            "avg_congestion": [h.get("average_congestion_proxy", 0) for h in hist],
            "crowded_road_count": [h.get("crowded_road_count", 0) for h in hist],
            "signal_waiting": [h.get("signal_waiting", 0) for h in hist],
            "travel_time_minutes": travel_min,
            "od_actual": od_actual,
            "od_expected_share": od_expected,
            "summary": {
                "total_agents": total,
                "arrived": arrived,
                "arrival_pct": round(100.0 * arrived / total, 1) if total else 0.0,
                "avg_travel_min": round(sum(travel_min) / arrived, 1) if arrived else 0.0,
                "total_signal_stops": sum(h.get("signal_waiting", 0) for h in hist),
            },
            "network": self._network_analysis(hist),
            "egress": self._egress_analysis(cycles),
            "detectors": [self._detector_payload(d) for d in self._detectors],
        }

    def _egress_analysis(self, cycles: list[int]) -> dict[str, Any]:
        """Analyse egress; returns {"enabled": False} until it is declared.

        Clearance time runs from the declaration until 90% of the vehicles that arrived are home.
        """
        from collections import Counter
        event = self._event_agents()
        sm = self.cfg.step_minutes
        declared = self._egress_declared_cycle
        if declared is None or not cycles:
            return {"enabled": False}
        home_cycles = [a.egress_arrival_cycle for a in event if a.egress_arrival_cycle is not None]
        cum_home = [sum(1 for c in home_cycles if c <= cyc) for cyc in cycles]
        start_counter = Counter(a.egress_start_cycle for a in event if a.egress_start_cycle is not None)
        departures = [start_counter.get(c, 0) for c in cycles]
        travel = [(a.egress_arrival_cycle - a.egress_start_cycle) * sm for a in event
                  if a.egress_arrival_cycle is not None and a.egress_start_cycle is not None]
        od = Counter(a.home_town for a in event if a.phase in ("egress", "home") and a.home_town).most_common(12)
        reached = sum(1 for a in event if a.arrival_cycle is not None)
        returned = len(home_cycles)
        clearance_min = None
        if reached:
            target = 0.9 * reached
            for cyc, c in zip(cycles, cum_home):
                if c >= target:
                    clearance_min = (cyc - declared) * sm
                    break
        return {
            "enabled": True,
            "declared_cycle": declared,
            "cumulative_home": cum_home,
            "departures": departures,
            "travel_time_minutes": travel,
            "od": od,
            "summary": {
                "reached_stadium": reached,
                "returned_home": returned,
                "return_pct": round(100.0 * returned / reached, 1) if reached else 0.0,
                "avg_egress_travel_min": round(sum(travel) / len(travel), 1) if travel else 0.0,
                "clearance_min": clearance_min,
            },
        }

    @staticmethod
    def _los_grade(proxy: float) -> str:
        """Map a congestion proxy to a level of service, A (free flow) to F (congested)."""
        for thr, g in ((0.2, "A"), (0.4, "B"), (0.6, "C"), (0.75, "D"), (0.9, "E")):
            if proxy < thr:
                return g
        return "F"

    def _network_analysis(self, hist: list[dict[str, Any]]) -> dict[str, Any]:
        """Assess the network with all vehicles: volume, LOS, bottlenecks and load shares."""
        vol_event = [h.get("event_on_network", 0) for h in hist]
        vol_ambient = [h.get("ambient_on_network", 0) for h in hist]
        congs = [h.get("average_congestion_proxy", 0.0) for h in hist]
        mean_c = round(sum(congs) / len(congs), 4) if congs else 0.0
        peak_c = round(max(congs), 4) if congs else 0.0
        # Top 10 bottleneck links by peak congestion over the run.
        rows = sorted(self._road_peak.values(), key=lambda r: r["peak_proxy"], reverse=True)[:10]
        bottlenecks = [{
            "name": r["name"],
            "peak_proxy": r["peak_proxy"],
            "los": self._los_grade(r["peak_proxy"]),
            "peak_flow": r["peak_flow"],
            "capacity": r["capacity"],
            "vc": round(r["peak_flow"] / r["capacity"], 2) if r["capacity"] else 0.0,
        } for r in rows]
        tot_veh = self._event_vehsteps + self._ambient_vehsteps
        return {
            "ambient_count": self._ambient_count,
            "volume_event": vol_event,
            "volume_ambient": vol_ambient,
            "los": {"mean_congestion": mean_c, "peak_congestion": peak_c,
                    "mean_grade": self._los_grade(mean_c), "peak_grade": self._los_grade(peak_c)},
            "bottlenecks": bottlenecks,
            "event_load_share": round(100.0 * self._event_vehsteps / tot_veh, 1) if tot_veh else 0.0,
            "ambient_load_share": round(100.0 * self._ambient_vehsteps / tot_veh, 1) if tot_veh else 0.0,
        }

    def _llm_init_info(self) -> dict[str, Any]:
        """Return the initial data for the model selector: current model and vLLM candidates.

        Runs on the event loop, so availability is read from a cache and no HTTP is sent; websocket
        probes the models in a thread.
        """
        try:
            from llm_server import llm_config, model_registry
            return {
                "backend": "vllm",
                "current_model": llm_config.current_model(),
                "vllm_models": model_registry.models_payload(),
            }
        except ImportError:
            return {"backend": "vllm", "current_model": "", "vllm_models": []}

    def _load_agent_profiles(self) -> dict[str, Any]:
        """Return {name: {identity, traits}} from the persona pool for the inspector, {} without one."""
        from ..decisions import profile_pool
        profiles: dict[str, Any] = {}
        for a in profile_pool.load_pool():
            ident = a.get("identity") or {}
            name = str(ident.get("name") or "").strip()
            if name:
                profiles[name] = {"identity": ident, "traits": a.get("traits") or {}}
        return profiles
