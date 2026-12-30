"""Default simulation engine, with UXsim as the physics and routing backend.

``UXsimEngine`` subclasses ``SimulationEngine`` and overrides only physics and routing. Demand, decisions,
perception labels, detectors, snapshots, analysis and exports are inherited, so the public interface is
the same for the web layer and the decision cores. See docs/ARCHITECTURE.md, "UXsim backend".
"""

from __future__ import annotations

import gc
import logging
import math
import os
import time

import numpy as np

from .. import config
from ..domain.agent import VehicleAgent
from ..domain.events import RouteStatus
from ..mobility import demand as demand_mod
from ..spatial import uxsim_builder
from . import engine as engine_mod
from .engine import SimulationEngine

logger = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


class UXsimEngine(SimulationEngine):
    """UXsim-backed engine with the same public interface as ``SimulationEngine``."""

    def __init__(self, cfg=None) -> None:
        super().__init__(cfg)
        self._world = None
        self._veh: dict[str, object] = {}  # agent_id -> uxsim Vehicle
        self._link_by_road: dict[str, object] = {}  # road_id -> uxsim Link
        self._roads_by_id: dict[str, object] = {}  # road_id -> Road
        self._veh_prog: dict[str, int] = {}  # agent_id -> number of links entered, diffed each step
        self._injected: dict[str, str] = {}  # agent_id -> action_mode already applied
        self._reroute_cycle: dict[str, int] = {}  # agent_id -> cycle of the last mid-trip reroute
        self._respawn_count: dict[str, int] = {}  # ambient agent_id -> respawns so far (for unique names)
        self._world_cap_steps = self.cfg.max_steps  # steps covered by the World
        # Settings come from [uxsim]; environment variables can override deltan and dev_crop_km.
        uc = config.UXSIM_CONFIG
        self._deltan = int(_env_float("UXSIM_DELTAN", uc.deltan))
        self._dev_crop_km = _env_float("UXSIM_DEV_CROP_KM", uc.dev_crop_km)

    # Setup
    def initialize(self) -> None:
        # Must run before the new World is built (see _clear_uxsim_state).
        self._clear_uxsim_state()
        super().initialize()
        assert self.network is not None
        # Development only; dev_crop_km = 0 simulates the whole network.
        if self._dev_crop_km > 0:
            self.network = uxsim_builder.crop_to_region(
                self.network, self._stadium_latlng, self._dev_crop_km)
            # The node set changed: rebuild everything derived from it and place the agents again.
            self._dest_node = self.network.nearest_node(*self._stadium_xy)
            self._build_arrival_nodes()
            self._build_town_node_index()
            self._build_edge_index()
            self._register_detectors()
            self._place_all_agents()
        self._roads_by_id = {r.road_id: r for r in self.network.all_roads()}
        self._build_world_and_vehicles()

    def _clear_uxsim_state(self) -> None:
        """Drop the previous run's World, vehicle handles and per-vehicle records.

        The World contains reference cycles and is very large at city scale. Collect it explicitly, or a
        reset could hold two Worlds in memory at once and run out of memory.
        """
        had_world = self._world is not None
        self._world = None
        self._veh = {}
        self._link_by_road = {}
        self._roads_by_id = {}
        self._veh_prog = {}
        self._injected = {}
        self._reroute_cycle = {}
        self._respawn_count = {}
        self._world_cap_steps = self.cfg.max_steps
        if had_world:
            gc.collect()

    def _egress_cap_steps(self) -> int:
        """Cap the extension by the World time axis, which cannot grow once the World is built."""
        return min(super()._egress_cap_steps(), self._world_cap_steps)

    def _may_still_move(self, agent) -> bool:
        """Exclude event vehicles without a UXsim vehicle.

        They never move, so waiting for them would run the egress extension to its limit.
        """
        return super()._may_still_move(agent) and agent.agent_id in self._veh

    def _use_route_trees(self) -> bool:
        return False  # UXsim does the routing

    def _spatial_cache_key(self):
        # Cropping changes the graph but not the graphml path or mtime, so a cached node-to-district index
        # would still cover the full network and place origins outside the crop.
        if self._dev_crop_km > 0:
            return None
        return super()._spatial_cache_key()

    def _place_all_agents(self) -> None:
        """Set origin/destination nodes and coordinates (draws from the RNG); UXsim does the routing."""
        for a in self.agents:
            self._place_agent_setup(a)
            a.current_path = [a.current_node]  # placeholder; inherited code expects a non-empty path
            a.path_index = 0
            a.route_status = RouteStatus.MOVING

    def _build_world_and_vehicles(self) -> None:
        assert self.network is not None
        sm = self.cfg.step_minutes
        # Reserve time for the egress extension ([egress].extend_minutes), because TMAX is fixed once the
        # World is built. This does not change the ingress dynamics.
        self._world_cap_steps = super()._egress_cap_steps()
        tmax = int((self._world_cap_steps + 2) * sm * 60)
        uc = config.UXSIM_CONFIG
        W = uxsim_builder.build_world(
            self.network, tmax=tmax, deltan=self._deltan, seed=self.cfg.seed,
            signals=self.signals, jam_density=uc.jam_density, reaction_time=uc.reaction_time,
            duo_update_time=uc.duo_update_time, duo_update_weight=uc.duo_update_weight,
            duo_noise=uc.duo_noise, route_choice_principle=uc.route_choice_principle,
            route_choice_update_gradual=uc.route_choice_update_gradual,
            instantaneous_TT_timestep_interval=uc.instantaneous_TT_timestep_interval,
            no_cyclic_routing=uc.no_cyclic_routing,
            hard_deterministic_mode=uc.hard_deterministic_mode,
            vehicle_logging_timestep_interval=uc.vehicle_logging_interval,
            reduce_memory_delete_vehicle_route_pref=uc.reduce_memory_route_pref)
        self._link_by_road = {l.name: l for l in W.LINKS}
        # Set Road.capacity to the UXsim jam storage (kappa x length), so that analysis, snapshots and GIS
        # exports use the same capacity as the physics.
        for rid, link in self._link_by_road.items():
            road = self._roads_by_id.get(rid)
            if road is not None:
                road.capacity = float(link.kappa) * float(link.length)
        in_net = set(self.network.graph.nodes())
        added = 0
        for a in self.agents:
            o, d = a.current_node, a.destination_node
            if o not in in_net or d not in in_net or o == d:
                continue
            dt = int(a.departure_cycle * sm * 60)
            try:
                self._veh[a.agent_id] = W.addVehicle(str(o), str(d), departure_time=dt,
                                                     name=a.agent_id)
                added += 1
            except Exception as e:  # noqa: BLE001
                logger.debug("addVehicle 失敗 %s: %s", a.agent_id, e)
        self._world = W
        from . import uxsim_sparse_routing
        if config.UXSIM_CONFIG.sparse_route_search:
            uxsim_sparse_routing.enable_sparse_routing()  # DUO searches only destinations in use
        else:
            uxsim_sparse_routing.disable_sparse_routing()  # the patch is process-wide, so undo it
        logger.info("UXsim 後端就緒：%d/%d 台車已建（deltan=%d）",
                    added, len(self.agents), self._deltan)

    # Readback: UXsim state to the agent and Road fields that inherited code uses
    @staticmethod
    def _status_from_state(state: str) -> RouteStatus:
        return {
            "home": RouteStatus.CREATED, "wait": RouteStatus.CREATED,
            "run": RouteStatus.MOVING, "end": RouteStatus.ARRIVED,
            "abort": RouteStatus.ERROR,
        }.get(state, RouteStatus.MOVING)

    def _readback(self, cycle: int) -> None:
        """Copy vehicle states to agents and link vehicle counts to Road flow and congestion."""
        assert self.network is not None
        # Links to Road flow and congestion, for perception and road colouring.
        self.network.reset_flows()
        for road_id, link in self._link_by_road.items():
            n = int(getattr(link, "num_vehicles", 0) or 0)
            if n <= 0:
                continue
            road = self._roads_by_id.get(road_id)
            if road is None:
                continue
            # Occupancy: vehicles / jam storage.
            storage = road.capacity
            road.current_flow = n
            road.congestion_proxy = round(min(1.0, n / storage), 4) if storage > 0 else 0.0
            rec = self._road_peak.get(road.road_id)  # whole-run peak, for build_analysis
            if rec is None or road.congestion_proxy > rec["peak_proxy"]:
                self._road_peak[road.road_id] = {
                    "road_id": road.road_id, "name": road.road_name or road.road_id,
                    "peak_proxy": road.congestion_proxy, "peak_flow": n,
                    "capacity": round(storage, 1)}
        # Vehicles to agent fields, plus the links entered this step (counted by _update_detectors).
        self._step_entered_edges = {}
        for a in self.agents:
            veh = self._veh.get(a.agent_id)
            if veh is None:
                a.waiting_for_origin = True
                continue
            try:
                # Diff log_t_link directly: same edges as veh.traveled_route() at a fraction of the cost
                # (tests/test_readback_edges.py). Its string entries are events, not Links.
                seq = [e[1] for e in veh.log_t_link if not isinstance(e[1], str)]
                prog = self._veh_prog.get(a.agent_id, 0)
                if len(seq) > prog:
                    self._step_entered_edges[a.agent_id] = [
                        l.name for l in seq[prog:] if getattr(l, "name", None)]
                    self._veh_prog[a.agent_id] = len(seq)
            except Exception:  # noqa: BLE001
                pass
            state = getattr(veh, "state", "wait")
            a.waiting_for_origin = state in ("home", "wait")
            a.route_status = self._status_from_state(state)
            a.speed_kmh = round(float(getattr(veh, "v", 0.0)) * 3.6, 2)
            a.waiting_at_signal = False
            a.distance_moved_last_step = 0.0  # overwritten below if on a link
            link = getattr(veh, "link", None)
            if link is not None:
                a.current_road_id = link.name
                a.current_node = getattr(getattr(link, "end_node", None), "name", a.current_node)
                a.current_path = [getattr(getattr(link, "start_node", None), "name", a.current_node),
                                  a.current_node]
                a.path_index = 0
                # Nodes visited over the whole trip, for get_agent_path; begin_egress_leg marks the split.
                if a.role == "event" and a.current_node and (
                        not a.visited_nodes or a.visited_nodes[-1] != a.current_node):
                    a.visited_nodes.append(a.current_node)
                # Heuristic for waiting at a red light: nearly stationary, heading to a signalised node.
                if a.speed_kmh < 1.0 and self.signals.is_signalized(a.current_node):
                    a.waiting_at_signal = True
                try:
                    x, y = veh.get_xy_coords()
                    prev_x, prev_y = a.x, a.y
                    a.x, a.y = float(x), float(y)
                    # Straight-line displacement, as in the legacy _move_agent; memory derives its "moved"
                    # label from it.
                    a.distance_moved_last_step = math.hypot(a.x - prev_x, a.y - prev_y)
                except Exception:  # noqa: BLE001
                    pass
            # Status shown in the frontend, with the same vocabulary as the legacy engine.
            if a.route_status == RouteStatus.ARRIVED:
                a.selected_action = "arrived"
            elif a.route_status == RouteStatus.ERROR:
                a.selected_action = "error"
            elif a.waiting_at_signal:
                a.selected_action = "wait_at_signal"
            elif self._reroute_cycle.get(a.agent_id) == cycle:
                a.selected_action = "goto_destination_recompute_path"
            elif link is not None:
                a.selected_action = "goto_destination"
            else:
                a.selected_action = "none"
            if state == "end" and a.arrival_cycle is None and a.role == "event":
                a.arrival_cycle = cycle
            # At "end", veh.link is None and the last position is one step old, possibly kilometres away.
            # Snap to the destination node so that arrived vehicles are drawn where they parked.
            if state == "end" and a.role == "event" and a.destination_node:
                try:
                    a.x, a.y = self.network.node_xy(a.destination_node)
                except Exception:  # noqa: BLE001
                    pass

    def _current_road(self, agent):
        """Return the Road of the agent's current UXsim link."""
        return self._roads_by_id.get(agent.current_road_id) if agent.current_road_id else None

    def _xy_to_latlng(self, x: float, y: float) -> tuple[float, float]:
        """Project the exact EPSG:3826 position to (lat, lng).

        The base class snaps to the nearest node, which would stack all vehicles on a link at one
        intersection. The per-vehicle cost is acceptable because _visible_agents limits how many are drawn.
        """
        return self._metric_to_latlng(x, y)

    def _recompute_flows(self) -> None:
        """Do nothing; _readback has already set the flows from the UXsim links."""
        return

    def _refresh_agent_perception(self, agent, pre_move: bool) -> None:
        """Extend the inherited perception with ``is_crowded``.

        The legacy engine sets it in _perceive_speed, which does not run here. Without it the congestion
        triggers in _triggered_agents and avoid_congestion would never fire.
        """
        super()._refresh_agent_perception(agent, pre_move)
        agent.is_crowded = agent.congestion_proxy >= self.cfg.crowded_road_threshold

    def _road_ahead(self, agent, congested_proxy: float, lookahead_m: float = 0.0) -> str:
        """Describe congestion on the next link toward the destination.

        The next link is the exit with the highest route_pref at the end of the current link, as in UXsim's
        route_next_link_choice but without its avoid-set and no-cycle filters. Returns AHEAD_CLEAR if there
        is no next link. ``lookahead_m`` is unused and kept for signature compatibility.
        """
        from ..domain import agent as agent_mod
        if agent.route_status in (RouteStatus.ARRIVED, RouteStatus.ERROR):
            return ""
        if agent.role != "event":  # background vehicles never reach the LLM
            return agent_mod.AHEAD_CLEAR
        veh = self._veh.get(agent.agent_id)
        link = getattr(veh, "link", None) if veh is not None else None
        if link is None:
            return agent_mod.AHEAD_CLEAR
        try:
            outlinks = list(link.end_node.outlinks.values())
            rp = veh.route_pref
            nxt = max(outlinks, key=lambda l: rp[l.id]) if (outlinks and rp is not None) else None
        except Exception:  # noqa: BLE001
            nxt = None
        road = self._roads_by_id.get(getattr(nxt, "name", None)) if nxt is not None else None
        if road is None:
            return agent_mod.AHEAD_CLEAR
        if road.congestion_proxy >= congested_proxy:
            return agent_mod.road_ahead_next_label(road.road_name)
        return agent_mod.AHEAD_CLEAR

    # Action modes: mapped onto existing UXsim route-choice parameters, no custom path search
    def _inject_routes(self, cycle: int) -> None:
        """Apply each event vehicle's action_mode as UXsim route-choice parameters.

        Directions always come from UXsim's own route_pref (its shortest-time tree):
          fast: homogeneous_DUO without prefer/avoid sets
          avoid_congestion: DUO plus set_links_avoid(congested links), leaving every node an exit
          tolerate_congestion: frozen copy of route_pref with principle "fixed", so no rerouting

        Applied when the mode changes. avoid_congestion also refreshes its avoid set while the vehicle is
        in congestion and the reroute cooldown has passed. Background vehicles stay on plain DUO.
        """
        if self._world is None:
            return
        sc = config.SCALING_CONFIG
        sm = max(1, self.cfg.step_minutes)
        avoid_set = None  # computed on first use, shared by all vehicles this step
        for a in self._event_agents():
            veh = self._veh.get(a.agent_id)
            if veh is None or a.waiting_for_origin:
                continue
            mode = a.action_mode or "fast"
            prev = self._injected.get(a.agent_id)
            first = prev != mode
            recompute = (mode == "avoid_congestion" and a.is_crowded
                         and (cycle - a.last_reroute_cycle) * sm >= sc.reroute_cooldown_minutes)
            if not (first or recompute):
                continue
            if mode == "avoid_congestion" and avoid_set is None:
                avoid_set = self._safe_congested_avoid_set()
            if not self._apply_action_mode(a, veh, mode, avoid_set):
                continue  # destination tree not ready; retry next step
            if recompute or (first and prev is not None):  # mid-trip change, not the initial route
                self._reroute_cycle[a.agent_id] = cycle
            self._injected[a.agent_id] = mode
            a.last_reroute_cycle = cycle

    def _apply_action_mode(self, a, veh, mode: str, avoid_set=None) -> bool:
        """Set the UXsim route-choice parameters for one vehicle.

        Returns False only if tolerate_congestion finds no destination tree yet; the caller then retries
        next step. Other failures are logged and return True.
        """
        try:
            if mode == "tolerate_congestion":
                # Freeze ROUTECHOICE's destination tree, not the vehicle's own route_pref: that is all zeros
                # right after departure, and the vehicle would pick exits arbitrarily and never arrive.
                # Until the tree is ready (e.g. before departure) stay on DUO; _inject_routes retries.
                veh.set_links_prefer([])
                veh.set_links_avoid([])
                try:
                    tree = veh.W.ROUTECHOICE.route_pref[veh.dest.id]
                except Exception:  # noqa: BLE001
                    tree = None
                if tree is not None and float(np.sum(tree)) > 0:
                    veh.route_pref = tree.copy() if hasattr(tree, "copy") else dict(tree)
                    veh.route_choice_principle = "fixed"
                    return True
                veh.route_choice_principle = "homogeneous_DUO"
                return False
            # Other modes follow DUO. Point route_pref back at the shared tree, since tolerate_congestion may
            # have replaced it with a frozen copy.
            veh.route_choice_principle = "homogeneous_DUO"
            try:
                veh.route_pref = veh.W.ROUTECHOICE.route_pref[veh.dest.id]
            except Exception:  # noqa: BLE001
                pass
            veh.set_links_avoid([])
            veh.set_links_prefer([])
            if mode == "avoid_congestion":
                veh.set_links_avoid(avoid_set or [])
            # Any other mode is plain DUO.
            return True
        except Exception as e:  # noqa: BLE001
            logger.debug("inject %s 失敗 %s: %s", mode, a.agent_id, e)
            return True

    def _safe_avoid_set(self, avoid_rids) -> list:
        """Return the links to avoid, leaving every node at least one exit that is not avoided.

        If all exits of a node were avoided, UXsim's route_next_link_choice would call max() on an empty
        list and crash.
        """
        if not avoid_rids or self.network is None:
            return []
        G = self.network.graph
        avoid = set(avoid_rids)
        for u in G.nodes():
            out_rids = []
            for v in G.successors(u):
                road = self.network.road_between(u, v)
                if road is not None:
                    out_rids.append(road.road_id)
            if out_rids and all(r in avoid for r in out_rids):  # keep one exit open
                avoid.discard(out_rids[0])
        return list(avoid)

    def _safe_congested_avoid_set(self) -> list:
        """Return the currently congested links, filtered by _safe_avoid_set."""
        thr = self.cfg.crowded_road_threshold
        congested = {rid for rid, r in self._roads_by_id.items() if r.congestion_proxy >= thr}
        return self._safe_avoid_set(congested)

    # Step: UXsim advances the physics; decisions, perception, detectors and metrics are inherited
    def step(self):
        from . import metrics
        if not self.is_initialized or self._world is None:
            raise RuntimeError("UXsim 引擎尚未初始化")

        cycle = self.scheduler.advance()
        self._elapsed_seconds = cycle * self.cfg.step_minutes * 60.0
        prof = self._profiler
        self._handle_egress(cycle)

        # Decisions (rule-based or LLM), then translated into UXsim route-choice parameters.
        env = self._environment_summary(cycle)
        with prof.phase("decide"):
            self._apply_step_decisions(env, cycle)
            self._inject_routes(cycle)

        # Advance to the end of this cycle. "move" includes the DUO route search, the main cost at city scale.
        t_target = int(cycle * self.cfg.step_minutes * 60)
        logger.info("step %d：UXsim 物理推進中…（含 DUO 路徑計算；首次與每 %ds 重算步在城市尺度需數分鐘，屬正常）",
                    cycle, int(config.UXSIM_CONFIG.duo_update_time))
        with prof.phase("move"):
            self._world.exec_simulation(until_t=t_target)
        with prof.phase("flow"):
            self._readback(cycle)
        self._respawn_arrived_ambient_ux(cycle)

        # Perception after the move.
        with prof.phase("perceive"):
            if self.cfg.nearby_mode == "grid":
                self._build_nearby_grid()
            for a in self.agents:
                if not a.waiting_for_origin:
                    self._refresh_agent_perception(a, pre_move=False)

        with prof.phase("detect"):
            self._update_detectors(cycle)

        # Metrics, trip phases, recording and snapshot.
        event_agents = self._event_agents()
        ambient_agents = self._ambient_agents()
        env = self._environment_summary(cycle)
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

        for a in event_agents:
            if not a.waiting_for_origin:
                a.update_memory(cycle, self.cfg.step_minutes, config.MEMORY_CONFIG)

        self._maybe_finish_egress(cycle)  # may end the run early; the snapshot must reflect it
        with prof.phase("snap"):
            snap = self._snapshot(cycle, env, mode_dist, status_dist)
        prof.flush(cycle)
        return snap

    def _respawn_arrived_ambient_ux(self, cycle: int) -> None:
        """Send each arrived background vehicle on a new trip to a gravity-sampled destination.

        Same semantics as the legacy _respawn_arrived_ambient: the trip continues from where the vehicle is,
        which keeps the background load steady. Each trip is a new, uniquely named UXsim vehicle, and the
        agent's handle is switched to it.
        """
        if not config.AMBIENT_CONFIG.respawn or self._world is None or self.network is None:
            return
        now = int(cycle * self.cfg.step_minutes * 60)  # World time after this cycle's physics
        in_net = set(self.network.graph.nodes())
        for a in self._ambient_agents():
            veh = self._veh.get(a.agent_id)
            if veh is None or getattr(veh, "state", "") != "end":
                continue
            origin = a.current_node
            dest = demand_mod.sample_dest_town(self.towns, (a.x, a.y), self.rng, config.DEMAND_CONFIG)
            dtown = self._town_by_name(dest) if dest else None
            dnode = self._dest_node_in_town(dest) if dtown is not None else self._dest_node
            if origin not in in_net or dnode not in in_net or origin == dnode:
                continue
            k = self._respawn_count.get(a.agent_id, 0) + 1
            try:
                nv = self._world.addVehicle(str(origin), str(dnode), departure_time=now,
                                            name=f"{a.agent_id}_r{k}")
            except Exception:  # noqa: BLE001
                continue
            self._veh[a.agent_id] = nv
            self._veh_prog[a.agent_id] = 0
            self._respawn_count[a.agent_id] = k
            a.origin_town = a.current_town or a.origin_town
            a.destination_town = dest or a.destination_town
            a.destination_node = dnode
            a.route_status = RouteStatus.MOVING
            a.arrival_cycle = None

    def _handle_egress(self, cycle: int) -> None:
        """Send event vehicles home once their departure cycle is due, as new UXsim vehicles.

        Scheduling (egress_cycle and profile) matches the legacy engine. If the home or origin node is
        outside the network, or the vehicle cannot be created, the agent counts as already home.

        The DUO rows of the home destinations are computed right away (ensure_dest_rows). Rows the sparse
        search has not covered are all zeros, and vehicles would pick exits arbitrarily until the next
        route search.
        """
        if self._egress_declared_cycle is None or self._world is None or self.network is None:
            return
        from . import uxsim_sparse_routing
        rc = getattr(self._world, "ROUTECHOICE", None)
        launched = []
        eg = config.effective_egress()
        sm = self.cfg.step_minutes
        window = max(0, round(eg.window_minutes / max(1, sm)))
        declared = self._egress_declared_cycle
        in_net = set(self.network.graph.nodes())
        now = max(0, int((cycle - 1) * sm * 60))  # World time, set by the previous step
        for a in self._event_agents():
            if a.phase != "dwell":
                continue
            if a.egress_cycle is None:  # first pass: assign a staggered departure cycle
                base = max(declared, a.arrival_cycle if a.arrival_cycle is not None else declared)
                if window <= 0:
                    a.egress_cycle = base
                else:
                    u = self.rng.random()
                    if eg.profile == "peak":
                        u = u * u
                    elif eg.profile == "gradual":
                        u = 1.0 - (1.0 - u) * (1.0 - u)
                    a.egress_cycle = base + int(round(u * window))
            if cycle < a.egress_cycle or not a.home_node:
                continue
            origin = a.destination_node or a.current_node  # arrival node near the stadium
            if a.home_node in in_net and origin in in_net and origin != a.home_node:
                try:
                    veh = self._world.addVehicle(str(origin), str(a.home_node),
                                                 departure_time=now, name=f"{a.agent_id}_eg")
                    if rc is not None:
                        # Use the shared destination row (filled in below) and drop the all-zero preference
                        # dict that addVehicle copies, to save memory.
                        veh.route_pref = rc.route_pref[veh.dest.id]
                    launched.append(veh)
                    self._veh[a.agent_id] = veh
                    self._veh_prog[a.agent_id] = 0
                    self._injected.pop(a.agent_id, None)
                    a.begin_egress_leg(cycle, carry_memory=eg.carry_ingress_memory)
                    a.phase = "egress"
                    a.destination_town = a.home_town
                    a.destination_node = a.home_node
                    a.route_status = RouteStatus.MOVING
                    a.waiting_for_origin = False
                    continue
                except Exception as e:  # noqa: BLE001
                    logger.debug("egress addVehicle 失敗 %s: %s", a.agent_id, e)
            a.phase = "home"  # could not launch
            a.egress_arrival_cycle = cycle
        if not launched or rc is None:
            return
        t0 = time.perf_counter()
        n = uxsim_sparse_routing.ensure_dest_rows(self._world, {v.dest.id for v in launched})
        for veh in launched:  # in case ensure_dest_rows ever replaces rows instead of writing in place
            veh.route_pref = rc.route_pref[veh.dest.id]
        if n:
            logger.info("散場 @ cycle %d：%d 台離場，補算 %d 個 home 終點的路徑樹（%.1fs）",
                        cycle, len(launched), n, time.perf_counter() - t0)

    # Interventions: demand_surge adds vehicles; avoid_area is only recorded and does not affect routing
    def apply_intervention(self, action: str, town: str = "", count: int = 0) -> str:
        if action == "demand_surge":
            if self._world is None or self.network is None:
                return "Simulation not initialized yet; not applied."
            n = self._surge_quota(count)
            if n <= 0:
                return f"Vehicle-add limit reached ({engine_mod.MAX_SURGE_AGENTS} per run); not applied."
            base = len(self.agents)
            now = int(self.scheduler.cycle * self.cfg.step_minutes * 60)
            in_net = set(self.network.graph.nodes())
            towns = self._available_towns
            added = 0
            for i in range(n):
                ag = VehicleAgent.from_config(f"surge_{base + i + 1:04d}", self.cfg)
                ag.origin_town = town or (towns[self.rng.randrange(len(towns))]
                                          if towns else self.cfg.default_origin_town)
                self._place_agent_setup(ag)
                o, d = ag.current_node, ag.destination_node
                if o in in_net and d in in_net and o != d:
                    try:
                        self._veh[ag.agent_id] = self._world.addVehicle(
                            str(o), str(d), departure_time=now, name=ag.agent_id)
                        self.agents.append(ag)
                        added += 1
                    except Exception:  # noqa: BLE001
                        pass
            logger.info("介入：UXsim 新增 %d 台車（來自 %s）", added, town or "各區")
            return f"Added {added} vehicles{(' (from ' + town + ')') if town else ''} to the simulation."
        if action == "avoid_area":
            t = self._town_by_name(town)
            if t is None or t.centroid_metric is None:
                return f'District "{town}" not found; not applied.'
            self._avoid_circles.append((t.centroid_metric.x, t.centroid_metric.y, 2500.0))
            return (f'Avoid-zone around "{town}" recorded; not yet applied to routing '
                    "on the UXsim backend (pending a stranding-safe mechanism).")
        return f"Unrecognized intervention: {action}"

    def clear_interventions(self) -> str:
        if not self._avoid_circles:
            return "No active avoid-zones."
        self._avoid_circles = []
        return "Avoid-zone records cleared."
