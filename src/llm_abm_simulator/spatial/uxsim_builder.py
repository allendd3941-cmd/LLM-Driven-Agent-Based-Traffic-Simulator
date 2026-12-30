"""Build a UXsim World from the project's RoadNetwork.

Nodes use EPSG:3826 metres. Links are named by ``road_id`` (f"{u}_{v}", unique per directed edge), which
readback and detectors use to map them back to roads. The engine adds the vehicles.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .road_network import RoadNetwork

logger = logging.getLogger(__name__)

# veh/m/lane, the UXsim default
DEFAULT_JAM_DENSITY = 0.2


def crop_to_region(network: "RoadNetwork", center_latlng: tuple[float, float],
                   radius_km: float) -> "RoadNetwork":
    """Return the largest strongly connected part of the network within radius_km of the center.

    The memory UXsim needs for route choice grows with the square of the node count (about 9 GiB for all
    of Tainan), so development runs can crop to the stadium area. 6-8 km is recommended, to cover the
    validation cameras within 5 km. ``radius_km <= 0`` returns the network unchanged.
    """
    from .. import config
    from . import road_network as rn

    if radius_km <= 0:
        return network
    from pyproj import Transformer
    to_m = Transformer.from_crs(config.CRS_WGS84, config.CRS_METRIC, always_xy=True)
    cx, cy = to_m.transform(center_latlng[1], center_latlng[0])
    r2 = (radius_km * 1000.0) ** 2
    g = network.graph
    keep = [n for n in g.nodes()
            if (lambda xy: (xy[0] - cx) ** 2 + (xy[1] - cy) ** 2 <= r2)(network.node_xy(n))]
    sub = rn._largest_scc(g.subgraph(keep).copy())
    logger.info("路網裁切 ≤%.1fkm：%d→%d 節點 / %d 邊（最大強連通）",
                radius_km, g.number_of_nodes(), sub.number_of_nodes(), sub.number_of_edges())
    return rn._wrap(sub)


def build_world(
    network: "RoadNetwork",
    *,
    tmax: int,
    deltan: int = 1,
    seed: int = 0,
    jam_density: float = DEFAULT_JAM_DENSITY,
    signals: Any = None,
    reaction_time: float = 1.0,
    duo_update_time: float = 600.0,
    duo_update_weight: float = 0.5,
    duo_noise: float = 0.01,
    route_choice_principle: str = "homogeneous_DUO",
    route_choice_update_gradual: bool = False,
    instantaneous_TT_timestep_interval: int = 5,
    no_cyclic_routing: bool = False,
    hard_deterministic_mode: bool = True,
    vehicle_logging_timestep_interval: int = -1,
    reduce_memory_delete_vehicle_route_pref: bool = True,
    print_mode: int = 0,
) -> Any:
    """Build a UXsim ``World`` with the network loaded and no vehicles.

    Args:
        tmax: simulated duration in seconds.
        deltan: vehicles per platoon; 1 keeps them individual, as LLM agents require. Cost grows with
            1/deltan^2.
        seed: random seed; reproducible together with hard_deterministic_mode.
        jam_density: veh/m per lane. Passed as jam_density_per_lane, so that kappa, storage and throughput
            all scale with the number of lanes.
        signals: optional ``SignalSystem``. Two-phase nodes get two equal phases without a yellow
            interval, and each inbound link gets the phase group of its approach.
    """
    import math

    from uxsim import World

    W = World(
        name="tainan", deltan=deltan, tmax=tmax, reaction_time=reaction_time,
        duo_update_time=duo_update_time, duo_update_weight=duo_update_weight, duo_noise=duo_noise,
        route_choice_principle=route_choice_principle,
        route_choice_update_gradual=route_choice_update_gradual,
        instantaneous_TT_timestep_interval=instantaneous_TT_timestep_interval,
        no_cyclic_routing=no_cyclic_routing,
        random_seed=seed, hard_deterministic_mode=hard_deterministic_mode,
        # Logging every vehicle at every step runs out of memory with many vehicles. -1 still keeps
        # log_t_link, which readback and detectors need. Deleting the route_pref of finished vehicles saves
        # more memory.
        vehicle_logging_timestep_interval=vehicle_logging_timestep_interval,
        reduce_memory_delete_vehicle_route_pref=reduce_memory_delete_vehicle_route_pref,
        print_mode=print_mode, save_mode=0, show_mode=0,
    )

    sig = signals if (signals is not None and getattr(signals, "enabled", False)) else None
    half = int(sig.cycle_s / 2) if sig else 0

    def _two_phase(node: str) -> bool:
        return bool(sig) and half > 0 and sig.is_signalized(node) \
            and sig._signals.get(node, {}).get("two", True)

    g = network.graph
    n_sig = 0
    for node_id in g.nodes():
        x_m, y_m = network.node_xy(node_id)
        if _two_phase(node_id):
            off = int(sig._signals[node_id].get("off", 0))
            W.addNode(str(node_id), float(x_m), float(y_m), signal=[half, half], signal_offset=off)
            n_sig += 1
        else:
            W.addNode(str(node_id), float(x_m), float(y_m))

    n_links = 0
    for (u, v), road in network.roads.items():
        sg = 0
        if _two_phase(v):
            ux, uy = network.node_xy(u)
            vx, vy = network.node_xy(v)
            bearing = math.degrees(math.atan2(vy - uy, vx - ux)) % 360.0
            sg = sig.group(v, bearing)
        W.addLink(
            road.road_id, str(u), str(v),
            length=max(float(road.length), 1.0),
            free_flow_speed=max(float(road.speed_car) / 3.6, 1.0),  # km/h to m/s
            number_of_lanes=max(1, int(round(float(road.lanes)))),
            jam_density_per_lane=jam_density, signal_group=sg,
        )
        n_links += 1

    logger.info("UXsim World 建置完成：%d 節點（%d 號誌）/ %d link（deltan=%d, tmax=%d）",
                g.number_of_nodes(), n_sig, n_links, deltan, tmax)
    return W
