"""Weighted shortest-path routing (legacy engine only).

Link costs combine current congestion with the action_mode's time/distance/comfort/capacity weights.
"""

from __future__ import annotations

import logging
import zlib
from typing import Any

import networkx as nx

from .road_network import RoadNetwork

logger = logging.getLogger(__name__)

_DEFAULT_WEIGHTS = {"time": 0.45, "distance": 0.25, "comfort": 0.20, "capacity": 0.10}

# Main and minor roads for road_class_bias
_MAJOR_HIGHWAYS = {"motorway", "trunk", "primary", "secondary",
                   "motorway_link", "trunk_link", "primary_link", "secondary_link"}
_MINOR_HIGHWAYS = {"residential", "service", "living_street", "unclassified", "track", "road"}
_AVOID_MULTIPLIER = 25.0  # cost factor that effectively closes a link


def _edge_jitter(u: str, v: str, seed: int, salt: str, randomness: float) -> float:
    """Return a deterministic cost factor for an edge, in [1 - randomness, 1 + randomness].

    Uses zlib.crc32 because Python's hash() is salted per process. The same seed gives the same factors;
    a different salt (agent_id) spreads agents over different routes.
    """
    key = f"{u}|{v}|{seed}|{salt}".encode()
    frac = (zlib.crc32(key) % 10_000) / 10_000.0  # [0, 1)
    return 1.0 + (frac * 2.0 - 1.0) * randomness


def find_path(
    network: RoadNetwork,
    origin_node: str,
    dest_node: str,
    strategy: dict[str, Any] | None = None,
    seed: int = 0,
    avoid_circles: list[tuple[float, float, float]] | None = None,
) -> list[str]:
    """Return the cheapest path as a list of nodes, or [] if there is none.

    Args:
        strategy: routing strategy of the action_mode: the time/distance/comfort/capacity weights plus
            optional flags, off when omitted. ``congestion_penalty`` scales cost with congestion,
            ``avoid_threshold`` is the congestion above which a link is effectively closed,
            ``road_class_bias`` favours main roads, ``randomness`` adds per-edge jitter and ``salt``
            (usually the agent_id) varies that jitter between agents.
        seed: seed for the jitter.
        avoid_circles: zones (x_m, y_m, radius_m) whose links are effectively closed.
    """
    if origin_node == dest_node:
        return [origin_node]

    s = strategy or {}
    graph = network.graph

    def _weight(u: Any, v: Any, _data: dict) -> float:
        road = network.road_between(u, v)
        if road is None:
            return 1.0
        return _edge_cost(network, u, v, road, s, seed, avoid_circles)

    try:
        return list(nx.shortest_path(graph, source=origin_node, target=dest_node, weight=_weight))
    except (nx.NetworkXNoPath, nx.NodeNotFound) as e:
        logger.debug("找不到路徑 %s → %s: %s", origin_node, dest_node, e)
        return []


def path_length_m(network: RoadNetwork, path: list[str]) -> float:
    """Return the path length in metres."""
    total = 0.0
    for a, b in zip(path, path[1:]):
        road = network.road_between(a, b)
        total += road.length if road else 0.0
    return total


# Destination trees ([scaling].route_trees): one static weight graph per action_mode and one reverse
# Dijkstra per destination. Vehicles with the same mode and destination take the same route.
def strategy_signature(s: dict[str, Any]) -> tuple:
    """Return a key that groups vehicles by strategy, ignoring the per-agent salt."""
    return (
        s.get("time", _DEFAULT_WEIGHTS["time"]),
        s.get("distance", _DEFAULT_WEIGHTS["distance"]),
        s.get("comfort", _DEFAULT_WEIGHTS["comfort"]),
        s.get("capacity", _DEFAULT_WEIGHTS["capacity"]),
        float(s.get("congestion_penalty", 0.0)),
        float(s.get("avoid_threshold", 1.0)),
        float(s.get("road_class_bias", 0.0)),
        float(s.get("randomness", 0.0)),
    )


def _edge_cost(network: RoadNetwork, u: str, v: str, road, s: dict[str, Any],
               seed: int, avoid_circles=None) -> float:
    """Return the cost of a link from its current congestion and the strategy.

    Shared by find_path and DestinationTrees. Without congestion (at init) this is the free-flow cost.
    """
    length = max(road.length, 1.0)
    speed = max(road.speed_car, 1.0)
    congestion = road.congestion_proxy
    time_factor = length / speed
    comfort_factor = 1.0 + congestion * 1.5
    congestion_factor = 1.0 + congestion * 2.0
    cost = length * (
        s.get("time", _DEFAULT_WEIGHTS["time"]) * time_factor / 100.0
        + s.get("distance", _DEFAULT_WEIGHTS["distance"]) * 1.0
        + s.get("comfort", _DEFAULT_WEIGHTS["comfort"]) * comfort_factor
        + s.get("capacity", _DEFAULT_WEIGHTS["capacity"]) * congestion_factor
    )
    congestion_penalty = float(s.get("congestion_penalty", 0.0))
    if congestion_penalty:
        cost *= 1.0 + congestion_penalty * congestion
    if congestion > float(s.get("avoid_threshold", 1.0)):
        cost *= _AVOID_MULTIPLIER
    road_class_bias = float(s.get("road_class_bias", 0.0))
    if road_class_bias:
        hw = road.highway.split(",")[0].strip().strip("[]'\" ")
        if hw in _MAJOR_HIGHWAYS:
            cost *= max(1e-3, 1.0 - road_class_bias)
        elif hw in _MINOR_HIGHWAYS:
            cost *= 1.0 + road_class_bias
    randomness = float(s.get("randomness", 0.0))
    if randomness:
        cost *= _edge_jitter(u, v, seed, str(s.get("salt", "")), randomness)
    if avoid_circles:
        vx, vy = network.node_xy(v)
        for cx, cy, r in avoid_circles:
            if (vx - cx) ** 2 + (vy - cy) ** 2 <= r * r:
                cost *= _AVOID_MULTIPLIER
                break
    return max(cost, 1e-3)


class DestinationTrees:
    """Reverse shortest-path trees for one strategy, reused across destinations.

    Link costs are fixed at construction. Each destination needs one Dijkstra run on the transposed graph,
    after which every origin reads its path from the predecessors.
    """

    def __init__(self, network: RoadNetwork, strategy: dict[str, Any], seed: int = 0,
                 avoid_circles=None) -> None:
        import numpy as np
        from scipy.sparse import csr_matrix

        self._idx = network._id_to_idx
        self._node_ids = network._node_ids
        s = {**strategy, "salt": ""}  # fixed salt: vehicles share the tree, so no per-vehicle jitter
        n = len(self._node_ids)
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        for (u, v), road in network.roads.items():
            ui = self._idx.get(u)
            vi = self._idx.get(v)
            if ui is None or vi is None:
                continue
            rows.append(ui)
            cols.append(vi)
            data.append(_edge_cost(network, u, v, road, s, seed, avoid_circles))
        csr = csr_matrix(
            (np.asarray(data, dtype=float), (np.asarray(rows), np.asarray(cols))),
            shape=(n, n),
        )
        # Transposed, so that a search from the destination gives the paths toward it.
        self._csr_t = csr.T.tocsr()
        self._pred_cache: dict[int, Any] = {}

    def _predecessors(self, dest_idx: int):
        from scipy.sparse.csgraph import dijkstra

        pred = self._pred_cache.get(dest_idx)
        if pred is None:
            _, pred = dijkstra(self._csr_t, directed=True, indices=dest_idx,
                               return_predecessors=True)
            self._pred_cache[dest_idx] = pred
        return pred

    def paths_to(self, dest_node: str, origins) -> dict[str, list[str]]:
        """Return {origin: path to dest_node}; the path is [] if either node is unknown or unreachable."""
        d = self._idx.get(dest_node)
        if d is None:
            return {o: [] for o in set(origins)}
        pred = self._predecessors(d)
        out: dict[str, list[str]] = {}
        lim = len(self._node_ids) + 1
        for o in set(origins):
            oi = self._idx.get(o)
            if oi is None:
                out[o] = []
                continue
            if oi == d:
                out[o] = [o]
                continue
            path = [o]
            cur = oi
            ok = True
            guard = 0
            while cur != d:
                p = int(pred[cur])
                if p < 0:  # unreachable
                    ok = False
                    break
                cur = p
                path.append(self._node_ids[cur])
                guard += 1
                if guard > lim:  # safeguard against a cycle; should not happen
                    ok = False
                    break
            out[o] = path if ok else []
        return out
