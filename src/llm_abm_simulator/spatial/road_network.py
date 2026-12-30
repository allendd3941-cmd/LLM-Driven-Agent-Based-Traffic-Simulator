"""Road network construction and spatial queries.

The network comes from the first source that works:

1. The scenario's graphml (default ``data/tainan_roads.graphml``, git-ignored).
2. An OSMnx download of the county's drivable roads, saved as graphml (first run, needs network access).
3. A deterministic synthetic grid over the county bounds.

The graphml holds only scalar attributes; edge geometry is stored as WKT and restored on load.
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path

import networkx as nx
import numpy as np
from shapely import wkt as shapely_wkt
from shapely.geometry import LineString

from .. import config
from ..domain.road import Road

logger = logging.getLogger(__name__)

def _spec_for(highway: str) -> dict[str, float]:
    """Return speeds (km/h) and lanes for an OSM highway type, from [highway_specs]."""
    # The tag may be a list rendered as a string; use its first entry.
    key = highway.split(",")[0].strip().strip("[]'\" ") if highway else ""
    return config.HIGHWAY_SPECS.get(key, config.DEFAULT_HIGHWAY_SPEC)


def _first_number(raw: object) -> float | None:
    """Return the first number in an OSM tag value such as 50, "50" or "2;3", or None.

    For a list, return the largest number found.
    """
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, list):
        nums = [n for n in (_first_number(x) for x in raw) if n is not None]
        return max(nums) if nums else None
    m = re.search(r"\d+(?:\.\d+)?", str(raw))
    return float(m.group()) if m else None


def _parse_lanes(data: dict, spec: dict[str, float]) -> float:
    """Return lanes per direction from OSM ``lanes``, or the road-class default if missing.

    OSM usually counts both directions, so two-way roads get half (rounded, at least 1).
    Limitation: the lanes:forward and lanes:backward tags are ignored.
    """
    val = _first_number(data.get("lanes"))
    if val is None or val <= 0:
        return float(spec.get("lanes", 1.0))
    oneway = data.get("oneway")
    is_oneway = oneway in (True, "yes", "true", "1", 1)
    if not is_oneway:
        val = max(1.0, round(val / 2.0))
    return float(val)


def _resolve_speeds(data: dict, spec: dict[str, float]) -> tuple[float, float]:
    """Return (speed_car, speed_moto) in km/h from OSM ``maxspeed``, or the road-class values if missing.

    Motorcycle speed keeps the car/motorcycle ratio of the road class. Values in mph are converted, and
    speeds are capped at 130 to limit outliers.
    """
    class_car = float(spec.get("speed_car", 40.0))
    class_moto = float(spec.get("speed_moto", 35.0))
    raw = data.get("maxspeed")
    v = _first_number(raw)
    if v is None or v <= 0:
        return class_car, class_moto
    if "mph" in str(raw).lower():
        v *= 1.60934
    v = min(v, 130.0)
    ratio = (class_moto / class_car) if class_car > 0 else 0.85
    return float(round(v, 1)), float(round(v * ratio, 1))


class RoadNetwork:
    """Directed road graph and its Road objects, with the spatial queries the simulation needs."""

    def __init__(self, graph: nx.DiGraph, roads: dict[tuple[str, str], Road]) -> None:
        self.graph = graph
        # (u, v) -> Road, one per graph edge
        self.roads = roads

        # Node coordinates as an array, for vectorised nearest-node queries
        self._node_ids: list[str] = list(graph.nodes())
        self._xy = np.array(
            [[graph.nodes[n]["x_m"], graph.nodes[n]["y_m"]] for n in self._node_ids],
            dtype=float,
        )
        self._id_to_idx = {n: i for i, n in enumerate(self._node_ids)}
        logger.info("路網就緒：%d 節點 / %d 邊", graph.number_of_nodes(), graph.number_of_edges())

    def node_xy(self, node: str) -> tuple[float, float]:
        """Return the node position in EPSG:3826 metres."""
        d = self.graph.nodes[node]
        return d["x_m"], d["y_m"]

    def node_latlng(self, node: str) -> tuple[float, float]:
        d = self.graph.nodes[node]
        return d["lat"], d["lng"]

    def nearest_node(self, x_m: float, y_m: float) -> str:
        """Return the node nearest to a point in EPSG:3826 metres."""
        d2 = (self._xy[:, 0] - x_m) ** 2 + (self._xy[:, 1] - y_m) ** 2
        return self._node_ids[int(np.argmin(d2))]

    def road_between(self, u: str, v: str) -> Road | None:
        return self.roads.get((u, v))

    def all_roads(self) -> list[Road]:
        return list(self.roads.values())

    def reset_flows(self) -> None:
        """Reset flow, congestion and weight on every road."""
        for road in self.roads.values():
            road.current_flow = 0
            road.congestion_proxy = 0.0
            road.weight = max(road.length, 1.0)


# Loading
def load_road_network(cfg: config.SimulationConfig | None = None) -> RoadNetwork:
    """Load the active scenario's network, falling back as described in the module docstring."""
    cfg = cfg or config.DEFAULT_CONFIG
    from .. import scenarios
    graphml_path = scenarios.active().road_graphml

    if graphml_path.exists():
        logger.info("讀取 bundle 路網: %s", graphml_path)
        try:
            return _from_graphml(graphml_path)
        except Exception as e:  # noqa: BLE001
            logger.warning("bundle 路網讀取失敗（%s），改用其他來源", e)

    if cfg.allow_osm_download:
        try:
            graph = build_osm_graph()
            save_graphml(graph, graphml_path)
            return _wrap(graph)
        except Exception as e:  # noqa: BLE001
            logger.warning("OSM 下載失敗（%s），改用 synthetic 路網", e)

    logger.info("使用 synthetic 路網（fallback）")
    return _wrap(build_synthetic_graph(cfg))


# OSM network
def build_osm_graph() -> nx.DiGraph:
    """Download the county's drivable roads with OSMnx and convert them to the project's graph."""
    import osmnx as ox  # lazy import: not needed when a graphml exists

    from . import gis_loader

    polygon = gis_loader.load_county_boundary_wgs84()
    logger.info("OSMnx 下載全縣 drivable 道路（全台南市 37 區）…")
    g_osm = ox.graph_from_polygon(polygon, network_type="drive")
    g = _convert_osm_graph(g_osm)
    return _largest_scc(g)


def _largest_scc(g: nx.DiGraph) -> nx.DiGraph:
    """Keep the largest strongly connected component, so that every node pair has a path."""
    if g.number_of_nodes() == 0:
        return g
    largest = max(nx.strongly_connected_components(g), key=len)
    sub = g.subgraph(largest).copy()
    logger.info("保留最大強連通分量：%d/%d 節點", sub.number_of_nodes(), g.number_of_nodes())
    return sub


def _convert_osm_graph(g_osm: nx.MultiDiGraph) -> nx.DiGraph:
    """Convert an OSMnx graph to the project's graph (metric and WGS84 nodes, Road attributes on edges)."""
    from pyproj import Transformer

    to_m = Transformer.from_crs(config.CRS_WGS84, config.CRS_METRIC, always_xy=True)
    g = nx.DiGraph()

    for n, data in g_osm.nodes(data=True):
        lng, lat = float(data["x"]), float(data["y"])
        x_m, y_m = to_m.transform(lng, lat)
        g.add_node(str(n), lat=lat, lng=lng, x_m=x_m, y_m=y_m)

    for u, v, data in g_osm.edges(data=True):
        su, sv = str(u), str(v)
        if g.has_edge(su, sv):
            continue
        highway = data.get("highway", "")
        if isinstance(highway, list):
            highway = highway[0] if highway else ""
        spec = _spec_for(str(highway))
        length = float(data.get("length", 0.0)) or _node_dist(g, su, sv)
        # Use the OSM curve if present, otherwise a straight line.
        geom = data.get("geometry")
        if geom is None:
            geom = LineString([(g.nodes[su]["lng"], g.nodes[su]["lat"]),
                               (g.nodes[sv]["lng"], g.nodes[sv]["lat"])])
        name = data.get("name", "")
        if isinstance(name, list):
            name = name[0] if name else ""
        # OSM lanes and speed limits where tagged, otherwise the road-class defaults.
        lanes = _parse_lanes(data, spec)
        speed_car, speed_moto = _resolve_speeds(data, spec)
        g.add_edge(
            su, sv,
            road_id=f"{su}_{sv}",
            length=length,
            highway=str(highway),
            road_name=str(name),
            speed_car=speed_car,
            speed_moto=speed_moto,
            lanes=lanes,
            capacity=max(1.0, lanes) * 12.0,
            wkt=geom.wkt,
        )
    logger.info("OSM 路網轉換完成：%d 節點 / %d 邊", g.number_of_nodes(), g.number_of_edges())
    return g


def _node_dist(g: nx.DiGraph, u: str, v: str) -> float:
    ux, uy = g.nodes[u]["x_m"], g.nodes[u]["y_m"]
    vx, vy = g.nodes[v]["x_m"], g.nodes[v]["y_m"]
    return math.hypot(ux - vx, uy - vy)


# Synthetic network
def build_synthetic_graph(cfg: config.SimulationConfig) -> nx.DiGraph:
    """Build a deterministic grid of two-way roads over the county bounds."""
    from pyproj import Transformer
    from . import gis_loader

    try:
        bounds = gis_loader.load_county_boundary_wgs84().bounds  # (min_lng, min_lat, max_lng, max_lat)
    except Exception:  # noqa: BLE001
        bounds = (120.10, 22.95, 120.30, 23.15)

    to_m = Transformer.from_crs(config.CRS_WGS84, config.CRS_METRIC, always_xy=True)
    minx, miny, maxx, maxy = bounds
    n = max(3, cfg.synthetic_grid_size)
    lngs = np.linspace(minx, maxx, n)
    lats = np.linspace(miny, maxy, n)

    g = nx.DiGraph()
    ids = [[f"g_{i}_{j}" for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(n):
            lng, lat = float(lngs[j]), float(lats[i])
            x_m, y_m = to_m.transform(lng, lat)
            g.add_node(ids[i][j], lat=lat, lng=lng, x_m=x_m, y_m=y_m)

    spec = config.HIGHWAY_SPECS.get("secondary", config.DEFAULT_HIGHWAY_SPEC)

    def _link(a: str, b: str) -> None:
        length = _node_dist(g, a, b)
        geom = LineString([(g.nodes[a]["lng"], g.nodes[a]["lat"]),
                           (g.nodes[b]["lng"], g.nodes[b]["lat"])])
        lanes = float(spec.get("lanes", 2))
        for u, v in ((a, b), (b, a)):
            g.add_edge(u, v, road_id=f"{u}_{v}", length=length, highway="secondary",
                       road_name="synthetic", speed_car=spec["speed_car"],
                       speed_moto=spec["speed_moto"], lanes=lanes,
                       capacity=max(1.0, lanes) * 12.0, wkt=geom.wkt)

    for i in range(n):
        for j in range(n):
            if j + 1 < n:
                _link(ids[i][j], ids[i][j + 1])
            if i + 1 < n:
                _link(ids[i][j], ids[i + 1][j])
    logger.info("synthetic 路網完成：%d 節點 / %d 邊", g.number_of_nodes(), g.number_of_edges())
    return g


# Graphml storage
def save_graphml(graph: nx.DiGraph, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, str(path))
    logger.info("路網已存成 graphml: %s", path)


# Parsed graph, shared across sessions and resets. It is read-only during simulation; flows live in each
# engine's own Road objects. The mtime in the key invalidates it when the file is rebuilt, and only the
# latest graph is kept.
_GRAPH_CACHE: dict[tuple[str, float], nx.DiGraph] = {}


def _parse_graphml(path: Path) -> nx.DiGraph:
    graph = nx.read_graphml(str(path))
    # Coordinates may be read back as strings, depending on the declared attribute type.
    for _, d in graph.nodes(data=True):
        for k in ("lat", "lng", "x_m", "y_m"):
            d[k] = float(d[k])
    return graph


def _from_graphml(path: Path) -> RoadNetwork:
    if not config.SCALING_CONFIG.cache_network:
        return _wrap(_parse_graphml(path))
    key = (str(path), path.stat().st_mtime)
    graph = _GRAPH_CACHE.get(key)
    if graph is None:
        graph = _parse_graphml(path)
        _GRAPH_CACHE.clear()
        _GRAPH_CACHE[key] = graph
        logger.info("graphml 解析並快取：%s", path)
    else:
        logger.info("graphml 命中快取（跳過 XML 解析）：%s", path)
    return _wrap(graph)


def _wrap(graph: nx.DiGraph) -> RoadNetwork:
    """Create the Road objects for a graph and wrap both in a RoadNetwork."""
    roads: dict[tuple[str, str], Road] = {}
    for u, v, data in graph.edges(data=True):
        geom = None
        w = data.get("wkt")
        if w:
            try:
                geom = shapely_wkt.loads(w)
            except Exception:  # noqa: BLE001
                geom = None
        highway = str(data.get("highway", ""))
        spec = _spec_for(highway)
        lanes = float(data.get("lanes", spec.get("lanes", 1.0)))
        # Placeholder capacity for the legacy engine (12 per lane); UXsimEngine replaces it with the jam
        # storage (kappa x length).
        roads[(u, v)] = Road(
            road_id=str(data.get("road_id", f"{u}_{v}")),
            node_a=u,
            node_b=v,
            length=float(data.get("length", 0.0)),
            highway=highway,
            highway_type=highway,
            road_name=str(data.get("road_name", "")),
            speed_car=float(data.get("speed_car", 45.0)),
            speed_moto=float(data.get("speed_moto", 35.0)),
            lanes=lanes,
            capacity=max(1.0, lanes) * 12.0,
            geometry_wgs84=geom,
        )
    return RoadNetwork(graph, roads)
