"""Build the signal artifact (network node to phase settings) from a shapefile of signal points.

    python -m llm_abm_simulator.spatial.build_signals

A node of ``data/tainan_roads.graphml`` with a signal point within ``snap_threshold_m`` becomes a
signalised intersection, which also merges the several signal heads of one intersection. Approaches are
split into two phase groups (along and across a road axis), and each node gets a deterministic offset.

The result, ``data/tainan_signals.json``, is committed; the raw shapefile is not needed at runtime.
Tainan publishes no signal timing, so cycle and yellow are synthetic values from ``[signals]``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math

import networkx as nx
import numpy as np

from .. import config
from .signals import _GROUP_HALF_WIDTH  # same threshold as the runtime grouping

logger = logging.getLogger(__name__)

# Signal points (EPSG:4326)
SIGNAL_SHP = config.DATA_DIR / "traffic_light" / "shapefile" / "traffic_light_points.shp"
SIGNALS_JSON = config.DATA_DIR / "tainan_signals.json"


def _bearing_deg(x0: float, y0: float, x1: float, y1: float) -> float:
    """Return the direction from (x0, y0) to (x1, y1) in degrees, 0..360, counter-clockwise from +x."""
    return math.degrees(math.atan2(y1 - y0, x1 - x0)) % 360.0


def _node_offset_s(node_id: str, cycle_s: int) -> int:
    """Hash the node id to an offset in [0, cycle_s), so that neighbouring signals are not in step."""
    h = int(hashlib.md5(node_id.encode("utf-8")).hexdigest(), 16)
    return h % max(1, cycle_s)


def build_signals(snap_threshold_m: float = 40.0, base_cycle_s: int = 90) -> dict:
    """Build the signal artifact as a dict."""
    import geopandas as gpd
    from scipy.spatial import cKDTree

    # Network nodes
    graph = nx.read_graphml(str(config.ROAD_GRAPHML))
    node_ids = list(graph.nodes())
    xy = np.array([[float(graph.nodes[n]["x_m"]), float(graph.nodes[n]["y_m"])] for n in node_ids])
    latlng = {n: (float(graph.nodes[n]["lat"]), float(graph.nodes[n]["lng"])) for n in node_ids}
    logger.info("路網節點 %d", len(node_ids))

    # Signal points near the network (bounding box plus the snap threshold), to save memory
    logger.info("讀號誌點位：%s", SIGNAL_SHP)
    pts = gpd.read_file(str(SIGNAL_SHP))
    pts = pts.to_crs(config.CRS_METRIC)
    minx, miny = xy.min(axis=0) - snap_threshold_m
    maxx, maxy = xy.max(axis=0) + snap_threshold_m
    px = pts.geometry.x.to_numpy()
    py = pts.geometry.y.to_numpy()
    in_bbox = (px >= minx) & (px <= maxx) & (py >= miny) & (py <= maxy)
    sig_xy = np.column_stack([px[in_bbox], py[in_bbox]])
    logger.info("bbox 內號誌點 %d / %d", len(sig_xy), len(pts))

    # Nodes within the snap threshold of a signal point
    if len(sig_xy) == 0:
        raise RuntimeError("bbox 內沒有號誌點，請確認 shapefile 與路網範圍一致")
    tree = cKDTree(sig_xy)
    dist, _ = tree.query(xy, k=1)
    signalized_idx = [i for i, d in enumerate(dist) if d <= snap_threshold_m]
    logger.info("號誌路口節點 %d（門檻 %.0fm）", len(signalized_idx), snap_threshold_m)

    # Phase axis and offset of each signalised node
    signals: dict[str, dict] = {}
    skipped_minor = 0
    for i in signalized_idx:
        node = node_ids[i]
        nx_m, ny_m = xy[i]
        # Approach directions modulo 180, so that opposite approaches share an axis.
        axes: list[float] = []
        for u in graph.predecessors(node):
            ux, uy = float(graph.nodes[u]["x_m"]), float(graph.nodes[u]["y_m"])
            axes.append(_bearing_deg(ux, uy, nx_m, ny_m) % 180.0)
        # Without inbound edges, use the outbound directions.
        if not axes:
            for w in graph.successors(node):
                wx, wy = float(graph.nodes[w]["x_m"]), float(graph.nodes[w]["y_m"])
                axes.append(_bearing_deg(nx_m, ny_m, wx, wy) % 180.0)
        if not axes:
            skipped_minor += 1
            continue
        ref_axis = float(axes[0])
        # Two-phase only if the runtime grouping puts approaches in both groups. Otherwise the unused phase
        # would halve the throughput of the other one.
        groups = {0 if _circ_dist_180(a, ref_axis) <= _GROUP_HALF_WIDTH else 1 for a in axes}
        two_phase = len(groups) > 1
        lat, lng = latlng[node]
        signals[node] = {
            "lat": round(lat, 6),
            "lng": round(lng, 6),
            "ax": round(ref_axis, 1),  # axis of phase group 0 (degrees, 0..180); group 1 is perpendicular
            "off": _node_offset_s(node, base_cycle_s),  # offset in seconds
            "two": bool(two_phase),  # False: one-way or ramp node, always green for vehicles
        }

    artifact = {
        "meta": {
            "snap_threshold_m": snap_threshold_m,
            "base_cycle_s": base_cycle_s,
            "count": len(signals),
            "two_phase_count": sum(1 for s in signals.values() if s["two"]),
            "synthetic_timing": True,
            "note": "Tainan publishes no phase timing: cycle and yellow come from [signals] in "
                    "config/simulation.toml; this file holds only nodes, phase axes and offsets.",
        },
        "signals": signals,
    }
    logger.info("號誌 artifact：%d 節點（兩相位 %d，跳過無邊 %d）",
                len(signals), artifact["meta"]["two_phase_count"], skipped_minor)
    return artifact


def _circ_dist_180(a: float, b: float) -> float:
    """Return the angular distance modulo 180 (0..90)."""
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def main() -> None:
    parser = argparse.ArgumentParser(description="建立號誌相位 artifact（tainan_signals.json）")
    parser.add_argument("--threshold", type=float, default=40.0, help="號誌 snap 到節點的距離門檻（公尺）")
    parser.add_argument("--cycle", type=int, default=90, help="offset 雜湊基準週期秒（不影響 runtime 週期）")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    artifact = build_signals(snap_threshold_m=args.threshold, base_cycle_s=args.cycle)
    SIGNALS_JSON.parent.mkdir(parents=True, exist_ok=True)
    SIGNALS_JSON.write_text(json.dumps(artifact, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已寫出 {SIGNALS_JSON}（{artifact['meta']['count']} 號誌節點，"
          f"兩相位 {artifact['meta']['two_phase_count']}）")


if __name__ == "__main__":
    main()
