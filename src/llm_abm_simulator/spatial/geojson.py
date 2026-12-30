"""Convert roads to WGS84 GeoJSON for the frontend's static road layer.

District boundaries come from ``gis_loader.load_towns_geojson``.
"""

from __future__ import annotations

from typing import Any

from .road_network import RoadNetwork


# Drawn by default; sending the full network would mean tens of thousands of polylines. Routing still uses
# every road.
_MAJOR_HIGHWAYS = {"motorway", "trunk", "primary", "secondary", "tertiary",
                   "motorway_link", "trunk_link", "primary_link", "secondary_link"}


def roads_to_geojson(network: RoadNetwork, only_major: bool = True) -> dict[str, Any]:
    """Return the roads as a FeatureCollection of LineStrings.

    The ``road_id`` property lets the frontend apply live colours to each road.

    Args:
        only_major: limit the output to major roads.
    """
    features: list[dict[str, Any]] = []
    for road in network.all_roads():
        geom = road.geometry_wgs84
        if geom is None:
            continue
        if only_major and road.highway.split(",")[0].strip().strip("[]'\" ") not in _MAJOR_HIGHWAYS:
            continue
        features.append({
            "type": "Feature",
            "geometry": geom.__geo_interface__,
            "properties": {
                "road_id": road.road_id,
                "highway": road.highway,
                "capacity": road.capacity,
            },
        })
    return {"type": "FeatureCollection", "features": features}
