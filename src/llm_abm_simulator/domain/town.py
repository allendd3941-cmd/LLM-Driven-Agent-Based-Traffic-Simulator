"""District data model (TOWN_MOI polygon).

Fields come from the TOWN_MOI DBF; spatial.gis_loader keeps only the districts of the active scenario's
county.
"""

from __future__ import annotations

from dataclasses import dataclass

from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry


@dataclass
class Town:
    """One district."""

    town_name: str  # TOWNNAME, e.g. 東區
    county_name: str = ""  # COUNTYNAME, e.g. 臺南市
    town_id: str = ""
    town_code: str = ""
    town_eng: str = ""
    county_id: str = ""
    county_code: str = ""
    population: float = 0.0  # weight in the gravity model; 0 means no data

    # Geometry and centroid in EPSG:3826 metres, used for distances and point-in-district tests
    geometry_metric: BaseGeometry | None = None
    centroid_metric: Point | None = None

    def contains_point(self, point: Point) -> bool:
        """Return whether a point (EPSG:3826) lies in this district, boundary included."""
        if self.geometry_metric is None:
            return False
        return self.geometry_metric.covers(point)
