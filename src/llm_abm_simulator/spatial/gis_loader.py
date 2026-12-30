"""Load GIS source data: districts, event destination, county boundary and default detectors.

Distances use EPSG:3826 (metres); the frontend map uses WGS84.
"""

from __future__ import annotations

import logging

import geopandas as gpd
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

from .. import config
from .. import scenarios
from ..domain.town import Town

logger = logging.getLogger(__name__)

# TOWN_MOI column names vary between source versions.
_TOWNNAME_COLS = ("TOWNNAME", "TownName", "townname", "TOWN_NAME")
_COUNTYNAME_COLS = ("COUNTYNAME", "CountyName", "countyname", "COUNTY_NAM")


def _first_col(gdf: gpd.GeoDataFrame, candidates: tuple[str, ...]) -> str | None:
    for col in candidates:
        if col in gdf.columns:
            return col
    return None


def _load_population(path=None) -> dict[str, float]:
    """Read the population CSV as {town_name: population}.

    Returns {} if the file is missing or unreadable; the gravity model then falls back.
    """
    path = path or config.TOWN_POPULATION_CSV
    if not path.exists():
        logger.info("找不到人口檔 %s，重力模型將回退（面積代理或停用）。", path)
        return {}
    try:
        import csv
        pops: dict[str, float] = {}
        with path.open("r", encoding="utf-8") as f:
            for row in csv.reader(f):
                if not row or row[0].lstrip().startswith("#") or row[0].strip() == "town_name":
                    continue
                if len(row) >= 2:
                    try:
                        pops[row[0].strip()] = float(row[1])
                    except ValueError:
                        continue
        logger.info("載入人口資料 %d 區", len(pops))
        return pops
    except OSError as e:
        logger.warning("讀取人口檔失敗：%s", e)
        return {}


def load_towns(cfg: config.SimulationConfig | None = None) -> list[Town]:
    """Load the districts of the active scenario's county, with metric geometry and centroid."""
    cfg = cfg or config.DEFAULT_CONFIG
    logger.info("載入行政區界: %s", config.TOWN_SHP)
    gdf = gpd.read_file(str(config.TOWN_SHP), encoding="utf-8")

    # Distances need EPSG:3826, which TOWN_MOI already uses.
    if gdf.crs is None:
        gdf = gdf.set_crs(config.CRS_METRIC, allow_override=True)
    elif gdf.crs.to_epsg() != 3826:
        gdf = gdf.to_crs(config.CRS_METRIC)

    county_col = _first_col(gdf, _COUNTYNAME_COLS)
    town_col = _first_col(gdf, _TOWNNAME_COLS)
    if town_col is None:
        raise ValueError(f"TOWN_MOI 找不到行政區名稱欄位，現有欄位: {list(gdf.columns)}")

    # TOWN_MOI covers all of Taiwan.
    scn = scenarios.active()
    if county_col is not None:
        gdf = gdf[gdf[county_col].astype(str).str.contains(scn.county_filter, na=False)].copy()
    logger.info("篩出行政區 %d 個（county_filter=%s）", len(gdf), scn.county_filter)

    populations = _load_population(scn.population_csv)
    towns: list[Town] = []
    for _, row in gdf.iterrows():
        geom: BaseGeometry = row.geometry
        name = str(row[town_col])
        towns.append(
            Town(
                town_name=name,
                county_name=str(row[county_col]) if county_col else cfg.county_name,
                town_id=str(row.get("TOWNID", "")),
                town_code=str(row.get("TOWNCODE", "")),
                town_eng=str(row.get("TOWNENG", "")),
                county_id=str(row.get("COUNTYID", "")),
                county_code=str(row.get("COUNTYCODE", "")),
                population=populations.get(name, 0.0),
                geometry_metric=geom,
                centroid_metric=geom.centroid,
            )
        )
    return towns


def load_towns_geojson() -> dict:
    """Return the active county's districts as WGS84 GeoJSON for the frontend boundary layer."""
    gdf = gpd.read_file(str(config.TOWN_SHP), encoding="utf-8")
    if gdf.crs is None:
        gdf = gdf.set_crs(config.CRS_METRIC, allow_override=True)
    county_col = _first_col(gdf, _COUNTYNAME_COLS)
    if county_col is not None:
        gdf = gdf[gdf[county_col].astype(str).str.contains(scenarios.active().county_filter, na=False)].copy()
    town_col = _first_col(gdf, _TOWNNAME_COLS)
    # Keep only the names, to keep the payload small.
    keep = [c for c in (town_col, county_col) if c]
    gdf = gdf[keep + ["geometry"]].rename(columns={town_col: "town_name"})
    gdf = gdf.to_crs(config.CRS_WGS84)
    import json
    return json.loads(gdf.to_json())


def load_stadium_point() -> tuple[Point, tuple[float, float]]:
    """Return the event destination as (EPSG:3826 point, WGS84 (lat, lng)).

    Uses the scenario's dest_lat/dest_lng if set, otherwise the bundled stadium shapefile.
    """
    scn = scenarios.active()
    if scn.dest_lat is not None and scn.dest_lng is not None:
        from pyproj import Transformer
        to_m = Transformer.from_crs(config.CRS_WGS84, config.CRS_METRIC, always_xy=True)
        x, y = to_m.transform(scn.dest_lng, scn.dest_lat)
        logger.info("場景目的地：%s (%.5f, %.5f)", scn.name, scn.dest_lat, scn.dest_lng)
        return Point(x, y), (scn.dest_lat, scn.dest_lng)

    logger.info("載入球場固定終點: %s", config.STADIUM_SHP)
    gdf = gpd.read_file(str(config.STADIUM_SHP), encoding="utf-8")
    if gdf.crs is None:
        gdf = gdf.set_crs(config.CRS_METRIC, allow_override=True)

    metric = gdf.to_crs(config.CRS_METRIC).geometry.iloc[0]
    wgs = gdf.to_crs(config.CRS_WGS84).geometry.iloc[0]
    return metric, (wgs.y, wgs.x)


def load_default_detectors(path=None) -> list[dict]:
    """Load the default detectors: the 55 real cameras within 5 km of the stadium used for validation.

    Reads ``data/validation_cameras.csv`` as ``[{lat, lng, ext_id, ext_name}, ...]``. ``ext_id`` is the
    camera UUID (device_group_id in the observed data). Returns [] if the file is missing or unreadable.
    """
    path = path or config.VALIDATION_CAMERAS_CSV
    if not path.exists():
        logger.info("找不到預設偵測器檔 %s，啟動時不放置預設監測器。", path)
        return []
    import csv
    out: list[dict] = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    lat = float(row["lat"])
                    lng = float(row["lon"])
                except (KeyError, ValueError):
                    continue
                out.append({
                    "lat": lat,
                    "lng": lng,
                    "ext_id": (row.get("device_group_id") or "").strip(),
                    "ext_name": (row.get("camera_name") or "").strip(),
                })
        logger.info("載入預設偵測器 %d 台（驗證用真實監視器）", len(out))
        return out
    except OSError as e:
        logger.warning("讀取預設偵測器檔失敗：%s", e)
        return []


def load_county_boundary_wgs84() -> BaseGeometry:
    """Return the active county's boundary as one WGS84 polygon, which bounds the OSM download."""
    logger.info("載入縣界（OSM 下載邊界）: %s", config.TOWN_SHP)
    gdf = gpd.read_file(str(config.TOWN_SHP), encoding="utf-8")
    if gdf.crs is None:
        gdf = gdf.set_crs(config.CRS_METRIC, allow_override=True)
    county_col = _first_col(gdf, _COUNTYNAME_COLS)
    if county_col is not None:
        gdf = gdf[gdf[county_col].astype(str).str.contains(scenarios.active().county_filter, na=False)].copy()
    gdf = gdf.to_crs(config.CRS_WGS84)
    return gdf.geometry.union_all()
