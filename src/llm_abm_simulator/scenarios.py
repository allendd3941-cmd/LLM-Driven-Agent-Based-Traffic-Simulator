"""Registry of scenarios, the interchangeable spatial inputs of a simulation.

Scenarios for other cities are written by ``spatial/build_scenario.py`` or uploaded in the UI. The active
scenario is global to the process; the engine must be reinitialized after switching.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

from . import config

logger = logging.getLogger(__name__)

SCENARIOS_DIR = config.DATA_DIR / "scenarios"  # scenario manifests (*.json)


@dataclass(frozen=True)
class Scenario:
    key: str
    name: str
    county_filter: str = "臺南|台南"  # regex on the county name; the shapefile covers all of Taiwan
    road_graphml: Path = config.ROAD_GRAPHML
    population_csv: Path = config.TOWN_POPULATION_CSV
    signals_json: Path = config.DATA_DIR / "tainan_signals.json"  # may be missing: no signals
    dest_lat: float | None = None  # event destination (WGS84); None = config.STADIUM_SHP
    dest_lng: float | None = None
    dest_town: str = "安定區"
    center_lat: float = 23.06  # initial map view
    center_lng: float = 120.23
    zoom: int = 12

    def to_summary(self) -> dict:
        return {"key": self.key, "name": self.name}


_REGISTRY: dict[str, Scenario] = {}
_ACTIVE_KEY: str = "tainan_stadium"


def register(s: Scenario) -> None:
    _REGISTRY[s.key] = s


def active() -> Scenario:
    return _REGISTRY[_ACTIVE_KEY]


def set_active(key: str) -> bool:
    global _ACTIVE_KEY
    if key in _REGISTRY:
        _ACTIVE_KEY = key
        logger.info("切換場景 → %s（%s）", key, _REGISTRY[key].name)
        return True
    return False


def all_summaries() -> list[dict]:
    return [s.to_summary() for s in _REGISTRY.values()]


def register_manifest(d: dict) -> Scenario:
    """Build a Scenario from a manifest dict and register it."""
    s = Scenario(
        key=d["key"], name=d.get("name", d["key"]),
        county_filter=d.get("county_filter", "臺南|台南"),
        road_graphml=Path(d["road_graphml"]),
        population_csv=Path(d.get("population_csv", config.TOWN_POPULATION_CSV)),
        signals_json=Path(d["signals_json"]) if d.get("signals_json") else config.DATA_DIR / "_none_.json",
        dest_lat=d.get("dest_lat"), dest_lng=d.get("dest_lng"),
        dest_town=d.get("dest_town", ""),
        center_lat=d.get("center_lat", 23.06), center_lng=d.get("center_lng", 120.23),
        zoom=d.get("zoom", 12),
    )
    register(s)
    return s


def validate_dest(lat, lng) -> tuple[float | None, float | None]:
    """Return the destination as floats, or (None, None) for the default; raise ValueError if invalid."""
    if lat is None and lng is None:
        return None, None
    try:
        la, ln = float(lat), float(lng)
    except (TypeError, ValueError):
        raise ValueError("dest_lat / dest_lng 須為數值") from None
    if not (math.isfinite(la) and math.isfinite(ln) and -90 <= la <= 90 and -180 <= ln <= 180):
        raise ValueError("dest_lat / dest_lng 超出範圍")
    return la, ln


def _load_manifests() -> None:
    """Register every manifest in SCENARIOS_DIR; built-in keys and invalid files are skipped."""
    if not SCENARIOS_DIR.exists():
        return
    for p in sorted(SCENARIOS_DIR.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if d.get("key") in BUILTIN_KEYS:
                logger.warning("場景 manifest %s 使用內建 key，略過", p)
                continue
            validate_dest(d.get("dest_lat"), d.get("dest_lng"))
            register_manifest(d)
            logger.info("載入場景 manifest：%s", p.stem)
        except (OSError, KeyError, ValueError, json.JSONDecodeError) as e:
            logger.warning("場景 manifest 解析失敗 %s：%s", p, e)


# Built-in scenarios
register(Scenario(key="tainan_stadium", name="Tainan Asia-Pacific Stadium (default)", dest_town="安定區"))
# Same city with the event at Tainan Station, which changes the OD pattern and congestion
register(Scenario(key="tainan_station", name="Tainan Station (demo event)",
                  dest_lat=22.9971, dest_lng=120.2128, dest_town="東區",
                  center_lat=23.00, center_lng=120.21, zoom=13))
BUILTIN_KEYS = frozenset(_REGISTRY)  # uploads and manifests cannot override these
_load_manifests()
