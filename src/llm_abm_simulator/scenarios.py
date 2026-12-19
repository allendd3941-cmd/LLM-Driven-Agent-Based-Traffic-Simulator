"""scenarios.py — 場景（圖層）抽象與登錄表：可抽換的模擬場景。

場景＝模擬需要的所有空間輸入：
  - county_filter：行政區界要保留哪個縣市（TOWN_MOI 為全台，用此篩選）
  - road_graphml：路網（OSM graphml）
  - population_csv：各區人口（重力需求生成用）
  - signals_json：號誌 artifact（可無）
  - dest_lat/lng + dest_town：事件目的地（None → 用內建球場 shapefile）
  - center/zoom：前端地圖初始視角

預設＝台南亞太棒球場。新城市由 ``spatial/build_scenario.py`` 產生或由 UI 上傳。
active 場景為 process 全域（單人 demo；切換後重新初始化引擎）。
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

from . import config

logger = logging.getLogger(__name__)

SCENARIOS_DIR = config.DATA_DIR / "scenarios"   # builder 產生的場景 manifest（*.json）放這


@dataclass(frozen=True)
class Scenario:
    key: str
    name: str
    county_filter: str = "臺南|台南"
    road_graphml: Path = config.ROAD_GRAPHML
    population_csv: Path = config.TOWN_POPULATION_CSV
    signals_json: Path = config.DATA_DIR / "tainan_signals.json"
    dest_lat: float | None = None        # None → 用 STADIUM_SHP
    dest_lng: float | None = None
    dest_town: str = "安定區"
    center_lat: float = 23.06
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
    """由 manifest dict 建立並註冊一個 Scenario（builder 產生 / UI 上傳共用）。"""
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
    """目的地座標：兩者皆無（用預設球場）或皆為範圍內的有限數值；否則 ValueError。"""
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
    """讀 data/scenarios/*.json（builder / UI 上傳產生）並註冊。"""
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


# ---- 內建場景 ----
# 預設：台南亞太棒球場（dest_lat/lng=None → 用 STADIUM_SHP）
register(Scenario(key="tainan_stadium", name="Tainan Asia-Pacific Stadium (default)", dest_town="安定區"))
# 示範：同城換事件地點（台南火車站 → 不同 OD/壅塞）
register(Scenario(key="tainan_station", name="Tainan Station (demo event)",
                  dest_lat=22.9971, dest_lng=120.2128, dest_town="東區",
                  center_lat=23.00, center_lng=120.21, zoom=13))
BUILTIN_KEYS = frozenset(_REGISTRY)   # 上傳 / manifest 不可覆蓋
_load_manifests()
