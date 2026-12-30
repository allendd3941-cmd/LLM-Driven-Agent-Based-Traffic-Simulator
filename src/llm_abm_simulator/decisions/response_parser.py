"""Lenient parser for LLM decision responses.

Expected output (see src/llm_server/prompts/decision_making_prompt.txt):

    {"agents": [{"agent name": "...", "action mode": "fast",
                 "vehicle_type": "motorcycle", "reason": "..."}]}

Keys may use spaces or underscores (``"action mode"`` / ``action_mode``) and some have Chinese
aliases. Responses that are not pure JSON (markdown fences, surrounding text, truncation) are
accepted.
"""

from __future__ import annotations

import logging
from typing import Any

from llm_server import json_utils

logger = logging.getLogger(__name__)

# Key aliases per field
_ORIGIN_KEYS = ("origin", "residential_location", "origin_town", "origin_taz", "出發點", "起點")
_MODE_KEYS = ("action_mode", "action mode", "mode", "type")
_VEHICLE_KEYS = ("vehicle_type", "vehicle type", "車種", "vehicle_ownership")
_REASON_KEYS = ("reason", "理由", "原因", "why")
_NAME_KEYS = ("agent name", "agent_name", "name", "profile_name")
_ID_KEYS = ("agent_id", "agent name", "agent_name", "name")
_ROW_LIST_KEYS = ("agents", "decisions", "initial_vehicles", "requested_agents")


# JSON extraction
def coerce_json(body: Any) -> Any:
    """Convert a response body to a Python object.

    Tolerates fences, surrounding text and syntax noise (see llm_server.json_utils). If the array is
    truncated, the complete objects are returned as a list. An unparsable body is returned
    unchanged, which parse_rows treats as no rows.
    """
    if isinstance(body, (dict, list)):
        return body
    if not isinstance(body, str):
        return body

    parsed = json_utils.loads_lenient(body)
    if parsed is not None:
        return parsed
    # Broken or truncated structure: salvage the complete objects.
    salvaged = json_utils.salvage_objects(body)
    if salvaged:
        return salvaged
    return body


# Field normalization
def normalize_town_name(raw: Any, available_towns: list[str], default: str) -> str:
    """Return the first available district name contained in ``raw``, or ``default``.

    Longer names are tried first so that "安南區" is not matched as "南區".
    """
    cleaned = str(raw) if raw is not None else ""
    for town in sorted((t for t in available_towns if t), key=len, reverse=True):
        if town in cleaned:
            return town
    return default


def normalize_vehicle_type(raw: Any, default: str = "car") -> str:
    cleaned = str(raw) if raw is not None else ""
    low = cleaned.lower()
    # Values are car/motorcycle; Chinese labels and English synonyms are also accepted.
    if "機車" in cleaned or any(k in low for k in ("motorcycle", "motorbike", "scooter", "moped")):
        return "motorcycle"
    if "汽車" in cleaned or any(k in low for k in ("car", "automobile", "sedan")):
        return "car"
    dlow = str(default).lower()
    return "motorcycle" if ("機車" in str(default) or "motorcycle" in dlow) else "car"


def _first_key(row: dict, keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in row and str(row[k]).strip() != "":
            return row[k]
    return None


# Row parsing
def parse_row(row: dict, available_towns: list[str], default_origin: str) -> dict[str, Any]:
    """Extract id, name, origin, action_mode, vehicle_type and reason from one agent row."""
    name = _first_key(row, _NAME_KEYS)
    agent_id = _first_key(row, _ID_KEYS)

    origin_raw = _first_key(row, _ORIGIN_KEYS)
    origin = normalize_town_name(origin_raw, available_towns, default_origin) if origin_raw is not None else ""

    mode_raw = _first_key(row, _MODE_KEYS)
    action_mode = ""
    if isinstance(mode_raw, dict):
        action_mode = str(mode_raw.get("mode_name") or mode_raw.get("mode") or "")
    elif mode_raw is not None:
        action_mode = str(mode_raw)

    vt_raw = _first_key(row, _VEHICLE_KEYS)
    vehicle_type = normalize_vehicle_type(vt_raw) if vt_raw is not None else ""

    reason_raw = _first_key(row, _REASON_KEYS)
    reason = str(reason_raw).strip() if reason_raw is not None else ""

    return {
        "agent_id": str(agent_id) if agent_id is not None else "",
        "profile_name": str(name) if name is not None else "",
        "origin_town": origin,
        "action_mode": action_mode,
        "vehicle_type": vehicle_type,
        "reason": reason,
    }


def parse_rows(body: Any, available_towns: list[str], default_origin: str) -> list[dict[str, Any]]:
    """Parse a whole response into a list of agent rows.

    Accepts a dict holding one of ``_ROW_LIST_KEYS``, a list of rows, a single row dict, or a string
    (converted by coerce_json).
    """
    parsed = coerce_json(body)
    rows: list[dict] = []

    if isinstance(parsed, dict):
        for key in _ROW_LIST_KEYS:
            if key in parsed and isinstance(parsed[key], list):
                rows = [r for r in parsed[key] if isinstance(r, dict)]
                break
        if not rows and any(k in parsed for k in (_ORIGIN_KEYS + _MODE_KEYS)):
            rows = [parsed]
    elif isinstance(parsed, list):
        rows = [r for r in parsed if isinstance(r, dict)]

    return [parse_row(r, available_towns, default_origin) for r in rows]
