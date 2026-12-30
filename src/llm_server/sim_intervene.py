"""Map a natural-language command to one of a restricted set of interventions.

- avoid_area(town): avoid a district. The UXsim engine only records it; the legacy engine reroutes
  vehicles.
- demand_surge(town, count): add count vehicles departing from a district.
- none: no match, nothing happens.

Keywords are tried first; the LLM is called only when they do not settle the command (see
run_intervene).
"""

from __future__ import annotations

import re

from . import llm_client

_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["avoid_area", "demand_surge", "none"]},
        "town": {"type": "string"},
        "count": {"type": "integer"},
        "reason": {"type": "string"},
    },
    "required": ["action"],
}

_SYSTEM = (
    "You are the intervention-command parser of a traffic simulation. Map the user's command "
    "(English or Chinese) to one of the restricted actions: avoid_area (avoid a district), "
    "demand_surge (send count vehicles into a district), or none (no match). "
    "town must be one of the provided 'available districts' (return the exact district string from that list, "
    "e.g. translate 'East District' to the matching '東區'); count is an integer. Output JSON only."
)


def _keyword_parse(text: str, towns: list[str]) -> dict:
    """Parse the command deterministically from keywords and district names."""
    town = next((t for t in sorted(towns, key=len, reverse=True) if t and t in text), "")
    low = text.lower()
    num = re.search(r"(\d+)", text)
    count = int(num.group(1)) if num else 0
    if any(k in text for k in ("避", "封", "繞", "別走", "不要走")) \
            or any(k in low for k in ("avoid", "block", "stay away", "steer clear", "don't go", "do not go")):
        return {"action": "avoid_area", "town": town, "count": 0}
    if (any(k in text for k in ("湧入", "增加", "多", "湧進", "新增"))
            or any(k in low for k in ("surge", "send", "add", "pour", "flood", "influx", "more vehicle"))) and (count or town):
        return {"action": "demand_surge", "town": town, "count": count or 100}
    return {"action": "none", "town": town, "count": count}


def _normalize_town(town: object, towns: list[str]) -> str:
    """Return the available district equal to or contained in ``town``, or "" if none matches."""
    town = str(town or "")
    if town and town not in towns:
        town = next((t for t in sorted(towns, key=len, reverse=True) if t and t in town), "")
    return town


def run_intervene(text: str, available_towns: list[str]) -> dict:
    """Return {action, town, count}, with town normalized to an available district.

    The LLM is called in two cases: the keywords give no action (it parses the whole command), or
    they give an action but no district while the text contains "district" (it only supplies the
    district). If the LLM fails, the keyword result stands.
    """
    parsed = _keyword_parse(text, available_towns)
    need_town = parsed.get("action") != "none" and not parsed.get("town") and "district" in text.lower()
    if parsed.get("action") == "none" or need_town:
        try:
            from . import json_utils
            prompt = (f"Available districts: {available_towns}\nUser command: {text}\n"
                      "Output the corresponding action JSON (action/town/count).")
            raw = llm_client.generate(prompt, system=_SYSTEM, options={"seed": 42},
                                      fmt=_SCHEMA, label="intervene")
            llm_parsed = json_utils.loads_lenient(raw)
            if isinstance(llm_parsed, dict) and llm_parsed.get("action") in ("avoid_area", "demand_surge"):
                if not need_town:
                    parsed = llm_parsed
                else:
                    parsed = {**parsed, "town": _normalize_town(llm_parsed.get("town"), available_towns)}
        except Exception:  # noqa: BLE001
            pass

    return {"action": parsed.get("action", "none"),
            "town": _normalize_town(parsed.get("town"), available_towns),
            "count": int(parsed.get("count", 0) or 0)}
