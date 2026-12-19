"""sim_intervene.py — 把使用者的自然語言指令對應到「受限動作集」（NL 介入）。

受限動作（只有這些）：
- avoid_area(town)：避開某行政區。預設 UXsim 引擎只記錄不重新規劃；legacy 引擎會讓車輛繞開。
- demand_surge(town, count)：從某區突然湧入 count 台車。
- none：無法對應（不做任何事）。

先用關鍵字解析；判不出動作、或缺區名時才呼叫 LLM（結構化輸出 schema）。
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
    """關鍵字 + 區名比對（第一優先的確定性解析）。"""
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
    """town 正規化到可用區（含部分比對）；對不到回 ""。"""
    town = str(town or "")
    if town and town not in towns:
        town = next((t for t in sorted(towns, key=len, reverse=True) if t and t in town), "")
    return town


def run_intervene(text: str, available_towns: list[str]) -> dict:
    """回傳 {action, town, count}（town 正規化到可用區）。

    關鍵字優先；判不出動作（none）才用 LLM 解析。關鍵字判出動作但抓不到區名、且指令含
    「district」（英文區名）→ 只請 LLM 補區名。LLM 失敗則維持關鍵字結果。"""
    parsed = _keyword_parse(text, available_towns)
    need_town = parsed.get("action") != "none" and not parsed.get("town") and "district" in text.lower()
    if parsed.get("action") == "none" or need_town:
        try:
            from . import json_utils
            prompt = (f"Available districts: {available_towns}\nUser command: {text}\n"
                      "Output the corresponding action JSON (action/town/count).")
            raw = llm_client.generate(prompt, system=_SYSTEM, options={"seed": 42},
                                      think="low", fmt=_SCHEMA, label="intervene")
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
