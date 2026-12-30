"""Build the RAG subqueries for ``rag_store.retrieve_multi`` from the simulation state.

Each decision batch yields up to three subqueries, keyed by the tag shown in the provenance:

- 路況 (situation): the network-wide traffic block of the perception text.
- 任務 (task): fixed description of the mode choice under congestion, naming the three action_mode
  values.
- 人格 (persona): most frequent occupations, vehicles and traits in the batch.

The English action_mode keys barely match a Chinese knowledge base under char n-grams; the Chinese
descriptions next to them do the matching.
"""

from __future__ import annotations

import json
from collections import Counter

from . import perception

# Task subquery; keep it aligned with the action_mode enum in decision_making.
Q_TASK = (
    "在壅塞與時間壓力下，選擇交通方式與車種的行為傾向。交通方式有三種："
    "fast（想要快一點、爭取時間）、"
    "tolerate_congestion（繼續塞車也沒關係、不改道）、"
    "avoid_congestion（避開壅塞、改道繞行）"
)

_TRAIT_KEYS = ("attitudes", "habits", "decision_making_tendencies",
               "economic_preferences_and_tradeoffs")


def _parse_agents(profile_json: str) -> list[dict]:
    """Parse agent_profile_data (a ``{"agents": [...]}`` JSON string) into a list of personas.

    Broken or truncated JSON goes through json_utils; return [] if that fails too.
    """
    if not profile_json:
        return []
    try:
        obj = json.loads(profile_json)
        if isinstance(obj, dict) and isinstance(obj.get("agents"), list):
            return [a for a in obj["agents"] if isinstance(a, dict)]
    except (ValueError, TypeError):
        pass
    try:  # the input may be raw LLM text
        from . import json_utils
        return [o for o in json_utils.salvage_objects(profile_json)
                if isinstance(o, dict) and "identity" in o]
    except Exception:  # noqa: BLE001
        return []


def q_situation(perception_text: str) -> str:
    """Return the situation subquery: current network-wide congestion."""
    return perception.global_situation_text(perception_text)


def q_task() -> str:
    """Return the fixed task subquery."""
    return Q_TASK


def q_persona(profile_json: str, top: int = 4) -> str:
    """Return the persona subquery (top occupations, vehicles, traits); empty without personas."""
    agents = _parse_agents(profile_json)
    if not agents:
        return ""
    occ: Counter = Counter()
    veh: Counter = Counter()
    traits: Counter = Counter()
    for a in agents:
        idn = a.get("identity") or {}
        if idn.get("occupation"):
            occ[str(idn["occupation"]).strip()] += 1
        if idn.get("vehicle_ownership"):
            veh[str(idn["vehicle_ownership"]).strip()] += 1
        tr = a.get("traits") or {}
        for key in _TRAIT_KEYS:
            for item in (tr.get(key) or []):
                if item:
                    traits[str(item).strip()] += 1

    parts: list[str] = []
    g_occ = "、".join(w for w, _ in occ.most_common(top) if w)
    if g_occ:
        parts.append(g_occ)
    g_veh = "、".join(w for w, _ in veh.most_common(2) if w)
    if g_veh:
        parts.append(f"{g_veh}為主")
    g_tr = "、".join(w for w, _ in traits.most_common(top) if w)
    if g_tr:
        parts.append(g_tr)
    return "；".join(parts)


def build_subqueries(perception_text: str, profile_json: str) -> dict[str, str]:
    """Return the subqueries keyed by tag, leaving out empty ones."""
    subs: dict[str, str] = {}
    s = q_situation(perception_text)
    if s:
        subs["路況"] = s
    subs["任務"] = q_task()
    p = q_persona(profile_json)
    if p:
        subs["人格"] = p
    return subs


# Fixed subqueries for persona generation, which runs before any perception or persona exists.
_Q_PROFILE = {
    "人口社經": "台南市居民的年齡、職業、收入與家庭結構分布（用於生成具代表性的交通模擬人物）",
    "運具行為": "台南市居民的汽機車持有率、通勤運具選擇與駕駛習慣",
    "活動情境": "前往亞太棒球場觀賽人潮的組成與尖峰進出場出行特性",
}


def build_profile_subqueries() -> dict[str, str]:
    """Return the persona-generation subqueries (population, travel mode, activity) keyed by tag."""
    return dict(_Q_PROFILE)


_HYDE_SYS = "你是交通疏運與管制領域的助理，只輸出一段建議文字。"


# Repeating the query balances its TF-IDF term weight against the longer pseudo-document.
HYDE_QUERY_REPEAT = 3


def hyde_expand(query: str, generate) -> str:
    """Expand a query with an LLM-written pseudo-document (HyDE).

    The text is appended to the query (repeated ``HYDE_QUERY_REPEAT`` times) rather than replacing
    it, which keeps the original terms for lexical retrieval. ``generate`` is normally
    ``llm_client.generate``. Return the query unchanged if generation fails or is empty.
    """
    if not query:
        return query
    prompt = (
        "針對以下交通情境，寫一段 2~3 句、像『交通管制計畫／疏運手冊』會出現的具體建議文字"
        "（陳述句、不要列點、不要前言）：\n" + query
    )
    try:
        out = generate(prompt, system=_HYDE_SYS, label="hyde")
        out = (out or "").strip()
    except Exception:  # noqa: BLE001
        return query
    if not out:
        return query
    return ((query + " ") * HYDE_QUERY_REPEAT + out).strip()
