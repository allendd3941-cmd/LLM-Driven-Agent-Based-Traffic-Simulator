"""rag_query.py — RAG 多重查詢的「domain 查詢建構器」。

把每批決策的模擬狀態（環境感知文字 + 這批 persona）拆成子查詢，交給通用的
``rag_store.retrieve_multi`` 檢索、RRF 融合。

三條子查詢：
- 路況：取【全域路況】（當前壅塞情勢）。
- 任務：固定描述壅塞下的交通方式選擇，含三種 action_mode（英文 key + 中文）。
- 人格：聚合這批 persona 的高頻職業/車種/特質。

任務子查詢的英文 key 對中文知識庫幾乎不起作用（char n-gram），比對靠中文描述。
"""

from __future__ import annotations

import json
from collections import Counter

from . import perception

# 任務子查詢（幾乎固定）：對齊 decision_making 的三種 action_mode enum。
Q_TASK = (
    "在壅塞與時間壓力下，選擇交通方式與車種的行為傾向。交通方式有三種："
    "fast（想要快一點、爭取時間）、"
    "tolerate_congestion（繼續塞車也沒關係、不改道）、"
    "avoid_congestion（避開壅塞、改道繞行）"
)

_TRAIT_KEYS = ("attitudes", "habits", "decision_making_tendencies",
               "economic_preferences_and_tradeoffs")


def _parse_agents(profile_json: str) -> list[dict]:
    """把 agent_profile_data（``{"agents":[...]}`` JSON 字串）解析成 persona list。

    壞掉/截斷時用 json_utils 救援；都失敗回 []。
    """
    if not profile_json:
        return []
    try:
        obj = json.loads(profile_json)
        if isinstance(obj, dict) and isinstance(obj.get("agents"), list):
            return [a for a in obj["agents"] if isinstance(a, dict)]
    except (ValueError, TypeError):
        pass
    try:  # 救援殘缺 JSON（可能餵進原始 LLM 文字）
        from . import json_utils
        return [o for o in json_utils.salvage_objects(profile_json)
                if isinstance(o, dict) and "identity" in o]
    except Exception:  # noqa: BLE001
        return []


def q_situation(perception_text: str) -> str:
    """路況子查詢：當前全域壅塞情勢。"""
    return perception.global_situation_text(perception_text)


def q_task() -> str:
    """任務子查詢：決策目標（固定）。"""
    return Q_TASK


def q_persona(profile_json: str, top: int = 4) -> str:
    """人格子查詢：聚合這批 persona 的高頻職業/車種/特質，拼成短句；無 persona 回 ''。"""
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
    """組三條子查詢 {標籤: 查詢字串}；空的子查詢直接略過（不貢獻檢索）。"""
    subs: dict[str, str] = {}
    s = q_situation(perception_text)
    if s:
        subs["路況"] = s
    subs["任務"] = q_task()
    p = q_persona(profile_json)
    if p:
        subs["人格"] = p
    return subs


# persona 生成用的固定子查詢（此時還沒有 perception/persona）；整次生成共用一份檢索
_Q_PROFILE = {
    "人口社經": "台南市居民的年齡、職業、收入與家庭結構分布（用於生成具代表性的交通模擬人物）",
    "運具行為": "台南市居民的汽機車持有率、通勤運具選擇與駕駛習慣",
    "活動情境": "前往亞太棒球場觀賽人潮的組成與尖峰進出場出行特性",
}


def build_profile_subqueries() -> dict[str, str]:
    """persona 生成用的固定子查詢 {標籤: 查詢字串}（人口/運具/活動）。"""
    return dict(_Q_PROFILE)


_HYDE_SYS = "你是交通疏運與管制領域的助理，只輸出一段建議文字。"


# 原查詢重複次數：平衡較長的 pseudo-document 在 TF-IDF 中的詞頻權重
HYDE_QUERY_REPEAT = 3


def hyde_expand(query: str, generate) -> str:
    """查詢擴充：LLM 生成 pseudo-document，串接在原查詢（重複 ``HYDE_QUERY_REPEAT`` 次）之後。

    串接而非取代，保留原查詢詞給 lexical 檢索。``generate`` 通常是 ``llm_client.generate``；
    生成失敗/空 → 回原 query。
    """
    if not query:
        return query
    prompt = (
        "針對以下交通情境，寫一段 2~3 句、像『交通管制計畫／疏運手冊』會出現的具體建議文字"
        "（陳述句、不要列點、不要前言）：\n" + query
    )
    try:
        out = generate(prompt, system=_HYDE_SYS, think="low", label="hyde")
        out = (out or "").strip()
    except Exception:  # noqa: BLE001
        return query
    if not out:
        return query
    return ((query + " ") * HYDE_QUERY_REPEAT + out).strip()
