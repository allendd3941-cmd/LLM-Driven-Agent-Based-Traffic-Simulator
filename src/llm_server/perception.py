"""Build the perception text for decision_making from the step payload.

Deterministic template, no LLM call.
"""

from __future__ import annotations

from pathlib import Path

OUTPUT_PATH = Path(__file__).resolve().parent.parent.parent / "output"
count = 0


def _fmt_global(env: dict) -> list[str]:
    lines = ["【全域路況】"]
    lines.append(
        f"整體交通：{env.get('overall_traffic', '未知')}；"
        f"壅塞趨勢：{env.get('congestion_trend', '未知')}；"
        f"目的地：{env.get('destination_town', '')}"
    )
    hotspots = env.get("congestion_hotspots") or []
    if hotspots:
        hs = "；".join(
            f"{h.get('town', '?')}（{h.get('level', '?')}／{h.get('crowded_roads', '?')}條壅塞）"
            for h in hotspots
        )
        lines.append(f"壅塞熱點：{hs}")
    else:
        lines.append("壅塞熱點：無")
    return lines


def _fmt_agent(a: dict) -> str:
    e = a.get("environment", {}) or {}
    mem = a.get("memory", {}) or {}
    name = a.get("agent_name") or a.get("agent_id", "?")
    return (
        f"・{name}："
        f"位於 {e.get('current_town', '?')}／{e.get('current_road', '?')}，"
        f"腳下{e.get('traffic_here', '?')}、{e.get('speed_status', '?')}、前方{e.get('road_ahead', '?')}，"
        f"距終點約 {e.get('distance_to_destination_m', '?')} 公尺、鄰近 {e.get('nearby_agent_count', '?')} 車，"
        f"現用模式「{a.get('action_mode', '?')}」，旅次印象：{mem.get('summary', '') or '（無）'}"
    )


def global_situation_text(perception_text: str) -> str:
    """Return the network-wide traffic block of the text, or the whole text if there is none.

    Used as the RAG situation subquery, where per-vehicle status would only add noise.
    """
    text = perception_text or ""
    start = text.find("【全域路況】")
    if start == -1:
        return text.strip()
    rest = text[start:]
    nxt = rest.find("【各車當前狀況】")
    return (rest if nxt == -1 else rest[:nxt]).strip()


def agents_situation_text(perception_text: str) -> str:
    """Return the per-vehicle status block of the text, or the whole text if there is none.

    The decision prompt places it after the network-wide block, which is identical for all batches
    of a step, to raise the vLLM prefix cache hit rate.
    """
    text = perception_text or ""
    start = text.find("【各車當前狀況】")
    if start == -1:
        return text.strip()
    return text[start:].strip()


def run_perception(gama_body, output: bool = False) -> str:
    """Return the perception text for a step payload ({environment, agents_status}).

    With ``output=True`` the text is also written to the output directory for debugging.
    """
    global count
    count += 1

    body = gama_body if isinstance(gama_body, dict) else {}
    env = body.get("environment", {}) or {}
    agents = body.get("agents_status", []) or []

    lines = _fmt_global(env)
    lines.append("")
    lines.append("【各車當前狀況】")
    lines.extend(_fmt_agent(a) for a in agents)
    text = "\n".join(lines)

    if output:
        try:
            OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
            (OUTPUT_PATH / f"perception_output_{count}.txt").write_text(text, encoding="utf-8")
        except OSError:
            pass
    return text
