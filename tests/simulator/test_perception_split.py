"""Splitting the perception text into citywide and per-vehicle blocks for LLM prefix caching."""

from __future__ import annotations

from llm_server.perception import (
    run_perception,
    global_situation_text,
    agents_situation_text,
)


def _payload():
    return {
        "environment": {
            "overall_traffic": "順暢",
            "congestion_trend": "持平",
            "destination_town": "安定區",
            "congestion_hotspots": [{"town": "永康區", "level": "高", "crowded_roads": 3}],
        },
        "agents_status": [
            {"agent_name": "車A", "action_mode": "fast",
             "environment": {"current_town": "東區"}, "memory": {}},
            {"agent_name": "車B", "action_mode": "avoid_congestion",
             "environment": {"current_town": "南區"}, "memory": {}},
        ],
    }


def test_perception_global_agents_split():
    text = run_perception(_payload())
    g = global_situation_text(text)
    a = agents_situation_text(text)
    assert "【全域路況】" in g
    assert "【各車當前狀況】" not in g
    assert "永康區" in g  # hotspots are citywide information
    assert "【各車當前狀況】" in a
    assert "車A" in a and "車B" in a
    assert "【全域路況】" not in a


def test_perception_split_is_byte_stable_per_env():
    """Same environment, different vehicles: the citywide block stays byte-identical for prefix caching."""
    p1 = _payload()
    p2 = _payload()
    p2["agents_status"] = [p2["agents_status"][0]]
    g1 = global_situation_text(run_perception(p1))
    g2 = global_situation_text(run_perception(p2))
    assert g1 == g2
