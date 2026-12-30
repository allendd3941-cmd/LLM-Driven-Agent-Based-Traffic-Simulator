"""Registry of the selectable decision cores.

Feeds the frontend dropdown and the init payload. Each key is also the value of
``engine.last_decision_source``, which the frontend displays (CORE_LABEL in simulation.js).
"""

from __future__ import annotations

CORES: dict[str, dict[str, str]] = {
    "rule": {
        "key": "rule",
        "label": "規則式（Rule-based）",
        "desc": "確定性啟發式決策核心，零 LLM 成本、即時流暢；作為對照基線（baseline）。",
    },
    "llm": {
        "key": "llm",
        "label": "LLM 認知核心",
        "desc": "本進程直呼 llm_server pipeline，依人格 persona 與環境感知做決策（需 vLLM）。",
    },
}


def summaries() -> list[dict[str, str]]:
    """Return the cores listed in the frontend dropdown."""
    return list(CORES.values())
