"""decisions — 決策來源與回應解析。

兩種決策核心（預設由 [llm].use_llm 決定，預設 true＝LLM）：
- ``llm_adapter``    本進程直呼 ``llm_server`` pipeline（LLM 決策）。
- ``mock_policy``    確定性規則決策（LLM 失敗時的 fallback、背景車核心、baseline）。

``response_parser`` 提供 robust 的 LLM 回應解析。
"""

from __future__ import annotations

from .base import DecisionPolicy, InitAssignment, StepDecision
from .llm_adapter import LLMDecisionPolicy
from .mock_policy import MockDecisionPolicy

__all__ = [
    "DecisionPolicy",
    "InitAssignment",
    "StepDecision",
    "MockDecisionPolicy",
    "LLMDecisionPolicy",
]
