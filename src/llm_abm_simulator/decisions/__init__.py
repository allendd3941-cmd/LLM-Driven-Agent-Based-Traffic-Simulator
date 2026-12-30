"""Decision sources and response parsing.

``[llm].use_llm`` in config/simulation.toml selects the decision core (default: LLM):

- ``llm_adapter``: calls the ``llm_server`` pipeline in-process.
- ``mock_policy``: deterministic rules; LLM fallback, core of all background vehicles, and baseline.

``response_parser`` parses LLM responses leniently.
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
