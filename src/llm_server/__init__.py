"""LLM decision pipeline served by vLLM.

The simulator (``llm_abm_simulator``) calls it in-process:
``agent_profile`` -> ``perception`` -> ``decision_making``.
Prompt templates are in ``prompts/``; vLLM connection settings are in ``llm_config``.
"""

from __future__ import annotations
