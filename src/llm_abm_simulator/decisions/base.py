"""Common interface of the decision sources (rule-based or LLM).

The engine talks to a decision source only through ``DecisionPolicy``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from ..domain.agent import VehicleAgent


@dataclass
class InitAssignment:
    """Initial assignment for one agent."""

    agent_id: str
    profile_name: str = ""
    origin_town: str = ""
    vehicle_type: str = ""
    action_mode: str = ""
    reason: str = ""  # why this initial action_mode was chosen (shown in the frontend inspector)


@dataclass
class StepDecision:
    """Decision for one agent in one step."""

    agent_id: str
    action_mode: str = ""
    vehicle_type: str = ""
    reason: str = ""  # why this action_mode was chosen (about 10-20 words)


@runtime_checkable
class DecisionPolicy(Protocol):
    """Protocol implemented by every decision source."""

    name: str  # "rule" | "llm"

    def initialize_agents(
        self, agents: list[VehicleAgent], available_towns: list[str]
    ) -> dict[str, InitAssignment]:
        """Return the initial assignments keyed by agent_id."""
        ...

    def decide_step(
        self,
        agents: list[VehicleAgent],
        environment: dict[str, Any],
        cycle: int,
    ) -> dict[str, StepDecision]:
        """Return this step's decisions keyed by agent_id."""
        ...
