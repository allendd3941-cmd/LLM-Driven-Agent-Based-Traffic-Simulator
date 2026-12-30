"""Rule-based decision core (no LLM).

Used as the comparison baseline, as the fallback when the LLM fails, and for all background
vehicles. All randomness goes through the injected RNG, so the same seed gives the same result. The
core key ``"rule"`` (``name``) becomes ``engine.last_decision_source`` and is shown in the frontend.
"""

from __future__ import annotations

import random
from typing import Any

from ..config import SimulationConfig
from ..domain.agent import VehicleAgent
from .base import InitAssignment, StepDecision

_NAME_POOL = (
    "陳大明", "林小華", "王志偉", "張美玲", "李建宏", "黃雅芳", "吳家豪", "劉淑娟",
    "蔡宗翰", "楊佩琪", "鄭凱文", "許雅婷", "謝明哲", "郭怡君", "洪俊傑", "蕭淑芬",
    "賴冠廷", "曾惠玲", "盧志明", "葉雅琪", "呂文傑", "施佳穎", "朱建國", "潘慧如",
    "廖宗瑋", "趙美珍", "周志豪", "高淑惠", "沈彥廷", "邱雅琳",
)

# Reasons for the initial action_mode. No traffic has been observed yet, so they state a plan;
# the next decision overwrites them.
_INIT_REASON = {
    "fast": "Starting out: aiming to reach the destination quickly.",
    "avoid_congestion": "Starting out: planning to route around congestion.",
    "tolerate_congestion": "Starting out: will keep the route and tolerate some congestion.",
}


class MockDecisionPolicy:
    """Rule-based decision source."""

    name = "rule"

    def __init__(self, cfg: SimulationConfig, rng: random.Random) -> None:
        self.cfg = cfg
        self.rng = rng

    def initialize_agents(
        self, agents: list[VehicleAgent], available_towns: list[str]
    ) -> dict[str, InitAssignment]:
        from ..config import ACTION_MODES, VEHICLE_TYPES

        towns = available_towns or [self.cfg.default_origin_town]
        result: dict[str, InitAssignment] = {}
        for agent in agents:
            # Fixed RNG draw order (name, town, vehicle, mode) keeps runs reproducible per seed.
            profile_name = _NAME_POOL[self.rng.randrange(len(_NAME_POOL))]
            origin_town = towns[self.rng.randrange(len(towns))]
            vehicle_type = self.rng.choice(VEHICLE_TYPES)
            mode = self.rng.choice(ACTION_MODES)
            result[agent.agent_id] = InitAssignment(
                agent_id=agent.agent_id,
                profile_name=profile_name,
                origin_town=origin_town,
                vehicle_type=vehicle_type,
                action_mode=mode,
                reason=_INIT_REASON.get(mode, ""),
            )
        return result

    def decide_step(
        self,
        agents: list[VehicleAgent],
        environment: dict[str, Any],
        cycle: int,
    ) -> dict[str, StepDecision]:
        """Choose action_mode from congestion, distance and vehicle type; uses no randomness."""
        decisions: dict[str, StepDecision] = {}
        for agent in agents:
            congestion = agent.congestion_proxy
            distance = agent.distance_to_destination
            if congestion > 0.7:
                mode, reason = "avoid_congestion", "Heavy congestion; taking a smoother route"
            elif congestion > 0.4:
                mode, reason = "tolerate_congestion", "Moderate traffic; staying the course"
            elif distance < 2000:
                mode, reason = "fast", "Close to destination; heading straight there"
            elif agent.vehicle_type == "car":
                mode, reason = "fast", "Clear roads; want to arrive quickly"
            else:
                mode, reason = "tolerate_congestion", "Riding straight through, no detour"
            decisions[agent.agent_id] = StepDecision(
                agent_id=agent.agent_id, action_mode=mode, reason=reason)
        return decisions
