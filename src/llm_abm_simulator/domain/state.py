"""State snapshots for WebSocket broadcasts and test assertions.

The fields match the frontend protocol. Coordinates are always WGS84 (lat/lng), converted when a
snapshot is built.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentSnapshot:
    """Public state of one agent in one cycle."""

    agent_id: str
    profile_name: str
    lat: float
    lng: float
    route_status: str
    action_mode: str
    vehicle_type: str
    speed_kmh: float
    congestion_proxy: float
    distance_to_destination: float
    nearby_agent_count: int
    origin_town: str
    destination_town: str
    current_town: str
    current_road_id: str
    waiting_at_signal: bool = False  # waiting at a signalized intersection in this step
    selected_action: str = "none"  # low-level action for the frontend status row, e.g. "wait_at_signal"
    trip_summary: str = ""  # ``summary`` from the agent's memory (shown when it is clicked)
    decision_reason: str = ""  # why this action_mode was chosen (shown in the frontend)
    role: str = "event"  # "event" (heads for the venue) or "ambient" (background traffic)
    phase: str = "ingress"  # event vehicles: ingress, dwell, egress or home (see VehicleAgent.phase)
    last_decision_cycle: int | None = None  # cycle of the last new decision (frontend inspector)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class RoadSnapshot:
    """Public state of one road in one cycle, used by the frontend for colouring."""

    road_id: str
    flow: int
    capacity: float
    congestion_proxy: float
    color: str
    coords: list[list[float]] = field(default_factory=list)  # [[lng, lat], ...], to overlay minor roads

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class SimulationState:
    """Complete public state of one cycle (body of the WebSocket state_update message)."""

    cycle: int
    elapsed_minutes: int
    max_steps: int
    running: bool
    finished: bool
    decision_source: str  # "rule" or "llm"
    agents: list[AgentSnapshot] = field(default_factory=list)
    roads: list[RoadSnapshot] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    mode_distribution: dict[str, int] = field(default_factory=dict)
    status_distribution: dict[str, int] = field(default_factory=dict)
    # New decisions in this step: name/mode/reason (frontend decision log)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    # LLM parsing health: triggered/decided/fallback/source
    decision_health: dict[str, Any] = field(default_factory=dict)
    # RAG chunks injected in this step: chunk/source/idx/via/scores
    rag_provenance: list[dict[str, Any]] = field(default_factory=list)

    def to_message(self) -> dict[str, Any]:
        """Return the WebSocket JSON message."""
        return {
            "type": "state_update",
            "cycle": self.cycle,
            "elapsed_minutes": self.elapsed_minutes,
            "max_steps": self.max_steps,
            "running": self.running,
            "finished": self.finished,
            "decision_source": self.decision_source,
            "agents": [a.to_dict() for a in self.agents],
            "roads": [r.to_dict() for r in self.roads],
            "metrics": self.metrics,
            "mode_distribution": self.mode_distribution,
            "status_distribution": self.status_distribution,
            "decisions": self.decisions,
            "decision_health": self.decision_health,
            "rag_provenance": self.rag_provenance,
        }
