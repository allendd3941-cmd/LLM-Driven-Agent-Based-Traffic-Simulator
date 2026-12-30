"""Pure data models.

Only dataclasses and enums: no I/O and no geopandas / networkx dependency, which keeps unit tests fast.
"""

from __future__ import annotations

from .agent import VehicleAgent
from .events import RouteStatus
from .road import Road
from .state import AgentSnapshot, RoadSnapshot, SimulationState
from .town import Town

__all__ = [
    "VehicleAgent",
    "RouteStatus",
    "Road",
    "Town",
    "AgentSnapshot",
    "RoadSnapshot",
    "SimulationState",
]
