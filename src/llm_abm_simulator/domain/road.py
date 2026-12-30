"""Road data model. One Road is one directed edge (node_a -> node_b) of the road network."""

from __future__ import annotations

from dataclasses import dataclass

from shapely.geometry import LineString


@dataclass
class Road:
    """One directed road link."""

    # Topology and identity
    road_id: str
    node_a: str
    node_b: str
    length: float  # metres
    highway: str = ""  # OSM highway tag (primary/secondary/...)
    highway_type: str = ""  # same as highway, kept for the payload
    road_name: str = ""  # OSM name, may be empty

    # Speed and capacity, estimated from the highway type
    speed_car: float = 45.0  # km/h
    speed_moto: float = 35.0  # km/h
    lanes: float = 1.0
    capacity: float = 30.0  # vehicles the link can hold (UXsim: jam storage, kappa * length)

    # Travel time in seconds
    time_car: float = 0.0  # length / speed_car
    time_moto: float = 0.0
    travel_time: float = 0.0  # representative value, time_car by default

    # Dynamic state, updated every step
    current_flow: int = 0  # vehicles currently on this edge
    congestion_proxy: float = 0.0  # flow / capacity, clipped to [0, 1]
    weight: float = 1.0  # length scaled up by flow

    # WGS84 geometry in (lng, lat) order, for the frontend GeoJSON
    geometry_wgs84: LineString | None = None

    def __post_init__(self) -> None:
        # Fill in travel times that the source did not provide
        if self.time_car <= 0.0 and self.speed_car > 0.0:
            self.time_car = self.length / (self.speed_car / 3.6)
        if self.time_moto <= 0.0 and self.speed_moto > 0.0:
            self.time_moto = self.length / (self.speed_moto / 3.6)
        if self.travel_time <= 0.0:
            self.travel_time = self.time_car
        self.weight = max(self.length, 1.0)

    def update_flow(self, flow: int, capacity_fallback: float, flow_multiplier: float) -> None:
        """Recompute congestion_proxy and the dynamic weight from the current flow (legacy engine only).

        ``capacity_fallback`` replaces a non-positive capacity. The UXsim engine sets flow and
        congestion from its links instead.
        """
        self.current_flow = max(0, flow)
        denom = self.capacity if self.capacity > 0.0 else capacity_fallback
        self.congestion_proxy = min(1.0, self.current_flow / denom) if denom > 0 else 0.0
        self.weight = max(self.length, 1.0) * (1.0 + self.current_flow * flow_multiplier)

    def speed_limit_for(self, vehicle_type: str) -> float:
        """Return the speed limit (km/h) of this link for a vehicle type."""
        return self.speed_moto if vehicle_type == "motorcycle" else self.speed_car

    def to_payload(self) -> dict:
        """Return the road state for the LLM and debugging."""
        return {
            "road_id": self.road_id,
            "NAME": self.road_name,
            "highway": self.highway,
            "highway_ty": self.highway_type,
            "length": self.length,
            "lanes": self.lanes,
            "capacity": self.capacity,
            "speed_car": self.speed_car,
            "speed_moto": self.speed_moto,
            "time_car": self.time_car,
            "time_moto": self.time_moto,
            "time": self.travel_time,
            "current_flow": self.current_flow,
            "congestion_proxy": self.congestion_proxy,
        }
