"""Vehicle lifecycle status."""

from __future__ import annotations

from enum import Enum


class RouteStatus(str, Enum):
    """Route status of a vehicle; inherits str so that it serializes directly to a JSON string."""

    CREATED = "created"  # not on the road yet
    MOVING = "moving"
    ARRIVED = "arrived"
    ERROR = "error"  # e.g. no route could be planned

    def __str__(self) -> str:  # plain value in f-strings and CSV output
        return self.value
