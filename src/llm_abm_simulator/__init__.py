"""Agent-based traffic simulator with LLM or rule-based driver decisions.

- ``domain``: data models (agent, road, town, state, events), without I/O
- ``spatial``: GIS loading, road network, routing, signals, GeoJSON output
- ``decisions``: rule-based and LLM decision cores, response parsing
- ``mobility``: travel demand (origins and destinations)
- ``simulation``: engines, scheduling, metrics
- ``web``: FastAPI app, WebSocket session, access control; no simulation logic

This package owns the simulation state; the LLM is attached through an adapter in ``decisions``.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
