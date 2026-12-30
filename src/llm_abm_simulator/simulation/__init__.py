"""Simulation engines and supporting components.

- ``engine``: legacy engine and the shared lifecycle (initialize, step, run, reset).
- ``uxsim_engine``: default engine; extends ``engine`` with UXsim physics and routing.
- ``scheduler``: clock and stop condition.
- ``metrics``: congestion and distribution metrics, kept in memory.
- ``random_seed``: seeded random source.
"""

from __future__ import annotations

from .engine import SimulationEngine

__all__ = ["SimulationEngine"]
