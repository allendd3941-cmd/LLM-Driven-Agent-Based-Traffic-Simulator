"""Opt-in per-step phase timing ([scaling].profile_steps).

Use ``phase()`` around coarse phases and the cheaper ``add()`` / ``count()`` in per-agent loops.
``flush()`` logs one parseable line per step:
    ``step 3 prof: decide=0.10s move=2.30s(reroute=0.40s n=12) flow=0.05s total=2.45s``
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager

logger = logging.getLogger(__name__)

# Phases in log order; reroute and respawn are parts of move, shown in parentheses after it.
_MAIN_PHASES = ("decide", "move", "flow", "perceive", "detect", "snap")


class StepProfiler:
    """Per-step phase timer; near-zero cost when disabled, never affects simulation results."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self._times: dict[str, float] = {}
        self._counts: dict[str, int] = {}

    @contextmanager
    def phase(self, name: str):
        if not self.enabled:
            yield
            return
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._times[name] = self._times.get(name, 0.0) + (time.perf_counter() - t0)

    def add(self, name: str, seconds: float) -> None:
        """Add elapsed time measured in a hot loop."""
        if self.enabled:
            self._times[name] = self._times.get(name, 0.0) + seconds

    def count(self, name: str, n: int = 1) -> None:
        """Add to a counter from a hot loop."""
        if self.enabled:
            self._counts[name] = self._counts.get(name, 0) + n

    def flush(self, cycle: int) -> None:
        """Log this step's timings and clear them."""
        if not self.enabled or not self._times:
            self._times.clear()
            self._counts.clear()
            return
        total = sum(self._times.get(k, 0.0) for k in _MAIN_PHASES)
        parts: list[str] = []
        for k in _MAIN_PHASES:
            if k not in self._times:
                continue
            seg = f"{k}={self._times[k]:.2f}s"
            if k == "move":
                subs = []
                if "reroute" in self._times:
                    subs.append(f"reroute={self._times['reroute']:.2f}s n={self._counts.get('reroute_n', 0)}")
                if "respawn" in self._times:
                    subs.append(f"respawn={self._times['respawn']:.2f}s n={self._counts.get('respawn_n', 0)}")
                if subs:
                    seg += "(" + " ".join(subs) + ")"
            parts.append(seg)
        logger.info("step %d prof: %s total=%.2fs", cycle, " ".join(parts), total)
        self._times.clear()
        self._counts.clear()
