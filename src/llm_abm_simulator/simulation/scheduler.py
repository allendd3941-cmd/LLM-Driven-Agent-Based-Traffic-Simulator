"""Simulation clock and stop condition."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Scheduler:
    """Clock counting cycles of ``step_minutes`` each; finished after ``max_steps``."""

    max_steps: int
    step_minutes: int
    cycle: int = 0

    def advance(self) -> int:
        """Advance one cycle and return its number."""
        self.cycle += 1
        return self.cycle

    @property
    def elapsed_minutes(self) -> int:
        return self.cycle * self.step_minutes

    @property
    def finished(self) -> bool:
        return self.cycle >= self.max_steps

    def reset(self) -> None:
        self.cycle = 0
