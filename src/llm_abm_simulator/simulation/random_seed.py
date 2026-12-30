"""Seeded random source, so that the same seed reproduces the same trajectories."""

from __future__ import annotations

import random


def make_rng(seed: int) -> random.Random:
    """Return an independent generator seeded with ``seed``."""
    return random.Random(seed)
