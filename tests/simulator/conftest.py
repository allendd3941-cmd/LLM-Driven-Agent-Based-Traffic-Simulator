"""Shared pytest setup: put src/ on the import path and provide common fixtures."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

# Let the tests import llm_abm_simulator without an editable install.
_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from llm_abm_simulator.config import DEFAULT_CONFIG  # noqa: E402


@pytest.fixture(autouse=True)
def _no_ambient():
    """Disable ambient traffic so tests see only event vehicles (faster and reproducible)."""
    from llm_abm_simulator import config
    config.set_runtime_ambient_count(0)
    yield
    config.set_runtime_ambient_count(None)


@pytest.fixture
def small_config():
    """Return a small, fast scenario (few agents, few steps)."""
    return dataclasses.replace(DEFAULT_CONFIG, nb_agents=5, max_steps=8, use_llm=False, seed=42)
