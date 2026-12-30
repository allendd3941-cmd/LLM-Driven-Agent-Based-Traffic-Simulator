"""Replies to natural-language interventions on the UXsim engine: English, with district names in Chinese.

Runs the real engine on a small crop (as test_uxsim_egress.py does) instead of the full-city World.
"""

from __future__ import annotations

import dataclasses
import re

import pytest

from llm_abm_simulator import config
from llm_abm_simulator.config import DEFAULT_CONFIG

pytest.importorskip("uxsim")

CROP_KM = 1.5
_CJK = re.compile(r"[㐀-鿿　-〿＀-￯]")


@pytest.fixture
def engine(monkeypatch):
    from llm_abm_simulator.simulation import uxsim_sparse_routing
    from llm_abm_simulator.simulation.uxsim_engine import UXsimEngine
    monkeypatch.delenv("UXSIM_DEV_CROP_KM", raising=False)
    monkeypatch.delenv("UXSIM_DELTAN", raising=False)
    monkeypatch.setattr(config, "UXSIM_CONFIG", dataclasses.replace(config.UXSIM_CONFIG, dev_crop_km=CROP_KM))
    cfg = dataclasses.replace(DEFAULT_CONFIG, nb_agents=20, max_steps=20, step_minutes=1, use_llm=False, seed=42)
    eng = UXsimEngine(cfg)
    eng.initialize()
    eng.step()
    yield eng
    uxsim_sparse_routing.disable_sparse_routing()


def _english(msg: str, towns) -> bool:
    rest = msg
    for t in sorted(towns, key=len, reverse=True):
        rest = rest.replace(t, "")
    return not _CJK.search(rest)


def test_surge_reply_english_and_vehicles_added(engine):
    town = engine._dest_town
    n0 = len(engine.agents)
    msg = engine.apply_intervention("demand_surge", town, 30)
    added = len(engine.agents) - n0
    assert added > 0
    assert msg == f"Added {added} vehicles (from {town}) to the simulation."
    engine.step()  # the added vehicles run normally


def test_surge_without_town_reply_english(engine):
    n0 = len(engine.agents)
    msg = engine.apply_intervention("demand_surge", "", 10)
    assert msg == f"Added {len(engine.agents) - n0} vehicles to the simulation."


def test_avoid_reply_english(engine):
    towns = engine._available_towns
    msg = engine.apply_intervention("avoid_area", "東區", 0)
    assert "東區" in msg and _english(msg, towns), msg
    assert engine.apply_intervention("avoid_area", "Mars", 0) == 'District "Mars" not found; not applied.'


def test_unknown_action_reply_english(engine):
    assert engine.apply_intervention("teleport", "東區", 0) == "Unrecognized intervention: teleport"


def test_clear_replies_english(engine):
    assert engine.clear_interventions() == "No active avoid-zones."
    engine.apply_intervention("avoid_area", "東區", 0)
    msg = engine.clear_interventions()
    assert _english(msg, []) and msg, msg
    assert engine.clear_interventions() == "No active avoid-zones."


def test_surge_before_initialize_reply_english():
    from llm_abm_simulator.simulation.uxsim_engine import UXsimEngine
    eng = UXsimEngine(dataclasses.replace(DEFAULT_CONFIG, nb_agents=5, use_llm=False))
    msg = eng.apply_intervention("demand_surge", "東區", 10)
    assert msg and _english(msg, []), msg


def test_surge_total_is_capped(engine, monkeypatch):
    """Besides the limit of 1000 per command, the total added over a run is capped."""
    from llm_abm_simulator.simulation import engine as engine_mod
    monkeypatch.setattr(engine_mod, "MAX_SURGE_AGENTS", 30)
    town = engine._dest_town
    engine.apply_intervention("demand_surge", town, 25)
    engine.apply_intervention("demand_surge", town, 25)
    surge = [a for a in engine.agents if a.agent_id.startswith("surge_")]
    assert len(surge) <= 30
    msg = engine.apply_intervention("demand_surge", town, 10)
    assert msg.startswith("Vehicle-add limit reached"), msg
    assert _english(msg, [town])
