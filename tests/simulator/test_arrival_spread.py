"""K-nearest gate assignment on the arrival circle.

Covers the assignment invariants and the spread gained by K=5 over K=1.
"""

from __future__ import annotations

import dataclasses
from collections import Counter

import numpy as np

from llm_abm_simulator.config import DEFAULT_CONFIG
from llm_abm_simulator.simulation.engine import SimulationEngine


def _engine(k: int, radius: float = 800.0, n: int = 300):
    cfg = dataclasses.replace(DEFAULT_CONFIG, nb_agents=n, max_steps=2, use_llm=False,
                              seed=7, arrival_radius_m=radius, arrival_gates_per_car=k)
    eng = SimulationEngine(cfg)
    eng.initialize()
    return eng


def _event(eng):
    return [a for a in eng.agents if a.role == "event"]


# Assignment invariants

def test_assigned_in_arrival_nodes():
    eng = _engine(5)
    nodes = set(eng._arrival_nodes)
    assert all(a.destination_node in nodes for a in _event(eng))


def test_assigned_within_k_nearest():
    eng = _engine(5)
    k = 5
    coords = eng._arrival_coords
    keff = min(k, len(eng._arrival_nodes))
    for a in _event(eng):
        ox, oy = eng.network.node_xy(a.current_node)  # current_node is still the origin after initialize()
        d2 = (coords[:, 0] - ox) ** 2 + (coords[:, 1] - oy) ** 2
        knearest = {eng._arrival_nodes[i] for i in np.argsort(d2)[:keff]}
        assert a.destination_node in knearest


def test_k1_equals_nearest():
    eng = _engine(1)
    for a in _event(eng):
        assert a.destination_node == eng._nearest_arrival_node(a.current_node)


def test_deterministic():
    d1 = {a.agent_id: a.destination_node for a in _event(_engine(5))}
    d2 = {a.agent_id: a.destination_node for a in _event(_engine(5))}
    assert d1 == d2


def test_radius_zero_single_dest():
    eng = _engine(5, radius=0)
    assert eng._arrival_nodes == [eng._dest_node]
    assert {a.destination_node for a in _event(eng)} == {eng._dest_node}


def test_k_exceeds_available_no_crash():
    eng = _engine(100000)  # K far above the number of nodes: use them all
    nodes = set(eng._arrival_nodes)
    assert all(a.destination_node in nodes for a in _event(eng))


# Spread of K=5 compared with K=1

def test_spread_improves_distribution():
    n = 400
    c1 = Counter(a.destination_node for a in _event(_engine(1, n=n)))
    c5 = Counter(a.destination_node for a in _event(_engine(5, n=n)))
    tot = sum(c1.values())
    top1_1, top1_5 = max(c1.values()) / tot, max(c5.values()) / tot
    assert top1_5 <= top1_1 * 0.6  # busiest node's share drops by at least 40%
    assert len(c5) >= len(c1) * 2  # at least twice as many nodes in use
    assert max(c5.values()) <= max(c1.values()) * 0.6  # busiest node's count drops by at least 40%
