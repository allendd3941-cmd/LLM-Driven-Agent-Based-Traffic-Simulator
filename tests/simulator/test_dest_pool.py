"""Sparse destination pool: each district gets ceil(population / per_capita) distinct nodes.

Exercises engine._build_dest_pool and _dest_node_in_town ([demand].dest_pool_per_capita) on the real GIS data.
"""

from __future__ import annotations

import math

from llm_abm_simulator import config
from llm_abm_simulator.simulation.engine import SimulationEngine


def test_dest_pool_bounded_and_subset(small_config):
    per_cap = config.DEMAND_CONFIG.dest_pool_per_capita
    assert per_cap > 0, "預設應啟用稀疏終點"

    eng = SimulationEngine(small_config)
    eng.initialize()

    towns = [t for t in eng.towns
             if t.population and t.population > 0 and eng._town_nodes.get(t.town_name)]
    assert towns, "需有有人口且有節點的區"
    t = towns[0]
    town_nodes = eng._town_nodes[t.town_name]
    pool = eng._dest_pool_for(t.town_name)

    expect = min(math.ceil(t.population / per_cap), len(town_nodes))
    assert len(pool) == expect  # capped by the number of nodes in the district
    assert len(set(pool)) == len(pool)
    assert set(pool) <= set(town_nodes)
    assert eng._dest_node_in_town(t.town_name) in set(pool)


def test_dest_pool_total_smaller_than_nodes(small_config):
    eng = SimulationEngine(small_config)
    eng.initialize()
    total_pool = sum(len(eng._dest_pool_for(t.town_name)) for t in eng.towns)
    assert 0 < total_pool < len(eng.network._node_ids)  # few destinations keep routing sparse


def test_dest_pool_deterministic_and_disable(small_config):
    import dataclasses
    e1 = SimulationEngine(small_config)
    e1.initialize()
    e2 = SimulationEngine(small_config)
    e2.initialize()
    name = next(t.town_name for t in e1.towns
                if t.population and t.population > 0 and e1._town_nodes.get(t.town_name))
    assert e1._dest_pool_for(name) == e2._dest_pool_for(name)

    # per_capita <= 0 disables the pool; _dest_node_in_town then falls back to _node_in_town.
    orig = config.DEMAND_CONFIG
    try:
        config.DEMAND_CONFIG = dataclasses.replace(orig, dest_pool_per_capita=0)
        e3 = SimulationEngine(small_config)
        e3.initialize()
        assert e3._dest_pool_for(name) == []
        assert e3._dest_node_in_town(name) in set(e3._town_nodes[name])
    finally:
        config.DEMAND_CONFIG = orig
