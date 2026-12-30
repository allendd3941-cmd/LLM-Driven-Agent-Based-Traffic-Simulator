"""Sparse route_search must match UXsim's native all-pairs route_pref exactly for actual destinations.

This is the correctness guarantee of simulation/uxsim_sparse_routing.py: less work, same result.
"""

from __future__ import annotations

import numpy as np
import pytest

uxsim = pytest.importorskip("uxsim")


def _build_small_world():
    """Build a small network and run it briefly to fill traveltime_instant (deterministic, no RNG)."""
    W = uxsim.World(name="t", deltan=1, tmax=600, print_mode=0, save_mode=0,
                    show_mode=0, random_seed=0, hard_deterministic_mode=True)
    coords = {"A": (0, 0), "B": (1000, 0), "C": (2000, 0), "D": (1000, 1000)}
    for nm, (x, y) in coords.items():
        W.addNode(nm, x, y)
    for a, b in [("A", "B"), ("B", "C"), ("A", "D"), ("D", "C"), ("B", "D")]:
        W.addLink(f"{a}{b}", a, b, length=1000, free_flow_speed=10, number_of_lanes=1)
        W.addLink(f"{b}{a}", b, a, length=1000, free_flow_speed=10, number_of_lanes=1)
    W.adddemand("A", "C", 0, 100, volume=5)
    W.adddemand("A", "B", 0, 100, volume=3)
    W.adddemand("D", "C", 0, 100, volume=2)
    W.exec_simulation(duration_t=120)  # fills traveltime_instant
    return W


def test_sparse_route_pref_matches_full():
    from llm_abm_simulator.simulation import uxsim_sparse_routing as sr

    W = _build_small_world()
    rc = W.ROUTECHOICE
    t = W.T * W.DELTAT
    try:
        # Native all-pairs, unpatched; starting from zeros gives a deterministic DUO initialization.
        sr.disable_sparse_routing()
        rc.route_pref[:] = 0
        rc.route_search_all(t, noise=0)
        rc.homogeneous_DUO_update()
        full = rc.route_pref.copy()

        # Sparse version, also from zeros.
        sr.enable_sparse_routing()
        rc.route_pref[:] = 0
        rc.route_search_all(t, noise=0)
        rc.homogeneous_DUO_update()
        sparse = rc.route_pref

        D = rc._sparse_dests
        assert len(D) >= 1  # B and C
        for k in D:
            assert np.array_equal(full[k], sparse[k]), f"終點 {k} 的 route_pref 與原生不一致"
    finally:
        sr.disable_sparse_routing()  # the patch is process-wide


def test_active_dests_collects_vehicle_destinations():
    from llm_abm_simulator.simulation import uxsim_sparse_routing as sr

    W = _build_small_world()
    D = set(int(x) for x in sr._active_dest_ids(W))
    # Demand is A->C, A->B and D->C.
    assert W.get_node("C").id in D
    assert W.get_node("B").id in D
    # A and D are no vehicle's destination; skipping them is what saves the work.
    assert W.get_node("A").id not in D


# ensure_dest_rows: destinations first used between two route searches (home nodes at egress)
#
# Sparse route_search computes route_pref rows only for current destinations. Egress vehicles are created
# later and head to new nodes whose rows are all zero until the next search (duo_update_time); under
# hard_deterministic they would take the first outgoing link at every node. ensure_dest_rows fills those
# rows with exactly the values native all-pairs would have at that moment.

def _build_world_for_replay(duo_update_time: float):
    """Same network with frequent route searches, to check ordered replay and the DUO mixing weights.

    Only B and C are destinations, so the rows of A and D stay zero in sparse mode.
    """
    W = uxsim.World(name="t", deltan=1, tmax=1200, print_mode=0, save_mode=0,
                    show_mode=0, random_seed=0, hard_deterministic_mode=True,
                    duo_update_time=duo_update_time, duo_update_weight=0.5)
    coords = {"A": (0, 0), "B": (1000, 0), "C": (2000, 0), "D": (1000, 1000)}
    for nm, (x, y) in coords.items():
        W.addNode(nm, x, y)
    for a, b in [("A", "B"), ("B", "C"), ("A", "D"), ("D", "C"), ("B", "D")]:
        W.addLink(f"{a}{b}", a, b, length=1000, free_flow_speed=10, number_of_lanes=1)
        W.addLink(f"{b}{a}", b, a, length=1000, free_flow_speed=10, number_of_lanes=1)
    W.adddemand("A", "C", 0, 600, volume=60)
    W.adddemand("A", "B", 0, 600, volume=30)
    W.adddemand("D", "C", 0, 600, volume=20)
    return W


def _native_and_sparse(until_t: float, duo_update_time: float = 60):
    from llm_abm_simulator.simulation import uxsim_sparse_routing as sr
    sr.disable_sparse_routing()
    Wn = _build_world_for_replay(duo_update_time)
    Wn.exec_simulation(until_t=until_t)
    sr.enable_sparse_routing()
    Ws = _build_world_for_replay(duo_update_time)
    Ws.exec_simulation(until_t=until_t)
    return Wn, Ws


def test_ensure_dest_rows_matches_native_after_several_searches():
    from llm_abm_simulator.simulation import uxsim_sparse_routing as sr
    try:
        Wn, Ws = _native_and_sparse(until_t=400)
        missing = [Ws.get_node("A").id, Ws.get_node("D").id]
        # Precondition: unused destination rows are zero in sparse mode but filled natively.
        for k in missing:
            assert not np.any(Ws.ROUTECHOICE.route_pref[k])
            assert np.any(Wn.ROUTECHOICE.route_pref[k])
        rng_state = Ws.rng.bit_generator.state

        assert sr.ensure_dest_rows(Ws, missing) == 2

        for k in missing:
            assert np.array_equal(Ws.ROUTECHOICE.route_pref[k], Wn.ROUTECHOICE.route_pref[k]), \
                f"補算的終點 {k} 列與原生 all-pairs 不一致"
        for k in Ws.ROUTECHOICE._sparse_dests:  # existing rows are untouched
            assert np.array_equal(Ws.ROUTECHOICE.route_pref[k], Wn.ROUTECHOICE.route_pref[k])
        assert Ws.rng.bit_generator.state == rng_state  # no RNG use, so the later simulation is unchanged
        assert sr.ensure_dest_rows(Ws, missing) == 0  # already up to date
    finally:
        sr.disable_sparse_routing()


def test_ensure_dest_rows_catches_up_again_after_later_searches():
    """After further searches, a second call replays the missed ones and still matches native all-pairs."""
    from llm_abm_simulator.simulation import uxsim_sparse_routing as sr
    try:
        sr.disable_sparse_routing()
        Wn = _build_world_for_replay(60)
        Wn.exec_simulation(until_t=200)
        sr.enable_sparse_routing()
        Ws = _build_world_for_replay(60)
        Ws.exec_simulation(until_t=200)
        A = Ws.get_node("A").id
        assert sr.ensure_dest_rows(Ws, [A]) == 1
        sr.disable_sparse_routing()
        Wn.exec_simulation(until_t=500)
        sr.enable_sparse_routing()
        Ws.exec_simulation(until_t=500)
        assert sr.ensure_dest_rows(Ws, [A]) == 1
        assert np.array_equal(Ws.ROUTECHOICE.route_pref[A], Wn.ROUTECHOICE.route_pref[A])
    finally:
        sr.disable_sparse_routing()


def test_ensure_dest_rows_is_noop_when_sparse_routing_is_off():
    from llm_abm_simulator.simulation import uxsim_sparse_routing as sr
    sr.disable_sparse_routing()
    W = _build_world_for_replay(60)
    W.exec_simulation(until_t=200)
    before = W.ROUTECHOICE.route_pref.copy()
    assert sr.ensure_dest_rows(W, [W.get_node("A").id]) == 0  # native all-pairs fills every row itself
    assert np.array_equal(W.ROUTECHOICE.route_pref, before)
