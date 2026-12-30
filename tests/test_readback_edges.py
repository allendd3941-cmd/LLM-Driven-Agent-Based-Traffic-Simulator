"""Links read from veh.log_t_link must equal veh.traveled_route()[0].links, element by element.

uxsim_engine._readback relies on this to avoid the slower traveled_route(). Covers vehicles crossing several
links in one step.
"""

from __future__ import annotations

import pytest

uxsim = pytest.importorskip("uxsim")


def _build_world():
    """Build a small network with A->B->C->D demand, so vehicles cross several links per step."""
    W = uxsim.World(name="t", deltan=1, tmax=2000, print_mode=0, save_mode=0,
                    show_mode=0, random_seed=0, hard_deterministic_mode=True)
    coords = {"A": (0, 0), "B": (1000, 0), "C": (2000, 0), "D": (3000, 0), "E": (1000, 1000)}
    for nm, (x, y) in coords.items():
        W.addNode(nm, x, y)
    for a, b in [("A", "B"), ("B", "C"), ("C", "D"), ("A", "E"), ("E", "C")]:
        W.addLink(f"{a}{b}", a, b, length=1000, free_flow_speed=20, number_of_lanes=1)
    W.adddemand("A", "D", 0, 300, volume=12)
    W.adddemand("A", "C", 0, 300, volume=6)
    return W


def _seq_new(veh):
    """Return link names from log_t_link, using the same expression as uxsim_engine._readback."""
    return [e[1].name for e in veh.log_t_link if not isinstance(e[1], str)]


def _seq_old(veh):
    """Return link names from traveled_route(), or None if the vehicle has no route yet."""
    try:
        return [l.name for l in veh.traveled_route()[0].links]
    except Exception:  # noqa: BLE001
        return None


def test_edge_extraction_equivalent_every_step():
    W = _build_world()
    saw_multilink = False
    prev_len = {}
    for _ in range(20):
        W.exec_simulation(duration_t=100)  # 100 s at 20 m/s over 1000 m links: about 2 links per step
        for veh in W.VEHICLES.values():
            new = _seq_new(veh)
            old = _seq_old(veh)
            if old is None:
                continue
            assert new == old, f"veh {veh.name}: new={new} old={old}"
            # Make sure some vehicle really crosses several links in one step.
            pl = prev_len.get(veh.name, 0)
            if len(new) - pl >= 2:
                saw_multilink = True
            prev_len[veh.name] = len(new)
    assert saw_multilink, "測試情境應包含一步跨多條 link 的車（否則沒測到 A2）"


def test_empty_log_safe():
    """A vehicle that has not entered the network yields an empty list."""
    W = _build_world()
    for veh in W.VEHICLES.values():
        assert _seq_new(veh) == []
