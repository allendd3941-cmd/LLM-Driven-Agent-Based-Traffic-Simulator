"""Turning off UXsim trajectory logging must not affect detectors or vehicle behaviour.

Runs the same simulation with logging on (interval=1, reduce_memory_route_pref=False) and with the defaults
(interval=-1, reduce_memory_route_pref=True), then compares vehicle positions/states, entered links and
detector counts exactly. Detectors rely on log_t_link, which UXsim records in both settings.

Uses a 4 km crop: the invariant does not depend on network size, and two full-city Worlds (about 9 GB each)
would run out of memory.
"""

from __future__ import annotations

import dataclasses
import hashlib

import pytest

from llm_abm_simulator import config
from llm_abm_simulator.config import DEFAULT_CONFIG
from llm_abm_simulator.simulation.uxsim_engine import UXsimEngine
from llm_abm_simulator.spatial import gis_loader

pytest.importorskip("uxsim")

STEPS = 4
CROP_KM = 4.0  # radius around the stadium; covers enough cameras while keeping the World small


def _detector_counts(eng):
    """Return the cumulative counts of both directions of every detector as sorted, comparable tuples."""
    out = []
    for d in eng._detectors:
        a = d.get("a", {}) or {}
        b = d.get("b", {}) or {}
        out.append((d["id"],
                    tuple(sorted((k, int(v)) for k, v in a.items())),
                    tuple(sorted((k, int(v)) for k, v in b.items()))))
    return sorted(out)


def _detector_total(det) -> int:
    """Return the sum of all detector counts, to prove the comparison is not vacuous."""
    return sum(v for _, a, b in det for (_, v) in list(a) + list(b))


def _run(interval: int):
    orig = config.UXSIM_CONFIG
    try:
        config.UXSIM_CONFIG = dataclasses.replace(
            orig, vehicle_logging_interval=interval,
            reduce_memory_route_pref=(interval == -1), dev_crop_km=CROP_KM)
        config.set_runtime_ambient_count(250)
        cfg = dataclasses.replace(DEFAULT_CONFIG, nb_agents=180, max_steps=STEPS,
                                  step_minutes=5, use_llm=False, seed=7)
        eng = UXsimEngine(cfg)
        # Without the default cameras there would be nothing to compare.
        eng.set_detectors(gis_loader.load_default_detectors())
        eng.initialize()
        eng.resume()
        pos = hashlib.sha256()
        edges = hashlib.sha256()
        entered_total = 0
        for _ in range(STEPS):
            eng.step()
            for a in sorted(eng.agents, key=lambda x: x.agent_id):
                pos.update(f"{a.agent_id}|{round(a.x, 2)}|{round(a.y, 2)}|"
                           f"{a.route_status}|{a.selected_action}\n".encode())
            for aid in sorted(eng._step_entered_edges):
                rids = eng._step_entered_edges[aid]
                edges.update(f"{aid}|{','.join(rids)}\n".encode())
                entered_total += len(rids)
        det = _detector_counts(eng)
        return pos.hexdigest(), edges.hexdigest(), det, entered_total, len(eng._detectors)
    finally:
        config.UXSIM_CONFIG = orig


def test_logging_off_does_not_affect_detectors_or_logic():
    pos_on, edges_on, det_on, ent_on, ndet_on = _run(1)
    pos_off, edges_off, det_off, ent_off, ndet_off = _run(-1)

    # Guard against comparing two empty results: cameras, detections and entered links must exist.
    assert ndet_off >= 1, "crop 內無偵測器 → 對拍無意義（放大 CROP_KM）"
    assert _detector_total(det_off) > 0, "偵測器計數為 0 → 沒車經過相機，對拍空過（放大 CROP_KM）"
    assert ent_off > 0, "logging 關掉後進入邊為空 → log_t_link 沒運作"

    assert ent_on == ent_off
    assert edges_on == edges_off, "進入邊序列在 logging on/off 下不一致"
    assert det_on == det_off, "偵測器計數在 logging on/off 下不一致"
    assert pos_on == pos_off, "車輛位置/狀態在 logging on/off 下不一致"
