"""稀疏 route_search 對拍測試：稀疏版的 route_pref 必須與 UXsim 原生 all-pairs 對「實際終點」逐元素相同。

這是 simulation/uxsim_sparse_routing.py 的核心正確性保證——只算得少、結果不變。
"""

from __future__ import annotations

import numpy as np
import pytest

uxsim = pytest.importorskip("uxsim")


def _build_small_world():
    """小路網 + 幾台車，跑一小段讓 traveltime_instant 有值。回傳 World（hard_deterministic → 無 rng、可對拍）。"""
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
    W.exec_simulation(duration_t=120)   # 推進一小段，填 traveltime_instant
    return W


def test_sparse_route_pref_matches_full():
    from llm_abm_simulator.simulation import uxsim_sparse_routing as sr

    W = _build_small_world()
    rc = W.ROUTECHOICE
    t = W.T * W.DELTAT
    try:
        # 原生 all-pairs（確保未 patch；從全 0 route_pref 起 → DUO 確定性初始化）
        sr.disable_sparse_routing()
        rc.route_pref[:] = 0
        rc.route_search_all(t, noise=0)
        rc.homogeneous_DUO_update()
        full = rc.route_pref.copy()

        # 稀疏版（同樣從全 0 起）
        sr.enable_sparse_routing()
        rc.route_pref[:] = 0
        rc.route_search_all(t, noise=0)
        rc.homogeneous_DUO_update()
        sparse = rc.route_pref

        D = rc._sparse_dests
        assert len(D) >= 1                       # 有抓到實際終點（B、C）
        for k in D:
            assert np.array_equal(full[k], sparse[k]), f"終點 {k} 的 route_pref 與原生不一致"
    finally:
        sr.disable_sparse_routing()              # 還原，不污染其他測試


def test_active_dests_collects_vehicle_destinations():
    from llm_abm_simulator.simulation import uxsim_sparse_routing as sr

    W = _build_small_world()
    D = set(int(x) for x in sr._active_dest_ids(W))
    # 終點是 C 與 B（demand A→C、A→B、D→C）
    assert W.get_node("C").id in D
    assert W.get_node("B").id in D
    # A、D 不是任何車的終點 → 不在 active 集合（這正是稀疏的省力來源）
    assert W.get_node("A").id not in D


# ----------------------------------------------------------------------
# ensure_dest_rows：兩次 route_search 之間才首次被用到的終點（散場的 home 節點）
# ----------------------------------------------------------------------
# bug：稀疏 route_search 只替「搜尋當下已有車要去」的終點算 route_pref 列。散場車在宣告後才建、
# 終點是之前沒有車要去的 home 節點 → 該列全 0，要等下一次 route_search（預設 1800 s 後，或 run 結束後）
# 才補上；期間 hard_deterministic 下每個路口都選第一條出口，車往錯的方向開、塞在出口。
# ensure_dest_rows 要把這些列補成「原生 all-pairs 此刻會有的值」（逐元素相同）。

def _build_world_for_replay(duo_update_time: float):
    """與 _build_small_world 同路網，但 route_search 較頻繁（多次搜尋 → 驗證依序重放 + DUO 混合權重）。
    終點只有 B、C（A、D 不是任何車的終點 → 稀疏模式下這兩列全 0）。"""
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
        for k in missing:   # 前提：稀疏模式下沒有車要去的終點列是全 0（原生則已算好）
            assert not np.any(Ws.ROUTECHOICE.route_pref[k])
            assert np.any(Wn.ROUTECHOICE.route_pref[k])
        rng_state = Ws.rng.bit_generator.state

        assert sr.ensure_dest_rows(Ws, missing) == 2

        for k in missing:
            assert np.array_equal(Ws.ROUTECHOICE.route_pref[k], Wn.ROUTECHOICE.route_pref[k]), \
                f"補算的終點 {k} 列與原生 all-pairs 不一致"
        for k in Ws.ROUTECHOICE._sparse_dests:   # 原本就有的列不受影響
            assert np.array_equal(Ws.ROUTECHOICE.route_pref[k], Wn.ROUTECHOICE.route_pref[k])
        assert Ws.rng.bit_generator.state == rng_state   # 不消耗 rng（不改變之後的模擬）
        assert sr.ensure_dest_rows(Ws, missing) == 0      # 已是最新 → 不重算
    finally:
        sr.disable_sparse_routing()


def test_ensure_dest_rows_catches_up_again_after_later_searches():
    """補算後又經過幾次 route_search（這些終點仍沒有車要去）→ 再呼叫要補上錯過的搜尋，仍與原生相同。"""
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
    assert sr.ensure_dest_rows(W, [W.get_node("A").id]) == 0   # 原生 all-pairs 本來就每列都算
    assert np.array_equal(W.ROUTECHOICE.route_pref, before)
