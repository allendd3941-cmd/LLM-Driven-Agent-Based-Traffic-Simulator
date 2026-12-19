"""uxsim_sparse_routing.py — 稀疏終點 route_search（UXsim DUO 選路的吞吐優化）。

UXsim 的 `RouteChoice.route_search_all` 每 `duo_update_time` 對全節點當終點跑 all-pairs Dijkstra，
在全市路網是瓶頸。本模組 patch `RouteChoice`，只對「目前有車要去的終點集合 D」算最短路樹並只更新
`route_pref[k]`（k∈D）；`adj_mat_time` 逐字照原版建，故 `route_pref[D]` 與原生逐元素相同
（tests/test_sparse_routing.py）。前提：`next`/`dist` 只被 `homogeneous_DUO_update` 使用
（本專案不用 heterogeneous_DUO）。搭配 `[demand].dest_pool_per_capita` 收斂終點數；
`[uxsim].sparse_route_search=false` 退回原生。詳見 docs/ARCHITECTURE.md「City-scale performance」。

`ensure_dest_rows`：兩次搜尋之間才首次被用到的終點（散場的 home 節點）該列仍全 0，會依序重放錯過的
搜尋補齊；UXsimEngine._handle_egress 建車後呼叫。
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

logger = logging.getLogger(__name__)


def _active_dest_ids(W) -> np.ndarray:
    """目前所有 vehicle（含未出發/已抵達）的終點節點 id 集合（排序、去重）。"""
    ids = set()
    for v in W.VEHICLES.values():
        d = getattr(v, "dest", None)
        if d is not None:
            ids.add(d.id)
    return np.array(sorted(ids), dtype=int)


def _build_adj_mat_time(s, t: float, noise: float) -> None:
    """逐 link 建 adj_mat_time——**與 uxsim.RouteChoice.route_search_all 完全相同**（保證結果一致）。"""
    W = s.W
    n = len(W.NODES)
    s.adj_mat_time = np.zeros([n, n])
    adj_mat_link_count = np.zeros([n, n])
    for link in W.LINKS:
        i = link.start_node.id
        j = link.end_node.id
        if W.ADJ_MAT[i, j]:
            if W.hard_deterministic_mode is False:
                new_link_tt = link.traveltime_instant[-1] * W.rng.uniform(1, 1 + noise) + link.get_toll(t)
            else:
                new_link_tt = link.traveltime_instant[-1] + link.get_toll(t)
            cnt = adj_mat_link_count[i, j]
            s.adj_mat_time[i, j] = s.adj_mat_time[i, j] * cnt / (cnt + 1) + new_link_tt / (cnt + 1)
            adj_mat_link_count[i, j] += 1
            if link.capacity_in == 0:
                s.adj_mat_time[i, j] = np.inf
        else:
            s.adj_mat_time[i, j] = np.inf


def _sparse_route_search_all(s, t: float, infty=np.inf, noise=0):
    """只對 active 終點 D 算最短路樹（取代 all-pairs）。把 next 存成 compact (|D|, N)。"""
    _build_adj_mat_time(s, t, noise)
    adj_t = csr_matrix(s.adj_mat_time).T
    # 每次搜尋的轉置圖（稀疏）：供 ensure_dest_rows 重放（D 為空也要記，原生每次都更新每列）
    s.__dict__.setdefault("_adj_t_hist", []).append(adj_t)
    D = _active_dest_ids(s.W)
    s._sparse_dests = D
    if len(D) == 0:
        s._sparse_next = None
        return
    # 在轉置圖上從 D 個終點各做一次 Dijkstra：pred[m, i] = 在原圖中「從 i 往終點 D[m] 的下一個節點」。
    _dist, pred = dijkstra(adj_t, indices=D, return_predecessors=True)
    s._sparse_next = pred   # shape (|D|, N)


def _sparse_homogeneous_DUO_update(s):
    """只更新 route_pref 的 active 終點列（k∈D）；其餘列維持 0（沒車去、不影響選路）。"""
    W = s.W
    D = getattr(s, "_sparse_dests", None)
    nxt = getattr(s, "_sparse_next", None)
    if D is None or nxt is None or len(D) == 0:
        return
    if W.route_choice_update_gradual:
        weight0 = W.DUO_UPDATE_WEIGHT * (W.DELTAT / W.DUO_UPDATE_TIME)
    else:
        weight0 = W.DUO_UPDATE_WEIGHT
    start_nodes = np.array([l.start_node.id for l in W.LINKS])
    end_nodes = np.array([l.end_node.id for l in W.LINKS])
    rp = s.route_pref
    for m in range(len(D)):
        k = int(D[m])
        # 該終點下，每條 link 是否為「其起點往 k 的下一跳」→ 1，其餘 0（與原版 next_node_mask 同義）。
        mask = end_nodes == nxt[m][start_nodes]
        weight = 1.0 if np.sum(rp[k]) == 0 else weight0   # 空 preference → 確定性初始化（同原版）
        rp[k] = rp[k] * (1 - weight) + weight * mask
    hist = getattr(s, "_adj_t_hist", None)
    if hist:   # 記下每列已套用到第幾次搜尋（ensure_dest_rows 只重放之後錯過的）
        ver = s.__dict__.setdefault("_row_ver", {})
        last = len(hist) - 1
        for k in D:
            ver[int(k)] = last


def ensure_dest_rows(W, dest_ids, chunk: int = 256) -> int:
    """把終點 dest_ids 的 route_pref 列補到「原生 all-pairs 此刻會有的值」，回傳補了幾列。

    用於兩次 route_search 之間才首次被用到的終點（散場的 home 節點）：該列錯過了哪些搜尋，
    就用那些搜尋當下的圖（_adj_t_hist）依序重放 DUO 更新（空列 weight=1，其餘 DUO_UPDATE_WEIGHT，
    同 _sparse_homogeneous_DUO_update）→ 與原生逐元素相同（route_choice_update_gradual=False 時；
    gradual 模式每個 timestep 都混合一次，這裡每次搜尋只混合一次，為近似）。
    不消耗 rng、不重建 adj_mat_time；原生 all-pairs（未 patch）或尚未搜尋過時不動作。
    每批 chunk 個終點做 Dijkstra，限制暫存 dist/pred 記憶體。
    """
    if not _PATCHED:
        return 0
    s = getattr(W, "ROUTECHOICE", None)
    hist = getattr(s, "_adj_t_hist", None) if s is not None else None
    if not hist:
        return 0
    ver = s.__dict__.setdefault("_row_ver", {})
    last = len(hist) - 1
    first_missed = {}
    for k in {int(k) for k in dest_ids}:
        v = ver.get(k, -1)
        if v < last:
            first_missed[k] = v + 1
    if not first_missed:
        return 0
    if W.route_choice_update_gradual:
        weight0 = W.DUO_UPDATE_WEIGHT * (W.DELTAT / W.DUO_UPDATE_TIME)
    else:
        weight0 = W.DUO_UPDATE_WEIGHT
    start_nodes = np.array([l.start_node.id for l in W.LINKS])
    end_nodes = np.array([l.end_node.id for l in W.LINKS])
    rp = s.route_pref
    for m in range(min(first_missed.values()), last + 1):
        ks = sorted(k for k, f in first_missed.items() if f <= m)
        for i in range(0, len(ks), chunk):
            part = ks[i:i + chunk]
            _dist, pred = dijkstra(hist[m], indices=part, return_predecessors=True)
            for r, k in enumerate(part):
                mask = end_nodes == pred[r][start_nodes]
                weight = 1.0 if np.sum(rp[k]) == 0 else weight0
                rp[k] = rp[k] * (1 - weight) + weight * mask
    for k in first_missed:
        ver[k] = last
    return len(first_missed)


# UXsim 在 exec_simulation 內才建 W.ROUTECHOICE（非 World() 當下）→ 改 patch RouteChoice **類別**
# （時機無關、所有後續/既有 World 一致）。存原版以便 disable 還原（對拍/baseline）。
_PATCHED = False
_ORIG: dict = {}


def enable_sparse_routing() -> None:
    """patch uxsim.RouteChoice 類別 → DUO 用稀疏版（process-wide、idempotent）。"""
    global _PATCHED
    if _PATCHED:
        return
    from uxsim.uxsim import RouteChoice
    _ORIG["route_search_all"] = RouteChoice.route_search_all
    _ORIG["homogeneous_DUO_update"] = RouteChoice.homogeneous_DUO_update
    RouteChoice.route_search_all = _sparse_route_search_all
    RouteChoice.homogeneous_DUO_update = _sparse_homogeneous_DUO_update
    _PATCHED = True
    logger.info("UXsim 稀疏 route_search 已啟用（DUO 只對實際終點算最短路）")


def disable_sparse_routing() -> None:
    """還原 UXsim 原生 all-pairs route_search（[uxsim].sparse_route_search=false / 對拍 / 測試）。"""
    global _PATCHED
    if not _PATCHED:
        return
    from uxsim.uxsim import RouteChoice
    RouteChoice.route_search_all = _ORIG["route_search_all"]
    RouteChoice.homogeneous_DUO_update = _ORIG["homogeneous_DUO_update"]
    _PATCHED = False
