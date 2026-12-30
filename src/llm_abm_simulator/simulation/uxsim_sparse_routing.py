"""Sparse-destination route search for UXsim's DUO route choice.

UXsim's ``RouteChoice.route_search_all`` runs an all-pairs Dijkstra every ``duo_update_time``, which is
the bottleneck at city scale. This module patches ``RouteChoice`` to search only from the destinations
vehicles use and to update only their ``route_pref`` rows. ``adj_mat_time`` is built exactly as upstream,
so those rows are element-wise identical to the native result (tests/test_sparse_routing.py).

This requires that only ``homogeneous_DUO_update`` reads ``next`` and ``dist``, so heterogeneous_DUO is
not supported. ``[demand].dest_pool_per_capita`` limits the number of destinations;
``[uxsim].sparse_route_search = false`` restores the native search.
See docs/ARCHITECTURE.md, "City-scale performance".
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

logger = logging.getLogger(__name__)


def _active_dest_ids(W) -> np.ndarray:
    """Return the sorted destination node ids of all vehicles, including pending and arrived ones."""
    ids = set()
    for v in W.VEHICLES.values():
        d = getattr(v, "dest", None)
        if d is not None:
            ids.add(d.id)
    return np.array(sorted(ids), dtype=int)


def _build_adj_mat_time(s, t: float, noise: float) -> None:
    """Build adj_mat_time exactly as uxsim.RouteChoice.route_search_all, including its RNG draws."""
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
    """Search only from destinations in use (D), storing next hops as a compact (|D|, N) array."""
    _build_adj_mat_time(s, t, noise)
    adj_t = csr_matrix(s.adj_mat_time).T
    # Kept for ensure_dest_rows to replay. Recorded even if D is empty, since the native search updates
    # every row each time.
    s.__dict__.setdefault("_adj_t_hist", []).append(adj_t)
    D = _active_dest_ids(s.W)
    s._sparse_dests = D
    if len(D) == 0:
        s._sparse_next = None
        return
    # On the transposed graph, pred[m, i] is the next node from i toward destination D[m].
    _dist, pred = dijkstra(adj_t, indices=D, return_predecessors=True)
    s._sparse_next = pred


def _sparse_homogeneous_DUO_update(s):
    """Update only the route_pref rows of destinations in use; no vehicle reads the others."""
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
        # Links that are the next hop from their start node toward k (upstream's next_node_mask).
        mask = end_nodes == nxt[m][start_nodes]
        weight = 1.0 if np.sum(rp[k]) == 0 else weight0  # an empty row is set outright, as upstream
        rp[k] = rp[k] * (1 - weight) + weight * mask
    hist = getattr(s, "_adj_t_hist", None)
    if hist:  # last search applied to each row; ensure_dest_rows replays later ones
        ver = s.__dict__.setdefault("_row_ver", {})
        last = len(hist) - 1
        for k in D:
            ver[int(k)] = last


def ensure_dest_rows(W, dest_ids, chunk: int = 256) -> int:
    """Bring the route_pref rows of dest_ids to the values the native all-pairs search would hold now.

    Needed for destinations first used between two searches (home nodes at egress). Replays the DUO
    update on the stored graph of every search a row missed, so the result is element-wise identical to
    native when route_choice_update_gradual is False. Gradual mode is approximate: native blends at every
    time step, this blends once per search.

    Draws no random numbers. Does nothing if the patch is off or no search has run yet. Each Dijkstra
    call handles at most ``chunk`` destinations to bound memory. Returns the number of rows updated.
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


# UXsim creates W.ROUTECHOICE inside exec_simulation, not in World(), so the class is patched rather than
# an instance. The originals are kept so that disable_sparse_routing can restore them.
_PATCHED = False
_ORIG: dict = {}


def enable_sparse_routing() -> None:
    """Patch uxsim's RouteChoice class with the sparse versions (process-wide, idempotent)."""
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
    """Restore UXsim's native all-pairs route search."""
    global _PATCHED
    if not _PATCHED:
        return
    from uxsim.uxsim import RouteChoice
    RouteChoice.route_search_all = _ORIG["route_search_all"]
    RouteChoice.homogeneous_DUO_update = _ORIG["homogeneous_DUO_update"]
    _PATCHED = False
