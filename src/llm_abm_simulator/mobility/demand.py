"""Travel demand from a gravity model.

Event vehicles share one destination, so their origins follow an attraction-constrained model that is
independent of the persona: with [demand].enabled, the drawn district replaces the origin taken from the
persona's residential_location.

    weight_i = population_i * f(d_i)
    f(d) = exp(-beta * d_km)    (decay="exp")
         = d_km ** (-beta)      (decay="power")
    P_i = weight_i / sum(weight)

beta is the distance sensitivity, and d_km is at least min_distance_km. All sampling is seeded and
reproducible. Without population data, or when disabled, the engine keeps the existing origins.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..config import DemandConfig
    from ..domain.town import Town

logger = logging.getLogger(__name__)


def gravity_weights(towns: list["Town"], venue_xy: tuple[float, float],
                    cfg: "DemandConfig") -> list[tuple["Town", float]] | None:
    """Return [(town, weight)] for the districts with population, or None if there are none."""
    vx, vy = venue_xy
    out: list[tuple[Town, float]] = []
    total = 0.0
    for t in towns:
        if t.population <= 0 or t.centroid_metric is None:
            continue
        d_m = math.hypot(t.centroid_metric.x - vx, t.centroid_metric.y - vy)
        d_km = max(d_m / 1000.0, cfg.min_distance_km)
        decay = math.exp(-cfg.beta * d_km) if cfg.decay == "exp" else d_km ** (-cfg.beta)
        w = t.population * decay
        if w > 0:
            out.append((t, w))
            total += w
    if not out or total <= 0:
        return None
    return out


def assign_origin_towns(agents, towns: list["Town"], venue_xy: tuple[float, float],
                        rng, cfg: "DemandConfig") -> bool:
    """Set ``origin_town`` of each agent from the gravity model (seeded, one draw per agent).

    Return False when disabled or without population data; the engine then keeps the existing origins.
    """
    if not cfg.enabled:
        return False
    weighted = gravity_weights(towns, venue_xy, cfg)
    if weighted is None:
        logger.warning("無人口資料可用，重力需求生成略過（保留既有出生地）。")
        return False

    names = [t.town_name for t, _ in weighted]
    cum: list[float] = []
    acc = 0.0
    for _, w in weighted:
        acc += w
        cum.append(acc)
    total = cum[-1]

    for a in agents:
        r = rng.random() * total
        # Binary search for the drawn district
        lo, hi = 0, len(cum) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if r <= cum[mid]:
                hi = mid
            else:
                lo = mid + 1
        a.origin_town = names[lo]
    logger.info("重力需求生成完成：%d agents 分配到 %d 個有人口的區（beta=%.3f, decay=%s）",
                len(agents), len(names), cfg.beta, cfg.decay)
    return True


def _weighted_index(cum: list[float], total: float, rng) -> int:
    """Draw an index from cumulative weights by binary search (one RNG draw)."""
    r = rng.random() * total
    lo, hi = 0, len(cum) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if r <= cum[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


def sample_od_pairs(towns: list["Town"], n: int, rng, cfg: "DemandConfig"
                    ) -> list[tuple[str, str]] | None:
    """Draw ``n`` origin-destination district pairs for background traffic (seeded, reproducible).

    This is a production-constrained gravity model, i.e. trip generation and distribution of the
    four-step model:

        origin i:       proportional to population_i
        destination j:  proportional to population_j * f(d_ij), j != i

    f is the decay function in the module docstring. Return None if fewer than two districts have
    population data, which disables background traffic.
    """
    if n <= 0:
        return None
    pops = [t for t in towns if t.population > 0 and t.centroid_metric is not None]
    if len(pops) < 2:
        return None
    names = [t.town_name for t in pops]
    cx = [t.centroid_metric.x for t in pops]
    cy = [t.centroid_metric.y for t in pops]

    # Cumulative origin weights (population)
    o_cum: list[float] = []
    acc = 0.0
    for t in pops:
        acc += t.population
        o_cum.append(acc)
    o_total = o_cum[-1]

    out: list[tuple[str, str]] = []
    for _ in range(n):
        oi = _weighted_index(o_cum, o_total, rng)
        # Cumulative destination weights (population times distance decay), excluding the origin
        d_cum: list[float] = []
        acc = 0.0
        for j, t in enumerate(pops):
            if j == oi:
                acc += 0.0
                d_cum.append(acc)
                continue
            d_m = math.hypot(cx[j] - cx[oi], cy[j] - cy[oi])
            d_km = max(d_m / 1000.0, cfg.min_distance_km)
            decay = math.exp(-cfg.beta * d_km) if cfg.decay == "exp" else d_km ** (-cfg.beta)
            acc += t.population * decay
            d_cum.append(acc)
        d_total = d_cum[-1]
        if d_total <= 0:
            di = (oi + 1) % len(pops)
        else:
            di = _weighted_index(d_cum, d_total, rng)
        out.append((names[oi], names[di]))
    return out


def sample_dest_town(towns: list["Town"], origin_xy: tuple[float, float],
                     rng, cfg: "DemandConfig") -> str | None:
    """Draw a destination district for a respawning background vehicle, by population and distance decay.

    Return None without population data.
    """
    pops = [t for t in towns if t.population > 0 and t.centroid_metric is not None]
    if not pops:
        return None
    ox, oy = origin_xy
    cum: list[float] = []
    acc = 0.0
    for t in pops:
        d_m = math.hypot(t.centroid_metric.x - ox, t.centroid_metric.y - oy)
        d_km = max(d_m / 1000.0, cfg.min_distance_km)
        decay = math.exp(-cfg.beta * d_km) if cfg.decay == "exp" else d_km ** (-cfg.beta)
        acc += t.population * decay
        cum.append(acc)
    if acc <= 0:
        return None
    return pops[_weighted_index(cum, acc, rng)].town_name


def sample_residence(towns: list["Town"], rng) -> str | None:
    """Draw a home district by population, regardless of distance; None without population data.

    Fallback egress destination for rule-based vehicles (no persona) and personas whose residence
    matches no district.
    """
    pops = [t for t in towns if t.population > 0]
    if not pops:
        return None
    cum: list[float] = []
    acc = 0.0
    for t in pops:
        acc += t.population
        cum.append(acc)
    if acc <= 0:
        return None
    return pops[_weighted_index(cum, acc, rng)].town_name


def expected_distribution(towns: list["Town"], venue_xy: tuple[float, float],
                          cfg: "DemandConfig", top_k: int = 10) -> list[tuple[str, float]]:
    """Return the ``top_k`` districts by expected share of visitors, or [] without population data."""
    weighted = gravity_weights(towns, venue_xy, cfg)
    if weighted is None:
        return []
    total = sum(w for _, w in weighted)
    rows = sorted(((t.town_name, w / total) for t, w in weighted), key=lambda x: x[1], reverse=True)
    return rows[:top_k]
