"""Runtime signal system: phase groups and red/green state.

Reads the scenario's signal file (default ``data/tainan_signals.json``, built offline by
``build_signals.py``). Without the file there are no signals.

One road axis has right of way at a time:
    tc = (elapsed_s + offset) % cycle, half = cycle / 2
    group 0 (reference axis) is green for tc in [0, half - yellow)
    group 1 (perpendicular axis) is green for tc in [half, cycle - yellow)
Both groups are red during the yellow interval that ends each half.

Cycle and yellow are synthetic values from ``[signals]``, since Tainan publishes no signal timing.
"""

from __future__ import annotations

import json
import logging

from .. import config

logger = logging.getLogger(__name__)

SIGNALS_JSON = config.DATA_DIR / "tainan_signals.json"

# Approaches within this angle (degrees) of the reference axis belong to phase group 0, the others to
# group 1.
_GROUP_HALF_WIDTH = 45.0


def _circ_dist_180(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


class SignalSystem:
    """Signal phase queries. Stateless: the phase depends only on elapsed_s."""

    def __init__(self, signals: dict[str, dict], cycle_s: float, yellow_s: float,
                 enabled: bool = True) -> None:
        self._signals = signals
        self.cycle_s = max(1.0, float(cycle_s))
        self.yellow_s = max(0.0, float(yellow_s))
        self.enabled = enabled and bool(signals)

    def is_signalized(self, node: str) -> bool:
        return self.enabled and node in self._signals

    def group(self, node: str, bearing_deg: float) -> int:
        """Return an approach's phase group: 0 on the reference axis or without a signal, otherwise 1."""
        cfg = self._signals.get(node)
        if cfg is None:
            return 0
        return 0 if _circ_dist_180(bearing_deg % 180.0, cfg["ax"]) <= _GROUP_HALF_WIDTH else 1

    def is_green(self, node: str, bearing_deg: float, elapsed_s: float) -> bool:
        """Return whether an approach is green at elapsed_s; always True without a signal.

        Used by the legacy engine only; UXsim runs its own signal phases (see uxsim_builder).
        """
        if not self.enabled:
            return True
        cfg = self._signals.get(node)
        if cfg is None:
            return True
        if not cfg.get("two", True):
            return True  # single-axis or ramp signal: always green for vehicles
        g = 0 if _circ_dist_180(bearing_deg % 180.0, cfg["ax"]) <= _GROUP_HALF_WIDTH else 1
        tc = (elapsed_s + cfg["off"]) % self.cycle_s
        half = self.cycle_s / 2.0
        if g == 0:
            return 0.0 <= tc < (half - self.yellow_s)
        return half <= tc < (self.cycle_s - self.yellow_s)

    def phase_payload(self) -> dict:
        """Return the static signal settings; the frontend animates the phases from elapsed time."""
        return {
            "cycle_s": self.cycle_s,
            "yellow_s": self.yellow_s,
            "group_half_width": _GROUP_HALF_WIDTH,
            "signals": [
                {"id": nid, "lat": c["lat"], "lng": c["lng"],
                 "ax": c["ax"], "off": c["off"], "two": c.get("two", True)}
                for nid, c in self._signals.items()
            ],
        }

    def __len__(self) -> int:
        return len(self._signals)


def load_signal_system(cfg: config.SignalConfig | None = None) -> SignalSystem:
    """Load the active scenario's signals, or a disabled system if off, missing or unreadable."""
    cfg = cfg or config.SIGNAL_CONFIG
    if not cfg.enabled:
        return SignalSystem({}, cfg.cycle_s, cfg.yellow_s, enabled=False)
    from .. import scenarios
    path = scenarios.active().signals_json
    if not path.exists():
        logger.info("找不到 %s，號誌系統停用（行為同無號誌）。可執行 build_signals 產生。", path)
        return SignalSystem({}, cfg.cycle_s, cfg.yellow_s, enabled=False)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        logger.warning("號誌 artifact 載入失敗（%s），停用號誌系統", e)
        return SignalSystem({}, cfg.cycle_s, cfg.yellow_s, enabled=False)
    signals = data.get("signals", {})
    logger.info("號誌系統就緒：%d 號誌路口，cycle=%.0fs yellow=%.0fs", len(signals), cfg.cycle_s, cfg.yellow_s)
    return SignalSystem(signals, cfg.cycle_s, cfg.yellow_s, enabled=True)
