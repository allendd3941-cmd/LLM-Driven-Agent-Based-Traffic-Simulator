"""simulation — 模擬引擎與相關元件。

- ``random_seed`` 統一亂數來源（同 seed → 同軌跡）。
- ``scheduler``   cycle / elapsed 時間推進與停止條件。
- ``metrics``     壅塞與分佈指標（記憶體中的 history，不寫檔）。
- ``engine``      legacy 引擎與生命週期：initialize / step / run / reset。
- ``uxsim_engine`` UXsim 物理/路由後端（預設；繼承 engine）。
"""

from __future__ import annotations

from .engine import SimulationEngine

__all__ = ["SimulationEngine"]
