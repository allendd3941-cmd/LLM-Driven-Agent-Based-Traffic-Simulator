"""llm_abm_simulator — Python-native 交通 ABM 模擬器。

交通 Agent-Based Model 模擬器，附一個薄的 FastAPI / WebSocket web 層做 demo。

分層架構：

- ``domain``     — 純資料模型（agent / road / town / state / events），無任何 I/O。
- ``spatial``    — GIS 載入、路網建構、路徑規劃、GeoJSON 輸出（依賴 geopandas / networkx）。
- ``decisions``  — 決策來源（規則式 / LLM adapter）與回應解析。
- ``mobility``   — 事件需求生成（出發地分配）。
- ``simulation`` — 模擬引擎、排程、指標、情境設定、亂數種子。
- ``web``        — FastAPI app、WebSocket handler、存取控制（薄層，不含模擬邏輯）。

原則：模擬狀態由本套件擁有，LLM 整合是 adapter。
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
