# 背景常態交通流（Ambient Traffic）與兩層交通分析

在「去球場的事件車」之外，注入**不指定事件終點的常態背景車**，提供路網基礎負載，
讓事件車感知到的壅塞不只來自彼此；最終分析把背景＋事件車一起納入「路網層」評估。

對應程式碼：
- `src/llm_abm_simulator/mobility/demand.py`（`sample_od_pairs` 雙邊重力 OD、`sample_dest_town` 重生）
- `src/llm_abm_simulator/domain/agent.py`（`role` 欄位：`"event"` / `"ambient"`）
- `src/llm_abm_simulator/simulation/engine.py`（`_build_ambient_agents` / `_respawn_arrived_ambient` /
  `build_analysis` 的 `_network_analysis`）；UXsim 引擎另有 `_respawn_arrived_ambient_ux`
- `src/llm_abm_simulator/config.py` 的 `AmbientConfig` + `config/simulation.toml` 的 `[ambient]`

---

## 1. 設計（運輸規劃四步驟）

1. **Trip generation**：路網上維持 `[ambient].count` 台背景車，抵達後換新 OD 重生（`respawn`）→ 穩態背景流。
2. **Trip distribution**：鄉鎮對間的**雙邊重力模型**（`demand.sample_od_pairs`）：
   - 起點 i ∝ `population_i`
   - 終點 j ∝ `population_j × f(d_ij)`，j≠i；`f(d)=exp(−beta·d_km)` 或 `d_km^(−beta)`（沿用 `[demand].beta/decay`）
3. **Assignment**：與事件車同一張路網 → 產生 link flow / congestion。
4. **Performance**：路網層績效（見第 3 節）。

重生不 teleport：以目前位置為新起點、依距離衰減（`sample_dest_town`）抽新目的地。

背景車**一律走規則式核心、不呼叫 LLM、不存記憶（`memory == {}`）、不可 inspect**，純粹是路網負載來源。

無人口資料（`data/gis/town_population.csv` 全 0，或換縣市未附人口）→ `sample_od_pairs` 回 None → 背景車流自動停用。

---

## 2. 前端

- 背景車以低調的灰色半透明小點顯示、不可點選；圖例有「背景車流」顯示/隱藏開關，狀態列顯示「背景車 N」。
- 左側「背景常態車流」欄位可設定數量（0＝關閉），範圍 `0..[ambient].max_count`
  （`control{action:"set_ambient"}` → `config.set_runtime_ambient_count`，模擬進行中需先重設）。

---

## 3. 兩層交通分析（`build_analysis`）

### ① 事件層（只算事件車）
抵達曲線（累積 / 每步抵達率）、旅行時間分布、出發地 OD（實際 vs 重力期望）、號誌停等。

### ② 路網層（事件車＋背景車）
`_network_analysis`：
- **路網車流量隨時間**：事件 vs 背景（堆疊）。
- **服務水準 LOS**：由平均/尖峰 `congestion_proxy` 映射成 A–F。
- **Top-N 瓶頸路段**：整趟尖峰壅塞最高的路段（路名、V/C、LOS、尖峰車流/容量；`engine._road_peak` 全程累積尖峰）。
- **路網負載占比（事件 / 背景）**：以「車·步」累積量算出事件車佔路網負載的比例，不需另跑基線模擬。

> 路網層的流量/壅塞含所有移動中的車；事件 KPI 只算 `role=="event"` 的車。

---

## 4. 可調參數（`config/simulation.toml` 的 `[ambient]`）

```toml
[ambient]
enabled = true       # 是否注入背景常態車流
count = 0            # 穩態背景車數（前端可在 0..max_count 覆寫）
respawn = true       # 抵達後以新 OD 重生（false＝抵達即停）
max_count = 100000   # 前端/介入可設的背景車上限
```

換縣市請一併附該縣市人口 CSV，否則背景車流停用。

---

## 5. 與其他機制的關係

- **可重現性**：OD 抽樣與重生都走 seeded RNG，同 seed 同軌跡。
- **決策核心切換**：只影響事件車；背景車永遠規則式（見 `docs/DEMO_FEATURES_zh-TW.md`）。
- **NL 介入**：`demand_surge`（某區湧入 N 台）新增的是事件車；背景車不受 NL 介入移除。
