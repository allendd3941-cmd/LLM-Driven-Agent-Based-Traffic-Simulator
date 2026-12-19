# 系統總覽

**LLM-Driven Mobility Digital Twin for Event-Based Urban Traffic Simulation**（ACM SIGSPATIAL 2026 Demo）

在真實 OSM 路網與行政區人口上，以 **LLM 認知核心**驅動事件參與者（台南亞太棒球場進出場車流）的路徑策略決策，
疊加**規則式背景車流**，做成可即時互動的事件交通數位分身，並輸出交通主管機關視角的交通衝擊評估。

## 文件地圖

| 文件 | 內容 |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | 分層架構、每步資料流、UXsim 後端 |
| [ACTION_MODES_zh-TW.md](ACTION_MODES_zh-TW.md) | 三種 action_mode 與其路徑選擇映射 |
| [SCALING_zh-TW.md](SCALING_zh-TW.md) | 事件觸發 + 並行批次的 LLM 規模化、vLLM 啟動、引擎效能 |
| [DEMAND_zh-TW.md](DEMAND_zh-TW.md) | 事件車出生地的重力模型 |
| [AMBIENT_zh-TW.md](AMBIENT_zh-TW.md) | 背景常態車流與兩層交通分析 |
| [EGRESS_zh-TW.md](EGRESS_zh-TW.md) | 散場疏運評估 |
| [MEMORY_zh-TW.md](MEMORY_zh-TW.md) | 單一旅次記憶 |
| [ENVIRONMENT_zh-TW.md](ENVIRONMENT_zh-TW.md) | 送給 LLM 的環境感知 |
| [DEMO_FEATURES_zh-TW.md](DEMO_FEATURES_zh-TW.md) | 前端互動功能、協定、存取控制 |
| [DATA.md](DATA.md) | 資料來源（GIS、路網、人口、號誌） |

## 架構

- **`llm_abm_simulator`**（模擬器）：`domain`、`spatial`（路網 / GIS / 號誌）、`mobility`（重力需求）、
  `decisions`（核心 registry / 規則式 / LLM adapter / persona 池）、`simulation`（引擎）、`web`（FastAPI + WebSocket）。
- **`llm_server`**（LLM pipeline，in-process 呼叫）：人物生成、感知（確定性模板，不呼叫 LLM）、決策（結構化輸出）、
  RAG、暫停對話、NL 介入、vLLM client 與模型登錄表。
- **引擎**：預設 UXsim（車流物理與路徑選擇交給 UXsim）；`LLM_ABM_ENGINE=legacy` 切回自寫引擎。
- 前端：Leaflet + Chart.js（`simulation_web/frontend/`）。

## 設計重點

1. **可切換的決策核心**：事件車用 LLM（預設，`[llm].use_llm = true`）或規則式，前端可在執行期切換。
   LLM 呼叫失敗時自動 fallback 規則式；背景車永遠規則式。LLM 只選 `action_mode`（策略），不選路徑。
2. **事件觸發 + 並行批次**：LLM 模式下只有遇到壅塞（上升緣、過 cooldown）的車才重決，觸發車依 token 預算切批並行送出 →
   LLM 成本 ∝ 決策事件數，而非 agent × 步數。詳見 [SCALING](SCALING_zh-TW.md)。
3. **persona 與出生地解耦**：人格來自 LLM 生成的原型池（`[profile].pool_size`，車多時循環重用，也可離線預先生成放入
   `output/agent_profile_output_1.txt`）；出生地由生產約束重力模型決定（`T_i ∝ 人口_i × f(d_i)`，`[demand]`）。
4. **LLM 事件車 + 規則式背景流**：背景車以雙邊重力 OD 產生並在抵達後重生，提供路網基礎負載（`[ambient]`）。
5. **時空需求**：事件車在 `[departure].window_minutes` 內依 profile 分批出發；手動「宣告散場」後依 `[egress]` 錯開離場返家，
   同一次模擬涵蓋進場與散場兩個尖峰。
6. **兩層交通評估**：事件層（抵達曲線、旅行時間、OD vs 重力期望）與路網層（LOS、瓶頸 V/C、事件車負載比），加上散場層與車流監測器；可匯出 Shapefile 與 CSV。
7. **確定性記憶與感知**：每車單一旅次記憶，`summary` 一律由確定性模板產生（不呼叫 LLM）；感知同樣是確定性模板。
8. **號誌**：ESRI 號誌點位 snap 到路網節點，兩相位交替（`[signals]`）。
9. **互動數位分身**：模型選擇、Prompt 編輯、RAG、場景切換/上傳、暫停查詢與 NL 介入，見 [DEMO_FEATURES](DEMO_FEATURES_zh-TW.md)。

現成元件（引用、非本專案貢獻）：UXsim、vLLM、networkx、OSMnx、shapely / pyproj、scikit-learn、FastAPI / uvicorn、Leaflet、Chart.js。

## 可重現性

- 全程 seeded RNG（`[reproducibility].seed`）：同 seed → 同軌跡（車輛建立、出生地、背景 OD、persona 分批）。
- LLM 文字（決策理由與 mode 選擇）是唯一的非確定來源；記憶與感知皆為確定性模板。
- 大規模近似（`nearby_mode`、`town_mode`）都可切回 `exact`。
- 號誌點位與人口 CSV 隨 repo 提供；全台南市 OSM 路網 `data/tainan_roads.graphml` 不進 repo，首次執行時以 OSMnx 自動下載建檔（需網路，或事先建好放入）。

## 限制

1. 台南只有號誌點位、沒有時相資料 → `cycle_s` / `yellow_s` 為合成值，不是真實號誌孿生。
2. `data/gis/town_population.csv` 為近似人口值。
3. RAG 為 TF-IDF（非語意 embedding）。
4. NL 介入只有受限動作集；`avoid_area` 只在 legacy 引擎影響路由，UXsim 上僅記錄。
5. 鄰近車數與 `current_town` 預設為近似（可切 `exact`）。
6. 車數 > persona 原型數時會出現同名車。
7. 網頁上傳場景只接受本專案格式的 graphml。
8. LOS / 容量為壅塞 proxy 映射，未經 HCM 校準。
9. 一個 vLLM process 只服務一個模型；很新的 GPU（如 sm_120）需較新的 vllm 與 CUDA 12.8+ torch。

## 執行

- **一鍵啟動**：`./start_demo.sh`（檢查環境 → vLLM 7B :8001 + 1.5B :8002 → 網頁 :8080）。SSH 通道、`DEMO_TOKEN` 等用法見腳本檔頭。
- **手動**：先依 [SCALING §1](SCALING_zh-TW.md) 啟動 vLLM（務必 `--host 127.0.0.1`），再開網頁；連線設定在 `.env`
  （`VLLM_URL`、`VLLM_SMALL_URL`，`VLLM_MODEL` 選用）。
- **無 GPU**：前端決策核心選「規則式」，或設 `[llm].use_llm = false`。
