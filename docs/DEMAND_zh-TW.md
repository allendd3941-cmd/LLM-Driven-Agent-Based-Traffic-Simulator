# 事件需求生成（出生地分配）— 重力模型

出生地與 persona 解耦：persona 只決定行為（`residential_location` 只當風味文字），
出生地由**生產約束重力模型**依各區**人口**與到**場館距離**的衰減加權抽樣。
因此 persona 池只需數百個原型，換圖層時出生地自動依該圖層人口分布生成。

## 模型

單一目的地（場館）、生產約束重力模型：

```
weight_i = population_i × f(d_i)
  f(d) = exp(−beta · d_km)      （decay = "exp"，預設）
       = d_km^(−beta)           （decay = "power"）
  P_i  = weight_i / Σ weight     （各區被抽中機率）
d_i = 區 i 形心到場館的距離（公尺座標 EPSG:3826）；下限 min_distance_km。
```

每個 agent 依 `P` 抽一個出生區（引擎的 seeded RNG → 同 seed 同結果）。

## 設定（`config/simulation.toml` 的 `[demand]`）

```toml
[demand]
enabled = true        # false → 回退既有出生地指派
beta = 0.08           # 距離衰減；越大越集中在近場館的區
decay = "exp"         # "exp" 或 "power"
min_distance_km = 0.5 # 距離下限，避免同區 d→0 權重爆掉
dest_pool_per_capita = 1000  # 稀疏終點：每區取 ceil(人口/此值) 個不重複隨機節點當終點池；0/負=停用
```

### 稀疏終點池（`dest_pool_per_capita`）

所有**終點**（背景車 OD 終點、散場回家的家）收斂到有界池：每區取 `ceil(人口 / dest_pool_per_capita)`
個不重複隨機節點。搭配 `[uxsim].sparse_route_search`，UXsim 的 DUO route_search 只需對這些終點算最短路。
- 起點不受影響（仍可為區內任一節點）。
- 池用獨立 rng 建，不擾動主隨機序列。`0/負`＝停用（終點為區內任一節點）。
- 機制詳見 [`ARCHITECTURE.md`](ARCHITECTURE.md)「City-scale performance」、`simulation/uxsim_sparse_routing.py`、`tests/simulator/test_sparse_routing.py`。

### 球場抵達圈（`arrival_radius_m`、`arrival_gates_per_car`）

事件車終點不是單一球場節點，而是以球場為心、半徑 `arrival_radius_m`（目前 600m）內的路網節點
（對應周邊停車場/入口）；車走到該節點即抵達（UXsim 原生 end_trip）。半徑越大，車越早在外圈抵達、
越少匯聚到核心，但「抵達」的語意也越寬。

- **K-nearest 分流**：從離出發地最近的 `arrival_gates_per_car`（預設 5）個圈內節點中，以穩定 hash
  （crc32(agent_id|seed)，跨進程可重現）挑一個，避免同方向車擠同一節點。`K=1` 只挑最近；圈內節點 < K 則用全部。
- 圈內無節點 → 回退單一球場節點。
- 已抵達車的顯示位置 snap 到其終點節點；前端以半透明圓圈顯示抵達圈（圖例「抵達圈」可開關）。
- `arrival_distance_threshold_m` 僅 legacy 引擎使用，勿與 `arrival_radius_m` 混淆。
- 程式：`engine._build_arrival_nodes` / `_assign_arrival_node`；測試 `tests/simulator/test_arrival_circle.py`、`test_arrival_spread.py`。

## 資料來源

- 人口：`data/gis/town_population.csv`（`town_name,population`，`#` 開頭為註解）。
- 目前是**近似值（約 2023 量級）**，只用於相對權重；可用內政部戶政司／臺南市民政局官方數據以同格式替換，不需改程式。
- 無人口資料（population 全 0）或 `enabled=false` → 略過重力生成，保留既有出生地指派。

## 程式對應

- `src/llm_abm_simulator/mobility/demand.py`：`gravity_weights` / `assign_origin_towns` / `expected_distribution`。
- `engine.initialize()`：`_initial_decisions()` 後呼叫 `demand.assign_origin_towns(...)` 覆寫出生地，再 `_place_agent`（區內隨機路網節點）。
- 稀疏終點池：`engine._build_dest_pool` / `_dest_node_in_town` / `_dest_pool_for`；稀疏 route_search 在 `simulation/uxsim_sparse_routing.py`。
- `domain/town.py`：`Town.population`；`spatial/gis_loader.py`：載入時 join 人口 CSV。
- Persona 池（`profile_pool`）仍指派 name/車種，但不決定出生地。
