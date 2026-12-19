# 散場（Egress）疏運評估

在「進場（ingress：往球場）」之外的**散場（egress：離場返家）**階段與其交通評估。

對應程式：
- `config.py` `EgressConfig` + `config/simulation.toml` `[egress]`
- `domain/agent.py`（`phase`/`home_node`/`home_town`/`egress_cycle`/`egress_start_cycle`/`egress_arrival_cycle`/`begin_egress_leg`）
- `mobility/demand.py` `sample_residence`（人口加權抽居住地）
- `simulation/engine.py`（`_assign_home`/`_build_persona_residence`/`declare_egress`/`_handle_egress`/`_egress_analysis`）
- `web/websocket.py`（`declare_egress` 控制指令）
- 前端：`index.html` 活動階段卡 + 已返家 KPI + 分析③；`simulation.js`/`charts.js`/`app.js`

---

## 1. 階段模型
每台**事件車**有 `phase`：
```
ingress（往球場） → dwell（抵達球場停留） → egress（往家） → home（已返家）
```
- `dwell`：停車、不移動、不算路網流量。
- 宣告散場後，停留中的車在散場視窗內陸續離場 → `egress`（重新規劃路徑往家）。
- **背景車不分階段**（全程穩態負載）→ 散場壅塞 = 散場事件車 + 背景車。

## 2. 觸發方式：手動
由前端「宣告散場開始」按鈕觸發（`control{action:"declare_egress"}` → `engine.declare_egress()`），
等同操作者宣布比賽結束。目前沒有自動排程。

## 3. 散場終點（`destination`）
- `residence`（預設）：回**居住地**。
  - LLM 核心：persona 的 `residential_location`，以 `response_parser.normalize_town_name` 對應到行政區。
  - 對應不到 / 規則式車（無 persona）：`sample_residence`（∝ 各區人口、與距離無關）抽一個居住區。
  - 出生時（`_place_agent` → `_assign_home`）就決定 `home_town`/`home_node`，seeded、可重現。
- `origin`：回進場出生地（單純來回程）。

## 4. 散場錯開（`profile`）
宣告後每台車在 `window_minutes` 內 seeded 抽一個 `egress_cycle`：
- `peak`（預設）：大多數車在宣告後立刻離場、快速遞減（u²），洪峰最尖銳。
- `uniform`：視窗內平均離場。
- `gradual`：拖長、偏後段。

## 5. 跨旅次記憶（`carry_ingress_memory`，預設 `true`）
- `true`：`begin_egress_leg(carry_memory=True)` **保留**進場累積的記憶，散場 LLM 決策看得到進場經驗。
- `false`：重置記憶累積器，散場那一腿獨立量測。
- 前端「跨旅次記憶」選單或 `config.set_runtime_egress` 可即時切換。
- 散場旅時/OD/清場分析用獨立的 `egress_start_cycle / egress_arrival_cycle`，不受此旗標影響。
- 點選 agent 可看整趟路徑（`get_agent_path`），同 seed 開/關對照散場路徑差異。

## 6. 散場層評估（`build_analysis` 的 `egress`）
分析面板的**③ 散場層**（宣告散場後才有資料）：
- **疏散曲線**：累積返家 + 每步離場數。
- **散場旅行時間分布**（分鐘）。
- **返家地分布（OD）**：各區返家車數 Top。
- **清場時間（clearance time）**：從宣告散場到 90% 曾抵達球場的車返家所需分鐘數。
- summary：返家率、平均散場旅時、清場時間。

路網層（LOS / V·C / 瓶頸 / 車流量）本就統計所有移動中的車，散場車流自動納入，可與進場對照。

## 7. 設定（`config/simulation.toml` 的 `[egress]`）
```toml
[egress]
destination = "residence"   # residence | origin
window_minutes = 5          # 錯開離場視窗（分鐘）
profile = "peak"            # peak | uniform | gradual
extend_minutes = 60         # 宣告散場後最多延長幾分鐘（全部返家即提早結束；0＝不延長）
# carry_ingress_memory 未列於 TOML 時用 config.py 預設 true
```

## 8. 可重現性與限制
- 居住地抽樣、散場錯開時間都走 seeded RNG → 同 seed 同軌跡。
- 限制：
  1. 只能手動觸發。
  2. 散場視為單一返家旅次，未模型化多目的/轉乘。
  3. persona 居住地文字可能雜（已正規化）；規則式/對不到者用人口加權後備 → 散場 OD 是人口加權近似。
  4. run 最多跑到 `max_steps` + `extend_minutes`；屆時仍有車未返家，清場時間量不完整。
