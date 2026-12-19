# 旅次記憶設計（單一 memory）

agent 的旅次記憶要像人類回想這趟旅程，而不是逐步回放原始數值：
人記得「那邊很塞、換過幾次路、走了大概多久」，不記 `congestion_proxy=0.43` 或路段 ID。
因此記憶是**固定大小**的單一物件，每步更新（不累加），並把量化感知轉成**質性印象**。
`summary` 由**確定性模板**生成，不經 LLM 重寫。

對應程式碼：
- `src/llm_abm_simulator/domain/agent.py`（`memory` 欄位、`update_memory`、`_compose_summary` 模板、質性轉換）
- `src/llm_abm_simulator/config.py` 的 `MemoryConfig`（質性門檻）+ `config/simulation.toml` 的 `[memory]`
- `src/llm_server/perception.py`（確定性模板：把 `memory.summary` 等組成文字給 decision，不呼叫 LLM）

背景車（ambient）**不存記憶**（`memory == {}`）；記憶只屬於事件車。見 `docs/AMBIENT_zh-TW.md`。

---

## 1. memory 的欄位

```json
{
  "summary": "從官田區出發前往安定區；一路大致順暢；曾在善化區一帶遇到壅塞；中途換了 2 次策略，目前採「avoid_congestion」；正在接近目的地；已行進約 30 分鐘。",
  "step": 30,                    // 目前 cycle
  "where": "善化區・南科九路",     // 行政區・路名
  "traffic_feel": "普通",         // 順暢 / 普通 / 壅塞（當下）
  "mode_used": "fast",           // 目前採用的 action mode
  "moved": "前進中",              // 前進中 / 緩慢 / 停滯（當下）
  "getting_closer": true,        // 是否比上一步更接近目的地
  "remaining": "約 7.6 公里",     // 粗略剩餘距離
  "elapsed": "約 30 分鐘（30 步）",
  "congested_spots": ["善化區"],  // 塞過的地點（去重、上限 congested_spots_max）
  "mode_switches": 2,            // 整趟換過幾次策略
  "overall_smoothness": "順暢"    // 整趟順暢度：順暢 / 中等 / 不順
}
```

## 2. 量化 → 質性印象

| 印象欄位 | 來源量化值 | 門檻（TOML `[memory]`） |
|---|---|---|
| `traffic_feel` | `congestion_proxy` 或 `is_crowded` | `≥ feel_congested_proxy` → 壅塞；`≥ feel_normal_proxy` → 普通；否則 順暢 |
| `moved` | 當步**有效速度**（位移÷週期時間，km/h） | `< moved_stalled_kmh` → 停滯（含等紅燈）；`< moved_slow_kmh` → 緩慢；否則 前進中 |
| `overall_smoothness` | 整趟平均 `congestion_proxy` | `≥ smoothness_rough_proxy` → 不順；`≥ smoothness_mid_proxy` → 中等；否則 順暢 |
| `where` | `current_town` + `current_road_name` | 兩者皆有 →「行政區・路名」；只有區 → 區；路名空則退回 road_id |

標籤文字（順暢/普通/壅塞…）是與 prompt 語意綁定的設計常數，定義在 `agent.py`；TOML 只調數值門檻。

## 3. `summary` 怎麼生成

每步把剛走完的一步摺疊進內部累積器（`agent.py` 中 `_` 開頭欄位，不外送）：
`_mode_switch_count`、`_congested_spots`（上限 `congested_spots_max`）、`_smoothness_sum/_smoothness_n`、`_start_cycle`。

`_compose_summary` 依序拼出：出發/目的地 → 整趟順暢度 → 塞過的地點 → 換策略次數 → 接近/抵達 → 已行進時間。
規則式與 LLM 核心皆同；零額外 token、無隨機、可重現。

## 4. 可調參數

```toml
[memory]
feel_congested_proxy = 0.6
feel_normal_proxy = 0.3
moved_stalled_kmh = 5.0
moved_slow_kmh = 15.0
smoothness_rough_proxy = 0.6
smoothness_mid_proxy = 0.3
congested_spots_max = 5        # 最多記幾個塞過的地點
distance_decimals = 1
```

改完重啟伺服器生效；缺值回退 `MemoryConfig` 預設。載入時檢查門檻合理性（如 `feel_normal_proxy ≤ feel_congested_proxy`），不合理直接報錯。

## 5. 資料流

- 寫入：引擎每步對**事件車**呼叫 `agent.update_memory(cycle, step_minutes, MEMORY_CONFIG)`。
- 送 LLM：`agent.build_api_payload()` 送 `memory` 欄位；`run_perception`（確定性模板）讀 `memory.summary` 組成感知文字給 `decision_making` prompt。
- 前端 inspect 的「旅次摘要」讀 snapshot 的 `trip_summary`（＝ `memory.summary`）。
- 散場時是否保留進場記憶由 `[egress].carry_ingress_memory` 決定（預設保留）；見 `docs/EGRESS_zh-TW.md`。
- persona 生成（`agent_profile`）與執行期旅次記憶互相獨立：persona prompt 不含記憶欄位。
