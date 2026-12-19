# Action Mode（三種行為模式）

每台事件車在每個 cycle 有一個 `action_mode`，由決策核心（規則式或 LLM）決定。核心**只回傳 mode 名字**，
套用時由引擎翻成路徑選擇行為。語意定義在 `src/llm_server/prompts/decision_making_prompt.txt`：

| mode | 語意 |
|---|---|
| `fast` | 想要快一點 |
| `tolerate_congestion` | 塞車也沒關係、不改道 |
| `avoid_congestion` | 避開壅塞、改道繞行 |

---

## 1. UXsim 引擎（預設）

三個 mode 只映射到 UXsim 既有的路徑選擇參數，**不自算路徑**（方向一律來自 UXsim 的最短時間樹）：

| mode | UXsim 設定 |
|---|---|
| `fast` | `homogeneous_DUO`，清空 prefer/avoid（純最短時間） |
| `avoid_congestion` | DUO + `set_links_avoid`：避開 `congestion_proxy ≥ [perception].crowded_road_threshold`（預設 0.6）的 link；每個節點至少保留一個出口，車不會卡死 |
| `tolerate_congestion` | 凍結當下的 `route_pref`（複製）並設 principle `"fixed"`：之後不再改道 |

- **重算時機**：mode 一改變，下一步就套用；`avoid_congestion` 另在車輛處於壅塞且距上次重算超過
  `[scaling].reroute_cooldown_minutes`（預設 10 模擬分鐘）時重算避開集合。
- 背景車（ambient）不經此映射，一律純 DUO。
- 實作：`simulation/uxsim_engine.py`（`_inject_routes` / `_apply_action_mode` / `_safe_congested_avoid_set`）；
  更多見 [`ARCHITECTURE.md`](ARCHITECTURE.md)「UXsim backend」。

> `[action_modes.*]` 的權重、期望速度與策略旗標**只有 legacy 引擎會讀**（下節）；在 UXsim 上改這些值不影響結果。

---

## 2. Legacy 引擎（`LLM_ABM_ENGINE=legacy`）

legacy 引擎用 Dijkstra（`spatial/routing.py` `_edge_cost`）自算路徑，每個 mode 是一組**數值 + 策略旗標**，
集中在 `config/simulation.toml` 的 `[action_modes.<mode>]`。

### 基礎邊成本
```
edge_cost = length × (
    w_time     · (length / speed) / 100
  + w_distance · 1
  + w_comfort  · (1 + congestion × 1.5)
  + w_capacity · (1 + congestion × 2.0)
)
```
`congestion` 即 `congestion_proxy`。車輛所在路段 `congestion_proxy ≥ crowded_road_threshold` 時視為壅塞（`is_crowded`），會觸發重算。

### 策略旗標（預設皆關閉 → 等同基礎最短路徑）
| 旗標 | 作用 | 關閉值 |
|---|---|---|
| `congestion_penalty` | 成本 ×(1 + penalty × congestion) | `0.0` |
| `avoid_threshold` | `congestion_proxy >` 此值的邊成本 ×25（近乎封路） | `1.0` |
| `road_class_bias` | `>0`：幹道打折、小路加罰（目前無 mode 使用） | `0.0` |
| `recompute_on_crowded` | 壅塞時是否重算路徑 | `true` |
| `route_randomness` | 每邊成本 ±值的確定性微擾（`crc32` 雜湊，同 seed 可重現），分散車流 | `0.0` |

### 目前 TOML 值
| mode | desired_speed_kmh | time | distance | comfort | capacity | 旗標 |
|---|---|---|---|---|---|---|
| `fast` | 100 | 0.70 | 0.20 | 0.05 | 0.05 | randomness 0.05 |
| `tolerate_congestion` | 80 | 0.55 | 0.30 | 0.10 | 0.05 | `recompute_on_crowded=false`、randomness 0.05 |
| `avoid_congestion` | 80 | 0.20 | 0.10 | 0.25 | 0.45 | penalty 3.0、avoid_threshold 0.6、randomness 0.20 |

- 缺某個 key 回退 `config.py` `_DEFAULT_ACTION_MODE_PROFILES` 的程式預設；TOML key 名稱即 `ActionModeProfile` 欄位名。改值後重設模擬即生效。
- `[scaling].route_trees = true`（預設）時改用反向終點樹路由，同 mode + 終點共用一棵樹，`route_randomness` 不再分車、只在 `route_trees = false` 時逐車分散。
- 套用流程：`VehicleAgent.apply_action_mode` → `routing_strategy()` → `routing.find_path` / 終點樹。

---

## 3. 限制

- 各 mode 的差異要在模擬跑出壅塞後才明顯；開場低壅塞時可能走相同路線。
- 數值為 demo 取向的經驗值，未以實測資料校準。
