# 環境感知設計（送 LLM 的環境資訊）

送給 LLM 決策的環境資訊要讓 LLM 看懂「塞在哪、會不會更糟、接下來的路順不順」，
同時控制 prompt 長度。

對應程式碼：
- `src/llm_abm_simulator/simulation/engine.py`（`_environment_summary` 算全域熱點/趨勢、`_llm_environment` 瘦身、`_refresh_env_labels` / `_road_ahead` 算每車質性標籤）
- `src/llm_abm_simulator/simulation/uxsim_engine.py`（UXsim 版 `_road_ahead`）
- `src/llm_abm_simulator/domain/agent.py`（`build_environment_payload` 組裝、質性標籤常數與 helper）
- `src/llm_abm_simulator/config.py` 的 `PerceptionContextConfig` + `config/simulation.toml` 的 `[perception_context]`
- `src/llm_server/perception.py`（**確定性模板**：把結構化環境組成感知文字，不呼叫 LLM）
- `src/llm_server/prompts/decision_making_prompt.txt`（decision prompt）

LLM 選 action_mode（fast / avoid_congestion / tolerate_congestion）需要的是：前方路況、壅塞的空間分布、
自己快不快、目前走在哪條路。以下設計只送這些，且全部質性化。

---

## 1. 全域環境（每步一份，不隨 agent 數膨脹）

**給 LLM 的精簡質性版**（`engine._llm_environment`）：

| 欄位 | 內容 | 來源 |
|---|---|---|
| `cycle` | 目前模擬 cycle | — |
| `destination_town` | 事件目的地 | cfg |
| `overall_traffic` | 全市整體壅塞：順暢 / 普通 / 壅塞 | `average_congestion_proxy` 套 `[memory]` 的 `feel_*` |
| `congestion_trend` | 改善中 / 持平 / 惡化中 | 本步 vs 上一步平均壅塞，門檻 ±0.02 |
| `congestion_hotspots` | top-K 壅塞**行政區**，每筆 `{town, level, crowded_roads}` | 由 agent 所在區 + 路況聚合 |

```jsonc
"environment": {
  "cycle": 12,
  "destination_town": "安定區",
  "overall_traffic": "普通",
  "congestion_trend": "惡化中",
  "congestion_hotspots": [
    {"town": "善化區", "level": "壅塞", "crowded_roads": 6},
    {"town": "永康區", "level": "普通", "crowded_roads": 3}
  ]
}
```

`_environment_summary` 的完整輸出另含 `agent_count` / `active_road_count` / `crowded_road_count` /
`average_congestion_proxy` / `elapsed_minutes` 等裸統計，只給 recorder/前端，不進 LLM。

熱點由 agent 的 `current_town` + `congestion_proxy` 聚合（`congestion_proxy ≥ [perception].crowded_road_threshold`
的路段計為壅塞），成本 O(agent 數)，不掃全路網；只列有壅塞的行政區。

## 2. 每車局部（純質性，不送裸 proxy）

| 欄位 | 內容 | 算法 |
|---|---|---|
| `current_road` | 「路名（等級）」 | `road_name` + 清理後的 `highway`；路名缺時退到等級 / road_id |
| `traffic_here` | 腳下壅塞感：順暢 / 普通 / 壅塞 | `congestion_proxy` 套 `[memory]` 的 `feel_*` |
| `speed_status` | 自由流 / 略慢 / 壅塞緩行 / 已抵達 | `speed_kmh ÷ 速限`，門檻 `speed_free_ratio` / `speed_slow_ratio` |
| `road_ahead` | 前方路況 | 見下 |

```jsonc
"current_road": "南科九路（secondary）",
"traffic_here": "普通",
"speed_status": "略慢",
"road_ahead": "下一條路壅塞（南科路）"
```

`road_ahead` 只看前方（腳下由 `traffic_here` 表示），壅塞判定為 `congestion_proxy ≥ feel_congested_proxy`：
- **UXsim（預設）**：看朝終點的**下一條 link**（目前 link 末端節點、UXsim `route_pref` 最大的出口邊）→
  「下一條路壅塞（路名）」或「前方順暢」。背景車一律回「前方順暢」。
- **legacy 引擎**：沿 `current_path` 從下一段起往前看 `lookahead_distance_m`，回「前方約 X 公里後壅塞（路名）」或「前方順暢」。

## 3. 控制 context 的做法

| 槓桿 | 做法 |
|---|---|
| 質性編碼 | `順暢/普通/壅塞`、`自由流/略慢` 等標籤取代浮點數（與記憶同一套詞彙） |
| 全域只送一份 | `congestion_hotspots` / `congestion_trend` 放全域，不在每個 agent 重複 |
| 上限 | `hotspots_top_k` 限制熱點數 |
| 只列有壅塞的區 | 順暢區不佔位 |

## 4. 可調參數（`config/simulation.toml` 的 `[perception_context]`）

```toml
[perception_context]
hotspots_top_k = 5           # 全域熱點取前幾個行政區
lookahead_distance_m = 500   # 僅 legacy 引擎：road_ahead 往前看的距離（公尺）
speed_free_ratio = 0.8       # speed/速限 ≥ 此值 →「自由流」
speed_slow_ratio = 0.5       # ≥ 此值 →「略慢」；否則「壅塞緩行」
```

質性門檻沿用 `[memory]` 的 `feel_congested_proxy` / `feel_normal_proxy`；標籤文字是設計常數，定義在 `domain/agent.py`。

## 5. 資料流

- engine 每步在 `_refresh_agent_perception` → `_refresh_env_labels` 算每車 `traffic_here / speed_status / road_ahead`；
  `_environment_summary` 算全域 `congestion_trend / congestion_hotspots`。
- `agent.build_environment_payload()` 組每車環境；全域環境經 `engine._llm_environment()` 瘦身後由 `decisions/llm_adapter.py` 的 `_build_step_payload` 組進 prompt payload。
  `perception.py` 確定性組成感知文字，交給 `decision_making` prompt。
- 全為規則運算，不含隨機、不呼叫 LLM，維持「同 seed → 同軌跡」。
- **與路徑選擇的關係**：這些資訊只影響 LLM 選哪個 action_mode；實際改道由引擎依 mode 執行。
  UXsim 上 `avoid_congestion` 避開 `congestion_proxy ≥ [perception].crowded_road_threshold` 的 link（見 `uxsim_engine._inject_routes`）；
  legacy 引擎由 `spatial/routing.py` 的加權最短路與 action_mode 的 `avoid_threshold` 等旗標決定。
