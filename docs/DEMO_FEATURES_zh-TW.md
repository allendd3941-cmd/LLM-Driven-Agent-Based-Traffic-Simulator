# 互動 Demo 功能

前端（`simulation_web/frontend/`）與後端之間全部走 WebSocket `control{action, value}` 訊息；
少數上傳/下載走 HTTP。UI 文字預設英文（`i18n.js`，設 `window.LANG = "zh"` 改回中文）。

## 1. 介面

- **頂列**：開始 / 暫停 / 單步 / 重設、執行狀態（待命 / 執行中第 N 步 / 已暫停 / 已完成）、連線狀態、忙碌進度條。
- **左側控制面板**：模擬設定、車流監測器、決策核心、進出場時間型態、圖層開關（號誌 / 背景車 / 抵達圈）、活動階段。
- **地圖**：浮動 KPI 列（週期、已歷時、決策核心、已抵達、已返家、未出發、背景車、壅塞路段、平均壅塞）、圖例、左下角 Assistant 對話鈕。
  點擊車輛開啟 Vehicle inspector（行為模式、上次重決週期、決策理由、旅次摘要、persona）。
- **底部面板**（可收合）：即時 / 分析 / 日誌三分頁。
- 左面板↔地圖、地圖↔底部面板之間有可拖曳分隔條（尺寸記在 localStorage，雙擊還原）。

## 2. 模擬設定與「套用設定」

事件車數、背景車數、週期數、每週期分鐘、進出場時間型態、監測器等改動**不會立即生效**，按「套用設定」才一次送出
`apply_config`、只重新初始化一次。模擬進行中需先重設。週期數與每週期分鐘的範圍由 `[ui].steps_*` / `step_minutes_options` 下發。

## 3. 決策核心（規則式 / LLM）

「決策核心」兩個按鈕可在執行期切換（`control{action:"set_mode", value:"rule"|"llm"}`）。預設 LLM（`[llm].use_llm = true`）。

- **規則式**（`decisions/mock_policy.py`）：確定性、零成本，可作對照基線；也是 LLM 呼叫失敗時的自動 fallback。
- **LLM**（`decisions/llm_adapter.py`）：依人格與感知決策，事件觸發 + 並行批次（見 [SCALING_zh-TW.md](SCALING_zh-TW.md)）。
- 切換只影響**事件車**；背景車永遠用規則式。選規則式時，LLM 專屬控件（模型、重新生成人物、Prompts、RAG）會隱藏。
- 「重新生成人物」清空並重建 persona 原型池（`[profile].pool_size`）。

## 4. LLM 模型選擇器

在 `llm_server/model_registry.py` 登錄的兩個模型間切換：Qwen2.5-7B-Instruct（`VLLM_URL`，預設 :8001）與
Qwen2.5-1.5B-Instruct（`VLLM_SMALL_URL`，預設 :8002）。所有 LLM 用途（人物生成、決策、對話、介入）共用所選模型。

- 一個 vLLM 只服務一個模型，所以兩個模型各開一個 server（`start_demo.sh` 會一起啟動）。
- 以 `GET {url}/v1/models` 探測；離線的模型在下拉中停用，切換時不在線則保留原模型。
- `.env` 為啟動預設，UI 可即時覆寫。協定：`GET /api/llm/models`、`control{action:"set_llm", value:{model}}`。

## 5. 編輯 Prompts

「Prompts」開啟編輯器，可即時修改人物生成與決策 prompt、可還原預設（`llm_server/prompt_store.py`）。
決策仍以結構化輸出 schema 強制合法 JSON，prompt 改壞也不會讓解析崩潰。
協定：`GET /api/prompts`、`control{action:"set_prompt", value:{name, text}}`（text 空＝還原）。

## 6. RAG 知識庫

「Upload Documents」上傳純文字 / Markdown / CSV；LLM 決策（與人物生成）時把檢索到的片段注入 prompt。規則式決策不讀 RAG。

- 啟動時預載 `[rag].preload`（預設為虛構的示範手冊，可在前端清空）。
- 檢索：`llm_server/rag_store.py`，sklearn TF-IDF（`char_wb` n-gram，對中文友善），非語意 embedding。
  每批組三條子查詢（路況 / 任務 / 人格，`rag_query.py`），各自檢索後以 RRF 融合取 top-4。
- 選用的 pseudo-document 查詢擴充（`rag_store.hyde_enabled`，預設關；語料塊數 > 50 才啟用），每條子查詢多一次 LLM 呼叫。
- 決策日誌顯示每批參考了哪些片段，可點開看全文與分數。
- 只透過「LLM 選 action_mode」影響模擬，不改路網、號誌或需求。
- 協定：`GET /api/rag/status`、`POST /api/rag/add`{name, text}（上限 10 MB）、`/api/rag/clear`、`/api/rag/toggle`。

## 7. 場景（圖層）

場景合約為 `scenarios.Scenario`（路網 graphml、人口 CSV、號誌、目的地座標與所在區、地圖中心/zoom）。

- 內建：`tainan_stadium`（預設，亞太棒球場）、`tainan_station`（同城換事件地點）。前端下拉切換（`set_scenario`）會重新初始化。
- **建新城市場景**（需 OSMnx 與網路）：
  ```bash
  python -m llm_abm_simulator.spatial.build_scenario --key kaohsiung_arena --name "Kaohsiung Arena" \
    --county 高雄 --dest-lat 22.669 --dest-lng 120.302 --dest-town 左營區 --population <人口.csv>
  ```
  `--key --name --county --dest-lat --dest-lng --dest-town` 皆為必填；寫出 `data/scenarios/<key>.json`，啟動時自動註冊。
  預設人口 CSV 只有台南；換縣市請用 `--population` 指定 `town_name,population` CSV，否則重力需求會 fallback。
- **網頁上傳**：「上傳場景」填 key / 名稱 / 縣市 / 目的地，選**本專案格式**的 graphml（由 `build_scenario` / `build_roads` 產生、節點含 `x_m/y_m/lat/lng`）與選填人口 CSV → `POST /api/scenario/upload`（上限 100 MB）→ 驗證後註冊並切換。不支援任意 OSM 檔。

## 8. Assistant：查詢與介入

地圖左下角 Assistant 有兩種模式：

- **問（唯讀）**：以當前狀態（步數、抵達數、整體路況、壅塞熱點、等紅燈數）+ 所選 LLM 回答（`llm_server/sim_chat.py`），不改模擬；LLM 不可用時回傳當前狀態文字。
- **介入**：把自然語言解析成受限動作集（`llm_server/sim_intervene.py`）。**先用關鍵字解析**；判不出動作，或判出動作但沒抓到區名（英文 “… District”）時才請 LLM 解析。
  - `demand_surge(town, count)`：從某區新增事件車前往球場；單次 1–1000 台，整場累計最多 5000 台。新增的車不會被清除。
  - `avoid_area(town)`：在該區形心設半徑 2500 m 避讓圈，圈內路段成本 ×25 並重算路徑——**只在 legacy 引擎生效**；UXsim 引擎（預設）只記錄、不影響路由。
  - 只影響事件車，背景車不受影響。協定：`control{action:"intervene"|"clear_intervention", value}`。

## 9. 進場分批出發與散場

- **分批出發**：每台事件車有 `departure_cycle`，之前不移動、不計流量、不顯示（KPI「未出發」）。
  `[departure].window_minutes`（0＝同時出發）、`profile`（`uniform` / `front_loaded` / `peak`）；背景車不分批。
- **散場**：按「宣告散場開始」（`declare_egress`）後，已抵達的車在 `[egress].window_minutes` 內依 `profile`（`peak` / `uniform` / `gradual`）錯開離場，
  回 `destination`（`residence` 居住地 / `origin` 出發地）。詳見 [EGRESS_zh-TW.md](EGRESS_zh-TW.md)。
- **跨旅次記憶** `[egress].carry_ingress_memory`：開＝散場決策看得到進場累積的記憶；關＝兩段獨立，可同 seed 對照。
- 以上參數都可在「進出場時間型態」卡調整，按「套用設定」生效。
- **整趟路徑**：點事件車會畫出它走過的節點（進場、散場分段；`get_agent_path`）。

## 10. 分析面板

模擬結束自動產生，或隨時要求（`control{action:"analysis"}`，後端 `engine.build_analysis`）：

1. **事件層**（只算事件車）：抵達曲線（累積、每步抵達與出發）、旅行時間分布、出發地 OD（實際 vs 重力期望）、號誌停等。
2. **路網層**（事件車 + 背景車）：車流量隨時間（事件/背景堆疊）、服務水準 LOS、Top-N 瓶頸路段 V/C、事件車佔路網負載比。
3. **散場層**：疏散曲線、散場旅行時間、返家地分布、清場時間（90% 返家）。
4. **車流監測器**：各監測器通過次數（總量 / 汽車 / 機車 / 事件 / 背景）表格與每步曲線。
5. **匯出 GIS 圖層**：LOS / 車流量 / 壅塞 / 監測器 / 全部 → Shapefile zip（EPSG:4326，`spatial/gis_export.py`，`GET /api/gis/<name>`），可在 QGIS / ArcGIS 使用。
6. **匯出驗證 CSV**：選週末 / 平日案例，下載事件車資料 zip（`GET /api/validation/<name>`），供與真實監視器資料比對。

每張圖可下載 PNG；另可下載分析數據 CSV（時間序列 + 監測器）。LOS 與容量是由壅塞 proxy 映射的代理值，非 HCM 校準。

## 11. 車流監測器

把「車流監測器」卡的相機圖示拖到地圖放開，會吸附到最近路段（最近道路超過 1.5 km 則拒絕）；按「套用設定」後生效。
模擬中以「車輛進入該路段」累計通過次數，分車種 × 來源。被動量測，不影響模擬。

## 12. 大規模渲染

- 車數 ≤ `[ui].render_individual_max`（預設 1500）：逐台傳送與繪製。
- 超過時依前端 zoom 與可視範圍裁切：zoom < `[ui].agent_min_zoom`（預設 14）只顯示道路壅塞、不送車；zoom 進去只送可視範圍內的車。
  前端在平移/縮放後回報 `set_view`，後端立即回推一張快照。全域統計與圖表仍以全部車計算。zoom out 時無法點選單一車。
- `[ui].queue_render`：等紅燈的車在顯示時沿進場道往後錯開排列；只改畫面座標，不影響物理。

## 13. 日誌

- **決策日誌**：每次 LLM 重決後經 `state_update` 推送哪些車改成什麼 mode、理由，以及解析健康度（triggered / decided / fallback；fallback 多代表 LLM 輸出解析有問題）。逐步累積，重設清空。原始 JSON 仍寫入 `output/` 供離線檢查。
- **系統日誌**：操作、每步摘要、連線、逾時與錯誤，帶時間戳與等級。

## 14. 底圖

右上圖層控制切換底圖：設定 `CARTO_KEY`（`.env`）時提供 CARTO 暗色 / 淺色 Positron / Voyager，預設淺色 Positron；
沒有 key 時只有 OSM 與 Esri 衛星影像，預設 OSM。另有可開關的亮度 / 對比 / 飽和度調整（只作用於底圖）。

## 15. 存取控制

- **Host 允許清單**：預設只接受本機名稱；其他主機以 `ALLOWED_HOSTS`（逗號分隔）加入。
- **WebSocket Origin** 必須與 Host 同源。
- **`DEMO_TOKEN`**（選用）：設定後 `/ws` 需帶 `?token=`，修改型 POST 需帶 `X-Demo-Token` header（或 `?token=`）；唯讀 GET 不需要。`start_demo.sh` 支援 `DEMO_TOKEN=auto`。
- **上傳大小**：RAG 10 MB、場景 100 MB，其他 POST 1 MB。
