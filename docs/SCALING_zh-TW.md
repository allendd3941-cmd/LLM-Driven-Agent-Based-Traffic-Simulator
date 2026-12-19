# 規模化設計（讓 LLM 決策跑得動城市尺度）

目標：讓 LLM 驅動的微觀交通 ABM 擴展到上千～上萬台 agent 且仍可即時互動。三個互補機制讓
**LLM 成本 ∝ 決策事件數，而非 agent × 步數**：

1. **LLM 後端 vLLM**（OpenAI 相容、continuous batching 高並行）
2. **事件觸發決策**（只有需要時才叫 LLM）
3. **同步並行批次推論**（scatter–gather）

---

## 1. LLM 後端：vLLM

`llm_server/llm_client.py` 的 `generate()` 是所有 LLM 呼叫點（decision_making / agent_profile / RAG 查詢擴充 /
暫停對話 / 介入）的單一入口，走 vLLM `/v1/chat/completions`。結構化輸出（JSON schema）走頂層 `structured_outputs`。
`perception` 是確定性模板、不呼叫 LLM，所以每批決策只有一次 LLM 呼叫。

兩個 vLLM server（一個 process 只服務一個模型），連線設定在 `.env`：
```env
VLLM_URL=http://127.0.0.1:8001        # Qwen/Qwen2.5-7B-Instruct
VLLM_SMALL_URL=http://127.0.0.1:8002  # Qwen/Qwen2.5-1.5B-Instruct
# VLLM_MODEL=…  選用：預設模型；未設＝7B，不在登錄表的名稱 → 警告並改用 7B
```
模型登錄表在 `llm_server/model_registry.py`；前端可即時切換（見 [DEMO_FEATURES_zh-TW.md](DEMO_FEATURES_zh-TW.md)）。

### 啟動
`./start_demo.sh` 會依序啟動兩個 vLLM（7B `--max-num-seqs 64`、1.5B `32`）、等就緒，再開網頁 :8080。
環境變數覆寫與 SSH 通道 / `DEMO_TOKEN` 用法見腳本檔頭。

手動啟動（Linux + GPU，與專案 `.venv` 分開的環境）：
```bash
uv venv .vllm-env --python 3.12
uv pip install --python .vllm-env vllm ninja
source .vllm-env/bin/activate
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 \
  --port 8001 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.95 \
  --max-num-seqs 64 \
  --enable-prefix-caching
```
- **一定要 `--host 127.0.0.1`**：vLLM 沒有任何驗證，對外開放等於讓任何人使用 GPU。
- **不要用 `uv run --python .vllm-env vllm serve`**：在專案目錄裡 `uv run` 會改用/重建專案 `.venv`（沒有 vllm），導致 `Failed to spawn: vllm`。請先 `source .vllm-env/bin/activate`。
- **ninja**：FlashInfer 取樣 kernel 啟動時要 JIT 編譯；沒裝會崩於 `FileNotFoundError: 'ninja'`。若接著報缺 `nvcc`，改用 `VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve …`（PyTorch 原生取樣，免編譯）。
- 同一張 GPU 跑 7B + 1.5B 時，兩者 `--gpu-memory-utilization` 相加須 < 1（`start_demo.sh` 預設 0.70 + 0.20）。
- `--max-model-len` 要 ≥ `[llm_budget].max_model_len`；`--max-num-seqs` 是 server 同時處理的序列上限，超出的請求由 vLLM 排隊（見 §3）。
- `--enable-prefix-caching`：決策 prompt 把「整步共用的全域路況」放在 system + 模板之後、各批 RAG 與各車狀況之前，同一步所有批共用此前綴，可被快取。命中率偏低時可提高 `--gpu-memory-utilization` 給 KV cache 更多空間。
- 模型用 HF 格式（非 GGUF）。很新的 GPU（如 RTX 5090 / sm_120）需較新的 vllm 與 CUDA 12.8+ 的 torch，否則會出現 `no kernel image` / `sm_120 not supported`。

---

## 2. 事件觸發決策

LLM 核心下，事件車只在**壅塞訊號的上升緣**重決 `action_mode`；移動物理（紅燈、跟車、巡航）都不叫 LLM。

| 情況 | 觸發 LLM？ |
|---|---|
| 所在路段 `congestion_proxy ≥ crowded_road_threshold` 由否轉是 | 是 |
| 前方路徑新出現塞點（`road_ahead` 不再是順暢） | 是 |
| 紅燈 / 順暢巡航 / 已抵達 / 尚未出發 | 否 |

- **cooldown**：同車觸發後 `[scaling].cooldown_minutes` 模擬分鐘內不再觸發（與 `step_minutes` 無關）；同一段壅塞期間也不重複觸發。
- **初始 mode** 由規則式核心給、persona 依池序確定性指派 → 開場不對全部車呼叫 LLM。整趟沒遇到壅塞的車不會呼叫 LLM。
- **規則式核心**每步對全部事件車決策（便宜、確定性）；**背景車**一律規則式、不進事件觸發（見 [AMBIENT_zh-TW.md](AMBIENT_zh-TW.md)）。
- 記憶 `summary` 一律確定性模板，不呼叫 LLM（見 [MEMORY_zh-TW.md](MEMORY_zh-TW.md)）。
- `[scaling].event_triggered_decisions = false` 退回「每步對全部事件車決策」。

---

## 3. 同步並行批次推論

決策仍在該步內同步完成，但切批並行送出：
```
engine.step()：
  感知（確定性、無 LLM）
  → 找出觸發的事件車（上升緣 + cooldown）
  → 有：切批（每批 ≤ B）→ 執行緒池並行送出 → 等齊 → 依 agent_id 順序套用新 mode
    無：這步 0 次 LLM
  → 移動 / 更新流量 / 更新記憶 / 推 snapshot
```
- **批量 B** ＝ `min([scaling].batch_size, 依 [llm_budget] 反推的安全批量)`，保證每批 prompt 不超過 `max_model_len`；引擎每步 INFO 日誌印出採用值。
- **並行度**：同時送出的請求數 ＝ `min([scaling].concurrency, 本步批數)`。每批是一個請求；超過 vLLM `--max-num-seqs` 的部分在 server 端排隊，不會出錯，只是不再加速。
- **確定性**：gather 後依 agent_id 套用 → 物理可重現（LLM 文字本身非確定）。
- 已知小限制：並行批次寫 `output/` 決策檔時編號可能交錯（決策本身正確）。

---

## 4. 參數（`config/simulation.toml`）

```toml
[scaling]
event_triggered_decisions = true
cooldown_minutes = 10          # LLM 決策 cooldown（模擬分鐘）
reroute_cooldown_minutes = 10  # 重算路徑 cooldown（模擬分鐘）
batch_size = 100               # 每批 agent 上限（實際再被 token 預算壓低）
concurrency = 96               # 同時並行的批次（請求）數上限

[llm_budget]
max_model_len = 8192           # 對齊 vLLM --max-model-len
reserve_output_tokens = 1024
prompt_overhead_tokens = 800
chars_per_token = 2.0          # 用 `python -m llm_abm_simulator.calibrate` 量更準
```
門檻沿用 `[perception].crowded_road_threshold` 與 `[memory].feel_congested_proxy`。

---

## 5. 研究定位

vLLM / continuous batching 是現成基礎設施；本專案的貢獻在應用層：以**事件觸發 + 同步並行批次**的決策管線，
讓 LLM 成本 ∝ 決策事件數，使 LLM 驅動的微觀交通 ABM 可在城市尺度即時互動。

---

## 6. 引擎規模化

LLM 層之外，大規模的瓶頸在引擎的純計算與 I/O。以下優化除特別註明外都不改模擬結果：

| 項目 | 作法 | 設定 / 程式 |
|---|---|---|
| 節點→行政區索引 | init 時以 shapely `STRtree` 把每個節點歸到覆蓋它的區一次，放置車輛改 O(1) 抽樣（結果與逐台判定相同） | `engine._build_town_node_index` / `_node_in_town` |
| 鄰近車數 | 公尺方格桶 O(車數)，取代 O(車數²) 全比對；只餵 LLM 感知 | `[perception].nearby_mode = "grid" \| "exact"` |
| `current_town` | 用所在節點的區查表 O(1)；只在行政區交界可能差一個區，不影響軌跡 | `[perception].town_mode = "node" \| "exact"` |
| persona 池快取 | 池檔載入一次後留在記憶體 | `profile_pool._POOL_CACHE` |
| 可視範圍渲染 | 車數 > `[ui].render_individual_max` 時，zoom out 只送道路壅塞、zoom in 只送可視範圍內的車 | `engine._visible_agents` / `set_view`；見 [DEMO_FEATURES_zh-TW.md](DEMO_FEATURES_zh-TW.md) |
| 路網/索引快取 | 跨連線與重設共用已解析的 graphml 與節點索引（鍵＝路徑 + mtime） | `[scaling].cache_network` |
| WebSocket init 保活 | 初始化在背景執行緒跑，每數秒送進度，避免長 init 被瀏覽器/代理 idle timeout 斷線 | `web/websocket.py` |

**只對 legacy 引擎有效**（UXsim 自己負責路由）：
- `[scaling].route_trees`：init 與中途重算改用 scipy 反向最短路樹（同 mode + 終點共用一棵樹，背景車終點收斂到區代表節點）。**會改結果**（無逐車 jitter）；`false` 退回逐車 `find_path`。
- `[scaling].init_workers` / `parallel_init_min_agents`：init 路由用 multiprocessing 並行（不改結果）。

`nearby_mode = "exact"` + `town_mode = "exact"` 可作為精確對照基準。
