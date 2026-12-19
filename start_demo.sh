#!/usr/bin/env bash
# ============================================================================
# start_demo.sh — 一鍵啟動 demo：啟動前檢查 → vLLM 7B（:8001）＋ 1.5B（:8002）→ 網頁（:8080）
#
# 用法（建議在 tmux 裡執行）：
#     ./start_demo.sh                    # 7B ＋ 1.5B
#     SMALL_MODEL= ./start_demo.sh       # 只開 7B
#     DEMO_TOKEN=auto ./start_demo.sh    # 隨機存取 token：WebSocket 與所有修改型 API 須帶 token
#
# 連線：vLLM 與網頁預設只聽 127.0.0.1，筆電經 SSH 通道連入（腳本最後印出指令）。
#   WEB_HOST=0.0.0.0：同網段可直接連網頁（自動把本機 IP 加進 ALLOWED_HOSTS；請同時設 DEMO_TOKEN）。
#   VLLM_HOST=0.0.0.0：別台機器可直接連 vLLM（vLLM 沒有驗證，連得到就能用 GPU）。
#
# 兩個 vLLM 共用 GPU：--gpu-memory-utilization 相加須 < 1（預設 0.70 + 0.20，約 32 GB）；
#   只開 7B 時用 0.95。1.5B 起不來只會警告，demo 照常以 7B 進行。
# Ctrl+C：關閉網頁與本腳本啟動的 vLLM（執行前就在跑的 vLLM 會沿用、不關閉）。
#
# 可覆寫的環境變數：MODEL / VLLM_PORT / GPU_UTIL / MAX_NUM_SEQS（7B）、
#   SMALL_MODEL / SMALL_PORT / SMALL_GPU_UTIL / SMALL_MAX_NUM_SEQS / SMALL_WAIT_S（1.5B）、
#   WEB_PORT / MAX_MODEL_LEN / VLLM_WAIT_S / DEMO_TOKEN / ALLOWED_HOSTS / VLLM_HOST / WEB_HOST / TUNNEL_PORT
# DEMO_TOKEN：auto＝隨機產生，或自訂（英數與 . _ ~ -）；含 token 的網址只印在終端機，不寫進 log。
# CARTO_KEY：只從專案根目錄 .env 讀這一項（.env 不進 repo，範例見 .env.example）。
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
VLLM_PORT="${VLLM_PORT:-8001}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
SMALL_MODEL="${SMALL_MODEL-Qwen/Qwen2.5-1.5B-Instruct}"   # 設成空字串＝不啟動 1.5B
# 7B：權重約 14.3 GiB，其餘給 KV cache。與 1.5B 共用 GPU → 0.70；只開 7B → 0.95（同 docs/SCALING_zh-TW.md）
if [[ -n "$SMALL_MODEL" ]]; then GPU_UTIL="${GPU_UTIL:-0.70}"; else GPU_UTIL="${GPU_UTIL:-0.95}"; fi
SMALL_PORT="${SMALL_PORT:-8002}"
SMALL_GPU_UTIL="${SMALL_GPU_UTIL:-0.20}"
SMALL_MAX_NUM_SEQS="${SMALL_MAX_NUM_SEQS:-32}"
SMALL_WAIT_S="${SMALL_WAIT_S:-600}"      # 等 1.5B 載入的上限秒數（逾時只警告、不中止）
WEB_PORT="${WEB_PORT:-8080}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"      # vLLM 監聽位址；預設只聽本機（vLLM 無驗證，不對外開放）
WEB_HOST="${WEB_HOST:-127.0.0.1}"        # 網頁監聽位址；預設只聽本機（經 SSH 通道連入）
TUNNEL_PORT="${TUNNEL_PORT:-18080}"      # 印給筆電的 SSH 通道指令所用的筆電本機埠（只影響顯示）
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"   # 對齊 config/simulation.toml [llm_budget].max_model_len
VLLM_WAIT_S="${VLLM_WAIT_S:-900}"        # 等模型載入的上限秒數
# 只從 .env 取 CARTO_KEY 一項（不 source 整個檔，避免執行其內容或覆寫上面的設定）；環境變數已設定者優先
if [[ -z "${CARTO_KEY:-}" && -f .env ]]; then
  CARTO_KEY=$(sed -n 's/^[[:space:]]*CARTO_KEY[[:space:]]*=[[:space:]]*//p' .env | tail -1 | sed 's/[[:space:]]#.*$//' | tr -d "\"' \r")
fi
export CARTO_KEY="${CARTO_KEY:-}"
DEMO_TOKEN="${DEMO_TOKEN:-}"
if [[ "$DEMO_TOKEN" == "auto" ]]; then   # auto → 隨機 32 字元 hex
  DEMO_TOKEN=$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')
fi
export DEMO_TOKEN

TS=$(date +%F_%H%M%S)
LOG_DIR=output/logs
VLLM_LOG="$LOG_DIR/vllm_$TS.log"
SMALL_VLLM_LOG="$LOG_DIR/vllm_small_$TS.log"
WEB_LOG="$LOG_DIR/run_$TS.log"
VLLM_PID=""          # 只有本腳本啟動的 vLLM 才會記 PID（結束時只關自己開的）
SMALL_VLLM_PID=""
FAILED=0

ok()   { printf '  \033[32m✔\033[0m %s\n' "$*"; }
warn() { printf '  \033[33m!\033[0m %s\n' "$*"; }
bad()  { printf '  \033[31m✘\033[0m %s\n' "$*"; FAILED=1; }
step() { printf '\n\033[1m[%s] %s\033[0m\n' "$1" "$2"; }
die()  { printf '\n\033[31m啟動中止：%s\033[0m\n' "$*"; exit 1; }

port_in_use() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
is_loopback() { [[ "$1" == 127.* || "$1" == localhost || "$1" == ::1 ]]; }
HOST_IP=$(hostname -I 2>/dev/null | awk '{print $1}' || true)   # 取不到（無 -I 選項等）不中止，只影響顯示
# exposed <port>：從本機對外 IP 連得到該埠＝它不只聽 127.0.0.1（同網段的人也連得到）
exposed() { [[ -n "$HOST_IP" ]] && (exec 3<>"/dev/tcp/$HOST_IP/$1") 2>/dev/null; }
vllm_serving() {   # vllm_serving <port> <model>：該埠上的 vLLM 模型清單含此模型
  curl -sf -m 3 "http://127.0.0.1:$1/v1/models" 2>/dev/null | grep -Fq "\"$2\""
}

# group_alive <pid>：該 vLLM 的程序群組還有程序活著（主程序已結束、但佔 GPU 的子程序 EngineCore 還在，也算）
group_alive() { [[ -n "$1" ]] && { kill -0 -- "-$1" 2>/dev/null || kill -0 "$1" 2>/dev/null; }; }

stop_vllms() {   # stop_vllms <pid>...：關掉本腳本啟動的 vLLM（含子程序）；先全部送 TERM 再一起等，最多 30 秒後 KILL
  local pid any alive=()
  for pid in "$@"; do group_alive "$pid" && alive+=("$pid"); done
  [[ ${#alive[@]} -gt 0 ]] || return 0
  printf '\n關閉 vLLM（PID %s，最多約 30 秒）…\n' "${alive[*]}"
  for pid in "${alive[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true; done
  for _ in $(seq 1 30); do
    any=0
    for pid in "${alive[@]}"; do group_alive "$pid" && any=1; done
    [[ $any -eq 1 ]] || break
    sleep 1
  done
  for pid in "${alive[@]}"; do
    group_alive "$pid" && { kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true; }
  done
  echo "vLLM 已關閉。"
}

cleanup() {
  trap - EXIT
  trap '' INT TERM HUP   # 清理途中再按 Ctrl+C 不可中斷（否則另一個 vLLM 會留著佔 GPU）
  stop_vllms "$SMALL_VLLM_PID" "$VLLM_PID"
}

# start_vllm <model> <port> <gpu_util> <max_num_seqs> <log> <pid變數名>：背景啟動一個 vLLM
start_vllm() {
  local model="$1" port="$2" util="$3" seqs="$4" log="$5" pidvar="$6" d snap="" hf_env=()
  # 模型已在本機 Hugging Face 快取 → 完全離線載入（不連網、不受過期登入權杖影響，會場沒網路也能啟動）；
  # 不在快取 → 需連網下載，且不自動帶本機權杖（公開模型不需要，帶了過期權杖反而 401）。
  # 只設給這個 vLLM（每個模型各自判斷是否在快取）。
  local hf_cache="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
  for d in "$hf_cache/models--${model//\//--}"/snapshots/*/; do
    [[ -s "${d}config.json" ]] && compgen -G "${d}*.safetensors" >/dev/null && { snap="$d"; break; }
  done
  if [[ -n "$snap" ]]; then
    hf_env=(HF_HUB_OFFLINE=1)
    ok "$model 已在本機快取 → 離線載入（$snap）"
  else
    hf_env=(HF_HUB_DISABLE_IMPLICIT_TOKEN=1)
    warn "本機快取找不到 $model（$hf_cache）→ 將連網下載（7B 約 15 GB、1.5B 約 3 GB）"
  fi
  mkdir -p "$LOG_DIR"
  echo "  啟動 vllm serve $model :$port（gpu-memory-utilization $util，log：$log）"
  # setsid：讓 vLLM 自成一個 process group，結束時能連同它的子程序一起關乾淨。
  # .vllm-env/bin 放進 PATH：vLLM 的 FlashInfer JIT 需要 ninja（見 docs/SCALING_zh-TW.md）。
  # 用 python -m 啟動、不走 .vllm-env/bin/vllm：該啟動腳本第一行寫死建立環境時的絕對路徑，目錄改名後即失效。
  # env -u：vLLM 自己會讀 VLLM_PORT（內部埠起點），命令列設了 VLLM_PORT 會被它拿去用、搶到 1.5B 的埠。
  env -u VLLM_PORT -u VLLM_HOST "${hf_env[@]}" PATH="$PWD/.vllm-env/bin:$PATH" setsid .vllm-env/bin/python -m vllm.entrypoints.cli.main serve "$model" \
    --host "$VLLM_HOST" --port "$port" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$util" \
    --max-num-seqs "$seqs" \
    --enable-prefix-caching \
    >"$log" 2>&1 < /dev/null &
  printf -v "$pidvar" '%s' "$!"
}

# wait_vllm <port> <model> <pid> <log> <上限秒數>：等到就緒回 0；程序結束或逾時回 1（不中止腳本）
wait_vllm() {
  local port="$1" model="$2" pid="$3" log="$4" limit="$5" start=$SECONDS
  until vllm_serving "$port" "$model"; do
    if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
      printf '\r'; echo "  vLLM（$model）已意外結束，log 最後幾行："
      tail -15 "$log" | sed 's/^/      /'
      return 1
    fi
    if (( SECONDS - start >= limit )); then
      printf '\r'; echo "  等了 ${limit} 秒 $model 仍未就緒（log：$log）"
      return 1
    fi
    printf '\r  %s 載入中…已等 %d 秒' "$model" $((SECONDS - start))
    sleep 5
  done
  printf '\r'
  ok "模型就緒：$model（:$port，等了 $((SECONDS - start)) 秒）"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP

printf '\033[1mLLM-ABM demo 啟動\033[0m  模型=%s（:%s）+ %s（:%s）  網頁=%s:%s\n' \
  "$MODEL" "$VLLM_PORT" "${SMALL_MODEL:-（不啟動）}" "$SMALL_PORT" "$WEB_HOST" "$WEB_PORT"
[[ -n "${TMUX:-}${STY:-}" ]] || warn "不在 tmux/screen 裡：SSH 斷線會連同 vLLM 與模擬器一起關掉（建議先 tmux new -s demo）"

# ----------------------------------------------------------------------------
step 1/4 "啟動前檢查"
# ----------------------------------------------------------------------------
command -v uv >/dev/null   && ok "uv：$(uv --version)" || bad "找不到 uv"
command -v curl >/dev/null && ok "curl" || bad "找不到 curl"
# 實際執行 .vllm-env 的 Python 確認 vllm 可用（不只看檔案在不在：環境內的啟動腳本可能寫死已失效的舊路徑）
if VLLM_VER=$(.vllm-env/bin/python -c "import importlib.metadata as m; print(m.version('vllm'))" 2>&1); then
  ok "vLLM 環境：.vllm-env（vllm $VLLM_VER）"
else
  bad "vLLM 環境無法執行：$(tail -1 <<<"$VLLM_VER")"
fi

for f in data/tainan_roads.graphml data/tainan_signals.json \
         data/gis/TOWN_MOI_1140318_3826.shp data/gis/town_population.csv \
         simulation_web/frontend/index.html; do
  [[ -s "$f" ]] && ok "$f" || bad "缺少 $f"
done
[[ -s "data/gis/亞太棒球場_accurate.shp" || -s "data/gis/亞太棒球場_point.shp" ]] \
  && ok "球場點位 shapefile" || bad "缺少球場點位 shapefile（data/gis/亞太棒球場_*.shp）"

# 以專案環境實際 import 一次（同時驗證 uv 環境、套件、人物池筆數、use_llm 設定）
export PYTHONPATH=src PYTHONUNBUFFERED=1
if PYINFO=$(uv run --frozen --no-sync python - 2>&1 <<'EOF'
import json, tomllib
import llm_abm_simulator.web.app  # noqa: F401  （import 失敗即環境有問題）
from llm_abm_simulator import config
pool = config.OUTPUT_DIR / "agent_profile_output_1.txt"
n = 0
if pool.exists():
    d = json.loads(pool.read_text(encoding="utf-8"))
    n = len(d.get("agents", d) if isinstance(d, dict) else d)
use_llm = tomllib.loads(config.CONFIG_TOML.read_text(encoding="utf-8")).get("llm", {}).get("use_llm")
print(f"POOL={n}")
print(f"USE_LLM={use_llm}")
EOF
); then
  ok "專案 Python 環境可正常 import"
  POOL=$(sed -n 's/^POOL=//p' <<<"$PYINFO")
  USE_LLM=$(sed -n 's/^USE_LLM=//p' <<<"$PYINFO")
  [[ "${POOL:-0}" -gt 0 ]] && ok "人物池：$POOL 筆" \
    || warn "人物池不存在或是空的（output/agent_profile_output_1.txt）：網頁第一次啟動時會用 LLM 自動生成，需數分鐘"
  [[ "$USE_LLM" == "True" ]] && ok "預設決策核心：LLM" \
    || warn "config/simulation.toml 的 use_llm=$USE_LLM：網頁會以「規則式」開啟，需手動按「LLM」"
else
  bad "專案 Python 環境 import 失敗："
  printf '%s\n' "$PYINFO" | tail -5 | sed 's/^/      /'
fi

[[ -n "$CARTO_KEY" ]] && ok "CARTO 底圖 key：已設定（內容不顯示）" \
  || warn "未設定 CARTO_KEY（.env）：地圖改用 OSM 底圖，CARTO 淺色/暗色底圖不可選"

if is_loopback "$WEB_HOST"; then
  ok "網頁只聽本機（$WEB_HOST）：只有經 SSH 通道才連得到"
else
  warn "網頁聽 $WEB_HOST：同網段的人都連得到網頁"
fi
is_loopback "$VLLM_HOST" && ok "vLLM 只聽本機（$VLLM_HOST）" \
  || warn "vLLM 聽 $VLLM_HOST：同網段的人可直接使用 GPU（vLLM 無驗證）"

if [[ -z "$DEMO_TOKEN" ]]; then
  is_loopback "$WEB_HOST" \
    || warn "未啟用存取 token：同網段任何人開網址即可接手操作（需要時用 DEMO_TOKEN=auto ./start_demo.sh）"
elif [[ "$DEMO_TOKEN" =~ ^[A-Za-z0-9._~-]+$ ]]; then
  ok "存取 token：已啟用（完整網址於啟動模擬器時顯示）"
else
  bad "DEMO_TOKEN 只能含英數與 . _ ~ -（會放進網址）"
fi

port_in_use "$WEB_PORT" && bad "網頁埠 $WEB_PORT 已被佔用（模擬器可能已在跑）" || ok "網頁埠 $WEB_PORT 可用"

# 網頁的模型下拉只認登錄表內的模型（src/llm_server/model_registry.py：7B→VLLM_URL、1.5B→VLLM_SMALL_URL）
[[ "$MODEL" == "Qwen/Qwen2.5-7B-Instruct" ]] \
  || warn "MODEL=$MODEL 不是登錄表的 7B：網頁會以 Qwen/Qwen2.5-7B-Instruct 呼叫 :$VLLM_PORT（會失敗）"
[[ -z "$SMALL_MODEL" || "$SMALL_MODEL" == "Qwen/Qwen2.5-1.5B-Instruct" ]] \
  || warn "SMALL_MODEL=$SMALL_MODEL 不是登錄表的 1.5B：網頁下拉會把 1.5B 顯示為 offline"
[[ -z "$SMALL_MODEL" || "$SMALL_PORT" != "$VLLM_PORT" ]] || bad "SMALL_PORT 與 VLLM_PORT 相同（$VLLM_PORT）"

if command -v free >/dev/null; then
  AVAIL_GB=$(free -g | awk '/^Mem:/{print $7}')
  [[ "$AVAIL_GB" -ge 12 ]] && ok "可用記憶體 ${AVAIL_GB} GB" \
    || warn "可用記憶體只有 ${AVAIL_GB} GB（全市 UXsim 約需 9 GB 以上）"
fi
if command -v pgrep >/dev/null && LEFTOVER=$(pgrep -f -u "$(id -u)" 'vllm\.entrypoints|(^|/)vllm serve' 2>/dev/null | tr '\n' ' '); then
  warn "已有 vLLM 程序在跑（PID ${LEFTOVER% }）：若不是你刻意開的，可能是上次沒關乾淨、正佔著 GPU（nvidia-smi 確認後再 kill）"
fi
if command -v nvidia-smi >/dev/null; then
  ok "GPU：$(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | head -1)"
else
  warn "找不到 nvidia-smi，無法確認 GPU 狀態"
fi

[[ "$FAILED" -eq 0 ]] || die "上面有 ✘ 的項目未通過"

# ----------------------------------------------------------------------------
step 2/4 "vLLM"
# ----------------------------------------------------------------------------
if vllm_serving "$VLLM_PORT" "$MODEL"; then
  ok "vLLM 已在 :$VLLM_PORT 服務 $MODEL → 直接沿用（結束時不會關掉它）"
  is_loopback "$VLLM_HOST" && exposed "$VLLM_PORT" \
    && warn "沿用的 vLLM（:$VLLM_PORT）對外開放、不只聽本機：建議先關掉它再重跑本腳本"
  [[ -z "$SMALL_MODEL" ]] \
    || warn "沿用既有的 7B：若它是以較高的 --gpu-memory-utilization（如 0.95）啟動，1.5B 會因 GPU 記憶體不足起不來"
else
  if port_in_use "$VLLM_PORT"; then
    die "埠 $VLLM_PORT 已被佔用，但不是服務 $MODEL 的 vLLM（可能是別的模型，請先關掉它）"
  fi
  start_vllm "$MODEL" "$VLLM_PORT" "$GPU_UTIL" "$MAX_NUM_SEQS" "$VLLM_LOG" VLLM_PID
fi

# ----------------------------------------------------------------------------
step 3/4 "等待模型就緒"
# ----------------------------------------------------------------------------
# 7B 是 demo 必要的：起不來就中止。等它就緒後才啟動 1.5B（vLLM 啟動時檢查 GPU 剩餘記憶體）。
if ! wait_vllm "$VLLM_PORT" "$MODEL" "$VLLM_PID" "$VLLM_LOG" "$VLLM_WAIT_S"; then
  die "vLLM 啟動失敗（完整 log：$VLLM_LOG）"
fi

# 1.5B 是選用的：任何失敗都只警告、關掉它，demo 以 7B 繼續（網頁下拉會顯示 1.5B offline）。
if [[ -z "$SMALL_MODEL" ]]; then
  warn "SMALL_MODEL 為空：不啟動 1.5B（網頁下拉會顯示 offline）"
elif vllm_serving "$SMALL_PORT" "$SMALL_MODEL"; then
  ok "vLLM 已在 :$SMALL_PORT 服務 $SMALL_MODEL → 直接沿用（結束時不會關掉它）"
  is_loopback "$VLLM_HOST" && exposed "$SMALL_PORT" \
    && warn "沿用的 vLLM（:$SMALL_PORT）對外開放、不只聽本機：建議先關掉它再重跑本腳本"
elif port_in_use "$SMALL_PORT"; then
  warn "埠 $SMALL_PORT 已被佔用，但不是服務 $SMALL_MODEL 的 vLLM → 不啟動 1.5B，demo 只用 7B"
else
  start_vllm "$SMALL_MODEL" "$SMALL_PORT" "$SMALL_GPU_UTIL" "$SMALL_MAX_NUM_SEQS" "$SMALL_VLLM_LOG" SMALL_VLLM_PID
  if ! wait_vllm "$SMALL_PORT" "$SMALL_MODEL" "$SMALL_VLLM_PID" "$SMALL_VLLM_LOG" "$SMALL_WAIT_S"; then
    stop_vllms "$SMALL_VLLM_PID"
    SMALL_VLLM_PID=""
    warn "1.5B 啟動失敗（log：$SMALL_VLLM_LOG）→ demo 只用 7B（可調低 GPU_UTIL / SMALL_GPU_UTIL 後重跑）"
  fi
fi

# ----------------------------------------------------------------------------
step 4/4 "啟動模擬器"
# ----------------------------------------------------------------------------
mkdir -p "$LOG_DIR"
export VLLM_URL="http://127.0.0.1:$VLLM_PORT" VLLM_MODEL="$MODEL" VLLM_SMALL_URL="http://127.0.0.1:$SMALL_PORT"
echo "  模擬器 log：$WEB_LOG"
URL_Q="${DEMO_TOKEN:+/?token=$DEMO_TOKEN}"   # 啟用 token 時網址帶 ?token=（只印在終端機，下方 tee 的 log 不含）
# 筆電 ssh 進來時用的伺服器位址（SSH_CONNECTION 第 3 欄）最準；沒有才用本機第一個 IP
SSH_SERVER_IP=$(awk '{print $3}' <<<"${SSH_CONNECTION:-}")
if is_loopback "$WEB_HOST"; then
  # 帳號與位址在執行時才取得、只印在終端機（不寫進 repo）；位址請換成筆電平常 ssh 這台伺服器用的那個
  printf '\n  \033[1m筆電上另開一個終端機，建立 SSH 通道（連線不中斷就一直開著）：\033[0m\n'
  printf '    ssh -N -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o ExitOnForwardFailure=yes -L %s:127.0.0.1:%s %s@%s\n' \
    "$TUNNEL_PORT" "$WEB_PORT" "$(id -un)" "${SSH_SERVER_IP:-${HOST_IP:-<伺服器位址>}}"
  printf '    （「帳號@位址」換成你平常 ssh 這台伺服器用的寫法即可，例如 ~/.ssh/config 的別名；筆電 %s 埠被佔用時可換別的埠）\n' "$TUNNEL_PORT"
  printf '  \033[1m→ 再用筆電瀏覽器開啟 http://localhost:%s%s\033[0m\n' "$TUNNEL_PORT" "$URL_Q"
else
  printf '\n  \033[1m→ 請開啟 http://%s:%s%s\033[0m   （本機：http://localhost:%s%s）\n' "${HOST_IP:-localhost}" "$WEB_PORT" "$URL_Q" "$WEB_PORT" "$URL_Q"
fi
printf '  按 Ctrl+C 結束（會一併關閉本腳本啟動的 vLLM）\n\n'

# 對外開放時把本機 IP / hostname 加進 Host 允許清單（見 web/access.py；已設 ALLOWED_HOSTS 者優先）
if ! is_loopback "$WEB_HOST" && [[ -z "${ALLOWED_HOSTS:-}" ]]; then
  ALLOWED_HOSTS="$( { hostname -I 2>/dev/null || true; } | xargs | tr ' ' ','),$(hostname 2>/dev/null || true)"
  ALLOWED_HOSTS="${ALLOWED_HOSTS#,}"
fi
export ALLOWED_HOSTS="${ALLOWED_HOSTS:-}"

# python -m uvicorn（不走 .venv/bin/uvicorn）：原因同 vLLM，啟動腳本寫死舊路徑。
uv run --frozen --no-sync python -m uvicorn llm_abm_simulator.web.app:app \
  --host "$WEB_HOST" --port "$WEB_PORT" \
  --ws-ping-interval 30 --ws-ping-timeout 86400 \
  2>&1 | tee -i "$WEB_LOG"   # -i：Ctrl+C 時 tee 不先死，模擬器的關閉訊息仍會寫進 log
