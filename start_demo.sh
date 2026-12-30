#!/usr/bin/env bash
# Start the demo: preflight checks, vLLM 7B (:8001) and 1.5B (:8002), then the web app (:8080).
#
# Usage (preferably inside tmux):
#   ./start_demo.sh                    # 7B and 1.5B
#   SMALL_MODEL= ./start_demo.sh       # 7B only
#   DEMO_TOKEN=auto ./start_demo.sh    # random token, required by the WebSocket and state-changing APIs
#
# Network: vLLM and the web app listen on 127.0.0.1 and are reached through an SSH tunnel; the script prints
# the command at the end.
#   WEB_HOST=0.0.0.0    exposes the web app to the local network and adds this machine's IPs to ALLOWED_HOSTS;
#                       set DEMO_TOKEN as well
#   VLLM_HOST=0.0.0.0   exposes vLLM, which has no authentication: anyone who can reach it can use the GPU
#
# GPU: the --gpu-memory-utilization values of the two vLLM servers must add up to less than 1 (default
# 0.70 + 0.20, about 32 GB in total); 7B alone uses 0.95. If 1.5B fails to start, the demo continues with 7B.
#
# Ctrl+C stops the web app and the vLLM servers started here. A vLLM that was already running is reused and
# left running.
#
# Environment variables:
#   7B:      MODEL / VLLM_PORT / GPU_UTIL / MAX_NUM_SEQS
#   1.5B:    SMALL_MODEL / SMALL_PORT / SMALL_GPU_UTIL / SMALL_MAX_NUM_SEQS / SMALL_WAIT_S
#   Common:  WEB_PORT / MAX_MODEL_LEN / VLLM_WAIT_S / DEMO_TOKEN / ALLOWED_HOSTS / VLLM_HOST / WEB_HOST /
#            TUNNEL_PORT
#   DEMO_TOKEN  "auto" for a random token, or a custom one (letters, digits and . _ ~ -). The URL containing
#               it is printed to the terminal only, not to the log.
#   CARTO_KEY   the only setting read from .env in the project root (see .env.example)
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
VLLM_PORT="${VLLM_PORT:-8001}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
SMALL_MODEL="${SMALL_MODEL-Qwen/Qwen2.5-1.5B-Instruct}"   # empty = do not start 1.5B
# The 7B weights take about 14.3 GiB; the rest of the share is KV cache. See docs/AGENT_DECISIONS.md.
if [[ -n "$SMALL_MODEL" ]]; then GPU_UTIL="${GPU_UTIL:-0.70}"; else GPU_UTIL="${GPU_UTIL:-0.95}"; fi
SMALL_PORT="${SMALL_PORT:-8002}"
SMALL_GPU_UTIL="${SMALL_GPU_UTIL:-0.20}"
SMALL_MAX_NUM_SEQS="${SMALL_MAX_NUM_SEQS:-32}"
SMALL_WAIT_S="${SMALL_WAIT_S:-600}"      # max seconds to wait for 1.5B; a timeout only warns
WEB_PORT="${WEB_PORT:-8080}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"      # loopback by default because vLLM has no authentication
WEB_HOST="${WEB_HOST:-127.0.0.1}"        # loopback by default; reached through an SSH tunnel
TUNNEL_PORT="${TUNNEL_PORT:-18080}"      # client-side port in the printed SSH command; display only
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"   # match [llm_budget].max_model_len in config/simulation.toml
VLLM_WAIT_S="${VLLM_WAIT_S:-900}"        # max seconds to wait for 7B
# Read only CARTO_KEY from .env. Sourcing the file would execute its contents and could override the settings
# above. An existing environment variable wins.
if [[ -z "${CARTO_KEY:-}" && -f .env ]]; then
  CARTO_KEY=$(sed -n 's/^[[:space:]]*CARTO_KEY[[:space:]]*=[[:space:]]*//p' .env | tail -1 | sed 's/[[:space:]]#.*$//' | tr -d "\"' \r")
fi
export CARTO_KEY="${CARTO_KEY:-}"
DEMO_TOKEN="${DEMO_TOKEN:-}"
if [[ "$DEMO_TOKEN" == "auto" ]]; then   # 32 random hex characters
  DEMO_TOKEN=$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')
fi
export DEMO_TOKEN

TS=$(date +%F_%H%M%S)
LOG_DIR=output/logs
VLLM_LOG="$LOG_DIR/vllm_$TS.log"
SMALL_VLLM_LOG="$LOG_DIR/vllm_small_$TS.log"
WEB_LOG="$LOG_DIR/run_$TS.log"
VLLM_PID=""   # set only for servers started here, so cleanup leaves reused ones running
SMALL_VLLM_PID=""
FAILED=0

ok()   { printf '  \033[32m✔\033[0m %s\n' "$*"; }
warn() { printf '  \033[33m!\033[0m %s\n' "$*"; }
bad()  { printf '  \033[31m✘\033[0m %s\n' "$*"; FAILED=1; }
step() { printf '\n\033[1m[%s] %s\033[0m\n' "$1" "$2"; }
die()  { printf '\n\033[31m啟動中止：%s\033[0m\n' "$*"; exit 1; }

port_in_use() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
is_loopback() { [[ "$1" == 127.* || "$1" == localhost || "$1" == ::1 ]]; }
HOST_IP=$(hostname -I 2>/dev/null | awk '{print $1}' || true)   # may be empty, e.g. hostname without -I
# exposed <port>: true if the port answers on this machine's network IP, i.e. not only on 127.0.0.1
exposed() { [[ -n "$HOST_IP" ]] && (exec 3<>"/dev/tcp/$HOST_IP/$1") 2>/dev/null; }
vllm_serving() {   # vllm_serving <port> <model>: true if the server on this port lists the model
  curl -sf -m 3 "http://127.0.0.1:$1/v1/models" 2>/dev/null | grep -Fq "\"$2\""
}

# group_alive <pid>: true while any process of the group is alive. The EngineCore child can outlive the main
# process and keep holding the GPU.
group_alive() { [[ -n "$1" ]] && { kill -0 -- "-$1" 2>/dev/null || kill -0 "$1" 2>/dev/null; }; }

# stop_vllms <pid>...: send TERM to every process group, wait up to 30 seconds, then KILL what is left
stop_vllms() {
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
  trap '' INT TERM HUP   # a second Ctrl+C must not interrupt cleanup and leave a vLLM holding the GPU
  stop_vllms "$SMALL_VLLM_PID" "$VLLM_PID"
}

# start_vllm <model> <port> <gpu_util> <max_num_seqs> <log> <pid variable>: start a vLLM in the background
start_vllm() {
  local model="$1" port="$2" util="$3" seqs="$4" log="$5" pidvar="$6" d snap="" hf_env=()
  # A model in the local Hugging Face cache is loaded offline, so startup needs neither a network nor a valid
  # login token. Otherwise it is downloaded without the local token: the models are public, and an expired
  # token would cause a 401. The setting applies to this vLLM process only.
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
  # setsid gives vLLM its own process group, so cleanup can stop it together with its children.
  # .vllm-env/bin is on PATH because the FlashInfer JIT in vLLM needs ninja (see docs/AGENT_DECISIONS.md).
  # python -m is used because the .vllm-env/bin/vllm launcher hard-codes the absolute path of the environment
  # and breaks when the directory is renamed.
  # env -u: vLLM reads VLLM_PORT itself as the base of its internal ports and could take the 1.5B port.
  env -u VLLM_PORT -u VLLM_HOST "${hf_env[@]}" PATH="$PWD/.vllm-env/bin:$PATH" setsid .vllm-env/bin/python -m vllm.entrypoints.cli.main serve "$model" \
    --host "$VLLM_HOST" --port "$port" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$util" \
    --max-num-seqs "$seqs" \
    --enable-prefix-caching \
    >"$log" 2>&1 < /dev/null &
  printf -v "$pidvar" '%s' "$!"
}

# wait_vllm <port> <model> <pid> <log> <max seconds>: return 0 once ready, 1 if the process exits or times out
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

step 1/4 "啟動前檢查"
command -v uv >/dev/null   && ok "uv：$(uv --version)" || bad "找不到 uv"
command -v curl >/dev/null && ok "curl" || bad "找不到 curl"
# Run the Python of .vllm-env instead of only checking that files exist: a moved environment is broken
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
[[ -s "data/gis/亞太棒球場_accurate.shp" ]] \
  && ok "球場點位 shapefile" || bad "缺少球場點位 shapefile（data/gis/亞太棒球場_accurate.shp）"

# Import the app once to check the uv environment, and read the persona pool size and use_llm
export PYTHONPATH=src PYTHONUNBUFFERED=1
if PYINFO=$(uv run --frozen --no-sync python - 2>&1 <<'EOF'
import json, tomllib
import llm_abm_simulator.web.app  # noqa: F401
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

# The web app only knows the models in src/llm_server/model_registry.py (7B: VLLM_URL, 1.5B: VLLM_SMALL_URL)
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

step 2/4 "vLLM"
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

step 3/4 "等待模型就緒"
# 7B is required. 1.5B starts only once 7B is ready, because vLLM checks the free GPU memory at startup.
if ! wait_vllm "$VLLM_PORT" "$MODEL" "$VLLM_PID" "$VLLM_LOG" "$VLLM_WAIT_S"; then
  die "vLLM 啟動失敗（完整 log：$VLLM_LOG）"
fi

# 1.5B is optional: on any failure, warn, stop it and continue with 7B (the web app shows 1.5B as offline).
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

step 4/4 "啟動模擬器"
mkdir -p "$LOG_DIR"
export VLLM_URL="http://127.0.0.1:$VLLM_PORT" VLLM_MODEL="$MODEL" VLLM_SMALL_URL="http://127.0.0.1:$SMALL_PORT"
echo "  模擬器 log：$WEB_LOG"
URL_Q="${DEMO_TOKEN:+/?token=$DEMO_TOKEN}"   # printed to the terminal only, never to the log
# Third field of SSH_CONNECTION: the server address the client connected to; falls back to HOST_IP
SSH_SERVER_IP=$(awk '{print $3}' <<<"${SSH_CONNECTION:-}")
if is_loopback "$WEB_HOST"; then
  printf '\n  \033[1m筆電上另開一個終端機，建立 SSH 通道（連線不中斷就一直開著）：\033[0m\n'
  printf '    ssh -N -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o ExitOnForwardFailure=yes -L %s:127.0.0.1:%s %s@%s\n' \
    "$TUNNEL_PORT" "$WEB_PORT" "$(id -un)" "${SSH_SERVER_IP:-${HOST_IP:-<伺服器位址>}}"
  printf '    （「帳號@位址」換成你平常 ssh 這台伺服器用的寫法即可，例如 ~/.ssh/config 的別名；筆電 %s 埠被佔用時可換別的埠）\n' "$TUNNEL_PORT"
  printf '  \033[1m→ 再用筆電瀏覽器開啟 http://localhost:%s%s\033[0m\n' "$TUNNEL_PORT" "$URL_Q"
else
  printf '\n  \033[1m→ 請開啟 http://%s:%s%s\033[0m   （本機：http://localhost:%s%s）\n' "${HOST_IP:-localhost}" "$WEB_PORT" "$URL_Q" "$WEB_PORT" "$URL_Q"
fi
printf '  按 Ctrl+C 結束（會一併關閉本腳本啟動的 vLLM）\n\n'

# When exposed, add this machine's IPs and hostname to the Host allowlist (see web/access.py); an explicit
# ALLOWED_HOSTS wins
if ! is_loopback "$WEB_HOST" && [[ -z "${ALLOWED_HOSTS:-}" ]]; then
  ALLOWED_HOSTS="$( { hostname -I 2>/dev/null || true; } | xargs | tr ' ' ','),$(hostname 2>/dev/null || true)"
  ALLOWED_HOSTS="${ALLOWED_HOSTS#,}"
fi
export ALLOWED_HOSTS="${ALLOWED_HOSTS:-}"

# python -m for the same reason as vLLM: the .venv/bin launcher hard-codes the environment path.
uv run --frozen --no-sync python -m uvicorn llm_abm_simulator.web.app:app \
  --host "$WEB_HOST" --port "$WEB_PORT" \
  --ws-ping-interval 30 --ws-ping-timeout 86400 \
  2>&1 | tee -i "$WEB_LOG"   # -i: tee survives Ctrl+C, so the shutdown messages reach the log
