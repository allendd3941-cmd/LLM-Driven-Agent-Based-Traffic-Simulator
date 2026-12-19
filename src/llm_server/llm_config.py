"""llm_config.py — 從環境變數（``.env``）讀 vLLM 連線設定成 typed 常數。

連線/基礎設施設定在 ``.env``；模擬參數在 ``config/simulation.toml``。
"""

import logging
import math
import os

from dotenv import load_dotenv

from . import model_registry

load_dotenv()

# 一個 vLLM process 只服務一個模型：VLLM_URL＝7B（預設），VLLM_SMALL_URL＝1.5B（見 model_registry）
VLLM_URL = os.getenv("VLLM_URL", "http://127.0.0.1:8001")
VLLM_SMALL_URL = os.getenv("VLLM_SMALL_URL", "http://127.0.0.1:8002")
# 預設模型：VLLM_MODEL 是登錄表內的模型就用它，否則（未設/其他模型）用 7B。
_ENV_MODEL = os.getenv("VLLM_MODEL", "")
VLLM_MODEL = model_registry.resolve_default_model(_ENV_MODEL)
if _ENV_MODEL and _ENV_MODEL != VLLM_MODEL:
    logging.getLogger(__name__).warning(
        "VLLM_MODEL=%s 不在模型登錄表，改用 %s", _ENV_MODEL, VLLM_MODEL)


def url_for(model: str | None = None) -> str:
    """模型 → 服務它的 vLLM URL（預設＝目前模型；不在登錄表的模型名走 VLLM_URL）。"""
    entry = model_registry.get(model or VLLM_MODEL)
    return str(globals().get(entry["url_env"]) or VLLM_URL) if entry else VLLM_URL


def set_runtime_llm(model: str | None = None) -> None:
    """即時切換目前使用的 vLLM 模型（endpoint 由 ``url_for`` 跟著模型走；可用性由呼叫端先探測）。"""
    global VLLM_MODEL
    if model:
        VLLM_MODEL = model


def current_model() -> str:
    """目前使用的 vLLM 模型名（整套 LLM 用途共用）。"""
    return VLLM_MODEL


# ----- HTTP 逾時（秒）：requests 的 (connect, read) -----
# read 涵蓋排隊 + 生成整包回應（stream=False）。呼叫端未傳 timeout 時 llm_client 依用途挑下列預設；
# 逾時由呼叫端降級。
def _env_seconds(name: str, default: float) -> float:
    """讀正數秒數環境變數；未設/壞值/非正數/inf → 回預設。"""
    try:
        v = float(os.getenv(name, ""))
    except ValueError:
        return default
    return v if v > 0 and math.isfinite(v) else default


LLM_CONNECT_TIMEOUT = _env_seconds("LLM_CONNECT_TIMEOUT", 5.0)
LLM_READ_TIMEOUT = _env_seconds("LLM_READ_TIMEOUT", 300.0)            # 決策批次 / hyde
LLM_READ_TIMEOUT_LONG = _env_seconds("LLM_READ_TIMEOUT_LONG", 600.0)  # persona 生成
LLM_READ_TIMEOUT_SHORT = _env_seconds("LLM_READ_TIMEOUT_SHORT", 120.0)  # chat / NL 介入

# 結構化輸出總開關：預設開；0/false/no/off 關閉（例如 vLLM 拒收 schema 時）
LLM_STRUCTURED_OUTPUTS = os.getenv("LLM_STRUCTURED_OUTPUTS", "1").strip().lower() not in ("0", "false", "no", "off")
