"""model_registry.py — vLLM 可選模型登錄表。

每項：id（HF 模型名）/ label / max_context（模型 context 上限）/ params / note /
url_env（endpoint 環境變數名）/ default_url。max_model_len = min(8192, max_context)，
須與 ``vllm serve --max-model-len`` 一致。

一個 vLLM process 只服務一個模型：7B 在 :8001（``VLLM_URL``，預設模型）、1.5B 在 :8002
（``VLLM_SMALL_URL``）。切模型時 endpoint 一起切；可用性以 ``GET {url}/v1/models`` 探測。
"""

from __future__ import annotations

import requests

VLLM_MODELS: list[dict] = [
    {"id": "Qwen/Qwen2.5-7B-Instruct", "label": "Qwen2.5-7B-Instruct (recommended)",
     "max_context": 32768, "params": "7B", "note": "best Chinese + JSON balance",
     "url_env": "VLLM_URL", "default_url": "http://127.0.0.1:8001"},
    {"id": "Qwen/Qwen2.5-1.5B-Instruct", "label": "Qwen2.5-1.5B-Instruct",
     "max_context": 32768, "params": "1.5B", "note": "fastest, high concurrency",
     "url_env": "VLLM_SMALL_URL", "default_url": "http://127.0.0.1:8002"},
]
DEFAULT_MODEL_ID = VLLM_MODELS[0]["id"]

# 專案用的 context 上限：開太大會吃 VRAM、降低並行
PROJECT_CONTEXT_CAP = 8192

# 可用性探測逾時（秒）
PROBE_TIMEOUT_S = 2.0
# 最近一次探測結果 {model_id: bool}；沒探測過的模型不在表內（＝未知）。
_AVAILABLE: dict[str, bool] = {}


def get(model_id: str) -> dict | None:
    for m in VLLM_MODELS:
        if m["id"] == model_id:
            return m
    return None


def resolve_default_model(env_model: str) -> str:
    """預設模型：``VLLM_MODEL`` 是登錄表內的模型就用它，否則（未設/其他模型）用 7B。"""
    return env_model if get(env_model) else DEFAULT_MODEL_ID


def max_context_for(model_id: str) -> int:
    m = get(model_id)
    return int(m["max_context"]) if m else PROJECT_CONTEXT_CAP


def suggested_max_model_len(model_id: str) -> int:
    return min(PROJECT_CONTEXT_CAP, max_context_for(model_id))


def probe(url: str, model_id: str, timeout: float = PROBE_TIMEOUT_S) -> bool:
    """``GET {url}/v1/models`` 且清單內有 ``model_id`` → True；連不上/非 200/格式不對 → False。

    會發 HTTP（最多 timeout 秒）→ 事件迴圈上請用 ``asyncio.to_thread`` 呼叫。
    """
    try:
        resp = requests.get(f"{url.rstrip('/')}/v1/models", timeout=timeout)
        if resp.status_code != 200:
            return False
        data = resp.json().get("data")
        return isinstance(data, list) and any(
            isinstance(m, dict) and m.get("id") == model_id for m in data)
    except Exception:  # noqa: BLE001  連線錯誤/逾時/壞 JSON 一律視為不可用
        return False


def check_available(model_id: str) -> bool:
    """探測單一模型並更新快取（會發 HTTP，請在執行緒呼叫）。"""
    from . import llm_config
    ok = probe(llm_config.url_for(model_id), model_id)
    _AVAILABLE[model_id] = ok
    return ok


def refresh_availability() -> dict[str, bool]:
    """探測全部模型並更新快取（會發 HTTP，請在執行緒呼叫）。"""
    return {m["id"]: check_available(m["id"]) for m in VLLM_MODELS}


def models_payload() -> list[dict]:
    """給前端下拉的模型清單：登錄表 + 實際 endpoint + 最近一次探測結果。

    只讀快取、不發 HTTP（engine.init_payload 在事件迴圈上呼叫）；
    available：True/False＝最近一次探測結果，None＝尚未探測（前端不鎖）。
    """
    from . import llm_config
    return [{**m, "url": llm_config.url_for(m["id"]), "available": _AVAILABLE.get(m["id"])}
            for m in VLLM_MODELS]
