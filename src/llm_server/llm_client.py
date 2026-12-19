"""llm_client.py — 統一的 LLM 呼叫 adapter（vLLM）。

走 OpenAI 相容 ``/v1/chat/completions``：system→system message、prompt→user message，
options 映射成 OpenAI 參數。只負責 transport，各 LLM 模組共用此入口。
"""

from __future__ import annotations

import logging
from typing import Any

import requests

from . import llm_config
from .timer import time_counter

logger = logging.getLogger(__name__)

# 依 label 挑預設 read 逾時（數值見 llm_config）；未列出＝一般
_LONG_TIMEOUT_LABELS = frozenset({"agent_profile"})          # persona 生成：單批輸出長
_SHORT_TIMEOUT_LABELS = frozenset({"sim_chat", "intervene"})  # 互動：使用者在等，寧可早點降級


def _default_timeout(label: str) -> tuple[float, float]:
    """呼叫端沒給 timeout 時的 (connect, read)；呼叫時才讀 llm_config（runtime/env 覆寫即時生效）。"""
    if label in _LONG_TIMEOUT_LABELS:
        read = llm_config.LLM_READ_TIMEOUT_LONG
    elif label in _SHORT_TIMEOUT_LABELS:
        read = llm_config.LLM_READ_TIMEOUT_SHORT
    else:
        read = llm_config.LLM_READ_TIMEOUT
    return (llm_config.LLM_CONNECT_TIMEOUT, read)


def generate(
    prompt: str,
    system: str = "",
    options: dict[str, Any] | None = None,
    think: str | None = None,
    model: str | None = None,
    label: str = "llm",
    timeout: float | tuple[float, float] | None = None,
    fmt: dict[str, Any] | None = None,
) -> str:
    """送一段 prompt 給 vLLM，回傳純文字回應。

    Args:
        prompt:   使用者 prompt（單一字串）。
        system:   system prompt（可空）。
        options:  seed / temperature / top_k / num_predict → 映射成 OpenAI 參數。
        think:    忽略（保留以相容呼叫端）。
        model:    覆寫模型名（預設用 ``llm_config.VLLM_MODEL``）。
        label:    計時 log 用標籤。
        timeout:  秒數或 (connect, read)；None＝依 label 用 llm_config 預設。
                  逾時丟 ``requests.Timeout``，由呼叫端降級。
        fmt:      結構化輸出 JSON schema → vLLM 頂層 ``structured_outputs.json``（受限解碼）。None＝不限制。
    """
    model = model or llm_config.VLLM_MODEL   # 只讀一次：URL 與 payload 模型名一致
    url = f"{llm_config.url_for(model).rstrip('/')}/v1/chat/completions"
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload: dict[str, Any] = {
        "model": model or llm_config.VLLM_MODEL,
        "messages": messages,
        "stream": False,
    }
    if options:
        if "temperature" in options:
            payload["temperature"] = options["temperature"]
        if "seed" in options:
            payload["seed"] = options["seed"]
        if "num_predict" in options:           # 輸出長度上限
            payload["max_tokens"] = options["num_predict"]
        if "top_k" in options:                 # vLLM 擴充參數，放頂層
            payload["top_k"] = options["top_k"]
    # 結構化輸出放頂層 structured_outputs；LLM_STRUCTURED_OUTPUTS=0 可關閉（parser 仍容錯）
    if fmt and llm_config.LLM_STRUCTURED_OUTPUTS:
        payload["structured_outputs"] = {"json": fmt}
    if timeout is None:
        timeout = _default_timeout(label)

    @time_counter
    def _post(u: str, p: dict[str, Any]) -> requests.Response:
        return requests.post(u, json=p, timeout=timeout)

    resp = _post(url, payload, file_name=label)
    if resp.status_code >= 400:
        # 帶出後端錯誤內文（raise_for_status 不含）
        raise RuntimeError(
            f"vLLM 後端回 {resp.status_code}：{resp.text[:500]}"
            f"（url={url}, model={payload.get('model')}）"
        )
    choice = resp.json()["choices"][0]
    if choice.get("finish_reason") == "length":
        # 撞到 token 上限被截斷；照回，由上層 salvage 救回已完整的物件
        logger.warning("%s 輸出達 token 上限被截斷（finish_reason=length, model=%s）",
                       label, payload.get("model"))
    return choice["message"]["content"]
