"""Transport for all LLM calls: vLLM's OpenAI-compatible ``/v1/chat/completions``."""

from __future__ import annotations

import logging
from typing import Any

import requests

from . import llm_config
from .timer import time_counter

logger = logging.getLogger(__name__)

# Labels with a non-default read timeout (values in llm_config)
_LONG_TIMEOUT_LABELS = frozenset({"agent_profile"})  # persona generation: long output per batch
_SHORT_TIMEOUT_LABELS = frozenset({"sim_chat", "intervene"})  # interactive: a user is waiting, degrade early


def _default_timeout(label: str) -> tuple[float, float]:
    """Return (connect, read) for a label; read from llm_config per call so overrides apply."""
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
    model: str | None = None,
    label: str = "llm",
    timeout: float | tuple[float, float] | None = None,
    fmt: dict[str, Any] | None = None,
) -> str:
    """Send one prompt to vLLM and return the response text.

    Args:
        prompt: user message.
        system: system message; omitted when empty.
        options: seed / temperature / top_k / num_predict, mapped to the OpenAI parameters.
        model: model name; defaults to ``llm_config.VLLM_MODEL``.
        label: name used in timing logs and to pick the default timeout.
        timeout: seconds or (connect, read); None picks the llm_config default for the label.
            ``requests.Timeout`` propagates and the caller falls back.
        fmt: JSON schema for constrained decoding, sent as vLLM's ``structured_outputs.json``;
            None means unconstrained.
    """
    model = model or llm_config.VLLM_MODEL  # read once so the URL and the payload use the same model
    url = f"{llm_config.url_for(model).rstrip('/')}/v1/chat/completions"
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
    }
    if options:
        if "temperature" in options:
            payload["temperature"] = options["temperature"]
        if "seed" in options:
            payload["seed"] = options["seed"]
        if "num_predict" in options:
            payload["max_tokens"] = options["num_predict"]
        if "top_k" in options:  # vLLM extension, sent as a top-level field
            payload["top_k"] = options["top_k"]
    # LLM_STRUCTURED_OUTPUTS=0 turns this off; the parsers tolerate unconstrained output.
    if fmt and llm_config.LLM_STRUCTURED_OUTPUTS:
        payload["structured_outputs"] = {"json": fmt}
    if timeout is None:
        timeout = _default_timeout(label)

    @time_counter
    def _post(u: str, p: dict[str, Any]) -> requests.Response:
        return requests.post(u, json=p, timeout=timeout)

    resp = _post(url, payload, file_name=label)
    if resp.status_code >= 400:
        # Include the backend error body, which raise_for_status omits.
        raise RuntimeError(
            f"vLLM 後端回 {resp.status_code}：{resp.text[:500]}"
            f"（url={url}, model={payload.get('model')}）"
        )
    choice = resp.json()["choices"][0]
    if choice.get("finish_reason") == "length":
        # Truncated at the token limit; the caller can still salvage the complete objects.
        logger.warning("%s 輸出達 token 上限被截斷（finish_reason=length, model=%s）",
                       label, payload.get("model"))
    return choice["message"]["content"]
