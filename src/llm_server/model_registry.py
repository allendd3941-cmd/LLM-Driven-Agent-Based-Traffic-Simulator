"""Registry of the selectable vLLM models.

``max_context`` is the model's own limit; the project uses min(8192, max_context), which must match
``vllm serve --max-model-len``. ``url_env`` names the environment variable that holds the endpoint.

Each vLLM process serves one model, so switching models also switches the endpoint: 7B (default) on
:8001 (``VLLM_URL``), 1.5B on :8002 (``VLLM_SMALL_URL``).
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

# Context limit used by the project; a larger one costs VRAM and reduces concurrency.
PROJECT_CONTEXT_CAP = 8192

# Availability probe timeout in seconds
PROBE_TIMEOUT_S = 2.0
# Latest probe result per model id; a model that has not been probed is absent.
_AVAILABLE: dict[str, bool] = {}


def get(model_id: str) -> dict | None:
    for m in VLLM_MODELS:
        if m["id"] == model_id:
            return m
    return None


def resolve_default_model(env_model: str) -> str:
    """Return ``env_model`` if it is registered, otherwise the 7B default."""
    return env_model if get(env_model) else DEFAULT_MODEL_ID


def max_context_for(model_id: str) -> int:
    m = get(model_id)
    return int(m["max_context"]) if m else PROJECT_CONTEXT_CAP


def suggested_max_model_len(model_id: str) -> int:
    return min(PROJECT_CONTEXT_CAP, max_context_for(model_id))


def probe(url: str, model_id: str, timeout: float = PROBE_TIMEOUT_S) -> bool:
    """Return True if ``GET {url}/v1/models`` lists ``model_id``; False on any error.

    Blocks for up to ``timeout`` seconds; call it through ``asyncio.to_thread`` from the event loop.
    """
    try:
        resp = requests.get(f"{url.rstrip('/')}/v1/models", timeout=timeout)
        if resp.status_code != 200:
            return False
        data = resp.json().get("data")
        return isinstance(data, list) and any(
            isinstance(m, dict) and m.get("id") == model_id for m in data)
    except Exception:  # noqa: BLE001  connection error, timeout or invalid JSON: unavailable
        return False


def check_available(model_id: str) -> bool:
    """Probe one model and cache the result. Blocking HTTP; call from a worker thread."""
    from . import llm_config
    ok = probe(llm_config.url_for(model_id), model_id)
    _AVAILABLE[model_id] = ok
    return ok


def refresh_availability() -> dict[str, bool]:
    """Probe every model and cache the results. Blocking HTTP; call from a worker thread."""
    return {m["id"]: check_available(m["id"]) for m in VLLM_MODELS}


def models_payload() -> list[dict]:
    """Return the model list for the frontend dropdown, with endpoints and cached availability.

    Sends no HTTP because engine.init_payload calls it on the event loop. ``available`` is None
    until the model has been probed; the frontend does not lock such models.
    """
    from . import llm_config
    return [{**m, "url": llm_config.url_for(m["id"]), "available": _AVAILABLE.get(m["id"])}
            for m in VLLM_MODELS]
