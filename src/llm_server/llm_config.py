"""vLLM connection settings read from environment variables (``.env``).

Simulation parameters are in ``config/simulation.toml``.
"""

import logging
import math
import os

from dotenv import load_dotenv

from . import model_registry

load_dotenv()

# One model per vLLM process: VLLM_URL serves 7B, VLLM_SMALL_URL 1.5B (see model_registry).
VLLM_URL = os.getenv("VLLM_URL", "http://127.0.0.1:8001")
VLLM_SMALL_URL = os.getenv("VLLM_SMALL_URL", "http://127.0.0.1:8002")
# VLLM_MODEL is used only if it is registered; otherwise the 7B default applies.
_ENV_MODEL = os.getenv("VLLM_MODEL", "")
VLLM_MODEL = model_registry.resolve_default_model(_ENV_MODEL)
if _ENV_MODEL and _ENV_MODEL != VLLM_MODEL:
    logging.getLogger(__name__).warning(
        "VLLM_MODEL=%s 不在模型登錄表，改用 %s", _ENV_MODEL, VLLM_MODEL)


def url_for(model: str | None = None) -> str:
    """Return the vLLM URL for ``model`` (default: current); unregistered names use VLLM_URL."""
    entry = model_registry.get(model or VLLM_MODEL)
    return str(globals().get(entry["url_env"]) or VLLM_URL) if entry else VLLM_URL


def set_runtime_llm(model: str | None = None) -> None:
    """Switch the current model at runtime; ``url_for`` then resolves to its endpoint.

    The caller must check availability first.
    """
    global VLLM_MODEL
    if model:
        VLLM_MODEL = model


def current_model() -> str:
    """Return the model currently used for every LLM call."""
    return VLLM_MODEL


# HTTP timeouts in seconds, passed to requests as (connect, read). The read timeout covers queueing
# plus generation of the whole response (stream=False). llm_client picks one by label when the
# caller gives none; on timeout the caller falls back.
def _env_seconds(name: str, default: float) -> float:
    """Read a positive number of seconds; anything else, including inf, gives the default."""
    try:
        v = float(os.getenv(name, ""))
    except ValueError:
        return default
    return v if v > 0 and math.isfinite(v) else default


LLM_CONNECT_TIMEOUT = _env_seconds("LLM_CONNECT_TIMEOUT", 5.0)
LLM_READ_TIMEOUT = _env_seconds("LLM_READ_TIMEOUT", 300.0)  # decision batches, HyDE
LLM_READ_TIMEOUT_LONG = _env_seconds("LLM_READ_TIMEOUT_LONG", 600.0)  # persona generation
LLM_READ_TIMEOUT_SHORT = _env_seconds("LLM_READ_TIMEOUT_SHORT", 120.0)  # chat, natural-language intervention

# On by default; 0/false/no/off disables structured outputs, e.g. if vLLM rejects the schema.
LLM_STRUCTURED_OUTPUTS = os.getenv("LLM_STRUCTURED_OUTPUTS", "1").strip().lower() not in ("0", "false", "no", "off")
