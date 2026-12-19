"""prompt_store.py — runtime 可覆寫的 prompt（前端可即時修改 / 還原預設）。

agent_profile / decision_making 在 import 時註冊預設 prompt，呼叫時用 ``get(name)`` 讀。
覆寫為 process 全域（單人 demo）。

改壞的 prompt 不保證產出合法 JSON：decision 有結構化輸出 schema（LLM_STRUCTURED_OUTPUTS=0 時關閉），
agent_profile 沒有；輸出靠 json_utils 容錯解析，解析失敗則降級。
"""

from __future__ import annotations

_DEFAULTS: dict[str, str] = {}
_OVERRIDES: dict[str, str] = {}
_LABELS: dict[str, str] = {"agent_profile": "Persona Generation Prompt", "decision_making": "Decision-making Prompt"}


def register_default(name: str, text: str) -> None:
    _DEFAULTS.setdefault(name, text)


def get(name: str) -> str:
    return _OVERRIDES.get(name) or _DEFAULTS.get(name, "")


def set_override(name: str, text: str | None) -> None:
    """設覆寫；text 空字串/None → 還原預設。"""
    if text and text.strip():
        _OVERRIDES[name] = text
    else:
        _OVERRIDES.pop(name, None)


def snapshot() -> dict[str, dict]:
    """給前端：每個 prompt 的 label / 預設 / 目前值 / 是否被覆寫。"""
    return {
        name: {
            "label": _LABELS.get(name, name),
            "default": default,
            "current": get(name),
            "overridden": name in _OVERRIDES,
        }
        for name, default in _DEFAULTS.items()
    }
