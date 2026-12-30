"""Prompts that the frontend can override at runtime.

agent_profile and decision_making register their default prompt on import and read the current one
with ``get(name)``. Overrides are process-wide (single-user demo).

An edited prompt may yield invalid JSON. The decision call is constrained by a schema (unless
LLM_STRUCTURED_OUTPUTS=0); agent_profile is not and relies on json_utils, falling back if parsing
fails.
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
    """Override a prompt; empty text or None restores the default."""
    if text and text.strip():
        _OVERRIDES[name] = text
    else:
        _OVERRIDES.pop(name, None)


def snapshot() -> dict[str, dict]:
    """Return label, default, current value and override flag of every prompt, for the frontend."""
    return {
        name: {
            "label": _LABELS.get(name, name),
            "default": default,
            "current": get(name),
            "overridden": name in _OVERRIDES,
        }
        for name, default in _DEFAULTS.items()
    }
