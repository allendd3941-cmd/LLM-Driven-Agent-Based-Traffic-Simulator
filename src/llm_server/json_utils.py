"""Lenient parsing of JSON produced by an LLM.

Handles trailing commas, truncated arrays, Python literals, smart quotes and ```json fences.
"""

from __future__ import annotations

import json
import re
from typing import Any

# Keys that commonly wrap a list of objects
_LIST_KEYS = ("agents", "decisions", "summaries", "initial_vehicles",
              "requested_agents", "items", "data", "results")


def _strip_fences(text: str) -> str:
    """Return the content of a ```json ... ``` fence, or the text itself if there is none."""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    return (m.group(1) if m else text).strip()


def repair(text: str) -> str:
    """Fix common syntax errors that make LLM output invalid JSON."""
    # Smart quotes to straight quotes
    text = (text.replace("“", '"').replace("”", '"')
                .replace("‘", "'").replace("’", "'"))
    # Python/JS literals to JSON. \b protects longer words only; a standalone match inside a string
    # value is also rewritten.
    text = re.sub(r"\bTrue\b", "true", text)
    text = re.sub(r"\bFalse\b", "false", text)
    text = re.sub(r"\b(?:None|NULL|Null)\b", "null", text)
    # Trailing commas before } or ]
    text = re.sub(r",(\s*[}\]])", r"\1", text)
    return text


def loads_lenient(text: Any) -> Any | None:
    """Parse LLM output into a Python object, or return None if it cannot be parsed."""
    if isinstance(text, (dict, list)):
        return text
    if not isinstance(text, str):
        return None
    t = _strip_fences(text)
    for candidate in (t, repair(t)):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def _balanced_object(text: str, start: int) -> tuple[str | None, int]:
    """Return the balanced object starting at text[start] (a '{') and the index after it.

    Return (None, len(text)) if the text ends first (truncated). Quotes and escapes are tracked, so
    braces inside strings are ignored.
    """
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1], i + 1
    return None, len(text)


def salvage_objects(text: Any) -> list[dict]:
    """Return the JSON objects found in LLM output that may be broken or truncated.

    If the whole text parses, return its list of objects (bare or under one of ``_LIST_KEYS``), or
    the single object. Otherwise extract each balanced {...} and parse it leniently; a truncated
    last object is dropped.
    """
    obj = loads_lenient(text)
    if isinstance(obj, list):
        return [o for o in obj if isinstance(o, dict)]
    if isinstance(obj, dict):
        for k in _LIST_KEYS:
            if isinstance(obj.get(k), list):
                return [o for o in obj[k] if isinstance(o, dict)]
        return [obj]

    if not isinstance(text, str):
        return []
    t = _strip_fences(text)
    # Start after the first '[' to skip the outer wrapper; without one, scan from the start.
    arr = t.find("[")
    i = arr + 1 if arr >= 0 else 0
    out: list[dict] = []
    n = len(t)
    while i < n:
        b = t.find("{", i)
        if b < 0:
            break
        block, end = _balanced_object(t, b)
        if block is None:  # truncated tail
            break
        parsed = loads_lenient(block)
        if isinstance(parsed, dict):
            out.append(parsed)
        i = end
    return out
