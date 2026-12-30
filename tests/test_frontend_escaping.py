"""Server strings must be escaped before Leaflet popups and tooltips parse them as HTML.

Scenario names (uploadable) and detector road names (uploaded graphml or OSM) are externally controlled.
"""
from __future__ import annotations

import re
from pathlib import Path

MAP_JS = Path(__file__).resolve().parents[1] / "simulation_web" / "frontend" / "map.js"


def _src() -> str:
    return MAP_JS.read_text(encoding="utf-8")


def test_map_has_html_escape_helper():
    assert re.search(r"function esc\(s\)", _src())


def test_scenario_name_popup_is_escaped():
    line = next(s for s in _src().splitlines() if "bindPopup(" in s and "destName" in s)
    assert "esc(destName)" in line, line


def test_detector_label_tooltip_is_escaped():
    line = next(s for s in _src().splitlines() if "bindTooltip(" in s and "label" in s and "📍" in s)
    assert "esc(label" in line, line


def test_cdn_assets_have_sri():
    """CDN assets need an integrity hash, except Google Fonts CSS, which varies by browser."""
    html = (MAP_JS.parent / "index.html").read_text(encoding="utf-8")
    tags = re.findall(r"<(?:script|link)[^>]+(?:src|href)=\"https://[^\"]+\"[^>]*>", html)
    cdn = [t for t in tags if "fonts.googleapis" not in t and "fonts.gstatic" not in t]
    assert cdn
    for t in cdn:
        assert 'integrity="sha384-' in t and 'crossorigin="anonymous"' in t, t
