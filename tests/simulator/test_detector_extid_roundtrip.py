"""Detector ext_id/ext_name survive the apply_config round trip.

The frontend sends back every detector on the map when settings are applied. export_validation_csv covers only
detectors that carry an ext_id (the camera UUID), so _sanitize_detectors must keep it or the CSV is empty.
"""

from __future__ import annotations

from llm_abm_simulator.web.websocket import _sanitize_detectors


def test_sanitize_preserves_ext_id_and_name():
    raw = [{"lat": 23.0, "lng": 120.2, "ext_id": "uuid-123", "ext_name": "長和路相機"}]
    assert _sanitize_detectors(raw) == [
        {"lat": 23.0, "lng": 120.2, "ext_id": "uuid-123", "ext_name": "長和路相機"}
    ]


def test_sanitize_manual_point_has_no_ext_fields():
    """A manually placed point has no camera UUID and must not gain one."""
    out = _sanitize_detectors([{"lat": 23.0, "lng": 120.2}])
    assert out == [{"lat": 23.0, "lng": 120.2}]
    assert "ext_id" not in out[0]


def test_sanitize_empty_ext_id_not_kept():
    """Empty values are dropped so that no fake UUID reaches the export."""
    out = _sanitize_detectors([{"lat": 1.0, "lng": 2.0, "ext_id": "", "ext_name": None}])
    assert out == [{"lat": 1.0, "lng": 2.0}]


def test_sanitize_drops_invalid_entries():
    raw = [{"lat": 1.0}, {"lng": 2.0}, "notadict", {"lat": 3.0, "lng": 4.0}]
    assert _sanitize_detectors(raw) == [{"lat": 3.0, "lng": 4.0}]


def test_sanitize_caps_at_100():
    """The cap of 100 leaves room for the 55 cameras plus manual points while bounding the payload."""
    raw = [{"lat": i, "lng": i, "ext_id": f"u{i}"} for i in range(150)]
    out = _sanitize_detectors(raw)
    assert len(out) == 100
    assert out[0] == {"lat": 0, "lng": 0, "ext_id": "u0"}
