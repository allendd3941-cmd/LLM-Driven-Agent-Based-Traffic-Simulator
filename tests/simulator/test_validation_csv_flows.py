"""Validation CSV export: total, event and background flow per detector.

doc_count holds event vehicles only and is read by external scripts, so the first six columns keep their names
and order, and total_count/background_count are appended. Each row satisfies
total_count == doc_count + background_count.

A bare SimulationEngine(cfg) loads no network, so known detector series are injected to test the export alone.
"""

from __future__ import annotations

import csv
import dataclasses
import io
import zipfile

from llm_abm_simulator.config import DEFAULT_CONFIG
from llm_abm_simulator.simulation.engine import SimulationEngine

_EXPECTED_FIRST6 = ["camera_name", "device_group_id", "stream_id", "time_start", "doc_count", "avg_speed"]
_EXPECTED_ALL = _EXPECTED_FIRST6 + ["total_count", "background_count"]
_EXT_ID = "uuid-cam-1"
_EXT_NAME = "長和路相機A"


def _export(tmp_path, case, total, event, step_minutes=5):
    """Export the given per-step series and return (fieldnames, gameday_rows, nogameday_rows)."""
    cfg = dataclasses.replace(DEFAULT_CONFIG, step_minutes=step_minutes)
    eng = SimulationEngine(cfg)
    eng.scheduler.cycle = len(total)
    eng._detectors = [{
        "id": "D1", "ext_id": _EXT_ID, "ext_name": _EXT_NAME, "label": "road-A",
        "lat": 23.0, "lng": 120.2, "dir_a": "a_b", "dir_b": "b_a",
        "a": {"ce": 0, "ca": 0, "me": 0, "ma": 0}, "b": {"ce": 0, "ca": 0, "me": 0, "ma": 0},
    }]
    eng._detector_series = {"D1": list(total)}
    eng._detector_series_event = {"D1": list(event)}

    zip_path = eng.export_validation_csv(case, tmp_path)

    def read(name):
        with zipfile.ZipFile(zip_path) as zf:
            with zf.open(name) as f:
                rdr = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"))
                return rdr.fieldnames, list(rdr)

    fields, gameday = read(f"{case}_gameday.csv")
    _, nogameday = read(f"{case}_nogameday.csv")
    return fields, gameday, nogameday


def test_columns_appended_first6_unchanged(tmp_path):
    fields, _, _ = _export(tmp_path, "weekend", total=[5, 4, 7], event=[2, 1, 3])
    assert fields[:6] == _EXPECTED_FIRST6
    assert fields == _EXPECTED_ALL


def test_doc_count_backward_compatible(tmp_path):
    """doc_count holds the event series."""
    _, gameday, _ = _export(tmp_path, "weekend", total=[5, 4, 7], event=[2, 1, 3])
    assert [int(r["doc_count"]) for r in gameday] == [2, 1, 3]


def test_total_count_is_total_series(tmp_path):
    _, gameday, _ = _export(tmp_path, "weekend", total=[5, 4, 7], event=[2, 1, 3])
    assert [int(r["total_count"]) for r in gameday] == [5, 4, 7]


def test_background_is_total_minus_event(tmp_path):
    _, gameday, _ = _export(tmp_path, "weekend", total=[5, 4, 7], event=[2, 1, 3])
    assert [int(r["background_count"]) for r in gameday] == [3, 3, 4]


def test_row_invariant_total_eq_doc_plus_background(tmp_path):
    _, gameday, _ = _export(tmp_path, "weekend", total=[5, 4, 7], event=[2, 1, 3])
    for r in gameday:
        assert int(r["total_count"]) == int(r["doc_count"]) + int(r["background_count"])


def test_nogameday_all_three_zero(tmp_path):
    """The no-game day is an all-zero baseline."""
    _, _, nogameday = _export(tmp_path, "weekend", total=[5, 4, 7], event=[2, 1, 3])
    for r in nogameday:
        assert int(r["doc_count"]) == 0
        assert int(r["total_count"]) == 0
        assert int(r["background_count"]) == 0


def test_background_clamped_non_negative(tmp_path):
    """Deduplication can make the event count exceed the total; the background is then clamped to 0."""
    _, gameday, _ = _export(tmp_path, "weekend", total=[5, 4, 7], event=[2, 9, 3])
    assert [int(r["background_count"]) for r in gameday] == [3, 0, 4]


def test_weekend_time_window_unchanged(tmp_path):
    """The window starts at 14:00 with 5-minute bins."""
    _, gameday, _ = _export(tmp_path, "weekend", total=[1, 1, 1], event=[0, 0, 0])
    ts = [r["time_start"] for r in gameday]
    assert ts[0] == "2026-03-29 14:00:00"
    assert ts[1] == "2026-03-29 14:05:00"
    assert ts[2] == "2026-03-29 14:10:00"


def test_weekday_time_window_unchanged(tmp_path):
    """The window starts at 16:30."""
    _, gameday, _ = _export(tmp_path, "weekday", total=[1, 1], event=[0, 0])
    assert gameday[0]["time_start"] == "2026-04-22 16:30:00"


def test_ext_id_mapping_unchanged(tmp_path):
    """device_group_id is ext_id and camera_name is ext_name."""
    _, gameday, _ = _export(tmp_path, "weekend", total=[1], event=[0])
    assert gameday[0]["device_group_id"] == _EXT_ID
    assert gameday[0]["camera_name"] == _EXT_NAME


def test_binning_5min_unchanged(tmp_path):
    """With step_minutes=1, five steps are aggregated into one bin."""
    total = [1, 1, 1, 1, 1, 2, 2, 2, 2, 2]  # bin sums 5, 10
    event = [0, 1, 0, 1, 0, 1, 1, 1, 1, 1]  # bin sums 2, 5
    _, gameday, _ = _export(tmp_path, "weekend", total=total, event=event, step_minutes=1)
    assert len(gameday) == 2
    assert [int(r["total_count"]) for r in gameday] == [5, 10]
    assert [int(r["doc_count"]) for r in gameday] == [2, 5]
    assert [int(r["background_count"]) for r in gameday] == [3, 5]
