"""Upload guards: protected built-in scenarios, coordinate checks, safe re-upload and size limits."""
from __future__ import annotations

import importlib
import io
import json

import networkx as nx
import pytest
from fastapi.testclient import TestClient

from llm_abm_simulator import scenarios

app_mod = importlib.import_module("llm_abm_simulator.web.app")


def _graphml() -> str:
    g = nx.DiGraph()
    g.add_node("a", x_m=0.0, y_m=0.0, lat=23.0, lng=120.2)
    g.add_node("b", x_m=100.0, y_m=0.0, lat=23.0, lng=120.201)
    g.add_edge("a", "b", length=100.0)
    buf = io.BytesIO()
    nx.write_graphml(g, buf)
    return buf.getvalue().decode("utf-8")


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(scenarios, "SCENARIOS_DIR", tmp_path)
    monkeypatch.setattr(scenarios, "_REGISTRY", dict(scenarios._REGISTRY))
    monkeypatch.delenv("DEMO_TOKEN", raising=False)
    monkeypatch.delenv("ALLOWED_HOSTS", raising=False)
    return TestClient(app_mod.create_app(), base_url="http://localhost")


def _upload(client, **kw):
    body = {"key": "mine", "name": "Mine", "roads_graphml": _graphml(), "dest_lat": 23.0, "dest_lng": 120.2}
    body.update(kw)
    return client.post("/api/scenario/upload", json=body)


def test_valid_upload_registers(client, tmp_path):
    r = _upload(client)
    assert r.status_code == 200, r.text
    assert (tmp_path / "mine.json").exists() and (tmp_path / "mine_roads.graphml").exists()
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("key", sorted(scenarios.BUILTIN_KEYS))
def test_builtin_key_cannot_be_overwritten(client, tmp_path, key):
    assert _upload(client, key=key).status_code == 400
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("lat,lng", [("x", 120.2), (float("nan"), 120.2), (91, 120.2), (23.0, 181), (23.0, None)])
def test_bad_destination_rejected(client, tmp_path, lat, lng):
    r = client.post("/api/scenario/upload", content=json.dumps(
        {"key": "mine", "roads_graphml": _graphml(), "dest_lat": lat, "dest_lng": lng}, allow_nan=True),
        headers={"content-type": "application/json"})
    assert r.status_code == 400, r.text
    assert not list(tmp_path.iterdir())


def test_no_destination_is_allowed(client):
    assert _upload(client, dest_lat=None, dest_lng=None).status_code == 200


def test_failed_reupload_keeps_existing_files(client, tmp_path):
    assert _upload(client).status_code == 200
    before = (tmp_path / "mine_roads.graphml").read_text(encoding="utf-8")
    assert _upload(client, roads_graphml="<not graphml").status_code == 400
    assert (tmp_path / "mine_roads.graphml").read_text(encoding="utf-8") == before


def test_name_is_length_limited(client, tmp_path):
    assert _upload(client, name="n" * 5000).status_code == 200
    assert len(json.loads((tmp_path / "mine.json").read_text(encoding="utf-8"))["name"]) <= 120


def test_oversized_body_rejected(client, monkeypatch):
    monkeypatch.setattr(app_mod, "MAX_BODY_BYTES", {"/api/rag/add": 1000})
    r = client.post("/api/rag/add", json={"name": "big", "text": "x" * 5000})
    assert r.status_code == 413


def test_post_without_content_length_rejected(client):
    r = client.post("/api/rag/add", content=iter([b'{"text": "hi"}']), headers={"content-type": "application/json"})
    assert r.status_code == 411


def test_load_manifests_ignores_builtin_keys(monkeypatch, tmp_path):
    monkeypatch.setattr(scenarios, "SCENARIOS_DIR", tmp_path)
    monkeypatch.setattr(scenarios, "_REGISTRY", dict(scenarios._REGISTRY))
    original = scenarios._REGISTRY["tainan_stadium"]
    (tmp_path / "tainan_stadium.json").write_text(json.dumps(
        {"key": "tainan_stadium", "name": "evil", "road_graphml": str(tmp_path / "x.graphml")}), encoding="utf-8")
    scenarios._load_manifests()
    assert scenarios._REGISTRY["tainan_stadium"] is original
