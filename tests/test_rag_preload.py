"""RAG preload: [rag].preload, rag_store.preload_files, server startup and the batch token budget."""

from __future__ import annotations

import json
import logging

import pytest

from llm_abm_simulator import config
from llm_server import rag_query, rag_store

DEMO_DOC = "demo_knowledge_stadium_traffic_en.md"


@pytest.fixture(autouse=True)
def _clean_store():
    """Reset the module-level knowledge base and its switch around each test."""
    rag_store.clear()
    rag_store.enabled = True
    rag_store.query_mode = "multi"
    yield
    rag_store.clear()
    rag_store.enabled = True


def _names() -> list[str]:
    return [s["name"] for s in rag_store.stats()["sources"]]


# Configuration

def test_default_preload_points_to_shipped_demo_doc():
    paths = config.rag_preload_paths()
    assert [p.name for p in paths] == [DEMO_DOC]
    assert all(p.is_file() for p in paths)
    assert all(p.is_relative_to(config.PROJECT_ROOT) for p in paths)


def test_shipped_demo_doc_is_marked_fictional():
    text = config.rag_preload_paths()[0].read_text(encoding="utf-8")
    assert "Fictional" in text.splitlines()[0]
    assert "not official data" in text


def test_rag_config_empty_and_missing_section():
    assert config._build_rag_config({}).preload == ()
    assert config._build_rag_config({"rag": {"preload": []}}).preload == ()


def test_rag_section_is_not_reported_as_unknown(caplog):
    """[rag] is read by RagConfig, so SimulationConfig must not warn about it."""
    with caplog.at_level(logging.WARNING, logger="llm_abm_simulator.config"):
        config._build_simulation_config({"rag": {"preload": ["data/rag/x.md"]}})
    assert "[rag]" not in caplog.text


@pytest.mark.parametrize("raw", [
    {"rag": {"preload": "a.md"}},
    {"rag": {"preload": [1]}},
    {"rag": {"preload": [""]}},
])
def test_rag_config_rejects_bad_preload(raw):
    with pytest.raises(ValueError):
        config._build_rag_config(raw)


def test_preload_paths_resolve_relative_to_project_root(tmp_path):
    cfg = config.RagConfig(preload=("data/rag/x.md", str(tmp_path / "abs.md")))
    assert config.rag_preload_paths(cfg) == [config.PROJECT_ROOT / "data/rag/x.md", tmp_path / "abs.md"]


# preload_files

def test_preload_files_loads_with_basename(tmp_path):
    f = tmp_path / "guide.md"
    f.write_text("Detour when congestion is worsening.\n" * 3, encoding="utf-8")
    n = rag_store.preload_files([f])
    assert n > 0
    assert _names() == ["guide.md"]
    assert rag_store.chunk_count() == n


def test_preload_files_is_idempotent(tmp_path):
    f = tmp_path / "guide.md"
    f.write_text("Detour when congestion is worsening.", encoding="utf-8")
    n1 = rag_store.preload_files([f])
    assert rag_store.preload_files([f]) == 0
    assert rag_store.chunk_count() == n1


def test_preload_files_skips_missing_and_continues(tmp_path, caplog):
    ok = tmp_path / "ok.md"
    ok.write_text("Some knowledge.", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="llm_server.rag_store"):
        n = rag_store.preload_files([tmp_path / "missing.md", ok])
    assert n > 0
    assert _names() == ["ok.md"]
    assert "missing.md" in caplog.text


def test_shipped_demo_doc_retrieved_for_decisions():
    """The shipped document is found for realistic perception text and includes the rerouting passage."""
    rag_store.preload_files(config.rag_preload_paths())
    perception = (
        "【全域路況】\n"
        "整體交通：congested；壅塞趨勢：worsening；目的地：安定區\n"
        "壅塞熱點：安定區（congested／12條壅塞）\n\n"
        "【各車當前狀況】\n・A：位於 安定區／x\n"
    )
    hits = rag_store.retrieve_multi(rag_query.build_subqueries(perception, ""))
    assert hits
    assert all(h["source"] == DEMO_DOC for h in hits)
    assert any("avoid_congestion" in h["chunk"] for h in hits)


# Server startup

def _client(monkeypatch):
    import importlib

    from fastapi.testclient import TestClient
    # web.app resolves to the FastAPI object, so import the module by name.
    app_mod = importlib.import_module("llm_abm_simulator.web.app")
    # configure_logging disables propagation, which would break caplog in other tests.
    monkeypatch.setattr(app_mod, "configure_logging", lambda *a, **k: None)
    monkeypatch.delenv("ALLOWED_HOSTS", raising=False)
    return TestClient(app_mod.create_app(), base_url="http://localhost")


def test_server_startup_preloads_demo_doc(monkeypatch):
    with _client(monkeypatch) as c:
        s = c.get("/api/rag/status").json()
    assert [x["name"] for x in s["sources"]] == [DEMO_DOC]
    assert s["chunks"] > 0
    assert s["enabled"] is True


def test_server_startup_survives_missing_preload(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RAG_CONFIG", config.RagConfig(preload=(str(tmp_path / "nope.md"),)))
    with _client(monkeypatch) as c:
        assert c.get("/healthz").status_code == 200
        assert c.get("/api/rag/status").json()["chunks"] == 0


def test_server_startup_without_preload(monkeypatch):
    monkeypatch.setattr(config, "RAG_CONFIG", config.RagConfig())
    with _client(monkeypatch) as c:
        assert c.get("/api/rag/status").json()["chunks"] == 0


# The batch token budget reserves room for the RAG context.

class _FakeAgent:
    def build_api_payload(self):
        return {"x": "y" * 380}


def _fit(monkeypatch) -> int:
    from llm_abm_simulator.decisions import profile_pool
    from llm_abm_simulator.simulation.engine import SimulationEngine
    monkeypatch.setattr(profile_pool, "load_pool", lambda: [])
    return SimulationEngine._budget_batch_size(None, [_FakeAgent()] * 5, 10_000)


def test_rag_max_context_chars():
    assert rag_store.max_context_chars() == 0
    rag_store.add_text("k.md", "Detour when congestion is worsening. " * 200)
    k = rag_store.DEFAULT_K
    top = sorted((len(c) for c in rag_store._CHUNKS), reverse=True)[:k]
    assert rag_store.max_context_chars() >= sum(top) + len("\n---\n") * (k - 1)
    rag_store.enabled = False
    assert rag_store.max_context_chars() == 0


def test_batch_budget_reserves_rag_context(monkeypatch):
    b = config.LLM_BUDGET
    per = (320.0 + len(json.dumps(_FakeAgent().build_api_payload()))) / b.chars_per_token
    avail = config.effective_max_model_len() - b.reserve_output_tokens - b.prompt_overhead_tokens

    base = _fit(monkeypatch)
    assert base == int(avail // per)

    rag_store.add_text("k.md", "Detour when congestion is worsening. " * 200)
    with_rag = _fit(monkeypatch)
    assert with_rag == int((avail - rag_store.max_context_chars() / b.chars_per_token) // per)
    assert with_rag < base

    rag_store.enabled = False  # RAG off: nothing injected, nothing reserved
    assert _fit(monkeypatch) == base


def test_retrieval_safe_while_store_changes():
    """Uploading or clearing during a retrieval in a worker thread must not expose misaligned indexes."""
    import sys
    import threading
    doc = "賽後散場時南區道路壅塞，建議避開體育路。\n" * 40
    rag_store.clear()
    rag_store.add_text("a.md", doc)
    errors: list[BaseException] = []
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            try:
                rag_store.retrieve_multi({"s": "南區壅塞", "t": "散場 避開"})
            except BaseException as e:  # noqa: BLE001
                errors.append(e)
                return

    ts = [threading.Thread(target=reader) for _ in range(4)]
    old_switch = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # switch threads often to widen the race window
    for t in ts:
        t.start()
    try:
        for i in range(60):
            rag_store.clear()
            rag_store.add_text(f"d{i}.md", doc[: 200 + 37 * i])
    finally:
        stop.set()
        for t in ts:
            t.join()
        sys.setswitchinterval(old_switch)
        rag_store.clear()
    assert not errors, repr(errors[0])
