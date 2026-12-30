"""RAG retrieval: subqueries, multi-query RRF fusion, HyDE expansion and persona-generation context."""

from __future__ import annotations

import pytest

from llm_server import rag_query, rag_store
from llm_server.perception import global_situation_text

PERCEPTION = (
    "【全域路況】\n"
    "整體交通：壅塞；壅塞趨勢：惡化；目的地：安平區\n"
    "壅塞熱點：安南區（高／3條壅塞）；中西區（中／1條壅塞）\n"
    "\n"
    "【各車當前狀況】\n"
    "・陳大文：位於安南區/中華路，腳下壅塞、速度緩慢…\n"
)

PROFILE = (
    '{"agents":[{"identity":{"occupation":"大學生","vehicle_ownership":"機車"},'
    '"traits":{"habits":["習慣提早到球場"],"economic_preferences_and_tradeoffs":["偏好省錢停車"]}},'
    '{"identity":{"occupation":"上班族","vehicle_ownership":"機車"},'
    '"traits":{"decision_making_tendencies":["常依現場人潮調整"]}}]}'
)


@pytest.fixture(autouse=True)
def _clean_store():
    """Reset the module-level knowledge base around each test."""
    rag_store.clear()
    rag_store.enabled = True
    rag_store.query_mode = "multi"
    rag_store.hyde_enabled = False
    rag_store.HYDE_GATE_CHUNKS = 50
    yield
    rag_store.clear()
    rag_store.hyde_enabled = False
    rag_store.HYDE_GATE_CHUNKS = 50


def test_global_situation_text_excludes_per_agent():
    gs = global_situation_text(PERCEPTION)
    assert "全域路況" in gs
    assert "各車當前狀況" not in gs
    assert "陳大文" not in gs


def test_global_situation_text_fallback():
    # Without section markers the whole text is returned.
    assert global_situation_text("隨便一段文字") == "隨便一段文字"
    assert global_situation_text("") == ""


def test_q_persona_aggregates():
    s = rag_query.q_persona(PROFILE)
    assert "大學生" in s and "上班族" in s
    assert "機車" in s


def test_q_persona_malformed_degrades_to_empty():
    assert rag_query.q_persona("這不是合法 json {{{") == ""
    assert rag_query.q_persona("") == ""
    assert rag_query.q_persona('{"agents":[]}') == ""


def test_build_subqueries_keys():
    subs = rag_query.build_subqueries(PERCEPTION, PROFILE)
    assert set(subs) == {"路況", "任務", "人格"}
    # Without personas the persona subquery is omitted.
    subs2 = rag_query.build_subqueries(PERCEPTION, "")
    assert "人格" not in subs2 and "任務" in subs2


def test_retrieve_multi_empty_store():
    subs = rag_query.build_subqueries(PERCEPTION, PROFILE)
    assert rag_store.retrieve_multi(subs) == []


def test_retrieve_multi_returns_provenance():
    rag_store.add_text("通勤調查.csv", "台南大學生與上班族多以機車通勤，偏好省錢停車與依現場人潮調整路線。")
    subs = rag_query.build_subqueries(PERCEPTION, PROFILE)
    hits = rag_store.retrieve_multi(subs)
    assert hits
    h = hits[0]
    assert set(h) >= {"chunk", "source", "idx", "via", "rrf", "scores"}
    assert h["source"] == "通勤調查.csv"
    assert isinstance(h["via"], list) and h["via"]


def test_rrf_boosts_multi_query_hit():
    # docA matches two subqueries (task and persona), docB only one.
    rag_store.add_text("docA", "壅塞時選擇交通方式與車種，大學生機車通勤偏好省錢避開壅塞改道")
    rag_store.add_text("docB", "大學生機車通勤")
    subs = rag_query.build_subqueries(PERCEPTION, PROFILE)
    hits = rag_store.retrieve_multi(subs)
    assert hits
    top = hits[0]
    assert len(top["via"]) >= 1
    rrfs = [h["rrf"] for h in hits]
    assert rrfs == sorted(rrfs, reverse=True)


def test_disabled_returns_empty():
    rag_store.add_text("docA", "壅塞改道分流")
    rag_store.enabled = False
    subs = rag_query.build_subqueries(PERCEPTION, PROFILE)
    assert rag_store.retrieve_multi(subs) == []
    assert rag_store.retrieve("壅塞") == []


def test_dedupe_provenance_merges_batches():
    """Duplicates by (source, idx) keep the highest rrf, and the result is sorted by rrf."""
    from llm_abm_simulator.simulation.engine import _dedupe_provenance
    prov = [
        {"source": "a.txt", "idx": 2, "rrf": 0.01, "via": ["路況"]},
        {"source": "a.txt", "idx": 2, "rrf": 0.03, "via": ["路況", "人格"]},  # same chunk, higher score
        {"source": "b.csv", "idx": 5, "rrf": 0.02, "via": ["人格"]},
    ]
    d = _dedupe_provenance(prov)
    assert len(d) == 2
    assert d[0]["rrf"] == 0.03 and d[0]["via"] == ["路況", "人格"]
    assert _dedupe_provenance([]) == []
    assert _dedupe_provenance([prov[0]] * 10, cap=3)


def test_hyde_gate():
    """HyDE is active only when enabled and the corpus has more chunks than the gate."""
    assert rag_store.hyde_active() is False  # off by default
    rag_store.hyde_enabled = True
    rag_store.HYDE_GATE_CHUNKS = 3
    rag_store.add_text("small", "壅塞分流。")  # one chunk, below the gate
    assert rag_store.hyde_active() is False
    # Long enough to be split into more chunks than the gate of 3.
    rag_store.add_text("big", "".join(f"管制計畫第{i}條：散場時相關幹道實施單向分流與替代道路引導。" for i in range(120)))
    assert rag_store.chunk_count() > 3
    assert rag_store.hyde_active() is True


def test_hyde_expand_degrades_on_failure():
    """A failed or empty generation, or an empty query, returns the original query unchanged."""
    def boom(prompt, **kw):
        raise RuntimeError("LLM down")

    assert rag_query.hyde_expand("整體壅塞", boom) == "整體壅塞"  # exception
    assert rag_query.hyde_expand("整體壅塞", lambda p, **k: "") == "整體壅塞"  # empty output
    assert rag_query.hyde_expand("整體壅塞", lambda p, **k: "   ") == "整體壅塞"  # whitespace only
    assert rag_query.hyde_expand("", lambda p, **k: "x") == ""  # empty query


def test_hyde_expand_concatenates_and_keeps_query():
    """As in Query2Doc, the repeated query is concatenated with the pseudo-document, not replaced by it."""
    q, doc = "整體壅塞", "散場應啟動替代道路分流。"
    out = rag_query.hyde_expand(q, lambda p, **k: doc)
    assert doc in out
    assert q in out
    assert out.count(q) == rag_query.HYDE_QUERY_REPEAT  # repetition balances query and document weight
    assert out != doc


def test_hyde_concat_retrieval_keeps_query_and_adds_expansion():
    """Concatenation keeps the query signal and adds the expansion.

    Chunk A has only query terms and chunk B only pseudo-document terms; only the concatenation finds both.
    """
    A, B = "整體壅塞情勢嚴重", "替代道路分流引導"
    rag_store.add_text("A", A)
    rag_store.add_text("B", B)
    q, doc = "整體壅塞", "散場替代道路分流"
    query_only = set(rag_store.retrieve(q, k=5))
    pseudo_only = set(rag_store.retrieve(doc, k=5))
    concat = set(rag_store.retrieve(rag_query.hyde_expand(q, lambda p, **k: doc), k=5))
    assert A in query_only and B not in query_only
    assert B in pseudo_only and A not in pseudo_only
    assert A in concat and B in concat


# Persona generation shares the rag_store but uses its own queries.

def test_build_profile_subqueries_keys():
    subs = rag_query.build_profile_subqueries()
    assert set(subs) == {"人口社經", "運具行為", "活動情境"}
    assert all(isinstance(v, str) and v for v in subs.values())


def test_profile_rag_context_disabled_degrades():
    """Without a usable knowledge base the context is empty and no LLM call is made."""
    from llm_server import agent_profile
    rag_store.enabled = False
    ctx, prov = agent_profile.build_profile_rag_context()
    assert ctx == "" and prov == []
    # Enabled but empty.
    rag_store.enabled = True
    ctx2, prov2 = agent_profile.build_profile_rag_context()
    assert ctx2 == "" and prov2 == []


def test_profile_rag_context_injects_and_prompt_contains():
    """Retrieved chunks appear in the context and in the user prompt."""
    from llm_server import agent_profile
    rag_store.add_text("人口調查.csv", "台南市居民汽機車持有率高，通勤多以機車為主；族群以大學生與上班族居多。")
    ctx, prov = agent_profile.build_profile_rag_context()
    assert prov
    assert "Reference population/behavior knowledge" in ctx and "持有率" in ctx
    p = agent_profile.build_user_prompt(10, ctx)
    assert "Reference population/behavior knowledge" in p and "Generate 10" in p
    # Without a context the prompt has no RAG header.
    assert "Reference population/behavior knowledge" not in agent_profile.build_user_prompt(10)
