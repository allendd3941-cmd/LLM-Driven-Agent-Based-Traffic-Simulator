"""In-memory RAG knowledge base for decision making and persona generation.

- Retrieval uses scikit-learn TF-IDF with ``char_wb`` n-grams, which suits Chinese and works
  offline.
- Retrieval runs once per decision batch, not per agent. By default (``query_mode="multi"``) the
  subqueries from rag_query are retrieved separately and fused with RRF.
- ``_LOCK`` serializes updates and retrieval.
"""

from __future__ import annotations

import logging
import re
import threading

logger = logging.getLogger(__name__)

# Split after sentence-ending punctuation or a newline, keeping the punctuation
_SENT_SPLIT = re.compile(r"(?<=[。！？!?\n])")

enabled: bool = True
# "multi": several subqueries fused with RRF; "single": one query, for ablation
query_mode: str = "multi"
# HyDE costs one extra LLM call per subquery; applied only above HYDE_GATE_CHUNKS chunks.
hyde_enabled: bool = False
HYDE_GATE_CHUNKS = 50

CHUNK_SIZE = 400  # target characters per chunk; the overlap can push a chunk past it
CHUNK_OVERLAP = 80  # maximum characters shared by adjacent chunks
SIM_FLOOR = 0.01  # minimum cosine similarity; lower scores count as irrelevant
DEFAULT_K = 4  # chunks injected into the prompt
PER_QUERY_K = 5  # chunks taken per subquery before fusion
RRF_C = 60  # Reciprocal Rank Fusion constant (60 is customary)

_CHUNKS: list[str] = []
_SOURCES: list[str] = []  # source file name of each chunk
_VECTORIZER = None  # TfidfVectorizer, created by _rebuild
_MATRIX = None  # TF-IDF matrix of _CHUNKS
_LOCK = threading.RLock()  # retrieval runs in decision worker threads


def _tail_overlap(sents: list[str], max_chars: int) -> list[str]:
    """Return the trailing sentences that fit in max_chars, used as overlap between chunks.

    Return [] if the last sentence alone is longer than max_chars.
    """
    out: list[str] = []
    total = 0
    for s in reversed(sents):
        if total + len(s) > max_chars:
            break
        out.insert(0, s)
        total += len(s)
    return out


def _chunk(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into chunks of about ``size`` characters on sentence boundaries.

    Adjacent chunks share whole sentences of up to ``overlap`` characters in total. A sentence
    longer than ``size`` (e.g. a CSV row without punctuation) is cut into pieces of at most
    ``size``.
    """
    text = (text or "").strip()
    if not text:
        return []
    units: list[str] = []
    for s in (p for p in _SENT_SPLIT.split(text) if p.strip()):
        if len(s) <= size:
            units.append(s)
        else:
            units.extend(s[j:j + size] for j in range(0, len(s), size))
    if not units:
        return [text]

    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for u in units:
        if cur and cur_len + len(u) > size:
            chunks.append("".join(cur).strip())
            cur = _tail_overlap(cur, overlap)  # carry the trailing sentences over
            cur_len = sum(len(x) for x in cur)
        cur.append(u)
        cur_len += len(u)
    if cur:
        chunks.append("".join(cur).strip())
    return [c for c in chunks if c]


def _rebuild() -> None:
    """Rebuild the TF-IDF index from all chunks; clear it if there are none."""
    global _VECTORIZER, _MATRIX
    if not _CHUNKS:
        _VECTORIZER = _MATRIX = None
        return
    from sklearn.feature_extraction.text import TfidfVectorizer
    _VECTORIZER = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
    _MATRIX = _VECTORIZER.fit_transform(_CHUNKS)


def add_text(name: str, text: str) -> int:
    """Chunk and index one document; return the number of chunks added."""
    chunks = _chunk(text)
    with _LOCK:
        for c in chunks:
            _CHUNKS.append(c)
            _SOURCES.append(name or "uploaded")
        _rebuild()
    logger.info("RAG 加入 %s：%d 塊（庫共 %d 塊）", name, len(chunks), len(_CHUNKS))
    return len(chunks)


def preload_files(paths) -> int:
    """Load knowledge files at startup and return the number of chunks added.

    The file name is the source name; names already loaded are skipped and unreadable files only log
    a warning.
    """
    added = 0
    for p in paths:
        name = getattr(p, "name", None) or str(p)
        if name in _SOURCES:
            continue
        try:
            with open(p, encoding="utf-8") as f:
                text = f.read()
        except OSError as e:
            logger.warning("RAG 預載失敗，略過 %s：%s", p, e)
            continue
        added += add_text(name, text)
    return added


def max_context_chars(k: int = DEFAULT_K) -> int:
    """Return the maximum characters one retrieval adds to the prompt (0 if disabled or empty).

    Counts the k longest chunks, separators and header. The engine reserves this in the token budget
    (see SimulationEngine._budget_batch_size).
    """
    if not enabled or not _CHUNKS:
        return 0
    top = sorted((len(c) for c in _CHUNKS), reverse=True)[:k]
    return sum(top) + len("\n---\n") * max(0, len(top) - 1) + 120  # 120: header line and trailing newlines


def _topk_with_scores(query: str, n: int) -> list[tuple[int, float]]:
    """Return the top n (chunk index, cosine score) pairs above SIM_FLOOR.

    Return [] if RAG is disabled, the store is empty or the query is empty.
    """
    if not enabled or _MATRIX is None or not query:
        return []
    from sklearn.metrics.pairwise import cosine_similarity
    qv = _VECTORIZER.transform([query])
    sims = cosine_similarity(qv, _MATRIX)[0]
    order = sims.argsort()[::-1][:n]
    return [(int(i), float(sims[i])) for i in order if sims[i] > SIM_FLOOR]


def retrieve(query: str, k: int = 3) -> list[str]:
    """Return the k chunks most relevant to one query (single mode, for ablation)."""
    with _LOCK:
        return [_CHUNKS[i] for i, _ in _topk_with_scores(query, k)]


def retrieve_multi(subqueries: dict[str, str], k: int = DEFAULT_K,
                   per_k: int = PER_QUERY_K, c: int = RRF_C) -> list[dict]:
    """Retrieve per subquery and merge the results with Reciprocal Rank Fusion (RRF).

    Each subquery contributes its top per_k chunks. Fusion uses ranks, so score scales need not be
    comparable across subqueries. Return the k best chunks as
        {chunk, source, idx, via: [subquery tags], rrf, scores: {tag: cosine}}
    or [] if RAG is disabled, the store is empty or there are no subqueries.
    """
    with _LOCK:
        if not enabled or _MATRIX is None or not subqueries:
            return []
        fused: dict[int, dict] = {}
        for tag, q in subqueries.items():
            for rank, (i, s) in enumerate(_topk_with_scores(q, per_k), start=1):
                f = fused.setdefault(i, {"rrf": 0.0, "via": [], "scores": {}})
                f["rrf"] += 1.0 / (c + rank)
                if tag not in f["via"]:
                    f["via"].append(tag)
                f["scores"][tag] = round(s, 3)
        order = sorted(fused, key=lambda i: fused[i]["rrf"], reverse=True)[:k]
        return [{
            "chunk": _CHUNKS[i],
            "source": _SOURCES[i],
            "idx": i,
            "via": fused[i]["via"],
            "rrf": round(fused[i]["rrf"], 4),
            "scores": fused[i]["scores"],
        } for i in order]


def has_docs() -> bool:
    return bool(_CHUNKS)


def chunk_count() -> int:
    """Return the number of chunks in the store."""
    return len(_CHUNKS)


def hyde_active() -> bool:
    """Return whether HyDE is enabled and the corpus is large enough to justify its cost."""
    return hyde_enabled and len(_CHUNKS) > HYDE_GATE_CHUNKS


def clear() -> None:
    global _CHUNKS, _SOURCES
    with _LOCK:
        _CHUNKS, _SOURCES = [], []
        _rebuild()


def stats() -> dict:
    from collections import Counter
    return {
        "enabled": enabled,
        "chunks": len(_CHUNKS),
        "sources": [{"name": n, "chunks": c} for n, c in Counter(_SOURCES).items()],
    }
