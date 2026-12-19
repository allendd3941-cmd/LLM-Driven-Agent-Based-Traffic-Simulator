"""rag_store.py — decision-making 的 RAG 知識庫（使用者上傳檔案 → 決策時檢索注入）。

- 檢索用 scikit-learn TF-IDF（``char_wb`` n-gram，對中文友善），離線可跑。
- 每批決策檢索一次（不做 per-agent 檢索）：預設 ``query_mode="multi"`` 以三條子查詢
  （路況/任務/人格，見 rag_query）各自檢索、RRF 融合後注入 decision prompt。
- 知識庫存記憶體，可上傳純文字/markdown/csv、清空、開關；增刪與檢索以 ``_LOCK`` 互斥。
"""

from __future__ import annotations

import logging
import re
import threading

logger = logging.getLogger(__name__)

# 句界：在句末標點/換行之後切，保留標點
_SENT_SPLIT = re.compile(r"(?<=[。！？!?\n])")

enabled: bool = True
# "multi"＝多重查詢（路況/任務/人格）+ RRF 融合；"single"＝單一 query（ablation 對照）
query_mode: str = "multi"
# HyDE 查詢擴充（預設關閉；每子查詢多一次 LLM 生成）：僅在語料塊數 > HYDE_GATE_CHUNKS 時生效
hyde_enabled: bool = False
HYDE_GATE_CHUNKS = 50

CHUNK_SIZE = 400                 # 每塊最多字元數
CHUNK_OVERLAP = 80               # 相鄰塊重疊字元數
SIM_FLOOR = 0.01                 # cosine 相似度下限（低於此視為不相關，不取）
DEFAULT_K = 4                    # 最終注入塊數（多重查詢融合後）
PER_QUERY_K = 5                  # 每條子查詢各取前幾塊
RRF_C = 60                       # Reciprocal Rank Fusion 常數（慣用 60）

_CHUNKS: list[str] = []          # 文字塊
_SOURCES: list[str] = []         # 各塊來源檔名
_VECTORIZER = None               # 延遲建立的 TfidfVectorizer
_MATRIX = None                   # fit_transform 結果
_LOCK = threading.RLock()        # 增刪與檢索互斥（檢索在 decision worker thread）


def _tail_overlap(sents: list[str], max_chars: int) -> list[str]:
    """取 sents 尾端、累計字元數 ≤ max_chars 的句子（用於塊間語意重疊）。

    最後一句本身就超過 max_chars → 回 []（寧可不重疊，也不讓塊超量）。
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
    """句感知切塊：先斷句，再貪婪打包到 ~size 字，塊間以整句重疊（≤overlap 字）。

    無標點的超長句（如 CSV 整列）硬切成 ≤size 的片段。
    """
    text = (text or "").strip()
    if not text:
        return []
    # 斷句；過長的單句硬切成 ≤size 的單位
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
        if cur and cur_len + len(u) > size:        # 放不下 → 先收一塊
            chunks.append("".join(cur).strip())
            cur = _tail_overlap(cur, overlap)       # 帶尾端整句到下一塊
            cur_len = sum(len(x) for x in cur)
        cur.append(u)
        cur_len += len(u)
    if cur:
        chunks.append("".join(cur).strip())
    return [c for c in chunks if c]


def _rebuild() -> None:
    """重建 TF-IDF 索引（每次增刪後）。無文件則清空。"""
    global _VECTORIZER, _MATRIX
    if not _CHUNKS:
        _VECTORIZER = _MATRIX = None
        return
    from sklearn.feature_extraction.text import TfidfVectorizer
    _VECTORIZER = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
    _MATRIX = _VECTORIZER.fit_transform(_CHUNKS)


def add_text(name: str, text: str) -> int:
    """加入一份文件（切塊後索引）。回傳新增的塊數。"""
    chunks = _chunk(text)
    with _LOCK:
        for c in chunks:
            _CHUNKS.append(c)
            _SOURCES.append(name or "uploaded")
        _rebuild()
    logger.info("RAG 加入 %s：%d 塊（庫共 %d 塊）", name, len(chunks), len(_CHUNKS))
    return len(chunks)


def preload_files(paths) -> int:
    """啟動時預載知識檔（以檔名當來源名；同名已載入則跳過，讀不到只記警告）。回傳新增的塊數。"""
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
    """單次檢索注入 prompt 的字元數上限（最長 k 塊＋分隔線＋標題列）；未啟用或空庫回 0。

    給引擎的批量 token 預算預留（見 SimulationEngine._budget_batch_size）。
    """
    if not enabled or not _CHUNKS:
        return 0
    top = sorted((len(c) for c in _CHUNKS), reverse=True)[:k]
    return sum(top) + len("\n---\n") * max(0, len(top) - 1) + 120   # 120：標題列 "[Reference …]\n" 與結尾換行


def _topk_with_scores(query: str, n: int) -> list[tuple[int, float]]:
    """單一 query 檢索：回傳前 n 個 (塊索引, cosine 分數)，過濾 < SIM_FLOOR；無庫/未啟用/空 query 回 []。"""
    if not enabled or _MATRIX is None or not query:
        return []
    from sklearn.metrics.pairwise import cosine_similarity
    qv = _VECTORIZER.transform([query])
    sims = cosine_similarity(qv, _MATRIX)[0]
    order = sims.argsort()[::-1][:n]
    return [(int(i), float(sims[i])) for i in order if sims[i] > SIM_FLOOR]


def retrieve(query: str, k: int = 3) -> list[str]:
    """回傳與 query 最相關的前 k 個文字塊（single 查詢；ablation 對照用）。"""
    with _LOCK:
        return [_CHUNKS[i] for i, _ in _topk_with_scores(query, k)]


def retrieve_multi(subqueries: dict[str, str], k: int = DEFAULT_K,
                   per_k: int = PER_QUERY_K, c: int = RRF_C) -> list[dict]:
    """多重查詢 + Reciprocal Rank Fusion（RRF）。

    每條子查詢各取 per_k 塊，依名次用 RRF 融合（不受跨查詢分數尺度影響），取融合分數最高的前 k 塊。

    回傳結構化 hit（含 provenance）：
        {chunk, source, idx, via:[子查詢標籤], rrf, scores:{標籤: cos}}
    無庫/未啟用/無子查詢回 []。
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
    """目前知識庫的塊數（HyDE size gate 用）。"""
    return len(_CHUNKS)


def hyde_active() -> bool:
    """是否實際啟用 HyDE：開關開 且 語料夠大（短語料不划算）。"""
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
