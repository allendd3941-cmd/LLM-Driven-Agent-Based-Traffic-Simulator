"""Persona pool: generated once, cached on disk, and reused across agents.

- The pool is stored as normalized JSON in output/agent_profile_output_1.txt.
- ``pool_size`` is independent of the vehicle count; with more vehicles than personas, callers cycle
  through the pool (``pool[i % len]``).
- Generation is batched because one long response would be truncated. Batch size follows the output
  token budget, each batch has its own seed, and batches run with ``[scaling].concurrency``.
- If generation fails the pool is empty and the caller falls back to the rule-based core.
"""

from __future__ import annotations

import json
import logging

from .. import config

logger = logging.getLogger(__name__)

POOL_FILENAME = "agent_profile_output_1.txt"

# In-memory cache so that decision batches do not reread the pool file. Updated by save_pool, reset
# by clear_pool.
_POOL_CACHE: list[dict] | None = None


def _pool_path():
    return config.OUTPUT_DIR / POOL_FILENAME


def _is_persona(o: object) -> bool:
    return isinstance(o, dict) and "identity" in o


def load_pool() -> list[dict]:
    """Return the persona pool, or [] if the file is missing or unparsable.

    Cached in memory after the first read because `personas_json` calls this for every batch.
    """
    global _POOL_CACHE
    if _POOL_CACHE is not None:
        return _POOL_CACHE
    from llm_server import json_utils

    path = _pool_path()
    if not path.exists():
        _POOL_CACHE = []
        return _POOL_CACHE
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        logger.warning("讀取 persona 池失敗：%s", e)
        return []
    _POOL_CACHE = [o for o in json_utils.salvage_objects(text) if _is_persona(o)]
    return _POOL_CACHE


def save_pool(pool: list[dict]) -> None:
    global _POOL_CACHE
    path = _pool_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"agents": pool}, ensure_ascii=False, indent=2), encoding="utf-8")
    _POOL_CACHE = list(pool)


# Approximate characters per persona JSON (7 short identity fields, 4 short trait sentences,
# punctuation); used to derive the batch size from the output budget.
_PERSONA_CHARS_EST = 320


def _gen_batch_size() -> int:
    """Return the number of personas per batch, derived from the output token budget.

    Output length is the bottleneck: available output tokens = effective_max_model_len -
    prompt_overhead, and one persona takes about _PERSONA_CHARS_EST / chars_per_token tokens.
    Applies a 0.6 safety factor and clamps to [5, 40].
    """
    b = config.LLM_BUDGET
    out_budget = max(1, config.effective_max_model_len() - b.prompt_overhead_tokens)
    per = max(1.0, _PERSONA_CHARS_EST / b.chars_per_token)
    return max(5, min(int(out_budget * 0.6 / per), 40))


def _generate(count: int) -> list[dict]:
    """Generate ``count`` personas in batches and return them merged ([] on failure).

    Batch i uses seed 42 + i, which gives varied but reproducible personas. Batches run with
    ``[scaling].concurrency`` and are merged in batch order, so concurrency does not affect the
    pool.
    """
    if count <= 0:
        return []
    try:
        from llm_server import json_utils
        from llm_server.agent_profile import build_profile_rag_context, run_agent_profile
    except ImportError as e:
        logger.warning("無法匯入 agent_profile 生成器：%s", e)
        return []

    # The RAG query is the same for every batch: retrieve once and share the context.
    rag_ctx, rag_prov = build_profile_rag_context()
    if rag_prov:
        srcs = sorted({str(h.get("source", "?")) for h in rag_prov})
        logger.info("persona 生成 RAG：檢索到 %d 段參考知識（來源：%s）", len(rag_prov), "、".join(srcs))

    bsize = _gen_batch_size()
    sizes: list[int] = []
    remaining = count
    while remaining > 0:
        take = min(bsize, remaining)
        sizes.append(take)
        remaining -= take

    def gen_one(idx: int, size: int) -> list[dict]:
        try:
            raw = run_agent_profile(output=False, agent_count=size, seed=42 + idx, rag_ctx=rag_ctx)
        except Exception as e:  # noqa: BLE001  e.g. vLLM unavailable
            logger.warning("persona 批次 %d 生成失敗：%s", idx, e)
            return []
        return [o for o in json_utils.salvage_objects(raw) if _is_persona(o)]

    concurrency = max(1, config.SCALING_CONFIG.concurrency)
    results: list[list[dict]] = [[] for _ in sizes]
    if concurrency > 1 and len(sizes) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(concurrency, len(sizes))) as ex:
            fut_to_idx = {ex.submit(gen_one, i, s): i for i, s in enumerate(sizes)}
            for fut, idx in fut_to_idx.items():
                try:
                    results[idx] = fut.result()
                except Exception as e:  # noqa: BLE001
                    logger.warning("persona 批次 %d 取結果失敗：%s", idx, e)
    else:
        for i, s in enumerate(sizes):
            results[i] = gen_one(i, s)

    pool = [p for batch in results for p in batch]
    logger.info("persona 原型生成：目標 %d、實得 %d（%d 批 ×≤%d，concurrency=%d）",
                count, len(pool), len(sizes), bsize, concurrency)
    return pool[:count]


def ensure_pool(n_needed: int, pool_size: int, force: bool = False) -> list[dict]:
    """Return the persona pool, generating personas up to ``pool_size`` as needed ([] on failure).

    - force=True or an empty pool: generate a new pool of pool_size.
    - Pool smaller than pool_size: generate the difference and append it.
    - Otherwise reuse the pool as is, even if it is larger than pool_size.
    ``n_needed`` is accepted but does not affect the pool size; callers cycle through the pool.
    """
    pool = [] if force else load_pool()
    target = max(1, pool_size)
    if not pool:
        pool = _generate(target)
        if pool:
            save_pool(pool)
    elif len(pool) < target:
        pool = pool + _generate(target - len(pool))
        if pool:
            save_pool(pool)
    return pool


def ensure_and_slice(n_needed: int, pool_size: int, force: bool = False) -> str:
    """Return n_needed personas in pool order as decision-prompt JSON, cycling if needed."""
    pool = ensure_pool(n_needed, pool_size, force)
    if not pool:
        return json.dumps({"agents": []}, ensure_ascii=False)  # generation failed: the caller falls back
    chosen = pool[:n_needed] if n_needed <= len(pool) else [pool[i % len(pool)] for i in range(n_needed)]
    return json.dumps({"agents": chosen}, ensure_ascii=False)


def assign_to_agents(agents, pool_size: int,
                     available_towns: list[str] | None = None,
                     default_origin: str = "") -> bool:
    """Assign personas to agents in pool order: profile_name, vehicle_type and origin district.

    Deterministic; the LLM is called only if the pool has to be generated. The origin comes from
    ``identity.residential_location``, normalized to a district in available_towns; if nothing
    matches, the agent keeps its origin_town, or gets default_origin when it has none. With
    [demand].enabled (default) the engine later overwrites origin_town from the gravity model, so
    the persona's district only takes effect when the demand model is off or population data is
    missing. Return False when the pool is unavailable (e.g. vLLM not running) so the caller can
    fall back.
    """
    pool = ensure_pool(len(agents), pool_size)
    if not pool:
        return False
    from . import response_parser
    towns = list(available_towns or [])
    for i, a in enumerate(agents):
        a.persona_index = i % len(pool)  # names repeat within the pool, so later lookups use this index
        ident = pool[a.persona_index].get("identity") or {}
        name = str(ident.get("name") or "").strip()
        a.profile_name = name or a.agent_id
        vt = str(ident.get("vehicle_ownership", ""))
        if vt.strip():
            a.vehicle_type = response_parser.normalize_vehicle_type(vt, default=a.vehicle_type)
        res = ident.get("residential_location")
        if towns and res is not None and str(res).strip():
            a.origin_town = response_parser.normalize_town_name(
                res, towns, a.origin_town or default_origin)
    return True


def personas_json(agents) -> str:
    """Return the agent_profile JSON for this batch of agents, aligned with their agents_status.

    Each agent's persona is looked up by ``persona_index``, because names repeat within the pool;
    the name must also match, in case the pool was replaced. Otherwise fall back to a lookup by
    profile_name, then to batch position.
    """
    pool = load_pool()
    by_name = {}
    for p in pool:
        nm = str((p.get("identity") or {}).get("name") or "").strip()
        if nm:
            by_name[nm] = p
    chosen = []
    for i, a in enumerate(agents):
        p = None
        idx = getattr(a, "persona_index", None)
        if idx is not None and 0 <= idx < len(pool):
            own = pool[idx]
            nm = str((own.get("identity") or {}).get("name") or "").strip()
            if (nm or a.agent_id) == a.profile_name:
                p = own
        if p is None:
            p = by_name.get(a.profile_name) or (pool[i % len(pool)] if pool else None)
        if p is not None:
            chosen.append(p)
    return json.dumps({"agents": chosen}, ensure_ascii=False)


def clear_pool() -> None:
    """Drop the pool file and cache so that the next initialization regenerates the personas."""
    global _POOL_CACHE
    _POOL_CACHE = None
    path = _pool_path()
    try:
        path.unlink(missing_ok=True)
    except OSError as e:
        logger.warning("刪除 persona 池失敗：%s", e)
