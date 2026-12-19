"""profile_pool.py — agent persona「原型池」：生成一次、穩定快取、抽樣重用。

- persona 是人物原型，存成穩定的正規化 JSON 池檔（output/agent_profile_output_1.txt）。
- ``pool_size`` 與車數分離：車數超過池大小時，呼叫端以 ``pool[i % len]`` 循環重用。
- 分批生成（單次輸出會截斷）：每批數量依輸出預算推算、各帶不同 seed，沿用
  ``[scaling].concurrency`` 並行；只在首次建池。前端「重新生成人物」刪池檔後重建。
- 池檔與生成輸出都用 ``llm_server.json_utils`` 強韌解析；生成失敗回空池，由上層 fallback 到規則式。
"""

from __future__ import annotations

import json
import logging

from .. import config

logger = logging.getLogger(__name__)

POOL_FILENAME = "agent_profile_output_1.txt"

# 記憶體快取：避免每個決策批次都重讀池檔。save_pool 更新、clear_pool 清空。
_POOL_CACHE: list[dict] | None = None


def _pool_path():
    return config.OUTPUT_DIR / POOL_FILENAME


def _is_persona(o: object) -> bool:
    return isinstance(o, dict) and "identity" in o


def load_pool() -> list[dict]:
    """讀正規化 persona 池（robust 解析）。檔案不存在/無法解析回 []。

    首次讀檔後快取在記憶體（`personas_json` 每決策批次都呼叫）。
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
    _POOL_CACHE = list(pool)   # 同步快取，避免下次又重讀檔


# 一個 persona JSON 約略字元數（identity 7 短欄 + traits 4 短句 + 標點）；用來依輸出預算推每批數量。
_PERSONA_CHARS_EST = 320


def _gen_batch_size() -> int:
    """每批生成幾個 persona —— **依輸出預算自動推算**（不寫死）。

    瓶頸是輸出長度：可用輸出 token ≈ effective_max_model_len − prompt_overhead；
    每 persona ≈ _PERSONA_CHARS_EST / chars_per_token 個 token。取 0.6 安全係數、clamp 到 [5, 40]。
    """
    b = config.LLM_BUDGET
    out_budget = max(1, config.effective_max_model_len() - b.prompt_overhead_tokens)
    per = max(1.0, _PERSONA_CHARS_EST / b.chars_per_token)
    return max(5, min(int(out_budget * 0.6 / per), 40))


def _generate(count: int) -> list[dict]:
    """分批呼叫 LLM 生成共 count 個 persona，robust 解析後合併（失敗回 []）。

    每批 ≤ ``_gen_batch_size()`` 個、各帶不同 seed（42+批次序號 → 多樣又可重現），
    沿用 ``[scaling].concurrency`` 並行；結果**依批次序號順序合併**（與並行與否無關，池可重現）。
    """
    if count <= 0:
        return []
    try:
        from llm_server import json_utils
        from llm_server.agent_profile import build_profile_rag_context, run_agent_profile
    except ImportError as e:
        logger.warning("無法匯入 agent_profile 生成器：%s", e)
        return []

    # RAG：整次生成只檢索一次（查詢固定、與批次無關）→ 所有批共用這份參考知識；無庫/未啟用 → 空字串（降級）。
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
        except Exception as e:  # noqa: BLE001  生成可能因 vLLM 不可用等失敗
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
    """確保原型池有 ~``pool_size`` 個 persona（**上限／cap**），回傳池 list（生成失敗回 []）。

    - force=True 或池為空 → 分批生成 pool_size 個成新池。
    - 池不足 pool_size → 補生差額並追加。否則直接重用。
    ``n_needed`` 不影響池大小（只為簽章相容）；車數超過池大小時由呼叫端循環重用。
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
    """確保池足夠並回傳「前 n_needed 個 persona」的 JSON 字串（餵 decision prompt 用）。"""
    pool = ensure_pool(n_needed, pool_size, force)
    if not pool:
        return json.dumps({"agents": []}, ensure_ascii=False)  # 生成失敗 → 空，上層 fallback
    chosen = pool[:n_needed] if n_needed <= len(pool) else [pool[i % len(pool)] for i in range(n_needed)]
    return json.dumps({"agents": chosen}, ensure_ascii=False)


def assign_to_agents(agents, pool_size: int,
                     available_towns: list[str] | None = None,
                     default_origin: str = "") -> bool:
    """init 用：依序把 persona 指派給 agent（agent i ← pool[i]），設 profile_name + vehicle_type + 出生點。

    確定性指派，不呼叫 LLM 做決策。出生點取 persona 的 ``identity.residential_location``
    （正規化成 available_towns 內的行政區；對不到保留既有 origin_town，其次 default_origin）。
    注意：[demand].enabled（預設）時，引擎之後會以重力模型覆寫 origin_town；persona 出生地
    只在需求模型停用或無人口資料時生效。
    回傳是否成功；池不可用（如 vLLM 未啟動）回 False，由上層 fallback 到規則式。
    """
    pool = ensure_pool(len(agents), pool_size)
    if not pool:
        return False
    from . import response_parser
    towns = list(available_towns or [])
    for i, a in enumerate(agents):
        a.persona_index = i % len(pool)   # 記住自己的 persona（池內有同名，之後不可依名字找）
        ident = pool[a.persona_index].get("identity") or {}
        name = str(ident.get("name") or "").strip()
        a.profile_name = name or a.agent_id
        vt = str(ident.get("vehicle_ownership", ""))
        if vt.strip():
            # 正規化為 car/motorcycle（接受英文或中文 機車/汽車）。
            a.vehicle_type = response_parser.normalize_vehicle_type(vt, default=a.vehicle_type)
        # 由 persona 的 residential_location 指定出生點（之後可能被重力需求模型覆寫）。
        res = ident.get("residential_location")
        if towns and res is not None and str(res).strip():
            a.origin_town = response_parser.normalize_town_name(
                res, towns, a.origin_town or default_origin)
    return True


def personas_json(agents) -> str:
    """為「這批」agent 組 decision prompt 用的 agent_profile JSON。

    優先用 agent 自己的 ``persona_index``（init 指派時記下；池內有同名 persona，依名字會拿到別人的），
    且該 persona 名字須與 agent 一致（池被換掉時不錯配）；否則退回依 profile_name 對應，缺則按序。
    讓每批決策只送該批 agent 的 persona（與其 agents_status 對齊），不送整池、不漏不錯配。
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
    """刪掉池檔（前端「重新生成人物」用：刪檔 + 重新初始化即會重生）。"""
    global _POOL_CACHE
    _POOL_CACHE = None   # 清快取，下次 load_pool 會重讀/觸發重生
    path = _pool_path()
    try:
        path.unlink(missing_ok=True)
    except OSError as e:
        logger.warning("刪除 persona 池失敗：%s", e)
