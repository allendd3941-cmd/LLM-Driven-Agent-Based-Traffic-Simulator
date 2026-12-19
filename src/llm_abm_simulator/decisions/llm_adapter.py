"""llm_adapter.py — 呼叫既有 LLM pipeline 的決策來源（in-process 直呼）。

組出 init_agents / step_update payload，直接在本進程呼叫 ``llm_server`` 的 pipeline 函式
（run_agent_profile / run_perception / run_decision_making），再用 ``response_parser`` 解析。

設計為同步（直呼）；web 層會以 executor 在背景執行緒呼叫，避免阻塞事件迴圈。
pipeline 不可用或解析不到時，回傳空 dict 並設 ``last_call_ok=False``，由引擎 fallback 到規則式。
"""

from __future__ import annotations

import logging
from typing import Any

from ..config import SimulationConfig
from ..domain.agent import VehicleAgent
from . import response_parser as rp
from .base import InitAssignment, StepDecision

logger = logging.getLogger(__name__)

_MODEL_NAME = "TrafficABM_Tainan_LLM"


class LLMDecisionPolicy:
    """在本進程直呼 llm_server pipeline 的決策來源。"""

    name = "llm"

    def __init__(self, cfg: SimulationConfig) -> None:
        self.cfg = cfg
        self.available_towns: list[str] = []
        self.last_call_ok: bool = False

    # ------------------------------------------------------------------
    def is_available(self) -> bool:
        """健康檢查：能否匯入 llm_server pipeline。"""
        import importlib.util
        try:
            return importlib.util.find_spec("llm_server") is not None
        except (ImportError, ValueError):
            return False

    # ------------------------------------------------------------------
    def initialize_agents(
        self, agents: list[VehicleAgent], available_towns: list[str]
    ) -> dict[str, InitAssignment]:
        self.available_towns = available_towns
        payload = self._build_init_payload(agents, available_towns)
        body, _ = self._call_inproc(payload)   # init 不需 provenance
        if body is None:
            self.last_call_ok = False
            return {}

        rows = rp.parse_rows(body, available_towns, self.cfg.default_origin_town)
        self.last_call_ok = bool(rows)
        return self._rows_to_init(rows, agents)

    def decide_step(
        self, agents: list[VehicleAgent], environment: dict[str, Any], cycle: int
    ) -> dict[str, StepDecision]:
        """DecisionPolicy 介面：只回決策。需要 provenance 用 decide_step_traced。"""
        return self.decide_step_traced(agents, environment, cycle)[0]

    def decide_step_traced(
        self, agents: list[VehicleAgent], environment: dict[str, Any], cycle: int
    ) -> tuple[dict[str, StepDecision], list[dict]]:
        """同 decide_step，但一併回傳本批 RAG provenance。

        **執行緒安全**：provenance 隨回傳值走（批次並行時不可用 self.xxx，會被互相蓋掉）。
        """
        payload = self._build_step_payload(agents, environment, cycle)
        body, provenance = self._call_inproc(payload, agents)
        if body is None:
            self.last_call_ok = False
            return {}, []

        rows = rp.parse_rows(body, self.available_towns, self.cfg.default_origin_town)
        self.last_call_ok = bool(rows)
        return self._rows_to_step(rows, agents), provenance

    # ------------------------------------------------------------------
    # payload 組裝
    # ------------------------------------------------------------------
    def _build_init_payload(self, agents: list[VehicleAgent], towns: list[str]) -> dict[str, Any]:
        return {
            "request_type": "init_agents",
            "model": _MODEL_NAME,
            "model_name": _MODEL_NAME,
            "cycle": 0,
            "vehicles": len(agents),
            "step_minutes": self.cfg.step_minutes,
            "max_steps": self.cfg.max_steps,
            "available_towns": towns,
            "requested_agents": [
                {
                    "agent_id": a.agent_id,
                    "fallback_origin_town": a.origin_town or self.cfg.default_origin_town,
                    "fixed_destination_town": a.destination_town,
                    "action_mode": a.build_action_mode_payload(),
                    "vehicle_type": a.vehicle_type,
                }
                for a in agents
            ],
        }

    def _build_step_payload(
        self, agents: list[VehicleAgent], environment: dict[str, Any], cycle: int
    ) -> dict[str, Any]:
        return {
            "request_type": "step_update",
            "model": _MODEL_NAME,
            "model_name": _MODEL_NAME,
            "cycle": cycle,
            "environment": environment,
            "agents_status": [a.build_api_payload() for a in agents],
        }

    # ------------------------------------------------------------------
    def _rows_to_init(
        self, rows: list[dict[str, Any]], agents: list[VehicleAgent]
    ) -> dict[str, InitAssignment]:
        by_id = {a.agent_id: a for a in agents}
        unassigned = [a.agent_id for a in agents]
        result: dict[str, InitAssignment] = {}
        for row in rows:
            aid = row["agent_id"] if row["agent_id"] in by_id else (unassigned.pop(0) if unassigned else None)
            if aid is None:
                continue
            if aid in unassigned:
                unassigned.remove(aid)
            result[aid] = InitAssignment(
                agent_id=aid,
                profile_name=row["profile_name"],
                origin_town=row["origin_town"],
                vehicle_type=row["vehicle_type"],
                action_mode=row["action_mode"],
            )
        return result

    def _rows_to_step(
        self, rows: list[dict[str, Any]], agents: list[VehicleAgent]
    ) -> dict[str, StepDecision]:
        """LLM 回應 row → agent。每台 agent 至多對到一列、已對到的**絕不覆寫**。

        1) agent_id 完全相符；2) 名字相符（profile_name）→ 給「同名且尚未對到」的
        第一台（同名 agent 依批內順序各取一列）；3) 最後手段：**列數＝批量**時，完全對不到批內任何
        agent 的列依序配給剩下未對到的 agent（例如模型把名字寫成簡體）；重複指向已對到 agent 的列丟棄。
        仍對不到的 agent 不給決策（維持現有 mode）。
        """
        ordered = [a.agent_id for a in agents]
        ids = set(ordered)
        by_name: dict[str, list[str]] = {}
        for a in agents:
            if a.profile_name:
                by_name.setdefault(a.profile_name.strip(), []).append(a.agent_id)
        picked: dict[str, dict[str, Any]] = {}   # agent_id → row（插入順序＝對到的順序）
        leftover: list[dict[str, Any]] = []
        for row in rows:
            name = row["profile_name"].strip()
            aid = row["agent_id"] if row["agent_id"] in ids and row["agent_id"] not in picked else None
            if aid is None:
                aid = next((x for x in by_name.get(name, []) if x not in picked), None)
            if aid is not None:
                picked[aid] = row
            elif row["agent_id"] not in ids and name not in by_name:
                leftover.append(row)   # 完全對不到批內任何 agent（如簡體名）→ 才可能依序對應
            # 其餘＝重複指向已對到的 agent（模型重複寫、漏寫別人）→ 丟棄，不可塞給被漏掉的 agent
        free = [x for x in ordered if x not in picked]
        if leftover and len(rows) == len(agents) and len(leftover) == len(free):
            picked.update(zip(free, leftover))   # 依序對應（只配給未對到的 agent）
        elif rows and (leftover or free):
            logger.info("LLM 回應對應：%d 列對不到 agent、%d 台無決策（維持現有 mode）", len(leftover), len(free))
        result: dict[str, StepDecision] = {}
        for aid, row in picked.items():
            result[aid] = StepDecision(
                agent_id=aid,
                action_mode=row["action_mode"],
                vehicle_type=row["vehicle_type"],
                reason=row.get("reason", ""),
            )
        return result

    # ------------------------------------------------------------------
    # 傳輸層：在本進程直呼 llm_server pipeline
    # ------------------------------------------------------------------
    def _call_inproc(self, payload: dict[str, Any],
                     agents: list[VehicleAgent] | None = None) -> tuple[Any | None, list[dict]]:
        """直接在本進程跑 llm_server pipeline（persona 池 → perception → decision_making）。

        ``agents`` 給定時（每步批次決策）→ 只送這批 agent 的 persona（與 payload 對齊）；
        未給定時（init 或整批）→ 切前 nb_agents 個。
        回傳 ``(LLM 原始文字, RAG provenance)``；失敗回 ``(None, [])`` 交由上層 fallback。
        """
        try:
            from llm_server.decision_making import run_decision_making
            from llm_server.perception import run_perception
        except ImportError as e:
            logger.warning("in-process LLM pipeline 匯入失敗（檢查 llm_server 是否可匯入）：%s", e)
            return None, []

        try:
            from .. import config
            from . import profile_pool
            # persona 池：穩定快取。批次決策只送該批 agent 的 persona；否則切前 n 個。
            if agents is not None:
                agent_profile = profile_pool.personas_json(agents)
            else:
                agent_profile = profile_pool.ensure_and_slice(self.cfg.nb_agents, config.PROFILE_CONFIG.pool_size)

            perception = run_perception(payload)  # 確定性模板（不呼叫 LLM、不落檔）
            return run_decision_making(agent_profile, perception, output=True)
        except Exception as e:  # noqa: BLE001  pipeline 內可能丟各種錯，一律降級
            logger.warning("in-process LLM pipeline 執行失敗：%s", e)
            return None, []
