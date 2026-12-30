"""Decision source that calls the LLM pipeline in-process.

Builds the init_agents / step_update payloads, calls ``llm_server`` directly and parses the result
with ``response_parser``. Calls are synchronous; the web layer runs them in a worker thread so the
event loop is not blocked. When the pipeline is unavailable or the response cannot be parsed,
methods return an empty dict and set ``last_call_ok=False`` so the engine can fall back to the
rule-based core.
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
    """Decision source backed by the in-process llm_server pipeline."""

    name = "llm"

    def __init__(self, cfg: SimulationConfig) -> None:
        self.cfg = cfg
        self.available_towns: list[str] = []
        self.last_call_ok: bool = False

    def initialize_agents(
        self, agents: list[VehicleAgent], available_towns: list[str]
    ) -> dict[str, InitAssignment]:
        self.available_towns = available_towns
        payload = self._build_init_payload(agents, available_towns)
        body, _ = self._call_inproc(payload)  # provenance is not needed at init
        if body is None:
            self.last_call_ok = False
            return {}

        rows = rp.parse_rows(body, available_towns, self.cfg.default_origin_town)
        self.last_call_ok = bool(rows)
        return self._rows_to_init(rows, agents)

    def decide_step(
        self, agents: list[VehicleAgent], environment: dict[str, Any], cycle: int
    ) -> dict[str, StepDecision]:
        """Return the decisions without the RAG provenance (see decide_step_traced)."""
        return self.decide_step_traced(agents, environment, cycle)[0]

    def decide_step_traced(
        self, agents: list[VehicleAgent], environment: dict[str, Any], cycle: int
    ) -> tuple[dict[str, StepDecision], list[dict]]:
        """Return the decisions and the RAG provenance of this batch.

        Thread safety: provenance travels with the return value because concurrent batches would
        overwrite each other on an instance attribute.
        """
        payload = self._build_step_payload(agents, environment, cycle)
        body, provenance = self._call_inproc(payload, agents)
        if body is None:
            self.last_call_ok = False
            return {}, []

        rows = rp.parse_rows(body, self.available_towns, self.cfg.default_origin_town)
        self.last_call_ok = bool(rows)
        return self._rows_to_step(rows, agents), provenance

    # Payload construction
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
        """Map LLM response rows to agents; each agent takes at most one row, never overwritten.

        Matching order:
        1. exact agent_id;
        2. profile_name, giving the row to the first unmatched agent of that name (agents sharing a
           name take rows in batch order);
        3. only when the row count equals the batch size, rows that match no agent in the batch are
           given in order to the unmatched agents (e.g. the model rewrote names in Simplified
           Chinese).
        Duplicate rows for an already matched agent are dropped. Agents left unmatched get no
        decision and keep their current mode.
        """
        ordered = [a.agent_id for a in agents]
        ids = set(ordered)
        by_name: dict[str, list[str]] = {}
        for a in agents:
            if a.profile_name:
                by_name.setdefault(a.profile_name.strip(), []).append(a.agent_id)
        picked: dict[str, dict[str, Any]] = {}  # agent_id -> row, in matching order
        leftover: list[dict[str, Any]] = []
        for row in rows:
            name = row["profile_name"].strip()
            aid = row["agent_id"] if row["agent_id"] in ids and row["agent_id"] not in picked else None
            if aid is None:
                aid = next((x for x in by_name.get(name, []) if x not in picked), None)
            if aid is not None:
                picked[aid] = row
            elif row["agent_id"] not in ids and name not in by_name:
                leftover.append(row)  # matches no agent in the batch: candidate for in-order assignment
            # Otherwise the row repeats a matched agent: drop it, do not give it to a skipped agent.
        free = [x for x in ordered if x not in picked]
        if leftover and len(rows) == len(agents) and len(leftover) == len(free):
            picked.update(zip(free, leftover))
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

    # Transport: in-process call of the llm_server pipeline
    def _call_inproc(self, payload: dict[str, Any],
                     agents: list[VehicleAgent] | None = None) -> tuple[Any | None, list[dict]]:
        """Run the llm_server pipeline (persona pool -> perception -> decision_making).

        With ``agents`` (a step batch), only the personas of those agents are sent, aligned with the
        payload; without it (init), the first nb_agents personas of the pool are used. Return ``(raw
        LLM text, RAG provenance)``, or ``(None, [])`` on failure so the caller can fall back.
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
            if agents is not None:
                agent_profile = profile_pool.personas_json(agents)
            else:
                agent_profile = profile_pool.ensure_and_slice(self.cfg.nb_agents, config.PROFILE_CONFIG.pool_size)

            perception = run_perception(payload)  # deterministic template: no LLM call, no file output
            return run_decision_making(agent_profile, perception, output=True)
        except Exception as e:  # noqa: BLE001  the pipeline can raise anything; always degrade
            logger.warning("in-process LLM pipeline 執行失敗：%s", e)
            return None, []
