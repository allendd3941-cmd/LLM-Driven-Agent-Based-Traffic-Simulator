"""Demo 操作流程：執行中重設/切場景/重生人物、執行中問答 → 前端狀態與控制指令不得卡住。

沿用 lifecycle 測試的假引擎與假 WebSocket（step 卡在 gate 上），不需網路/路網/UXsim。
"""

from __future__ import annotations

import asyncio
import sys
import types

import pytest

from llm_abm_simulator import scenarios
from llm_abm_simulator.decisions import profile_pool

from test_ws_session_lifecycle import (  # noqa: F401  tracker 是 fixture
    _DISCONNECT, _finish, _has, _start_session, _wait_until, tracker,
)

_REINIT = "Re-initializing the simulation…"


@pytest.fixture
def stub_chat(monkeypatch):
    """問答的 LLM 呼叫換成假的（不連網）；回傳收到的 (ctx, question) 紀錄。"""
    calls: list[tuple[str, str]] = []

    def run_sim_chat(ctx, question):
        calls.append((ctx, question))
        return f"answer: {question}"

    monkeypatch.setitem(sys.modules, "llm_server.sim_chat", types.SimpleNamespace(run_sim_chat=run_sim_chat))
    return calls


# ----------------------------------------------------------------------
# 執行中按重設 / 切場景 / 重生人物：在途那步算完後不得回「Simulation paused」（前端會 endBusy、
# 重設鈕恢復可按），且要在最後一個 state_update 之後、init 之前回「重新初始化中」讓前端保持忙碌。
# ----------------------------------------------------------------------
@pytest.mark.parametrize("action", ["reset", "set_scenario", "regenerate_profiles"])
def test_reinit_during_run_keeps_frontend_busy_until_init(tracker, monkeypatch, action):
    monkeypatch.setattr(profile_pool, "clear_pool", lambda: None)   # 不刪真的 persona 池檔
    value = scenarios.active().key if action == "set_scenario" else None
    done_status = {"reset": "Simulation reset", "set_scenario": "Switched scenario",
                   "regenerate_profiles": "Persona pool cleared"}[action]

    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        n0 = len(ws.sent)
        ws.control(action, value)
        await asyncio.sleep(0.1)
        tracker.gate.set()
        assert await _wait_until(lambda: _has(ws.statuses(), done_status), timeout=3.0), ws.statuses()
        after = ws.sent[n0:]
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1, tracker.events
        return after

    after = asyncio.run(main())
    kinds = [m["message"] if m.get("type") == "status" else m.get("type") for m in after]
    assert "Simulation paused" not in kinds, kinds
    assert _REINIT in kinds, kinds
    last_state = max(i for i, k in enumerate(kinds) if k == "state_update")
    assert last_state < kinds.index(_REINIT) < kinds.index("init"), kinds


def test_pause_still_reports_paused(tracker):
    """一般暫停（不是重設）照舊回「Simulation paused」。"""
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ws.control("pause")
        tracker.gate.set()
        assert await _wait_until(lambda: _has(ws.statuses(), "Simulation paused"), timeout=2.0), ws.statuses()
        ws.control("reset")   # 停住後再重設：不受上一次靜默停止影響
        assert await _wait_until(lambda: _has(ws.statuses(), "Simulation reset"), timeout=2.0), ws.statuses()
        ws.control("start")
        ws.control("pause")
        assert await _wait_until(lambda: ws.statuses().count("Simulation paused") == 2, timeout=2.0), ws.statuses()
        exc = await _finish(ws, task, tracker)
        assert exc is None

    asyncio.run(main())


# ----------------------------------------------------------------------
# 執行中問答：問題要等在途那步算完才能讀狀態，但不得卡住收訊迴圈 → 之後的暫停立即處理、不多跑一步
# ----------------------------------------------------------------------
def test_pause_after_ask_mid_step_is_handled_immediately(tracker, stub_chat):
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ws.control("ask", "how is traffic?")
        ws.control("pause")
        ok = await _wait_until(lambda: _has(ws.statuses(), "Pause requested"), timeout=1.0)
        note = f"statuses={ws.statuses()}"
        tracker.gate.set()
        assert await _wait_until(lambda: _has(ws.statuses(), "Simulation paused"), timeout=3.0), ws.statuses()
        assert await _wait_until(lambda: any(m.get("type") == "chat" for m in ws.sent), timeout=2.0), ws.sent
        cycle = session.engine.scheduler.cycle
        chats = [m["text"] for m in ws.sent if m.get("type") == "chat"]
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1, tracker.events
        assert ok, "pause was not processed while the ask waited for the in-flight step: " + note
        assert cycle == 1, "pause pressed during step 1 but the run went on to another step"
        assert chats == ["answer: how is traffic?"]
        assert stub_chat == [("ctx", "how is traffic?")]

    asyncio.run(main())


def test_ask_when_idle_still_answers(tracker, stub_chat):
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("ask", "q1")
        assert await _wait_until(lambda: any(m.get("type") == "chat" for m in ws.sent), timeout=2.0), ws.sent
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert [m["text"] for m in ws.sent if m.get("type") == "chat"] == ["answer: q1"]

    asyncio.run(main())


def test_ask_error_reports_status_and_keeps_session(tracker, stub_chat):
    async def main():
        ws, session, task = await _start_session(tracker)
        session.engine.fail["chat_context"] = RuntimeError("ctx boom")
        ws.control("ask", "q")
        ws.control("set_speed", 2)
        assert await _wait_until(lambda: _has(ws.statuses(), "Error: ask failed: ctx boom"), timeout=2.0), ws.statuses()
        assert await _wait_until(lambda: _has(ws.statuses(), "Speed set to 2.0"), timeout=2.0), ws.statuses()
        assert not task.done()
        exc = await _finish(ws, task, tracker)
        assert exc is None

    asyncio.run(main())


def test_disconnect_with_pending_ask_releases_engine_cleanly(tracker, stub_chat):
    """問題還在等在途那步時斷線：收尾不得讓問答在引擎釋放後讀狀態，也不留未完成的 task。"""
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ws.control("ask", "late question")
        await asyncio.sleep(0.05)
        ws.inbox.put_nowait(_DISCONNECT)
        await asyncio.sleep(0.05)
        tracker.gate.set()
        await asyncio.wait_for(task, 3.0)
        assert task.exception() is None
        assert session.engine is None and session._done.is_set()
        assert not _has(ws.statuses(), "Error: ask failed"), ws.statuses()
        assert tracker.max_active == 1, tracker.events
        pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        assert not pending, pending

    asyncio.run(main())
