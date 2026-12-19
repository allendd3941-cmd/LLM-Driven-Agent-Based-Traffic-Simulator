"""WebSocket 會話：按「宣告散場開始」= 宣告散場並開始跑。

bug：declare_egress 只做標記、不會開始跑 → 暫停/待命時按了沒反應（徽章卻顯示「執行中」）；
已跑完（Simulation complete）再按則一步都跑不了。另外宣告是在收訊迴圈裡等引擎鎖 →
在途那步（城市尺度數分鐘）算完前，之後的暫停/點車都卡住、暫停會多跑一步。

用 test_ws_session_lifecycle 的假引擎/假 WebSocket 直接驅動 SimulationSession.handle()。
"""

from __future__ import annotations

import asyncio
import threading

from llm_abm_simulator.web.websocket import SimulationSession
from test_ws_session_lifecycle import (  # noqa: F401  tracker 是 fixture
    _DISCONNECT, _MAX_STEPS, FakeWebSocket, _finish, _has, _start_session, _wait_until, tracker,
)


def _count(statuses: list[str], needle: str) -> int:
    return sum(1 for s in statuses if needle.lower() in s.lower())


def _after(statuses: list[str], first: str, then: str) -> bool:
    """statuses 中在第一個含 first 的訊息之後，是否出現含 then 的訊息。"""
    low = [s.lower() for s in statuses]
    idx = next((i for i, s in enumerate(low) if first.lower() in s), None)
    return idx is not None and any(then.lower() in s for s in low[idx + 1:])


def test_declare_while_idle_starts_the_run(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        tracker.gate.set()
        ws.control("declare_egress")
        assert await _wait_until(lambda: _has(ws.statuses(), "Simulation complete"), timeout=3.0), ws.statuses()
        st = ws.statuses()
        assert _after(st, "Egress declared", "Simulation started"), st
        assert session.engine.egress_declared
        assert session.engine.scheduler.cycle == session.engine.scheduler.max_steps
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1, f"engine calls overlapped: {tracker.events}"

    asyncio.run(main())


def test_declare_after_complete_extends_and_runs(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        tracker.gate.set()
        ws.control("start")
        assert await _wait_until(lambda: _has(ws.statuses(), "Simulation complete"), timeout=3.0)
        assert session.engine.scheduler.cycle == _MAX_STEPS
        ws.control("declare_egress")
        assert await _wait_until(lambda: _count(ws.statuses(), "Simulation complete") == 2, timeout=3.0), \
            ws.statuses()
        assert session.engine.scheduler.cycle == _MAX_STEPS + session.engine.egress_extend_steps
        assert not _has(ws.statuses(), "Reached max steps")
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1, f"engine calls overlapped: {tracker.events}"

    asyncio.run(main())


def test_declare_during_inflight_step_does_not_block_pause(tracker):
    """在途那步還在算時按散場、再按暫停：暫停要立刻被處理，且只跑完在途那一步就停（不多跑、不自動開始）。"""
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ws.control("declare_egress")
        ws.control("pause")
        assert await _wait_until(lambda: _has(ws.statuses(), "Pause requested"), timeout=1.0), \
            f"pause was blocked behind declare_egress: {ws.statuses()}"
        assert tracker.active_steps == 1
        tracker.gate.set()
        assert await _wait_until(lambda: _has(ws.statuses(), "Simulation paused"), timeout=3.0), ws.statuses()
        await asyncio.sleep(0.3)   # 給錯誤實作時間自動開跑
        assert session.engine.egress_declared, "宣告仍要套用"
        assert session.engine.scheduler.cycle == 1, "暫停後多跑了步"
        assert not session.engine.running
        assert not _after(ws.statuses(), "Simulation paused", "Simulation started")
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1, f"engine calls overlapped: {tracker.events}"

    asyncio.run(main())


def test_pause_then_declare_while_step_finishes_starts_egress(tracker):
    """先按暫停（在途那步還在算）再按散場：散場是之後的指令 → 那步算完後要開始跑散場。"""
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ws.control("pause")
        assert await _wait_until(lambda: _has(ws.statuses(), "Pause requested"), timeout=1.0)
        ws.control("declare_egress")
        await asyncio.sleep(0.05)
        tracker.gate.set()
        assert await _wait_until(lambda: _has(ws.statuses(), "Simulation complete"), timeout=3.0), ws.statuses()
        assert _after(ws.statuses(), "Egress declared", "Simulation started"), ws.statuses()
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1, f"engine calls overlapped: {tracker.events}"

    asyncio.run(main())


def test_reset_after_declare_does_not_autostart_new_run(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ws.control("declare_egress")
        ws.control("reset")
        await asyncio.sleep(0.05)
        tracker.gate.set()
        assert await _wait_until(lambda: _has(ws.statuses(), "Simulation reset"), timeout=3.0), ws.statuses()
        await asyncio.sleep(0.3)
        assert session.engine.scheduler.cycle == 0, "重設後不可自動開跑"
        assert not session.engine.running
        assert not _after(ws.statuses(), "Simulation reset", "Simulation started"), ws.statuses()
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1, f"engine calls overlapped: {tracker.events}"

    asyncio.run(main())


def test_declare_during_final_step_extends_without_completing_early(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        session.engine.scheduler.max_steps = 1
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ws.control("declare_egress")
        await asyncio.sleep(0.05)
        tracker.gate.set()
        assert await _wait_until(lambda: _has(ws.statuses(), "Simulation complete"), timeout=3.0), ws.statuses()
        await asyncio.sleep(0.2)
        assert session.engine.scheduler.cycle == 1 + session.engine.egress_extend_steps
        assert _count(ws.statuses(), "Simulation complete") == 1, ws.statuses()
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1, f"engine calls overlapped: {tracker.events}"

    asyncio.run(main())


def test_declare_with_no_arrivals_is_ignored(tracker):
    """還沒有車抵達球場：不宣告、不開跑（例：重設/重新初始化期間按下，排隊到新引擎才處理 →
    舊版會在新一輪第 0 步就宣告散場，車一抵達球場就掉頭）。回一張快照讓前端按鈕回到停用。"""
    async def main():
        ws, session, task = await _start_session(tracker)
        tracker.gate.set()
        session.engine.has_arrivals = False
        n_states = sum(1 for m in ws.sent if m.get("type") == "state_update")
        ws.control("declare_egress")
        assert await _wait_until(
            lambda: sum(1 for m in ws.sent if m.get("type") == "state_update") > n_states, timeout=2.0)
        await asyncio.sleep(0.3)
        assert not session.engine.egress_declared
        assert not _has(ws.statuses(), "Egress declared")
        assert not _has(ws.statuses(), "Simulation started")
        assert session.engine.scheduler.cycle == 0
        exc = await _finish(ws, task, tracker)
        assert exc is None

    asyncio.run(main())


def test_disconnect_while_declare_runs_in_thread_never_overlaps(tracker):
    """宣告正在執行緒裡跑時斷線：不可放掉引擎鎖讓排隊的 run loop 開始下一步（兩個執行緒碰同一個 World），
    也不可在斷線後再多跑一步。"""
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        block = threading.Event()
        session.engine.declare_block = block
        ws.control("declare_egress")
        await asyncio.sleep(0.05)
        tracker.gate.set()   # 在途那步算完 → 宣告拿到鎖、卡在執行緒裡；run loop 排在後面
        assert await _wait_until(lambda: any(e[:2] == ("enter", "declare_egress") for e in tracker.events))
        assert session.engine.scheduler.cycle == 1
        ws.inbox.put_nowait(_DISCONNECT)
        await asyncio.sleep(0.3)
        assert tracker.max_active == 1, f"engine calls overlapped: {tracker.events}"
        block.set()
        await asyncio.wait_for(task, 3.0)
        assert tracker.max_active == 1, f"engine calls overlapped: {tracker.events}"
        names = [e[1] for e in tracker.events if e[0] == "enter"]
        assert "step" not in names[names.index("declare_egress"):], f"斷線後又多跑了一步: {names}"
        assert session.engine is None

    asyncio.run(main())


def test_takeover_while_declare_runs_in_thread_never_overlaps(tracker):
    """閒置時按散場、宣告正在執行緒裡跑時新分頁接手：新連線的初始化要等舊的宣告做完。"""
    async def main():
        ws, session, task = await _start_session(tracker)
        block = threading.Event()
        session.engine.declare_block = block
        session.engine.has_arrivals = True
        ws.control("declare_egress")
        assert await _wait_until(lambda: any(e[:2] == ("enter", "declare_egress") for e in tracker.events))
        ws2 = FakeWebSocket()
        session2 = SimulationSession(ws2)
        task2 = asyncio.create_task(session2.handle())
        await asyncio.sleep(0.3)
        assert tracker.max_active == 1, f"engine calls overlapped: {tracker.events}"
        block.set()
        assert await _wait_until(lambda: "Initialization complete; ready to run." in ws2.statuses(), timeout=3.0)
        assert tracker.max_active == 1, f"engine calls overlapped: {tracker.events}"
        await asyncio.wait_for(task, 3.0)
        ws2.inbox.put_nowait(_DISCONNECT)
        await asyncio.wait_for(task2, 3.0)

    asyncio.run(main())


def test_declare_while_running_keeps_single_run_loop(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        loop_task = session._run_task
        ws.control("declare_egress")
        await asyncio.sleep(0.05)
        tracker.gate.set()
        assert await _wait_until(lambda: _has(ws.statuses(), "Simulation complete"), timeout=3.0), ws.statuses()
        assert session._run_task is loop_task, "宣告時已在跑 → 不可另開 run loop"
        assert _count(ws.statuses(), "Simulation started") == 1
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1, f"engine calls overlapped: {tracker.events}"

    asyncio.run(main())


def test_declare_error_is_reported_and_does_not_start(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        tracker.gate.set()
        session.engine.fail["declare_egress"] = RuntimeError("boom")
        ws.control("declare_egress")
        assert await _wait_until(lambda: _has(ws.statuses(), "Error: declare_egress failed: boom"), timeout=2.0)
        await asyncio.sleep(0.2)
        assert not _has(ws.statuses(), "Simulation started")
        assert not task.done()
        exc = await _finish(ws, task, tracker)
        assert exc is None

    asyncio.run(main())
