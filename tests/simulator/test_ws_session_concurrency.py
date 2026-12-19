"""對抗式審查：WebSocket 會話的並發 / 接手 / 斷線 / 取消路徑（沿用 lifecycle 測試的假引擎與假 WebSocket）。"""

from __future__ import annotations

import asyncio

import pytest

from llm_abm_simulator.web import websocket as wsmod
from llm_abm_simulator.web.websocket import SimulationSession

from test_ws_session_lifecycle import (  # noqa: F401  tracker 是 fixture
    _DISCONNECT, _MAX_STEPS, FakeEngine, FakeWebSocket, _finish, _has,
    _wait_until, tracker,
)


class CloseAwareWS(FakeWebSocket):
    """比照 Starlette：伺服器端 close 後 receive_json 立即 RuntimeError；卡在 receive 的會收到 disconnect。"""

    async def receive_json(self):
        if self.close_code is not None:
            raise RuntimeError('WebSocket is not connected. Need to call "accept" first.')
        return await super().receive_json()

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        await super().close(code, reason)
        self.inbox.put_nowait(_DISCONNECT)


async def _start_session(tracker):
    ws = CloseAwareWS()
    session = SimulationSession(ws)
    task = asyncio.create_task(session.handle())
    ok = await _wait_until(lambda: "Initialization complete; ready to run." in ws.statuses())
    assert ok, ws.statuses()
    return ws, session, task


def _view():
    return {"zoom": 14, "bounds": {"s": 1, "w": 2, "n": 3, "e": 4}}


# ----------------------------------------------------------------------
# R1 set_view 搶在 run loop 第一步之前拿到鎖 → 下一個 set_view 排在「整個 step」後面，收訊迴圈卡住
# ----------------------------------------------------------------------
def test_R1_set_view_burst_right_after_start_does_not_block_receive_loop(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        # 一次到齊（真實 uvicorn：已緩衝的 frame receive 時不讓出事件迴圈）
        ws.control("start")
        ws.control("set_view", _view())
        ws.control("set_view", _view())
        ws.control("set_speed", 2)
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ok = await _wait_until(lambda: _has(ws.statuses(), "Speed set to 2.0"), timeout=1.0)
        blocked_note = f"statuses={ws.statuses()} events={tracker.events}"
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1
        assert ok, "receive loop blocked behind an in-flight step by set_view: " + blocked_note

    asyncio.run(main())


# ----------------------------------------------------------------------
# R2 接手：舊連線 step 在途 → 新連線等它算完、關 4001、釋放後才初始化；不得重疊
# ----------------------------------------------------------------------
def test_R2_takeover_during_inflight_step(tracker):
    async def main():
        wsA, sA, tA = await _start_session(tracker)
        wsA.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        wsB = CloseAwareWS()
        sB = SimulationSession(wsB)
        tB = asyncio.create_task(sB.handle())
        await asyncio.sleep(0.2)
        assert sA._replaced
        assert not any(e[:2] == ("enter", "initialize") for e in tracker.events[2:]), tracker.events
        tracker.gate.set()
        assert await _wait_until(lambda: "Initialization complete; ready to run." in wsB.statuses(), 3.0), wsB.statuses()
        assert tA.done() and tA.exception() is None
        assert wsA.close_code == wsmod.TAKEOVER_CLOSE_CODE
        assert sA.engine is None
        assert tracker.max_active == 1, tracker.events
        assert wsmod._active_session is sB
        wsB.inbox.put_nowait(_DISCONNECT)
        await asyncio.wait_for(tB, 3.0)
        assert wsmod._active_session is None

    asyncio.run(main())


# ----------------------------------------------------------------------
# R3 接手時舊連線正卡在 _start_run（暫停→開始，等舊 loop）→ 不得在被接手後又開新 run loop
# ----------------------------------------------------------------------
def test_R3_takeover_while_old_session_waits_in_start_run(tracker):
    async def main():
        wsA, sA, tA = await _start_session(tracker)
        wsA.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        wsA.control("pause")
        wsA.control("start")
        assert await _wait_until(lambda: wsA.statuses().count("Waiting for the current step to finish…") >= 1)
        wsB = CloseAwareWS()
        sB = SimulationSession(wsB)
        tB = asyncio.create_task(sB.handle())
        await asyncio.sleep(0.1)
        tracker.gate.set()
        assert await _wait_until(lambda: "Initialization complete; ready to run." in wsB.statuses(), 3.0)
        steps = [e for e in tracker.events if e[:2] == ("enter", "step")]
        assert len(steps) == 1, f"old session started another run after takeover: {tracker.events}"
        assert tracker.max_active == 1
        assert tA.done()
        wsB.inbox.put_nowait(_DISCONNECT)
        await asyncio.wait_for(tB, 3.0)

    asyncio.run(main())


# ----------------------------------------------------------------------
# R4 接手時舊連線正在 reset（等在途 step）→ reset 的引擎呼叫與新連線 init 不得重疊
# ----------------------------------------------------------------------
def test_R4_takeover_while_old_session_resets(tracker):
    async def main():
        wsA, sA, tA = await _start_session(tracker)
        wsA.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        wsA.control("reset")
        wsA.control("declare_egress")
        await asyncio.sleep(0.05)
        wsB = CloseAwareWS()
        sB = SimulationSession(wsB)
        tB = asyncio.create_task(sB.handle())
        await asyncio.sleep(0.1)
        tracker.gate.set()
        assert await _wait_until(lambda: "Initialization complete; ready to run." in wsB.statuses(), 3.0)
        assert tracker.max_active == 1, tracker.events
        names = [e[1] for e in tracker.events if e[0] == "enter"]
        # 舊連線的 reset 在 B 的 init 之前做完
        last_init = len(names) - 1 - names[::-1].index("initialize")
        assert "reset" not in names[last_init:], names
        wsB.inbox.put_nowait(_DISCONNECT)
        await asyncio.wait_for(tB, 3.0)

    asyncio.run(main())


# ----------------------------------------------------------------------
# R5 三連線接手鏈：A 跑步中、B 等 A、C 接手 B → B 不初始化、只有 C 初始化；不重疊
# ----------------------------------------------------------------------
def test_R5_takeover_chain(tracker):
    async def main():
        wsA, sA, tA = await _start_session(tracker)
        wsA.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        wsB = CloseAwareWS()
        sB = SimulationSession(wsB)
        tB = asyncio.create_task(sB.handle())
        await asyncio.sleep(0.05)
        wsC = CloseAwareWS()
        sC = SimulationSession(wsC)
        tC = asyncio.create_task(sC.handle())
        await asyncio.sleep(0.05)
        tracker.gate.set()
        assert await _wait_until(lambda: "Initialization complete; ready to run." in wsC.statuses(), 3.0), wsC.statuses()
        assert tB.done() and tB.exception() is None
        assert "Initialization complete; ready to run." not in wsB.statuses()
        inits = [e for e in tracker.events if e[:2] == ("enter", "initialize")]
        assert len(inits) == 2, tracker.events   # A + C
        assert wsB.close_code == wsmod.TAKEOVER_CLOSE_CODE
        assert wsmod._active_session is sC
        assert tracker.max_active == 1
        wsC.inbox.put_nowait(_DISCONNECT)
        await asyncio.wait_for(tC, 3.0)

    asyncio.run(main())


# ----------------------------------------------------------------------
# R6 斷線時有指令卡在等鎖（宣告散場排在 step 後）→ 不重疊、最後仍釋放引擎
# ----------------------------------------------------------------------
def test_R6_disconnect_with_queued_engine_op(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ws.control("declare_egress")
        ws.inbox.put_nowait(_DISCONNECT)
        await asyncio.sleep(0.05)
        tracker.gate.set()
        await asyncio.wait_for(task, 3.0)
        assert session.engine is None and session._done.is_set()
        assert tracker.max_active == 1

    asyncio.run(main())


# ----------------------------------------------------------------------
# R7 最後一步跑完 → run loop finally 取鎖出分析；同時 start/step/analysis 進來 → 不 deadlock
# ----------------------------------------------------------------------
def test_R7_finish_with_concurrent_controls_no_deadlock(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        tracker.gate.set()
        ws.control("start")
        ws.control("analysis")
        ws.control("start")
        ws.control("step")
        ws.control("reset")
        ws.control("start")
        ws.control("set_speed", 4)
        assert await _wait_until(lambda: _has(ws.statuses(), "Speed set to 4.0"), timeout=3.0), ws.statuses()
        assert tracker.max_active == 1
        exc = await _finish(ws, task, tracker)
        assert exc is None

    asyncio.run(main())


# ----------------------------------------------------------------------
# R8 handle() 被 cancel（server 關閉）且 step 在途 → 不留孤兒：等 step 算完再釋放
# ----------------------------------------------------------------------
def test_R8_cancel_handle_mid_step(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        task.cancel()
        await asyncio.sleep(0.05)
        released_before_step_done = session.engine is None
        tracker.gate.set()
        try:
            await asyncio.wait_for(task, 3.0)
        except asyncio.CancelledError:
            pass
        assert not released_before_step_done
        assert session._done.is_set() and session.engine is None
        assert tracker.max_active == 1

    asyncio.run(main())


# ----------------------------------------------------------------------
# R9 run loop step 錯誤時新連線接手 → 舊連線收尾、新連線順利初始化
# ----------------------------------------------------------------------
def test_R9_takeover_when_step_fails(tracker):
    async def main():
        wsA, sA, tA = await _start_session(tracker)
        sA.engine.fail["step"] = RuntimeError("kaboom")
        wsA.control("start")
        assert await _wait_until(lambda: _has(wsA.statuses(), "kaboom"))
        wsB = CloseAwareWS()
        sB = SimulationSession(wsB)
        tB = asyncio.create_task(sB.handle())
        tracker.gate.set()
        assert await _wait_until(lambda: "Initialization complete; ready to run." in wsB.statuses(), 3.0)
        assert tA.done()
        wsB.inbox.put_nowait(_DISCONNECT)
        await asyncio.wait_for(tB, 3.0)

    asyncio.run(main())


# ----------------------------------------------------------------------
# R10 重設在等在途那步時被新連線接手 → 舊連線不再重新初始化
# ----------------------------------------------------------------------
def test_R10_reset_skipped_when_session_replaced_while_waiting_for_step(tracker):
    """重設在等在途那步時分頁被重新整理（新連線接手）→ 舊連線不可再做整城重新初始化（白等＋記憶體翻倍風險）。"""
    async def main():
        wsA, sA, tA = await _start_session(tracker)
        wsA.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        wsA.control("reset")
        await asyncio.sleep(0.05)
        wsB = CloseAwareWS()
        sB = SimulationSession(wsB)
        tB = asyncio.create_task(sB.handle())
        await asyncio.sleep(0.1)
        tracker.gate.set()
        assert await _wait_until(lambda: "Initialization complete; ready to run." in wsB.statuses(), 3.0)
        names = [e[1] for e in tracker.events if e[0] == "enter"]
        assert "reset" not in names, names
        assert tracker.max_active == 1, tracker.events
        await asyncio.wait_for(tA, 3.0)
        wsB.inbox.put_nowait(_DISCONNECT)
        await asyncio.wait_for(tB, 3.0)

    asyncio.run(main())


# ----------------------------------------------------------------------
# R11 舊連線半開（對端消失、TCP 未斷）→ 新連線接手不可被卡住
# ----------------------------------------------------------------------
class HalfOpenWS(CloseAwareWS):
    """對端已消失但 TCP 還沒斷（筆電掉 Wi-Fi；SSH 通道的伺服器端 sshd 還沒察覺、不再讀資料）：
    stalled 後 send / close 永遠卡住（送出緩衝區滿）、receive 永遠收不到東西。"""

    def __init__(self) -> None:
        super().__init__()
        self.stalled = False

    async def send_json(self, message: dict) -> None:
        if self.stalled:
            await asyncio.Event().wait()
        await super().send_json(message)

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        if self.stalled:
            await asyncio.Event().wait()
        await super().close(code, reason)


@pytest.mark.parametrize("running", [True, False], ids=["stuck-sending-step", "idle"])
def test_R11_takeover_not_blocked_by_half_open_previous_connection(tracker, monkeypatch, running):
    """舊連線卡在送資料（或關不掉）→ 新連線仍要在數秒內接手、初始化；舊引擎先釋放（記憶體只有一個引擎）。"""
    monkeypatch.setattr(wsmod, "_SEND_GRACE_S", 0.2, raising=False)

    async def main():
        wsA = HalfOpenWS()
        sA = SimulationSession(wsA)
        tA = asyncio.create_task(sA.handle())
        assert await _wait_until(lambda: "Initialization complete; ready to run." in wsA.statuses())
        if running:
            wsA.control("start")
            assert await _wait_until(lambda: tracker.active_steps == 1)
            wsA.stalled = True
            tracker.gate.set()   # 這步算完 → run loop 送 state_update 時卡住（還握著引擎鎖）
            assert await _wait_until(lambda: tracker.active_steps == 0)
        else:
            wsA.stalled = True
        await asyncio.sleep(0.05)
        wsB = CloseAwareWS()
        sB = SimulationSession(wsB)
        tB = asyncio.create_task(sB.handle())
        ok = await _wait_until(lambda: "Initialization complete; ready to run." in wsB.statuses(), 3.0)
        assert ok, f"new session blocked by half-open old one: {wsB.statuses()}"
        assert tA.done() and tA.exception() is None
        assert sA.engine is None
        assert tracker.max_active == 1, tracker.events
        wsB.inbox.put_nowait(_DISCONNECT)
        await asyncio.wait_for(tB, 3.0)

    asyncio.run(main())


def test_R11b_live_old_tab_still_told_it_was_replaced(tracker):
    """正常的舊分頁（連線健康、step 在途）被接手：仍收到「已在別處開啟」並以 4001 關閉。"""
    async def main():
        wsA, sA, tA = await _start_session(tracker)
        wsA.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        wsB = CloseAwareWS()
        sB = SimulationSession(wsB)
        tB = asyncio.create_task(sB.handle())
        await asyncio.sleep(0.1)
        tracker.gate.set()
        assert await _wait_until(lambda: "Initialization complete; ready to run." in wsB.statuses(), 3.0)
        assert _has(wsA.statuses(), "opened in another tab")
        assert wsA.close_code == wsmod.TAKEOVER_CLOSE_CODE
        wsB.inbox.put_nowait(_DISCONNECT)
        await asyncio.wait_for(tB, 3.0)

    asyncio.run(main())


class SwallowingCloseWS(CloseAwareWS):
    """比照 websockets legacy close()：等對端回 close frame 時吞掉 CancelledError、再等 close_timeout 才結束。"""

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        try:
            await asyncio.sleep(3)
        except asyncio.CancelledError:
            pass
        await asyncio.sleep(3)


def test_R11c_takeover_bounded_when_close_swallows_cancellation(tracker, monkeypatch):
    """舊連線的 close 不理會取消（真實 websockets 函式庫行為）→ 新連線仍在約 _SEND_GRACE_S 內接手。"""
    monkeypatch.setattr(wsmod, "_SEND_GRACE_S", 0.2)

    async def main():
        wsA = SwallowingCloseWS()
        sA = SimulationSession(wsA)
        tA = asyncio.create_task(sA.handle())
        assert await _wait_until(lambda: "Initialization complete; ready to run." in wsA.statuses())
        wsB = CloseAwareWS()
        sB = SimulationSession(wsB)
        tB = asyncio.create_task(sB.handle())
        ok = await _wait_until(lambda: "Initialization complete; ready to run." in wsB.statuses(), 2.0)
        assert ok, f"takeover waited on a close() that ignores cancellation: {wsB.statuses()}"
        assert sA.engine is None and tA.done()
        wsB.inbox.put_nowait(_DISCONNECT)
        await asyncio.wait_for(tB, 3.0)

    asyncio.run(main())
