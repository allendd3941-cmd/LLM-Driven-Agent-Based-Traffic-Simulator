"""WebSocket 會話生命週期測試：引擎存取序列化 + 控制指令錯誤隔離 + 初始化失敗處理。

bug（實際 demo 發生過）：暫停時 ``_stop_run_task`` cancel 掉 run loop，但執行緒裡的 ``engine.step``
停不了；再按開始 → 第二個 run loop 又呼叫 ``engine.step`` → 同一個 UXsim World 兩個 step 並發
→ uxsim Node.transfer ``IndexError: pop from an empty deque``。其他操作（reset / 宣告散場 / 套用設定 /
set_view 快照 …）也可能與執行緒中的 step 並發。另外任一控制指令丟例外（如 set_agents 'x'）會結束整個
連線 → 前端 2 秒後重連 → 全市重新初始化（數分鐘）；初始化失敗則前端每 2 秒無限重連。

此處用假引擎（step 卡在 threading.Event 上、記錄同時進入引擎的最大數量）+ 假 WebSocket
（asyncio.Queue 收訊、list 收集送出）直接驅動 ``SimulationSession.handle()``，不需網路/路網/UXsim。
"""

from __future__ import annotations

import asyncio
import json
import threading
import weakref

import pytest
from fastapi import WebSocketDisconnect

from llm_abm_simulator import config
from llm_abm_simulator.web import websocket as wsmod
from llm_abm_simulator.web.websocket import SimulationSession
from llm_server import model_registry

_MAX_STEPS = 3
_DISCONNECT = object()   # 放進收訊佇列 → receive_json 丟 WebSocketDisconnect（使用者關分頁）
_BAD_JSON = object()     # 放進收訊佇列 → receive_json 丟 JSONDecodeError（壞掉的文字 frame）


# ----------------------------------------------------------------------
# 假物件
# ----------------------------------------------------------------------
class _Tracker:
    """跨引擎共用的觀測器：記錄目前/最大同時進入引擎的呼叫數與事件順序。"""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.gate = threading.Event()        # step 卡在這裡，測試 set() 才放行
        self.active = 0
        self.max_active = 0
        self.active_steps = 0
        self.events: list[tuple] = []
        self.engines: list[weakref.ref] = []
        self.make_checks: list[dict] = []    # 每次重建引擎時：舊引擎是否已釋放

    def enter(self, name: str) -> None:
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            if name == "step":
                self.active_steps += 1
            self.events.append(("enter", name, self.active))

    def exit(self, name: str) -> None:
        with self.lock:
            self.active -= 1
            if name == "step":
                self.active_steps -= 1
            self.events.append(("exit", name, self.active))


class _Scheduler:
    def __init__(self) -> None:
        self.cycle = 0
        self.max_steps = _MAX_STEPS

    @property
    def finished(self) -> bool:
        return self.cycle >= self.max_steps

    @property
    def elapsed_minutes(self) -> int:
        return self.cycle * 15


class _State:
    def __init__(self, cycle: int) -> None:
        self.cycle = cycle

    def to_message(self) -> dict:
        return {"type": "state_update", "cycle": self.cycle}


class FakeEngine:
    """實作 SimulationSession 會用到的引擎介面；會改/讀世界狀態的方法都經 tracker 記錄重疊。"""

    def __init__(self, tracker: _Tracker, cfg) -> None:
        self.t = tracker
        self.cfg = cfg
        self.scheduler = _Scheduler()
        self.running = False
        self.is_initialized = False
        self._available_towns = ["A", "B"]
        self.fail: dict[str, Exception] = {}   # 方法名 → 要丟的例外（模擬引擎內部錯誤）
        self.egress_declared = False
        self.has_arrivals = True                # 已有車抵達球場（可宣告散場）；測試可改
        self.egress_extend_steps = 2            # 宣告散場時延長到「宣告步 + 此值」（模擬 World 預留的時間軸）
        self.declare_block: threading.Event | None = None   # 設了 → declare_egress 卡在執行緒裡直到 set()

    def _call(self, name: str):
        self.t.enter(name)
        try:
            if name in self.fail:
                raise self.fail[name]
        finally:
            if name != "step":
                self.t.exit(name)

    # --- 會碰世界狀態的方法 ---
    def initialize(self) -> None:
        self._call("initialize")
        self.is_initialized = True

    def step(self) -> _State:
        try:
            self._call("step")
            assert self.t.gate.wait(timeout=5.0), "測試沒有放行 step（gate 未 set）"
            self.scheduler.cycle += 1
            return _State(self.scheduler.cycle)
        finally:
            self.t.exit("step")

    def reset(self) -> None:
        self._call("reset")
        self.scheduler.cycle = 0
        self.scheduler.max_steps = _MAX_STEPS
        self.running = False
        self.egress_declared = False

    def declare_egress(self, require_arrivals: bool = False) -> str | None:
        if self.declare_block is None:
            self._call("declare_egress")
        else:   # 卡在執行緒裡（測試 set() 才放行），期間 tracker 記為進入引擎
            self.t.enter("declare_egress")
            try:
                assert self.declare_block.wait(timeout=5.0), "測試沒有放行 declare_egress"
            finally:
                self.t.exit("declare_egress")
        if self.egress_declared:
            return "Egress already declared; vehicles are leaving."
        if require_arrivals and not self.has_arrivals:
            return None
        self.egress_declared = True
        self.scheduler.max_steps = max(self.scheduler.max_steps,
                                       self.scheduler.cycle + self.egress_extend_steps)
        return "Egress declared"

    def egress_declarable(self) -> bool:
        return self.is_initialized and self.has_arrivals and not self.egress_declared

    def apply_intervention(self, action, town, count) -> str:
        self._call("apply_intervention")
        return "applied"

    def clear_interventions(self) -> str:
        self._call("clear_interventions")
        return "cleared"

    def build_analysis(self) -> dict:
        self._call("build_analysis")
        return {"ok": True}

    def snapshot_now(self) -> _State:
        self._call("snapshot_now")
        return _State(self.scheduler.cycle)

    def chat_context(self) -> str:
        self._call("chat_context")
        return "ctx"

    # --- 輕量讀取/設定 ---
    def pause(self) -> None:
        self.running = False

    def resume(self) -> None:
        self.running = True

    def init_payload(self) -> dict:
        return {"type": "init"}

    def set_view(self, zoom, bounds) -> None:
        self.view = (zoom, bounds)

    def set_detectors(self, specs) -> None:
        self.detectors = specs

    def get_agent_path(self, aid: str) -> dict:
        return {"agent_id": aid, "ingress": [], "egress": []}

    def snap_point(self, lat: float, lng: float) -> dict:
        return {"ok": False}


class FakeWebSocket:
    def __init__(self) -> None:
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.sent: list[dict] = []
        self.accepted = False
        self.close_code: int | None = None

    async def accept(self) -> None:
        self.accepted = True

    async def receive_json(self):
        item = await self.inbox.get()
        if item is _DISCONNECT:
            raise WebSocketDisconnect(1000)
        if item is _BAD_JSON:
            raise json.JSONDecodeError("Expecting value", "{bad", 0)
        return item

    async def send_json(self, message: dict) -> None:
        if self.close_code is not None:
            raise RuntimeError("Cannot call send once a close message has been sent.")
        self.sent.append(message)

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        self.close_code = code

    # --- 測試輔助 ---
    def control(self, action: str, value=None) -> None:
        self.inbox.put_nowait({"type": "control", "action": action, "value": value})

    def statuses(self) -> list[str]:
        return [m["message"] for m in self.sent if m.get("type") == "status"]


# ----------------------------------------------------------------------
# fixture / 輔助
# ----------------------------------------------------------------------
@pytest.fixture
def tracker(monkeypatch):
    t = _Tracker()

    def fake_make_engine(self):
        old = getattr(self, "engine", None)
        refs = [r for r in t.engines if r() is not None]
        t.make_checks.append({"session_engine_is_none": old is None,
                              "live_engines": len(refs),
                              "active": t.active})
        t.events.append(("make", t.active))
        eng = FakeEngine(t, self.cfg)
        eng.set_detectors(self._detector_specs)
        t.engines.append(weakref.ref(eng))
        return eng

    monkeypatch.setattr(SimulationSession, "_make_engine", fake_make_engine)
    monkeypatch.setattr(wsmod.gis_loader, "load_default_detectors", lambda: [])
    monkeypatch.setattr(wsmod, "_active_session", None)
    monkeypatch.setattr(wsmod, "_active_lock", asyncio.Lock())
    # 初始化完成後會探測各 vLLM（GET /v1/models）→ 測試不連網，一律回「未探測」
    monkeypatch.setattr(model_registry, "refresh_availability", lambda: {})
    # apply_config 會寫全域 runtime 設定 → 測完還原，避免污染其他測試
    for name in ("_RUNTIME_DEPARTURE", "_RUNTIME_EGRESS"):
        monkeypatch.setattr(config, name, getattr(config, name))
    yield t
    t.gate.set()   # 不論成敗都放行，避免執行緒卡住讓 asyncio.run 收尾時掛住


async def _wait_until(pred, timeout: float = 2.0) -> bool:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while loop.time() < end:
        if pred():
            return True
        await asyncio.sleep(0.01)
    return pred()


async def _start_session(tracker: _Tracker):
    ws = FakeWebSocket()
    session = SimulationSession(ws)
    task = asyncio.create_task(session.handle())
    ok = await _wait_until(lambda: "Initialization complete; ready to run." in ws.statuses())
    assert ok, f"session did not finish init: {ws.statuses()}"
    return ws, session, task


async def _finish(ws: FakeWebSocket, task: asyncio.Task, tracker: _Tracker):
    """放行 step、送斷線，等 handle() 結束；回傳 handle() 的例外（無則 None）。"""
    tracker.gate.set()
    ws.inbox.put_nowait(_DISCONNECT)
    done, _ = await asyncio.wait({task}, timeout=5.0)
    assert done, "handle() did not finish after disconnect"
    return task.exception()


def _has(statuses: list[str], needle: str) -> bool:
    return any(needle.lower() in s.lower() for s in statuses)


# ----------------------------------------------------------------------
# (a) 暫停 → 開始（step 還在執行緒裡算）：不得出現兩個並發 step，且「開始」不能被吃掉
# ----------------------------------------------------------------------
def test_pause_then_start_during_inflight_step_never_overlaps_and_start_not_lost(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ws.control("pause")
        ws.control("start")
        # 給舊實作足夠時間犯錯（開第二個 run loop → 第二個 step 進引擎）
        await _wait_until(lambda: tracker.active_steps >= 2, timeout=0.5)
        tracker.gate.set()
        # 「開始」沒被吃掉：一路跑到結束
        assert await _wait_until(lambda: _has(ws.statuses(), "Simulation complete"), timeout=3.0), ws.statuses()
        assert session.engine.scheduler.cycle == _MAX_STEPS
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1, f"engine calls overlapped: {tracker.events}"

    asyncio.run(main())


def test_start_during_run_loop_finally_window_is_not_lost(tracker):
    """run loop 已決定結束、卡在 finally 送「paused」時按開始：不能被吃掉，也不能與舊 loop 並存。"""
    async def main():
        ws, session, task = await _start_session(tracker)
        hold = asyncio.Event()
        reached = asyncio.Event()
        orig_send = ws.send_json

        async def slow_send(message):
            if message.get("type") == "status" and message.get("message") == "Simulation paused":
                reached.set()
                await hold.wait()      # 讓舊 loop 停在 finally 裡
            await orig_send(message)

        ws.send_json = slow_send
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ws.control("pause")
        tracker.gate.set()
        await asyncio.wait_for(reached.wait(), timeout=2.0)
        old_task = session._run_task
        assert not old_task.done()
        ws.control("start")
        await asyncio.sleep(0.2)
        assert session._run_task is old_task     # 舊 loop 還沒收完尾 → 還沒開新的
        hold.set()
        assert await _wait_until(lambda: _has(ws.statuses(), "Simulation complete"), timeout=3.0), ws.statuses()
        assert session.engine.scheduler.cycle == _MAX_STEPS
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1, f"engine calls overlapped: {tracker.events}"

    asyncio.run(main())


def test_disconnect_during_inflight_step_waits_then_releases_engine(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ws.inbox.put_nowait(_DISCONNECT)
        await asyncio.sleep(0.2)
        assert not task.done()                   # 在途的 step 還握著引擎 → 不能先釋放
        assert session.engine is not None
        tracker.gate.set()
        await asyncio.wait_for(task, timeout=3.0)
        assert session.engine is None
        assert session._done.is_set()
        assert tracker.max_active == 1

    asyncio.run(main())


def test_pause_reports_paused_after_current_step(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ws.control("pause")
        await _wait_until(lambda: _has(ws.statuses(), "waiting for the current step"), timeout=1.0)
        tracker.gate.set()
        assert await _wait_until(lambda: _has(ws.statuses(), "Simulation paused"), timeout=2.0), ws.statuses()
        assert await _wait_until(lambda: session._run_task.done(), timeout=2.0)
        assert session.engine.scheduler.cycle == 1      # 只算完在途那一步，沒有繼續跑
        assert not session.engine.running
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1

    asyncio.run(main())


# ----------------------------------------------------------------------
# (b) 執行中按「單步」→ 拒絕（不得與 run loop 的 step 並發）
# ----------------------------------------------------------------------
def test_manual_step_rejected_while_running(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ws.control("step")
        await _wait_until(lambda: tracker.active_steps >= 2 or _has(ws.statuses(), "cannot"), timeout=1.0)
        assert tracker.active_steps == 1, "manual step entered the engine while a run step was in flight"
        assert _has(ws.statuses(), "cannot single-step"), ws.statuses()
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1

    asyncio.run(main())


def test_manual_step_when_idle_still_works(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        tracker.gate.set()
        ws.control("step")
        assert await _wait_until(lambda: any(m.get("type") == "state_update" and m.get("cycle") == 1
                                             for m in ws.sent))
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1

    asyncio.run(main())


# ----------------------------------------------------------------------
# (c) reset / declare_egress / apply_config 等在途的 step 算完才碰引擎
# ----------------------------------------------------------------------
def test_reset_waits_for_inflight_step(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ws.control("pause")
        ws.control("reset")
        await _wait_until(lambda: any(e[:2] == ("enter", "reset") for e in tracker.events), timeout=0.5)
        assert not any(e[:2] == ("enter", "reset") for e in tracker.events), "reset ran during an in-flight step"
        tracker.gate.set()
        assert await _wait_until(lambda: _has(ws.statuses(), "Simulation reset"), timeout=2.0), ws.statuses()
        assert session.engine.scheduler.cycle == 0
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1, f"engine calls overlapped: {tracker.events}"

    asyncio.run(main())


def test_declare_egress_while_running_waits_for_current_step(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ws.control("declare_egress")
        await _wait_until(lambda: tracker.max_active >= 2
                          or _has(ws.statuses(), "waiting for the current step"), timeout=1.0)
        assert tracker.max_active == 1, "declare_egress ran concurrently with step"
        assert _has(ws.statuses(), "waiting for the current step"), ws.statuses()
        tracker.gate.set()
        assert await _wait_until(lambda: "Egress declared" in ws.statuses(), timeout=2.0)
        # 散場宣告後 run loop 繼續跑完
        assert await _wait_until(lambda: _has(ws.statuses(), "Simulation complete"), timeout=3.0), ws.statuses()
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1, f"engine calls overlapped: {tracker.events}"

    asyncio.run(main())


def test_apply_config_after_pause_during_first_step_does_not_rebuild(tracker):
    """第一步(cycle 0)在途時暫停 → 套用設定：舊版 cycle 仍為 0 就直接重建引擎（與孤兒 step 並存、記憶體翻倍）；
    新版視為已開跑而拒絕（在途那步算完後 cycle 本來就 > 0）。"""
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ws.control("pause")
        ws.control("apply_config", {"nb_agents": 7})
        await _wait_until(lambda: len(tracker.make_checks) >= 2, timeout=0.5)
        assert len(tracker.make_checks) == 1, "engine rebuilt while a step was still running"
        tracker.gate.set()
        assert await _wait_until(lambda: _has(ws.statuses(), "Cannot change settings"), timeout=2.0), ws.statuses()
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1, f"engine calls overlapped: {tracker.events}"

    asyncio.run(main())


def test_set_view_does_not_block_or_overlap_inflight_step(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ws.control("set_view", {"zoom": 14, "bounds": {"s": 1, "w": 2, "n": 3, "e": 4}})
        ws.control("set_speed", 2)
        # step 仍卡著：set_view 不得等它（只存 view、跳過即時快照），後面的指令照常處理
        assert await _wait_until(lambda: _has(ws.statuses(), "Speed set to 2.0"), timeout=1.0), ws.statuses()
        assert tracker.active_steps == 1
        assert session.engine.view[0] == 14
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1, f"engine calls overlapped: {tracker.events}"

    asyncio.run(main())


# ----------------------------------------------------------------------
# (d) 單一指令出錯 → 回錯誤狀態、連線不斷
# ----------------------------------------------------------------------
def test_bad_control_values_report_error_and_keep_session(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        tracker.gate.set()
        first_engine = session.engine
        ws.control("set_agents", "x")
        ws.control("apply_config", {"nb_agents": "x"})
        ws.inbox.put_nowait([1, 2, 3])                      # JSON 陣列 frame
        ws.inbox.put_nowait(_BAD_JSON)                     # 壞掉的 JSON 文字
        ws.control("get_agent_path", "oops")              # value 不是 dict
        session.engine.fail["declare_egress"] = RuntimeError("boom-runtime")
        ws.control("declare_egress")
        session.engine.fail["clear_interventions"] = ValueError("boom-value")
        ws.control("clear_intervention")
        ws.control("set_speed", 2)
        assert await _wait_until(lambda: _has(ws.statuses(), "Speed set to 2.0"), timeout=2.0), ws.statuses()
        st = ws.statuses()
        assert _has(st, "Error: set_agents failed")
        assert _has(st, "Error: apply_config failed")
        assert _has(st, "Error: get_agent_path failed")
        assert _has(st, "Error: declare_egress failed: boom-runtime")
        assert _has(st, "Error: clear_intervention failed: boom-value")
        assert not task.done()
        assert ws.close_code is None
        assert session.engine is first_engine            # 沒有因錯誤重建/釋放引擎
        exc = await _finish(ws, task, tracker)
        assert exc is None

    asyncio.run(main())


def test_run_loop_step_error_reports_error_status(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        tracker.gate.set()
        session.engine.fail["step"] = RuntimeError("uxsim exploded")
        ws.control("start")
        assert await _wait_until(lambda: _has(ws.statuses(), "uxsim exploded"), timeout=2.0), ws.statuses()
        assert _has(ws.statuses(), "Error:")
        ws.control("set_speed", 3)
        assert await _wait_until(lambda: _has(ws.statuses(), "Speed set to 3.0"), timeout=2.0)
        exc = await _finish(ws, task, tracker)
        assert exc is None

    asyncio.run(main())


# ----------------------------------------------------------------------
# (e) 初始化失敗 → 告知前端並以專用 close code 關閉（前端不自動重連）
# ----------------------------------------------------------------------
def test_init_failure_sends_error_and_closes_with_dedicated_code(tracker, monkeypatch):
    orig_init = FakeEngine.initialize

    def boom(self):
        orig_init(self)
        raise RuntimeError("road network missing")

    monkeypatch.setattr(FakeEngine, "initialize", boom)

    async def main():
        ws = FakeWebSocket()
        session = SimulationSession(ws)
        await asyncio.wait_for(session.handle(), timeout=5.0)   # 不應往外丟例外
        st = ws.statuses()
        assert _has(st, "Error: initialization failed"), st
        assert _has(st, "road network missing"), st
        assert ws.close_code == 4002
        assert getattr(wsmod, "INIT_FAILED_CLOSE_CODE", None) == 4002
        assert session.engine is None          # 引擎已釋放
        assert session._done.is_set()

    asyncio.run(main())


# ----------------------------------------------------------------------
# (f) 重設設定：先釋放舊引擎（+gc）再建新引擎，避免峰值記憶體翻倍
# ----------------------------------------------------------------------
def test_reconfigure_releases_old_engine_before_creating_new(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        tracker.gate.set()
        ws.control("set_agents", 7)
        assert await _wait_until(lambda: _has(ws.statuses(), "Event vehicles set to 7"), timeout=2.0), ws.statuses()
        assert len(tracker.make_checks) == 2
        rebuild = tracker.make_checks[1]
        assert rebuild["session_engine_is_none"], "old engine still referenced when the new one was created"
        assert rebuild["live_engines"] == 0, "old engine object still alive when the new one was created"
        assert session.engine.is_initialized
        exc = await _finish(ws, task, tracker)
        assert exc is None

    asyncio.run(main())


# ----------------------------------------------------------------------
# (g) 接手相關的小防護
# ----------------------------------------------------------------------
def test_release_for_takeover_tolerates_released_engine(tracker):
    async def main():
        ws = FakeWebSocket()
        session = SimulationSession(ws)
        session.engine = None    # 引擎已在 handle() 收尾時釋放
        await session._release_for_takeover()
        assert session._replaced
        assert ws.close_code == wsmod.TAKEOVER_CLOSE_CODE

    asyncio.run(main())


def test_session_replaced_during_takeover_skips_init(tracker, monkeypatch):
    async def fake_take_over(self):
        self._replaced = True    # 等待前一連線收尾期間又被更新的連線接手

    monkeypatch.setattr(SimulationSession, "_take_over", fake_take_over)

    async def main():
        ws = FakeWebSocket()
        session = SimulationSession(ws)
        await asyncio.wait_for(session.handle(), timeout=5.0)
        assert not any(e[:2] == ("enter", "initialize") for e in tracker.events), "replaced session still initialized"
        assert session._done.is_set()

    asyncio.run(main())


# ----------------------------------------------------------------------
# (h) 審查後補強：重設途中被接手、重建時的進度訊息、初始化後出錯、切場景時機、重建後保留可視範圍
# ----------------------------------------------------------------------
@pytest.mark.parametrize("action,value", [
    ("reset", None), ("regenerate_profiles", None), ("set_scenario", "__current__")])
def test_reinit_actions_send_progress_while_rebuilding(tracker, monkeypatch, action, value):
    """重設/重生人物/切場景在大規模下要數分鐘 → 期間要持續送進度（前端靠它維持忙碌、不讓按鈕過早可按）。"""
    import time as _time
    from llm_abm_simulator import scenarios
    from llm_abm_simulator.decisions import profile_pool

    monkeypatch.setattr(wsmod, "_KEEPALIVE_INTERVAL_S", 0.05)
    monkeypatch.setattr(profile_pool, "clear_pool", lambda: None)
    orig_reset = FakeEngine.reset

    def slow_reset(self):
        _time.sleep(0.4)
        orig_reset(self)

    monkeypatch.setattr(FakeEngine, "reset", slow_reset)
    if value == "__current__":
        value = scenarios.active().key

    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control(action, value)
        assert await _wait_until(lambda: any(e[:2] == ("exit", "reset") for e in tracker.events), 3.0)
        await asyncio.sleep(0.05)
        st = ws.statuses()
        i_re = next(i for i, s in enumerate(st) if s.startswith("Re-initializing"))
        progress = [s for s in st[i_re + 1:] if s.startswith("Initializing…")]
        assert progress, st
        exc = await _finish(ws, task, tracker)
        assert exc is None

    asyncio.run(main())


def test_error_after_init_closes_with_dedicated_code(tracker, monkeypatch):
    """初始化成功、但送 init 資料時出錯 → 一樣以 4002 關閉（否則前端每 2 秒重連、每次重做整城初始化）。"""
    def bad_payload(self):
        raise ValueError("Out of range float values are not JSON compliant")

    monkeypatch.setattr(FakeEngine, "init_payload", bad_payload)

    async def main():
        ws = FakeWebSocket()
        session = SimulationSession(ws)
        await asyncio.wait_for(session.handle(), timeout=5.0)   # 不應往外丟例外
        assert _has(ws.statuses(), "Error: initialization failed"), ws.statuses()
        assert ws.close_code == wsmod.INIT_FAILED_CLOSE_CODE
        assert session._done.is_set()

    asyncio.run(main())


def test_set_scenario_switches_only_after_inflight_step(tracker, monkeypatch):
    """切場景：在途那步算完（run loop 停好）之後才切換 active 場景，不可在 step 執行中改全域場景。"""
    from llm_abm_simulator import scenarios
    key = scenarios.active().key
    seen: list[int] = []
    orig = scenarios.set_active

    def spy(k):
        seen.append(tracker.active_steps)
        return orig(k)

    monkeypatch.setattr(scenarios, "set_active", spy)

    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ws.control("set_scenario", key)
        await asyncio.sleep(0.2)
        tracker.gate.set()
        assert await _wait_until(lambda: _has(ws.statuses(), "Switched scenario"), 3.0), ws.statuses()
        assert seen and all(n == 0 for n in seen), seen
        exc = await _finish(ws, task, tracker)
        assert exc is None

    asyncio.run(main())


def test_rebuild_keeps_reported_map_view(tracker):
    """套用設定重建引擎後沿用前端回報過的可視範圍（大車數時沒有 view 就不畫車，要等使用者拖地圖）。"""
    async def main():
        ws, session, task = await _start_session(tracker)
        tracker.gate.set()
        view = {"zoom": 15, "bounds": {"s": 22.9, "w": 120.1, "n": 23.0, "e": 120.3}}
        ws.control("set_view", view)
        await asyncio.sleep(0.05)
        ws.control("set_agents", 7)
        assert await _wait_until(lambda: _has(ws.statuses(), "Event vehicles set to 7"), timeout=2.0), ws.statuses()
        assert len(tracker.make_checks) == 2
        assert getattr(session.engine, "view", None) == (15, view["bounds"])
        exc = await _finish(ws, task, tracker)
        assert exc is None

    asyncio.run(main())


def test_unknown_scenario_does_not_pause_running_simulation(tracker):
    """不存在的場景 key（如已移除的上傳場景）：直接回 Unknown，不可先停掉執行中的模擬（徽章仍顯示執行中卻不再前進）。"""
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ws.control("set_scenario", "no_such_scenario")
        assert await _wait_until(lambda: _has(ws.statuses(), "Unknown scenario"), 1.0), ws.statuses()
        assert session.engine.running
        tracker.gate.set()
        assert await _wait_until(lambda: _has(ws.statuses(), "Simulation complete"), 3.0), ws.statuses()
        assert not _has(ws.statuses(), "Simulation paused")
        exc = await _finish(ws, task, tracker)
        assert exc is None

    asyncio.run(main())
