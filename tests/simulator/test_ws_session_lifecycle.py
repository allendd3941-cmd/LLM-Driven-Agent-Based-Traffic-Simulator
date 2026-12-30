"""WebSocket session lifecycle: serialized engine access, command error isolation, failed initialization.

Cancelling the run loop does not stop an engine.step already running in its thread. Starting again, or any
other engine operation, must wait for it: two concurrent steps corrupt a UXsim World (IndexError in
Node.transfer). A failing command must not end the connection either, since the frontend would reconnect
and re-initialize the whole city.

The tests drive SimulationSession.handle() with a fake engine (steps block on a threading.Event and
overlapping calls are counted) and a fake WebSocket; no network, road data or UXsim is needed.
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
_DISCONNECT = object()  # queued to make receive_json raise WebSocketDisconnect (tab closed)
_BAD_JSON = object()  # queued to make receive_json raise JSONDecodeError (malformed frame)


# Fakes
class _Tracker:
    """Record engine calls across engines: current and maximum overlap, and event order."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.gate = threading.Event()  # steps block here until the test sets it
        self.active = 0
        self.max_active = 0
        self.active_steps = 0
        self.events: list[tuple] = []
        self.engines: list[weakref.ref] = []
        self.make_checks: list[dict] = []  # per engine rebuild: was the old engine released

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
    """The engine interface used by SimulationSession; calls touching world state are tracked for overlap."""

    def __init__(self, tracker: _Tracker, cfg) -> None:
        self.t = tracker
        self.cfg = cfg
        self.scheduler = _Scheduler()
        self.running = False
        self.is_initialized = False
        self._available_towns = ["A", "B"]
        self.fail: dict[str, Exception] = {}  # method name -> exception to raise
        self.egress_declared = False
        self.has_arrivals = True  # vehicles are at the stadium, so egress can be declared
        self.egress_extend_steps = 2  # declaring egress allows this many steps from the current one
        # If set, declare_egress blocks in its thread until the event is set.
        self.declare_block: threading.Event | None = None

    def _call(self, name: str):
        self.t.enter(name)
        try:
            if name in self.fail:
                raise self.fail[name]
        finally:
            if name != "step":
                self.t.exit(name)

    # Methods that touch world state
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
        else:  # blocks in its thread until the test sets the event; counted as inside the engine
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

    # Lightweight reads and settings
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

    # Test helpers
    def control(self, action: str, value=None) -> None:
        self.inbox.put_nowait({"type": "control", "action": action, "value": value})

    def statuses(self) -> list[str]:
        return [m["message"] for m in self.sent if m.get("type") == "status"]


# Fixture and helpers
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
    # Initialization ends by probing each vLLM server (GET /v1/models); keep the tests offline.
    monkeypatch.setattr(model_registry, "refresh_availability", lambda: {})
    # apply_config writes global runtime settings; restore them afterwards.
    for name in ("_RUNTIME_DEPARTURE", "_RUNTIME_EGRESS"):
        monkeypatch.setattr(config, name, getattr(config, name))
    yield t
    t.gate.set()  # always release steps, or asyncio.run would hang on the blocked thread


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
    """Release steps, disconnect and wait for handle(); return its exception or None."""
    tracker.gate.set()
    ws.inbox.put_nowait(_DISCONNECT)
    done, _ = await asyncio.wait({task}, timeout=5.0)
    assert done, "handle() did not finish after disconnect"
    return task.exception()


def _has(statuses: list[str], needle: str) -> bool:
    return any(needle.lower() in s.lower() for s in statuses)


# Pause then start while a step is still running: no concurrent steps, and the start is not lost.
def test_pause_then_start_during_inflight_step_never_overlaps_and_start_not_lost(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ws.control("pause")
        ws.control("start")
        # Allow time for a second run loop to (wrongly) enter the engine.
        await _wait_until(lambda: tracker.active_steps >= 2, timeout=0.5)
        tracker.gate.set()
        # The start was kept: the run goes to completion.
        assert await _wait_until(lambda: _has(ws.statuses(), "Simulation complete"), timeout=3.0), ws.statuses()
        assert session.engine.scheduler.cycle == _MAX_STEPS
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1, f"engine calls overlapped: {tracker.events}"

    asyncio.run(main())


def test_start_during_run_loop_finally_window_is_not_lost(tracker):
    """A start arriving while the run loop is still sending "paused" in its finally block is kept.

    It must not run alongside the old loop either.
    """
    async def main():
        ws, session, task = await _start_session(tracker)
        hold = asyncio.Event()
        reached = asyncio.Event()
        orig_send = ws.send_json

        async def slow_send(message):
            if message.get("type") == "status" and message.get("message") == "Simulation paused":
                reached.set()
                await hold.wait()  # hold the old loop in its finally block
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
        assert session._run_task is old_task  # the old loop has not finished yet, so no new one was started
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
        assert not task.done()  # the in-flight step still uses the engine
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
        assert session.engine.scheduler.cycle == 1  # only the in-flight step completed
        assert not session.engine.running
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1

    asyncio.run(main())


# Single-stepping is rejected during a run.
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


# reset, declare_egress and apply_config touch the engine only after the in-flight step completes.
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
        # The run loop continues to the end after the declaration.
        assert await _wait_until(lambda: _has(ws.statuses(), "Simulation complete"), timeout=3.0), ws.statuses()
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1, f"engine calls overlapped: {tracker.events}"

    asyncio.run(main())


def test_apply_config_after_pause_during_first_step_does_not_rebuild(tracker):
    """The session counts as started even though cycle is still 0, so apply_config is refused.

    Rebuilding here would put a second engine next to the running step and double the memory.
    """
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
        # The step is still blocked: set_view only stores the view and skips the immediate snapshot.
        assert await _wait_until(lambda: _has(ws.statuses(), "Speed set to 2.0"), timeout=1.0), ws.statuses()
        assert tracker.active_steps == 1
        assert session.engine.view[0] == 14
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1, f"engine calls overlapped: {tracker.events}"

    asyncio.run(main())


# A failing command reports an error and keeps the connection.
def test_bad_control_values_report_error_and_keep_session(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        tracker.gate.set()
        first_engine = session.engine
        ws.control("set_agents", "x")
        ws.control("apply_config", {"nb_agents": "x"})
        ws.inbox.put_nowait([1, 2, 3])  # JSON array frame
        ws.inbox.put_nowait(_BAD_JSON)  # malformed JSON text
        ws.control("get_agent_path", "oops")  # value is not a dict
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
        assert session.engine is first_engine  # neither rebuilt nor released because of the errors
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


# Failed initialization is reported and closed with a dedicated code, so the frontend does not reconnect.
def test_init_failure_sends_error_and_closes_with_dedicated_code(tracker, monkeypatch):
    orig_init = FakeEngine.initialize

    def boom(self):
        orig_init(self)
        raise RuntimeError("road network missing")

    monkeypatch.setattr(FakeEngine, "initialize", boom)

    async def main():
        ws = FakeWebSocket()
        session = SimulationSession(ws)
        await asyncio.wait_for(session.handle(), timeout=5.0)  # must not raise
        st = ws.statuses()
        assert _has(st, "Error: initialization failed"), st
        assert _has(st, "road network missing"), st
        assert ws.close_code == 4002
        assert getattr(wsmod, "INIT_FAILED_CLOSE_CODE", None) == 4002
        assert session.engine is None
        assert session._done.is_set()

    asyncio.run(main())


# Reconfiguring releases the old engine (including gc) before building the new one to avoid a memory peak.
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


# Takeover edge cases
def test_release_for_takeover_tolerates_released_engine(tracker):
    async def main():
        ws = FakeWebSocket()
        session = SimulationSession(ws)
        session.engine = None  # already released at the end of handle()
        await session._release_for_takeover()
        assert session._replaced
        assert ws.close_code == wsmod.TAKEOVER_CLOSE_CODE

    asyncio.run(main())


def test_session_replaced_during_takeover_skips_init(tracker, monkeypatch):
    async def fake_take_over(self):
        self._replaced = True  # replaced by an even newer connection while waiting for the previous one

    monkeypatch.setattr(SimulationSession, "_take_over", fake_take_over)

    async def main():
        ws = FakeWebSocket()
        session = SimulationSession(ws)
        await asyncio.wait_for(session.handle(), timeout=5.0)
        assert not any(e[:2] == ("enter", "initialize") for e in tracker.events), "replaced session still initialized"
        assert session._done.is_set()

    asyncio.run(main())


# Re-initialization progress, errors after initialization, scenario switch timing and view persistence
@pytest.mark.parametrize("action,value", [
    ("reset", None), ("regenerate_profiles", None), ("set_scenario", "__current__")])
def test_reinit_actions_send_progress_while_rebuilding(tracker, monkeypatch, action, value):
    """Re-initialization takes minutes at city scale; steady progress keeps the frontend in its busy state."""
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
    """An error while sending init data also closes with 4002, or the frontend would reconnect every 2 s."""
    def bad_payload(self):
        raise ValueError("Out of range float values are not JSON compliant")

    monkeypatch.setattr(FakeEngine, "init_payload", bad_payload)

    async def main():
        ws = FakeWebSocket()
        session = SimulationSession(ws)
        await asyncio.wait_for(session.handle(), timeout=5.0)  # must not raise
        assert _has(ws.statuses(), "Error: initialization failed"), ws.statuses()
        assert ws.close_code == wsmod.INIT_FAILED_CLOSE_CODE
        assert session._done.is_set()

    asyncio.run(main())


def test_set_scenario_switches_only_after_inflight_step(tracker, monkeypatch):
    """The global active scenario changes only after the in-flight step, never while it runs."""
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
    """A rebuilt engine keeps the last reported view; large fleets are not drawn without one."""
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
    """An unknown scenario key is rejected without stopping the running simulation."""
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
