"""WebSocket session: declaring egress also starts the run.

Declaring while idle, paused or finished must start (and extend) the simulation. The declaration must not
hold up the receive loop while it waits for the in-flight step; otherwise a later pause would be delayed
and an extra step would run. Uses the fakes of test_ws_session_lifecycle.
"""

from __future__ import annotations

import asyncio
import threading

from llm_abm_simulator.web.websocket import SimulationSession
from test_ws_session_lifecycle import (  # noqa: F401  tracker is a fixture
    _DISCONNECT, _MAX_STEPS, FakeWebSocket, _finish, _has, _start_session, _wait_until, tracker,
)


def _count(statuses: list[str], needle: str) -> int:
    return sum(1 for s in statuses if needle.lower() in s.lower())


def _after(statuses: list[str], first: str, then: str) -> bool:
    """Return whether a message containing `then` follows the first one containing `first`."""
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
    """The pause is handled at once and only the in-flight step completes; the run does not restart."""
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
        await asyncio.sleep(0.3)  # time for an unwanted auto-start
        assert session.engine.egress_declared, "宣告仍要套用"
        assert session.engine.scheduler.cycle == 1, "暫停後多跑了步"
        assert not session.engine.running
        assert not _after(ws.statuses(), "Simulation paused", "Simulation started")
        exc = await _finish(ws, task, tracker)
        assert exc is None
        assert tracker.max_active == 1, f"engine calls overlapped: {tracker.events}"

    asyncio.run(main())


def test_pause_then_declare_while_step_finishes_starts_egress(tracker):
    """Egress declared after a pause is the later command, so the run resumes once the step completes."""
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
    """With no vehicle at the stadium nothing is declared or started; a snapshot disables the button again.

    This covers a click during a reset that only the new engine processes: declaring egress at step 0 would
    make vehicles turn around on arrival.
    """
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
    """On disconnect while the declaration runs in its thread, the engine lock must stay held.

    Otherwise the queued run loop would step the same World from a second thread. No step may run afterwards.
    """
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        block = threading.Event()
        session.engine.declare_block = block
        ws.control("declare_egress")
        await asyncio.sleep(0.05)
        # The declaration now gets the lock and blocks in its thread; the run loop queues behind it.
        tracker.gate.set()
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
    """A new tab taking over must wait for the old declaration to finish before it initializes."""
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
