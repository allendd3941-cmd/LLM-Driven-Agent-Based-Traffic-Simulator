"""WebSocket session concurrency: takeover, disconnect and cancellation, using the lifecycle test fakes."""

from __future__ import annotations

import asyncio

import pytest

from llm_abm_simulator.web import websocket as wsmod
from llm_abm_simulator.web.websocket import SimulationSession

from test_ws_session_lifecycle import (  # noqa: F401  tracker is a fixture
    _DISCONNECT, _MAX_STEPS, FakeEngine, FakeWebSocket, _finish, _has,
    _wait_until, tracker,
)


class CloseAwareWS(FakeWebSocket):
    """Like Starlette: after a server-side close, receive_json raises and a pending receive disconnects."""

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


# set_view may grab the lock before the run loop's first step. The next set_view must not queue behind
# that whole step and block the receive loop.
def test_set_view_burst_right_after_start_does_not_block_receive_loop(tracker):
    async def main():
        ws, session, task = await _start_session(tracker)
        # All at once: uvicorn does not yield to the event loop while receiving buffered frames.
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


# Takeover during an in-flight step: the new connection waits for it, closes the old one with 4001 and
# initializes only after the old engine is released.
def test_takeover_during_inflight_step(tracker):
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


# Takeover while the old connection waits in _start_run (pause, then start): it must not open another
# run loop afterwards.
def test_takeover_while_old_session_waits_in_start_run(tracker):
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


# Takeover while the old connection is resetting: its calls must not overlap the new initialization.
def test_takeover_while_old_session_resets(tracker):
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
        # No reset of the old connection may run once B starts initializing.
        last_init = len(names) - 1 - names[::-1].index("initialize")
        assert "reset" not in names[last_init:], names
        wsB.inbox.put_nowait(_DISCONNECT)
        await asyncio.wait_for(tB, 3.0)

    asyncio.run(main())


# Takeover chain: A is running, B waits for A, C replaces B. Only C may initialize.
def test_takeover_chain(tracker):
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
        assert len(inits) == 2, tracker.events  # A and C
        assert wsB.close_code == wsmod.TAKEOVER_CLOSE_CODE
        assert wsmod._active_session is sC
        assert tracker.max_active == 1
        wsC.inbox.put_nowait(_DISCONNECT)
        await asyncio.wait_for(tC, 3.0)

    asyncio.run(main())


# Disconnect while a command waits for the lock: no overlap, and the engine is still released.
def test_disconnect_with_queued_engine_op(tracker):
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


# The run loop takes the lock at the end to send the analysis; commands arriving then must not deadlock.
def test_finish_with_concurrent_controls_no_deadlock(tracker):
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


# handle() cancelled (server shutdown) during a step: the engine is released only after the step ends.
def test_cancel_handle_mid_step(tracker):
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


# Takeover after a failed step: the old connection cleans up and the new one initializes.
def test_takeover_when_step_fails(tracker):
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


def test_reset_skipped_when_session_replaced_while_waiting_for_step(tracker):
    """A replaced connection skips the city-wide re-initialization, which would waste time and memory."""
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


# A half-open old connection (peer gone, TCP not closed yet) must not block a takeover.
class HalfOpenWS(CloseAwareWS):
    """Peer gone while TCP is still open, e.g. a laptop losing Wi-Fi behind an SSH tunnel.

    Once stalled, send and close block forever (send buffer full) and receive never returns.
    """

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
def test_takeover_not_blocked_by_half_open_previous_connection(tracker, monkeypatch, running):
    """The new connection takes over within seconds; the old engine is released first, so only one exists."""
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
            # The step completes and the run loop blocks sending state_update while holding the engine lock.
            tracker.gate.set()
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


def test_live_old_tab_still_told_it_was_replaced(tracker):
    """A healthy old tab is told that the simulation was opened elsewhere and is closed with 4001."""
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
    """Like websockets legacy close(): swallow CancelledError and still wait out close_timeout."""

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        try:
            await asyncio.sleep(3)
        except asyncio.CancelledError:
            pass
        await asyncio.sleep(3)


def test_takeover_bounded_when_close_swallows_cancellation(tracker, monkeypatch):
    """Takeover completes within about _SEND_GRACE_S even if the old close() ignores cancellation."""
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
