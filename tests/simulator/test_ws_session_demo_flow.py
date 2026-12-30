"""Demo workflow: reset, scenario switch, persona regeneration and questions during a run.

None of them may leave the frontend state or the control commands stuck. Uses the fake engine and
WebSocket of the lifecycle tests (steps block on a gate).
"""

from __future__ import annotations

import asyncio
import sys
import types

import pytest

from llm_abm_simulator import scenarios
from llm_abm_simulator.decisions import profile_pool

from test_ws_session_lifecycle import (  # noqa: F401  tracker is a fixture
    _DISCONNECT, _finish, _has, _start_session, _wait_until, tracker,
)

_REINIT = "Re-initializing the simulation…"


@pytest.fixture
def stub_chat(monkeypatch):
    """Replace the chat LLM call with a fake and return the recorded (ctx, question) calls."""
    calls: list[tuple[str, str]] = []

    def run_sim_chat(ctx, question):
        calls.append((ctx, question))
        return f"answer: {question}"

    monkeypatch.setitem(sys.modules, "llm_server.sim_chat", types.SimpleNamespace(run_sim_chat=run_sim_chat))
    return calls


# Re-initializing during a run: once the in-flight step completes, the session must not report
# "Simulation paused" (the frontend would leave its busy state and re-enable the reset button). It reports
# the re-initialization after the last state_update and before init.
@pytest.mark.parametrize("action", ["reset", "set_scenario", "regenerate_profiles"])
def test_reinit_during_run_keeps_frontend_busy_until_init(tracker, monkeypatch, action):
    monkeypatch.setattr(profile_pool, "clear_pool", lambda: None)  # keep the real persona pool file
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
    """A plain pause, unlike a reset, reports "Simulation paused"."""
    async def main():
        ws, session, task = await _start_session(tracker)
        ws.control("start")
        assert await _wait_until(lambda: tracker.active_steps == 1)
        ws.control("pause")
        tracker.gate.set()
        assert await _wait_until(lambda: _has(ws.statuses(), "Simulation paused"), timeout=2.0), ws.statuses()
        ws.control("reset")  # the silent stop of a reset must not suppress the next pause message
        assert await _wait_until(lambda: _has(ws.statuses(), "Simulation reset"), timeout=2.0), ws.statuses()
        ws.control("start")
        ws.control("pause")
        assert await _wait_until(lambda: ws.statuses().count("Simulation paused") == 2, timeout=2.0), ws.statuses()
        exc = await _finish(ws, task, tracker)
        assert exc is None

    asyncio.run(main())


# A question during a run waits for the in-flight step before reading state, but must not block the
# receive loop: a following pause is handled immediately and no extra step runs.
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
    """On disconnect, a question still waiting must not read a released engine or leave a pending task."""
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
