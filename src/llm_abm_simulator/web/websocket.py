"""Simulation session for a single WebSocket connection.

Each connection owns one engine. The run loop is a background asyncio task that runs the synchronous
engine.step via ``asyncio.to_thread``. Only one connection is active at a time: before a new one takes
over, the old one finishes its in-flight step and releases its engine (a single city-scale engine takes
tens of GB).

Engine access is serialized by ``_engine_lock``, except for flag changes and quick read-only queries. A
step running in a thread is never cancelled: the thread cannot be stopped, and an orphaned step would
modify the same World concurrently with later operations. Pausing only sets a flag and waits for the
in-flight step.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import gc
import logging
import uuid
from typing import Any
from collections.abc import Callable

from fastapi import WebSocket, WebSocketDisconnect

from ..config import DEFAULT_CONFIG, UI_CONFIG, SimulationConfig
from ..simulation.engine import SimulationEngine
from ..spatial import gis_loader
from .logctx import session_id_var

logger = logging.getLogger(__name__)

# The frontend does not reconnect on these close codes (taken over / initialization failed)
TAKEOVER_CLOSE_CODE = 4001
INIT_FAILED_CLOSE_CODE = 4002
_TAKEOVER_WAIT_MAX_S = 900.0  # maximum wait for the old connection to finish
# Sent before re-initializing so that the frontend stays busy. Must not contain "reset" or "paused",
# which the frontend reads as a return to idle
_REINIT_STATUS = "Re-initializing the simulation…"
_KEEPALIVE_INTERVAL_S = 3.0  # progress interval during initialization (keeps the connection alive)
# Limit for the final notice and close: if the peer vanished while TCP is still open, send/close
# would block until the TCP timeout
_SEND_GRACE_S = 5.0

_active_session: "SimulationSession | None" = None
_active_lock = asyncio.Lock()


class _Closing(Exception):
    """The connection is closing; a blocked send/receive was abandoned (see _unless_closing)."""


def _sanitize_detectors(raw: Any) -> list[dict[str, Any]]:
    """Return the valid detector points sent by the frontend, dropping invalid entries.

    At most 100 are kept: the frontend sends back the 55 built-in validation cameras plus manually
    placed points.
    """
    out: list[dict[str, Any]] = []
    if isinstance(raw, list):
        for d in raw[:100]:
            try:
                item: dict[str, Any] = {"lat": float(d["lat"]), "lng": float(d["lng"])}
            except (KeyError, TypeError, ValueError):
                continue
            # Keep the camera UUID and name, which the validation CSV export matches to real cameras
            if d.get("ext_id"):
                item["ext_id"] = d["ext_id"]
            if d.get("ext_name"):
                item["ext_name"] = d["ext_name"]
            out.append(item)
    return out


class SimulationSession:
    """Manage the simulation lifecycle and control loop of one connection."""

    def __init__(self, websocket: WebSocket, base_cfg: SimulationConfig | None = None) -> None:
        self.ws = websocket
        self.cfg = base_cfg or DEFAULT_CONFIG
        # Default to the built-in validation cameras (55 within 5 km of the stadium); the frontend
        # can override them
        self._detector_specs: list[dict[str, Any]] = gis_loader.load_default_detectors()
        self.engine = self._make_engine()
        self.speed_multiplier = 1.0
        self._run_task: asyncio.Task | None = None
        self._send_lock = asyncio.Lock()  # the run loop and set_view snapshots must not send concurrently
        self._engine_lock = asyncio.Lock()  # serializes engine access (see module docstring)
        self._replaced = False  # taken over by a new connection: ignore control commands
        self._done = asyncio.Event()  # set once handle() has fully ended, including engine threads
        self._quiet_stop = False  # the caller re-initializes next: do not report "paused"
        self._ask_tasks: set[asyncio.Task] = set()  # background ask/egress tasks, cancelled on disconnect
        self._stop_seq = 0  # pause/stop count: egress auto-starts only if it is unchanged
        self._view_args: tuple[Any, dict] | None = None  # last viewport, re-applied after an engine rebuild
        self._closing = asyncio.Event()  # closing (taken over or closed): abandon blocked sends/receives

    def _make_engine(self) -> SimulationEngine:
        """Create the engine and apply the current detector points.

        UXsim by default; ``LLM_ABM_ENGINE=legacy`` selects the custom physics engine, which uses less
        memory (see docs/ARCHITECTURE.md).
        """
        import os
        if os.getenv("LLM_ABM_ENGINE", "uxsim").lower() == "legacy":
            eng: SimulationEngine = SimulationEngine(self.cfg)
        else:
            from ..simulation.uxsim_engine import UXsimEngine
            eng = UXsimEngine(self.cfg)
        eng.set_detectors(self._detector_specs)
        return eng

    async def _unless_closing(self, aw: Any) -> Any:
        """Return the result of ``aw``, or abandon it and raise _Closing once the connection is closing.

        There is no timeout in normal operation: a large frame can take long on a slow network.
        """
        op = asyncio.ensure_future(aw)
        if self._closing.is_set():
            op.cancel()
            raise _Closing
        stop = asyncio.ensure_future(self._closing.wait())
        try:
            await asyncio.wait({op, stop}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            stop.cancel()
            if not op.done():
                op.cancel()
                op.add_done_callback(lambda t: t.cancelled() or t.exception())  # result is not used
        if not op.done() or op.cancelled():  # abandoned; a cancel takes effect in the next loop iteration
            raise _Closing
        return op.result()

    async def _send_now(self, message: dict[str, Any]) -> None:
        async with self._send_lock:  # one frame at a time per connection; concurrent sends break it
            try:
                await self.ws.send_json(message)
            except (WebSocketDisconnect, RuntimeError):
                pass

    async def send(self, message: dict[str, Any]) -> None:
        try:
            await self._unless_closing(self._send_now(message))
        except _Closing:
            pass

    async def status(self, message: str) -> None:
        await self.send({"type": "status", "message": message})

    async def handle(self) -> None:
        session_id_var.set(uuid.uuid4().hex[:4])  # short connection id for the log prefix [sess xxxx]
        await self.ws.accept()
        try:
            await self._take_over()
            if self._replaced:  # taken over while waiting: skip the multi-GB initialization
                return
            await self.status("Loading GIS data and road network…")
            # Initialization can be slow: run it in a thread and send progress, so that
            # browser/proxy idle timeouts do not drop the connection
            try:
                await self._initialize_with_keepalive()
            except Exception as e:  # noqa: BLE001
                # This close code stops the frontend from reconnecting
                logger.error("初始化失敗：%s", e, exc_info=True)
                if not self._replaced:
                    await self.status(f"Error: initialization failed: {e}")
                    await self._close(INIT_FAILED_CLOSE_CODE, "initialization failed")
                return
            if self._replaced:  # taken over during initialization
                return
            try:
                await self._refresh_llm_availability()  # marks which vLLM is online in the model menu
                await self.send(self.engine.init_payload())
            except Exception as e:  # noqa: BLE001  as above: must not cause endless reconnects
                logger.error("初始化失敗（送出初始資料時）：%s", e, exc_info=True)
                if not self._replaced:
                    await self.status(f"Error: initialization failed: {e}")
                    await self._close(INIT_FAILED_CLOSE_CODE, "initialization failed")
                return
            await self.status("Initialization complete; ready to run.")

            try:
                while True:
                    try:
                        data = await self._unless_closing(self.ws.receive_json())
                    except (ValueError, KeyError, TypeError):
                        # Text that is not JSON, or a binary frame: skip it and keep the connection
                        logger.warning("忽略無法解析的 WebSocket frame")
                        continue
                    if isinstance(data, dict) and data.get("type") == "control":
                        await self._handle_control(str(data.get("action") or ""), data.get("value"))
            except WebSocketDisconnect:
                logger.info("WebSocket 連線結束")
            except _Closing:
                logger.info("本連線收尾（被新連線接手或已關閉），結束收訊")
            except RuntimeError as e:
                # Already closed (e.g. the client or proxy dropped during a long operation), so
                # receive_json raises RuntimeError; end quietly without a traceback
                logger.info("WebSocket 已關閉，結束本連線：%s", e)
        finally:
            # Pause first, so that the run loop starts no new step once it gets the lock
            if self.engine is not None:
                self.engine.pause()
            # Cancel background ask/egress tasks: they must not read state once the engine is gone
            for t in list(self._ask_tasks):
                t.cancel()
            if self._ask_tasks:
                await asyncio.wait(set(self._ask_tasks))
            # Let the in-flight step finish in its thread before releasing the engine
            if self.engine is not None:
                self.engine.pause()
            if self._run_task and not self._run_task.done():
                await asyncio.wait({self._run_task})
            await self._release_engine()
            self._done.set()

    async def _release_engine(self) -> None:
        """Drop the engine and collect garbage now; its reference cycles keep it alive otherwise."""
        global _active_session
        async with _active_lock:
            if _active_session is self:
                _active_session = None
        self.engine = None  # type: ignore[assignment]
        await asyncio.to_thread(gc.collect)

    async def _take_over(self) -> None:
        """Become the only active connection, after the previous one has ended and freed its memory."""
        global _active_session
        async with _active_lock:
            prev, _active_session = _active_session, self
        if prev is None or prev._done.is_set():
            return
        logger.info("新連線接手：停止並釋放前一個連線的模擬引擎")
        await prev._release_for_takeover()
        waited = 0.0
        while not prev._done.is_set() and waited < _TAKEOVER_WAIT_MAX_S:
            try:
                await asyncio.wait_for(prev._done.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                waited += 3.0
                await self.status(f"Waiting for the previous session to finish its current computation "
                                  f"and release memory… ({int(waited)}s)")
        if not prev._done.is_set():
            logger.warning("前一個連線 %.0fs 內未結束，直接初始化（記憶體可能暫時有兩個引擎）", waited)
        prev = None
        await asyncio.to_thread(gc.collect)  # collect the old engine now (many reference cycles)

    async def _release_for_takeover(self) -> None:
        """Give way to a new connection: let the in-flight step finish, then close."""
        self._replaced = True
        if self.engine is not None:  # handle() may already have released it
            self.engine.pause()  # the run loop ends after the current step
        try:  # bounded, since the peer may be gone and the send stuck
            await asyncio.wait_for(
                self.status("The simulator was opened in another tab/window; this one has been disconnected."),
                timeout=_SEND_GRACE_S)
        except asyncio.TimeoutError:
            logger.info("舊連線沒有回應（可能已斷線），不等它收通知")
        self._closing.set()  # abandons later sends (including a stuck run loop) and ends the receive loop
        if self._run_task and not self._run_task.done():
            await asyncio.wait({self._run_task})  # never cancelled (see module docstring)
        await self._close(TAKEOVER_CLOSE_CODE, "replaced by a new connection")

    async def _close(self, code: int, reason: str) -> None:
        """Close with ``code``, which tells the frontend whether to reconnect."""
        self._closing.set()  # abandons a stuck send first (it holds _send_lock) and ends the receive loop
        try:
            async with self._send_lock:
                # Not wait_for: close() swallows the cancellation and then waits close_timeout. Wait
                # up to the limit and let it finish in the background
                t = asyncio.ensure_future(self.ws.close(code=code, reason=reason))
                t.add_done_callback(lambda t: t.cancelled() or t.exception())
                await asyncio.wait({t}, timeout=_SEND_GRACE_S)
        except Exception:  # noqa: BLE001  the peer may be long gone
            pass

    @contextlib.asynccontextmanager
    async def _engine_access(self):
        """Hold the engine exclusively, for calls that change or iterate over world state.

        The frontend is told when it has to wait. asyncio.Lock is FIFO, so a waiter runs before the run
        loop's next step.
        """
        if self._engine_lock.locked():
            await self.status("Waiting for the current step to finish…")
        async with self._engine_lock:
            yield

    def _run_active(self) -> bool:
        """Return whether the run loop task is alive, including a paused one still computing its last step."""
        return self._run_task is not None and not self._run_task.done()

    async def _initialize_with_keepalive(self, fn: Callable[[], Any] | None = None,
                                         interval_s: float | None = None) -> None:
        """Run engine.initialize (or ``fn``, e.g. engine.reset) in a thread while sending progress messages.

        The messages keep the connection alive. Exceptions propagate to the caller.
        """
        interval_s = interval_s or _KEEPALIVE_INTERVAL_S
        init_task = asyncio.create_task(asyncio.to_thread(fn or self.engine.initialize))
        elapsed = 0.0
        while not init_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(init_task), timeout=interval_s)
            except asyncio.TimeoutError:
                elapsed += interval_s
                await self.status(f"Initializing… ({int(elapsed)}s; first compute of a large network/fleet takes longer)")
        await init_task  # propagates exceptions from initialization

    async def _handle_control(self, action: str, value: Any) -> None:
        """Run one control command; report errors to the frontend without dropping the connection.

        A dropped connection would reconnect and re-initialize the whole city.
        """
        try:
            await self._on_control(action, value)
        except Exception as e:  # noqa: BLE001
            logger.error("控制指令 %s 失敗：%s", action, e, exc_info=True)
            await self.status(f"Error: {action} failed: {e}")

    async def _on_control(self, action: str, value: Any) -> None:
        if self._replaced:  # taken over: ignore commands from the old tab
            return
        if self.engine is None:  # only possible after a failed engine rebuild
            await self.status("Error: the simulation engine is not available; reload the page.")
            return
        if action == "start" or action == "resume":
            await self._start_run()
        elif action == "pause":
            # Only set the flag: the in-flight step cannot be interrupted, so the run loop ends
            # after it and reports paused
            self._stop_seq += 1
            self.engine.pause()
            if self._run_active():
                await self.status("Pause requested; waiting for the current step to finish…")
            else:
                await self.status("Simulation paused")
        elif action == "step":
            await self._manual_step()
        elif action == "analysis":
            await self._send_analysis()
        elif action == "ask":
            # In the background: waiting for the lock or a slow LLM must not block the receive loop
            task = asyncio.create_task(self._ask_safely(str(value or "")))
            self._ask_tasks.add(task)
            task.add_done_callback(self._ask_tasks.discard)
        elif action == "intervene":
            await self._intervene(str(value or ""))
        elif action == "clear_intervention":
            async with self._engine_access():
                msg = await asyncio.to_thread(self.engine.clear_interventions)
                await self.send({"type": "chat", "text": "🧹 " + msg})
                await self.send(self.engine.snapshot_now().to_message())
        elif action == "set_prompt":
            v = value or {}
            from llm_server import prompt_store
            prompt_store.set_override(str(v.get("name", "")), v.get("text"))
            ov = bool((v.get("text") or "").strip())
            await self.status(f"{'Applied custom' if ov else 'Restored default'} prompt: {v.get('name')}")
        elif action == "reset":
            await self._reset()
        elif action == "set_speed":
            default = UI_CONFIG.speed_default
            self.speed_multiplier = max(UI_CONFIG.speed_min,
                                        min(float(value or default), UI_CONFIG.speed_max))
            await self.status(f"Speed set to {self.speed_multiplier:.1f}×")
        elif action == "set_agents":
            await self._set_agents(int(value or self.cfg.nb_agents))
        elif action == "set_mode":
            async with self._engine_access():  # changes engine.cfg, so never during a step
                self._set_mode(str(value or "rule"))
            await self.status(f"Decision core: {'LLM cognitive core' if self.cfg.use_llm else 'Rule-based'}")
        elif action == "set_ambient":
            await self._set_ambient(int(value) if value is not None else 0)
        elif action == "set_view":
            # Viewport from the frontend (zoom + bounds); an idle engine replies with a snapshot at
            # once. While the run loop is alive, even if the lock was just released, only store the
            # view: a snapshot could queue behind a whole step and block the receive loop.
            v = value or {}
            self._view_args = (v.get("zoom", 0), v.get("bounds") or {})
            self.engine.set_view(*self._view_args)  # a single attribute assignment, so no lock is needed
            if self.engine.is_initialized and not self._run_active() and not self._engine_lock.locked():
                async with self._engine_lock:
                    state = await asyncio.to_thread(self.engine.snapshot_now)
                    await self.send(state.to_message())
        elif action == "set_max_steps":
            await self._set_time(max_steps=int(value) if value is not None else None)
        elif action == "set_step_minutes":
            await self._set_time(step_minutes=int(value) if value is not None else None)
        elif action == "apply_config":
            await self._apply_config(value or {})
        elif action == "set_llm":
            await self._set_llm(value or {})
        elif action == "regenerate_profiles":
            await self._regenerate_profiles()
        elif action == "set_scenario":
            await self._set_scenario(str(value or ""))
        elif action == "declare_egress":
            # In the background, like ask: waiting for the lock must not block the receive loop
            task = asyncio.create_task(self._declare_egress_safely(self._stop_seq))
            self._ask_tasks.add(task)
            task.add_done_callback(self._ask_tasks.discard)
        # get_agent_path / snap_detector: quick read-only queries that skip the lock
        elif action == "get_agent_path":
            v = value or {}
            aid = str(v.get("agent_id", ""))
            if aid and self.engine.is_initialized:
                res = self.engine.get_agent_path(aid)
                await self.send({"type": "agent_path", **res})
        elif action == "snap_detector":
            v = value or {}
            try:
                res = self.engine.snap_point(float(v.get("lat")), float(v.get("lng")))
            except (TypeError, ValueError):
                res = {"ok": False}
            await self.send({"type": "detector_snap", **res})
        elif action == "export_gis":
            async with self._engine_access():
                await self._export_gis(str(value or "los"))
        elif action == "export_validation":
            async with self._engine_access():
                await self._export_validation(str(value or ""))
        else:
            logger.warning("未知控制指令: %s", action)

    async def _start_run(self, stop_seq: int | None = None) -> None:
        """Start or resume the run loop.

        ``stop_seq`` is passed by the auto-start after declaring egress: do not start if a pause or
        reset arrived while the old loop was finishing.
        """
        # A loop, because another start command may launch a new run loop during the wait
        while self._run_active():
            if self.engine.running:
                return
            # The old loop is on its last step, so wait for it to end: a resume alone could be lost,
            # and a second loop would run two steps concurrently
            await self.status("Waiting for the current step to finish…")
            await asyncio.wait({self._run_task})
            if self._replaced:
                return
            if stop_seq is not None and stop_seq != self._stop_seq:
                return
        if self.engine.scheduler.finished:
            await self.status("Reached max steps; reset first.")
            return
        self.engine.resume()
        self._run_task = asyncio.create_task(self._run_loop())
        await self.status("Simulation started")

    async def _run_loop(self) -> None:
        failed = False
        try:
            while True:
                # Each step holds the engine lock from the continue check to the send; other
                # operations run between steps
                async with self._engine_lock:
                    if not self.engine.running or self.engine.scheduler.finished:
                        break
                    await self.status(f"Computing step {self.engine.scheduler.cycle + 1}… (first run / route recompute can take a few minutes)")
                    state = await asyncio.to_thread(self.engine.step)
                    await self.send(state.to_message())
                await asyncio.sleep(0)  # yields to the event loop without adding a delay
        except Exception as e:  # noqa: BLE001
            failed = True
            logger.error("執行迴圈錯誤: %s", e, exc_info=True)
            await self.status(f"Error: simulation step failed: {e}")
        finally:
            self.engine.pause()
            if self.engine.scheduler.finished:
                await self.status(
                    f"Simulation complete: {self.engine.scheduler.cycle} steps"
                    f" ({self.engine.scheduler.elapsed_minutes} min)"
                )
                await self._send_analysis()
            elif not failed and not self._replaced and not self._quiet_stop:
                await self.status("Simulation paused")

    async def _stop_run_task(self) -> None:
        """Stop the run loop: pause, then wait for the in-flight step and the loop to end.

        The loop is never cancelled (see module docstring). The caller must not hold _engine_lock, which
        the loop needs to build the final analysis.
        """
        self._stop_seq += 1
        self.engine.pause()
        if self._run_active():
            self._quiet_stop = True
            try:
                await self.status("Waiting for the current step to finish…")
                await asyncio.wait({self._run_task})
            finally:
                self._quiet_stop = False

    async def _manual_step(self) -> None:
        """Run a single step; refused while the run loop is alive, since two steps must not overlap."""
        if self._run_active() or self._engine_lock.locked():
            await self.status("Cannot single-step during a run; pause and wait for the current step to finish.")
            return
        if self.engine.scheduler.finished:
            await self.status("Reached max steps; reset first.")
            return
        async with self._engine_lock:
            await self.status(f"Computing step {self.engine.scheduler.cycle + 1}… (first run / route recompute can take a few minutes)")
            state = await asyncio.to_thread(self.engine.step)
            await self.send(state.to_message())
        if self.engine.scheduler.finished:  # run finished; _send_analysis takes the lock itself
            await self._send_analysis()

    def _reconfig_blocked(self) -> bool:
        """Return whether the run has started; settings can then only change after a reset."""
        return self.engine.running or self._run_active() or self.engine.scheduler.cycle > 0

    async def _rebuild_engine(self) -> None:
        """Replace the engine after a settings change and initialize it.

        The caller must hold _engine_lock. The old engine is dropped and collected first, so that peak
        memory does not double.
        """
        self.engine = None  # type: ignore[assignment]
        await asyncio.to_thread(gc.collect)
        self.engine = self._make_engine()
        if self._view_args is not None:  # large fleets are not drawn without a viewport
            self.engine.set_view(*self._view_args)
        await self._initialize_with_keepalive()

    async def _reset(self) -> None:
        # A reset keeps the persona pool, so the same personas are reused
        await self._stop_run_task()
        if self._replaced:  # taken over while waiting
            return
        await self.status(_REINIT_STATUS)
        async with self._engine_access():
            await self._initialize_with_keepalive(self.engine.reset)
            await self.send(self.engine.init_payload())
        await self.status("Simulation reset")

    async def _set_agents(self, n: int) -> None:
        if self._reconfig_blocked():
            await self.status("Cannot change event-vehicle count while running; reset first.")
            return
        n = max(UI_CONFIG.agents_min, min(n, UI_CONFIG.agents_max))
        self.cfg = dataclasses.replace(self.cfg, nb_agents=n)
        async with self._engine_access():
            await self._rebuild_engine()
            await self.send(self.engine.init_payload())
        await self.status(f"Event vehicles set to {n}")

    async def _apply_config(self, v: dict) -> None:
        """Apply all settings submitted by the frontend with a single re-initialization."""
        from .. import config
        if self._reconfig_blocked():
            await self.status("Cannot change settings while running; reset first.")
            return
        changes: dict[str, Any] = {}
        if v.get("nb_agents") is not None:
            changes["nb_agents"] = max(UI_CONFIG.agents_min, min(int(v["nb_agents"]), UI_CONFIG.agents_max))
        if v.get("max_steps") is not None:
            changes["max_steps"] = max(UI_CONFIG.steps_min, min(int(v["max_steps"]), UI_CONFIG.steps_max))
        if v.get("step_minutes") is not None and int(v["step_minutes"]) in UI_CONFIG.step_minutes_options:
            changes["step_minutes"] = int(v["step_minutes"])
        self.cfg = dataclasses.replace(self.cfg, **changes)
        if v.get("ambient") is not None:
            config.set_runtime_ambient_count(max(0, min(int(v["ambient"]), config.AMBIENT_CONFIG.max_count)))
        config.set_runtime_departure(
            v.get("departure_profile"),
            int(v["departure_window"]) if v.get("departure_window") is not None else None)
        config.set_runtime_egress(
            v.get("egress_profile"),
            int(v["egress_window"]) if v.get("egress_window") is not None else None,
            v.get("egress_destination"),
            v.get("egress_carry_memory"))
        if v.get("detectors") is not None:
            self._detector_specs = _sanitize_detectors(v.get("detectors"))
        async with self._engine_access():
            await self._rebuild_engine()
            await self.send(self.engine.init_payload())
        dep = config.effective_departure()
        eg = config.effective_egress()
        await self.status(
            f"Applied: {self.cfg.nb_agents} event vehicles · background {config.effective_ambient_count()} · "
            f"{self.cfg.max_steps} cycles × {self.cfg.step_minutes} min · "
            f"ingress {dep.profile}/{dep.window_minutes}min · egress {eg.profile}/{eg.window_minutes}min→{eg.destination}")

    async def _set_time(self, max_steps: int | None = None, step_minutes: int | None = None) -> None:
        """Set the number of cycles and minutes per cycle, then re-initialize; refused during a run."""
        if self._reconfig_blocked():
            await self.status("Cannot change timing while running; reset first.")
            return
        ms = self.cfg.max_steps if max_steps is None else max(UI_CONFIG.steps_min, min(max_steps, UI_CONFIG.steps_max))
        sm = self.cfg.step_minutes
        if step_minutes is not None and step_minutes in UI_CONFIG.step_minutes_options:
            sm = step_minutes  # values outside the offered options are ignored
        self.cfg = dataclasses.replace(self.cfg, max_steps=ms, step_minutes=sm)
        async with self._engine_access():
            await self._rebuild_engine()
            await self.send(self.engine.init_payload())
        await self.status(f"Set: {ms} cycles × {sm} min/cycle")

    async def _set_ambient(self, n: int) -> None:
        """Override [ambient].count at runtime and re-initialize; refused during a run."""
        from .. import config
        if self._reconfig_blocked():
            await self.status("Cannot change background count while running; reset first.")
            return
        config.set_runtime_ambient_count(max(0, min(n, config.AMBIENT_CONFIG.max_count)))
        async with self._engine_access():
            await self._rebuild_engine()
            await self.send(self.engine.init_payload())
        await self.status(f"Background count set to {config.effective_ambient_count()}")

    async def _regenerate_profiles(self) -> None:
        """Clear the persona pool and re-initialize; the next LLM initialization generates a new pool."""
        from ..decisions import profile_pool
        await self._stop_run_task()
        if self._replaced:
            return
        await self.status(_REINIT_STATUS)
        async with self._engine_access():
            profile_pool.clear_pool()
            await self._initialize_with_keepalive(self.engine.reset)
            await self.send(self.engine.init_payload())
        await self.status("Persona pool cleared; will regenerate on the next LLM init.")

    async def _set_scenario(self, key: str) -> None:
        """Switch the active scenario, stopping any running simulation, and re-initialize the engine."""
        from .. import scenarios
        if key not in {s["key"] for s in scenarios.all_summaries()}:  # an invalid key must not stop the run
            await self.status(f"Unknown scenario: {key}")
            return
        await self._stop_run_task()  # a running step reads the global scenario, so stop before switching
        if self._replaced:
            return
        if not scenarios.set_active(key):
            await self.status(f"Unknown scenario: {key}")
            return
        await self.status(_REINIT_STATUS)
        async with self._engine_access():
            await self._initialize_with_keepalive(self.engine.reset)
            await self.send(self.engine.init_payload())
        await self.status(f"Switched scenario: {scenarios.active().name}")

    async def _declare_egress_safely(self, stop_seq: int) -> None:
        """Declare egress and start running, as a background task that reports errors to the frontend only.

        The declaration waits for the in-flight step and goes before the run loop's next one (the lock
        is FIFO). The run starts automatically only if egress was declared, steps remain, and no pause
        or reset arrived meanwhile (``stop_seq`` unchanged).
        """
        try:
            async with self._engine_access():
                if self._replaced:
                    return
                declarable = self.engine.egress_declarable()
                # require_arrivals=True: with no vehicle parked at the stadium, nothing is declared
                # and the result is None
                fut = asyncio.ensure_future(asyncio.to_thread(self.engine.declare_egress, True))
                try:
                    msg = await asyncio.shield(fut)
                except asyncio.CancelledError:
                    # The thread cannot be cancelled: pause, and hold the lock until it is done
                    self.engine.pause()
                    await asyncio.wait({fut})
                    raise
                if msg is not None:
                    await self.status(msg)
                if self.engine.is_initialized:  # refreshes the frontend buttons even if nothing was declared
                    await self.send(self.engine.snapshot_now().to_message())
                start = declarable and self.engine.egress_declared and not self.engine.scheduler.finished
            if start and stop_seq == self._stop_seq and not self._replaced:
                await self._start_run(stop_seq)
        except Exception as e:  # noqa: BLE001
            logger.error("控制指令 declare_egress 失敗：%s", e, exc_info=True)
            await self.status(f"Error: declare_egress failed: {e}")

    async def _ask_safely(self, question: str) -> None:
        """Run _ask and report errors to the frontend without dropping the connection."""
        try:
            await self._ask(question)
        except Exception as e:  # noqa: BLE001
            logger.error("控制指令 ask 失敗：%s", e, exc_info=True)
            await self.status(f"Error: ask failed: {e}")

    async def _ask(self, question: str) -> None:
        """Answer a read-only question about the current state; if the LLM fails, send the state text."""
        if not question.strip():
            return
        async with self._engine_access():  # held only to build the context, not during the slow LLM call
            ctx = self.engine.chat_context()
        try:
            from llm_server.sim_chat import run_sim_chat
            answer = await asyncio.to_thread(run_sim_chat, ctx, question)
        except Exception as e:  # noqa: BLE001  LLM unavailable: reply with the state text
            logger.warning("sim_chat 失敗：%s", e)
            answer = "(LLM temporarily unavailable; showing current simulation state)\n" + ctx
        await self.send({"type": "chat", "text": answer})

    async def _intervene(self, text: str) -> None:
        """Parse a natural-language intervention, apply it as a restricted action and update the frontend."""
        if not text.strip():
            return
        try:
            from llm_server.sim_intervene import run_intervene
            act = await asyncio.to_thread(run_intervene, text, self.engine._available_towns)
        except Exception as e:  # noqa: BLE001
            await self.send({"type": "chat", "text": f"(Intervention parse failed: {e})"})
            return
        if act["action"] == "none":
            await self.send({"type": "chat", "text": "No actionable intervention matched (try: send N vehicles in from a district, e.g. Send 300 vehicles from 永康區)."})
            return
        async with self._engine_access():  # not held for the LLM parsing above; waits for the in-flight step
            summary = await asyncio.to_thread(
                self.engine.apply_intervention, act["action"], act["town"], act["count"])
            await self.send({"type": "chat", "text": "🛠️ " + summary})
            await self.send(self.engine.snapshot_now().to_message())

    async def _send_analysis(self) -> None:
        """Send the traffic analysis data for the frontend's analysis panel."""
        try:
            async with self._engine_access():
                data = await asyncio.to_thread(self.engine.build_analysis)
            await self.send({"type": "analysis", **data})
        except Exception as e:  # noqa: BLE001
            logger.warning("分析資料產生失敗：%s", e)

    async def _export_gis(self, layer: str) -> None:
        """Export a GIS layer as a Shapefile zip and send its link; the caller holds the engine lock."""
        from .. import config
        if not self.engine.is_initialized:
            await self.status("Initialize the simulation before exporting layers.")
            return
        try:
            path = await asyncio.to_thread(self.engine.export_gis_layer, layer, config.OUTPUT_DIR)
        except ValueError as e:
            await self.status(f"Export failed: {e}")
            return
        except Exception as e:  # noqa: BLE001
            logger.error("GIS 匯出錯誤：%s", e, exc_info=True)
            await self.status("Export failed (server error).")
            return
        await self.send({"type": "download", "url": f"/api/gis/{path.name}", "name": path.name,
                         "label": f"GIS layer ({layer})"})

    async def _export_validation(self, case: str) -> None:
        """Export the validation CSVs (gameday, all-zero nogameday, run parameters) as a zip.

        ``case`` (weekend / weekday) sets the start of the time window and the file names. Needs at
        least one completed step; the caller holds the engine lock.
        """
        from .. import config
        case = case.strip().lower()
        if case not in ("weekend", "weekday"):
            await self.status("Select weekend or weekday before exporting.")
            return
        if not self.engine.is_initialized or self.engine.scheduler.cycle <= 0:
            await self.status("Run the simulation (at least one step) before exporting the validation CSV.")
            return
        try:
            path = await asyncio.to_thread(self.engine.export_validation_csv, case, config.OUTPUT_DIR)
        except ValueError as e:
            await self.status(f"Export failed: {e}")
            return
        except Exception as e:  # noqa: BLE001
            logger.error("驗證 CSV 匯出錯誤：%s", e, exc_info=True)
            await self.status("Export failed (server error).")
            return
        await self.send({"type": "download", "url": f"/api/validation/{path.name}", "name": path.name,
                         "label": f"Validation CSV ({case})"})

    async def _refresh_llm_availability(self) -> None:
        """Probe which vLLM servers are online (blocking HTTP GET /v1/models, so in a thread)."""
        try:
            from llm_server import model_registry
            await asyncio.to_thread(model_registry.refresh_availability)
        except Exception as e:  # noqa: BLE001  a failed probe must not block initialization
            logger.warning("vLLM 可用性探測失敗：%s", e)

    async def _send_llm_models(self) -> None:
        """Send the current model and availability; restores the menu selection after a refused switch."""
        await self.send({"type": "llm_models", "llm": self.engine._llm_init_info()})

    async def _set_llm(self, value: dict) -> None:
        """Switch the vLLM model together with its endpoint and max_model_len.

        The server of the new model is probed first. If it is offline the current model stays; otherwise
        every batch would fail and silently fall back to the rule-based core.
        """
        from .. import config
        from llm_server import llm_config, model_registry
        model = str(value.get("model") or "")
        cur = model_registry.get(llm_config.current_model())
        cur_label = cur["label"] if cur else llm_config.current_model()
        entry = model_registry.get(model)
        if entry is None:
            await self._send_llm_models()
            await self.status(
                f"Unable to switch: unknown LLM model {model or '(empty)'}; keeping {cur_label}.")
            return
        avail = await asyncio.to_thread(model_registry.refresh_availability)  # refreshes all models
        if not avail.get(model):
            await self._send_llm_models()
            await self.status(
                f"Unable to switch: {entry['label']} is offline (no vLLM serving {model} at "
                f"{llm_config.url_for(model)}); keeping {cur_label}.")
            return
        llm_config.set_runtime_llm(model)
        config.set_runtime_max_model_len(model_registry.suggested_max_model_len(model))
        await self._send_llm_models()
        await self.status(f"LLM model: {entry['label']}")

    def _set_mode(self, mode: str) -> None:
        # Keep the session cfg and engine.cfg in sync
        self.cfg = dataclasses.replace(self.cfg, use_llm=(mode == "llm"))
        self.engine.cfg = self.cfg
