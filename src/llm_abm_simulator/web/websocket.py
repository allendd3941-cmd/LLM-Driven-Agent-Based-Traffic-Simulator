"""websocket.py — 單一 WebSocket 連線的模擬會話。

每個連線一個引擎；run loop 是背景 asyncio task，每步以 ``asyncio.to_thread`` 跑同步的 engine.step。
同一時間只保留一個作用中連線：新連線接手前，舊連線先算完在途那步並釋放引擎（全市單引擎即數十 GB）。

規則：引擎存取一律經 ``_engine_lock`` 序列化；執行緒中在跑的 step 絕不 cancel（停不了執行緒，
孤兒 step 會與後續操作並發改同一個 World）。暫停只設旗標，等在途那步算完。
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import gc
import logging
import uuid
from typing import Any, Callable

from fastapi import WebSocket, WebSocketDisconnect

from ..config import DEFAULT_CONFIG, UI_CONFIG, SimulationConfig
from ..simulation.engine import SimulationEngine
from ..spatial import gis_loader
from .logctx import session_id_var

logger = logging.getLogger(__name__)

# 前端收到以下 close code 不自動重連（被接手 / 初始化失敗）
TAKEOVER_CLOSE_CODE = 4001
INIT_FAILED_CLOSE_CODE = 4002
_TAKEOVER_WAIT_MAX_S = 900.0   # 等舊連線收尾的上限
# 重新初始化前送出；前端據此維持忙碌（勿含 reset/paused 字樣，前端會轉待命）
_REINIT_STATUS = "Re-initializing the simulation…"
_KEEPALIVE_INTERVAL_S = 3.0   # 初始化期間送進度的間隔（維持連線存活）
# 收尾時送最後通知/關閉的上限：對端消失但 TCP 未斷時 send/close 會卡到 TCP 逾時
_SEND_GRACE_S = 5.0

_active_session: "SimulationSession | None" = None
_active_lock = asyncio.Lock()


class _Closing(Exception):
    """連線收尾中：放棄卡住的收送（見 SimulationSession._unless_closing）。"""


def _sanitize_detectors(raw: Any) -> list[dict[str, Any]]:
    """把前端送來的監測器點位清成 [{lat,lng}, ...]（丟棄無效項）。

    上限 100：前端會整批回送內建的 55 台驗證相機 + 手動加放的點。
    """
    out: list[dict[str, Any]] = []
    if isinstance(raw, list):
        for d in raw[:100]:
            try:
                item: dict[str, Any] = {"lat": float(d["lat"]), "lng": float(d["lng"])}
            except (KeyError, TypeError, ValueError):
                continue
            # 保留相機 UUID（ext_id/ext_name），匯出驗證 CSV 要用來對應真實相機
            if d.get("ext_id"):
                item["ext_id"] = d["ext_id"]
            if d.get("ext_name"):
                item["ext_name"] = d["ext_name"]
            out.append(item)
    return out


class SimulationSession:
    """管理單一連線的模擬生命週期與控制迴圈。"""

    def __init__(self, websocket: WebSocket, base_cfg: SimulationConfig | None = None) -> None:
        self.ws = websocket
        self.cfg = base_cfg or DEFAULT_CONFIG
        # 預設為內建驗證相機（球場 5 km 內 55 台）；前端送 detectors 時覆寫
        self._detector_specs: list[dict[str, Any]] = gis_loader.load_default_detectors()
        self.engine = self._make_engine()
        self.speed_multiplier = 1.0
        self._run_task: asyncio.Task | None = None
        self._send_lock = asyncio.Lock()   # 序列化送出：避免 run loop 與 set_view 快照並發 send 撞在一起
        self._engine_lock = asyncio.Lock() # 序列化引擎存取（見模組說明）
        self._replaced = False              # 已被新連線接手：不再處理控制指令
        self._done = asyncio.Event()        # handle() 完全結束（含執行中的引擎執行緒）後設定
        self._quiet_stop = False            # 停 run loop 後要重新初始化：收尾不回「已暫停」
        self._ask_tasks: set[asyncio.Task] = set()   # 背景問答/宣告散場（不卡收訊迴圈）；連線結束時取消
        self._stop_seq = 0                  # 暫停/停止次數：宣告散場後若又按暫停/重設就不自動開跑
        self._view_args: tuple[Any, dict] | None = None   # 前端最近回報的可視範圍；重建引擎後重新套用
        self._closing = asyncio.Event()     # 連線收尾中（被接手/關閉）：卡住的 send/receive 一律放棄

    def _make_engine(self) -> SimulationEngine:
        """建立引擎並套用目前的監測器點位。

        預設 UXsim；``LLM_ABM_ENGINE=legacy`` 改用自寫物理引擎（記憶體較省，見 docs/ARCHITECTURE.md）。
        """
        import os
        if os.getenv("LLM_ABM_ENGINE", "uxsim").lower() == "legacy":
            eng: SimulationEngine = SimulationEngine(self.cfg)
        else:
            from ..simulation.uxsim_engine import UXsimEngine
            eng = UXsimEngine(self.cfg)
        eng.set_detectors(self._detector_specs)
        return eng

    # ------------------------------------------------------------------
    async def _unless_closing(self, aw: Any) -> Any:
        """等 aw 完成並回傳結果；連線收尾中（_closing）則放棄它、丟 _Closing。

        正常運作不設逾時（大 frame 在慢網路可能送很久），只在決定收掉連線時才放棄。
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
                op.add_done_callback(lambda t: t.cancelled() or t.exception())   # 放棄的結果不再取用
        if not op.done() or op.cancelled():   # 已放棄（cancel 要等下一輪事件迴圈才生效）
            raise _Closing
        return op.result()

    async def _send_now(self, message: dict[str, Any]) -> None:
        async with self._send_lock:   # 同一連線一次只送一個 frame（並發 send 會壞掉）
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

    # ------------------------------------------------------------------
    async def handle(self) -> None:
        session_id_var.set(uuid.uuid4().hex[:4])   # 本連線短 id（log 帶 [sess xxxx]，多連線不交錯）
        await self.ws.accept()
        try:
            await self._take_over()
            if self._replaced:   # 等前一連線收尾期間又被更新的連線接手 → 不必再做（數 GB 的）初始化
                return
            await self.status("Loading GIS data and road network…")
            # init 可能很久：背景執行緒跑，同時定期送進度，避免被瀏覽器/代理 idle timeout 斷線
            try:
                await self._initialize_with_keepalive()
            except Exception as e:  # noqa: BLE001
                # 以專用 code 關閉，前端不自動重連
                logger.error("初始化失敗：%s", e, exc_info=True)
                if not self._replaced:
                    await self.status(f"Error: initialization failed: {e}")
                    await self._close(INIT_FAILED_CLOSE_CODE, "initialization failed")
                return
            if self._replaced:   # 初始化期間已被新連線接手 → 不再繼續
                return
            try:
                await self._refresh_llm_availability()   # 模型下拉標示哪個 vLLM 在線（探測放執行緒）
                await self.send(self.engine.init_payload())
            except Exception as e:  # noqa: BLE001  同上：送 init 資料失敗也不能讓前端無限重連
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
                        # 非 JSON 文字 / 二進位 frame：略過這一則，不結束連線
                        logger.warning("忽略無法解析的 WebSocket frame")
                        continue
                    if isinstance(data, dict) and data.get("type") == "control":
                        await self._handle_control(str(data.get("action") or ""), data.get("value"))
            except WebSocketDisconnect:
                logger.info("WebSocket 連線結束")
            except _Closing:
                logger.info("本連線收尾（被新連線接手或已關閉），結束收訊")
            except RuntimeError as e:
                # 連線已關（如長操作後 client/proxy 斷線）→ receive_json 會丟 RuntimeError；安靜收尾不噴 traceback
                logger.info("WebSocket 已關閉，結束本連線：%s", e)
        finally:
            # 先暫停：run loop 拿到鎖後不再開始新的一步
            if self.engine is not None:
                self.engine.pause()
            # 取消背景問答/宣告散場，避免引擎釋放後才去讀狀態
            for t in list(self._ask_tasks):
                t.cancel()
            if self._ask_tasks:
                await asyncio.wait(set(self._ask_tasks))
            # 等在途那步在執行緒中算完，再釋放引擎
            if self.engine is not None:
                self.engine.pause()
            if self._run_task and not self._run_task.done():
                await asyncio.wait({self._run_task})
            await self._release_engine()
            self._done.set()

    async def _release_engine(self) -> None:
        """連線結束 → 放掉引擎並立即 gc.collect（引擎物件互相參照，參照計數放不掉）。"""
        global _active_session
        async with _active_lock:
            if _active_session is self:
                _active_session = None
        self.engine = None   # type: ignore[assignment]
        await asyncio.to_thread(gc.collect)

    async def _take_over(self) -> None:
        """成為唯一作用中連線：請前一個連線停下並關閉，等它完全結束、回收記憶體後才返回。"""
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
        await asyncio.to_thread(gc.collect)   # 立即回收舊引擎（大量互相參照的物件）

    async def _release_for_takeover(self) -> None:
        """被新連線接手：等在途那步算完，再關閉連線。"""
        self._replaced = True
        if self.engine is not None:   # 引擎可能已在 handle() 收尾時釋放
            self.engine.pause()   # run loop 會在目前這步算完後自然結束
        try:   # 對端可能已消失（send 卡住）→ 有上限
            await asyncio.wait_for(
                self.status("The simulator was opened in another tab/window; this one has been disconnected."),
                timeout=_SEND_GRACE_S)
        except asyncio.TimeoutError:
            logger.info("舊連線沒有回應（可能已斷線），不等它收通知")
        self._closing.set()   # 之後的 send 一律放棄（含 run loop 卡在送資料）、收訊迴圈結束
        if self._run_task and not self._run_task.done():
            await asyncio.wait({self._run_task})   # 不 cancel，見模組說明
        await self._close(TAKEOVER_CLOSE_CODE, "replaced by a new connection")

    async def _close(self, code: int, reason: str) -> None:
        """以指定 close code 關閉連線（前端依 code 決定是否自動重連）。"""
        self._closing.set()   # 先放棄卡住的 send（它握著 _send_lock），收訊迴圈也隨之結束
        try:
            async with self._send_lock:
                # 不用 wait_for：close() 會吞掉取消再等 close_timeout；只等到上限，讓它在背景結束
                t = asyncio.ensure_future(self.ws.close(code=code, reason=reason))
                t.add_done_callback(lambda t: t.cancelled() or t.exception())
                await asyncio.wait({t}, timeout=_SEND_GRACE_S)
        except Exception:  # noqa: BLE001  對端可能早已斷線
            pass

    @contextlib.asynccontextmanager
    async def _engine_access(self):
        """取得引擎獨占權：會改/逐一讀世界狀態的引擎呼叫都包在裡面。

        鎖被佔用時先告知前端在等。asyncio.Lock 是 FIFO：等待者先於 run loop 的下一步拿到鎖。
        """
        if self._engine_lock.locked():
            await self.status("Waiting for the current step to finish…")
        async with self._engine_lock:
            yield

    def _run_active(self) -> bool:
        """run loop task 還沒結束（含：已按暫停、但在途那步還在執行緒中算）。"""
        return self._run_task is not None and not self._run_task.done()

    async def _initialize_with_keepalive(self, fn: Callable[[], Any] | None = None,
                                         interval_s: float | None = None) -> None:
        """背景跑 engine.initialize（或給定的 fn，如 engine.reset），同時定期送進度，維持連線存活。
        例外照常往上拋。"""
        interval_s = interval_s or _KEEPALIVE_INTERVAL_S
        init_task = asyncio.create_task(asyncio.to_thread(fn or self.engine.initialize))
        elapsed = 0.0
        while not init_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(init_task), timeout=interval_s)
            except asyncio.TimeoutError:
                elapsed += interval_s
                await self.status(f"Initializing… ({int(elapsed)}s; first compute of a large network/fleet takes longer)")
        await init_task   # 取結果並讓 init 內的例外正常傳遞

    # ------------------------------------------------------------------
    async def _handle_control(self, action: str, value: Any) -> None:
        """處理單一控制指令；錯誤只回報前端、不結束連線（斷線＝重連後全市重新初始化）。"""
        try:
            await self._on_control(action, value)
        except Exception as e:  # noqa: BLE001
            logger.error("控制指令 %s 失敗：%s", action, e, exc_info=True)
            await self.status(f"Error: {action} failed: {e}")

    async def _on_control(self, action: str, value: Any) -> None:
        if self._replaced:   # 已被新連線接手：忽略舊分頁送來的指令
            return
        if self.engine is None:   # 重建引擎失敗後的保護（正常不會發生）
            await self.status("Error: the simulation engine is not available; reload the page.")
            return
        if action == "start" or action == "resume":
            await self._start_run()
        elif action == "pause":
            # 只設旗標：執行緒中在途的那步無法中斷，run loop 會在它算完後結束並回報 paused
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
            # 背景執行：不讓等鎖 + 慢的 LLM 呼叫卡住收訊迴圈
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
            async with self._engine_access():   # 改 engine.cfg：不在 step 進行中途切換
                self._set_mode(str(value or "rule"))
            await self.status(f"Decision core: {'LLM cognitive core' if self.cfg.use_llm else 'Rule-based'}")
        elif action == "set_ambient":
            await self._set_ambient(int(value) if value is not None else 0)
        elif action == "set_view":
            # 前端回報可視範圍（zoom + bounds）；引擎閒置時立即回推一張快照。
            # run loop 還在（即使鎖剛釋放）就只存 view、跳過快照，避免收訊迴圈排到整步之後。
            v = value or {}
            self._view_args = (v.get("zoom", 0), v.get("bounds") or {})
            self.engine.set_view(*self._view_args)   # 只存 view（單一屬性指派），不需鎖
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
            # 背景執行（同 ask）：等鎖不卡收訊迴圈
            task = asyncio.create_task(self._declare_egress_safely(self._stop_seq))
            self._ask_tasks.add(task)
            task.add_done_callback(self._ask_tasks.discard)
        # get_agent_path / snap_detector：快速唯讀查詢，不取鎖（不必等整步算完）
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

    # ------------------------------------------------------------------
    async def _start_run(self, stop_seq: int | None = None) -> None:
        """開始/繼續跑。stop_seq（宣告散場的自動開跑用）：等舊 loop 收尾期間又按了暫停/重設 → 不開跑。"""
        # while：等待期間另一個「開始」可能已開了新 loop
        while self._run_active():
            if self.engine.running:   # 已在跑
                return
            # 舊 loop 還在算最後一步：等它結束再開新的（只 resume 可能被吃掉；另開 loop 會兩步並發）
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
                # 每步在引擎鎖內：判斷是否繼續 → 算一步 → 送結果；其他操作在步與步之間插入
                async with self._engine_lock:
                    if not self.engine.running or self.engine.scheduler.finished:
                        break
                    await self.status(f"Computing step {self.engine.scheduler.cycle + 1}… (first run / route recompute can take a few minutes)")
                    state = await asyncio.to_thread(self.engine.step)
                    await self.send(state.to_message())
                await asyncio.sleep(0)   # 只讓出事件迴圈，不加延遲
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
        """停止 run loop：pause 後等在途那步算完、loop 自然結束（絕不 cancel，見模組說明）。

        呼叫端不可持有 _engine_lock（loop 收尾出分析要用）。
        """
        self._stop_seq += 1
        self.engine.pause()
        if self._run_active():
            self._quiet_stop = True   # 呼叫端接著要重新初始化：收尾不回「已暫停」
            try:
                await self.status("Waiting for the current step to finish…")
                await asyncio.wait({self._run_task})
            finally:
                self._quiet_stop = False

    async def _manual_step(self) -> None:
        """手動單步。run loop 尚未結束時拒絕（兩個 step 不可並發）。"""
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
        if self.engine.scheduler.finished:  # 手動單步走到結束 → 出分析（_send_analysis 自己取鎖）
            await self._send_analysis()

    def _reconfig_blocked(self) -> bool:
        """已開跑（執行中 / 在途的步還沒算完 / 已算過步）→ 不允許改設定重建引擎，須先 reset。"""
        return self.engine.running or self._run_active() or self.engine.scheduler.cycle > 0

    async def _rebuild_engine(self) -> None:
        """設定變更 → 換新引擎並初始化。呼叫端須持有 _engine_lock。

        先放掉舊引擎並 gc 再建新的，避免新舊並存使峰值記憶體翻倍。
        """
        self.engine = None   # type: ignore[assignment]
        await asyncio.to_thread(gc.collect)
        self.engine = self._make_engine()
        if self._view_args is not None:   # 沿用前端回報過的可視範圍（大車數時沒 view 就不畫車）
            self.engine.set_view(*self._view_args)
        await self._initialize_with_keepalive()

    async def _reset(self) -> None:
        # reset 不刪 persona 池：重用同一批人物
        await self._stop_run_task()
        if self._replaced:   # 等待期間已被接手 → 不再重新初始化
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
        """一次套用前端「套用設定」送來的所有設定，只重新初始化一次。"""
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
        """設定「跑幾個週期 / 每週期幾分鐘」（比照 set_agents：進行中先擋，改了重新初始化）。"""
        if self._reconfig_blocked():
            await self.status("Cannot change timing while running; reset first.")
            return
        ms = self.cfg.max_steps if max_steps is None else max(UI_CONFIG.steps_min, min(max_steps, UI_CONFIG.steps_max))
        sm = self.cfg.step_minutes
        if step_minutes is not None and step_minutes in UI_CONFIG.step_minutes_options:
            sm = step_minutes   # 不在允許清單就忽略，沿用原值
        self.cfg = dataclasses.replace(self.cfg, max_steps=ms, step_minutes=sm)
        async with self._engine_access():
            await self._rebuild_engine()
            await self.send(self.engine.init_payload())
        await self.status(f"Set: {ms} cycles × {sm} min/cycle")

    async def _set_ambient(self, n: int) -> None:
        """設定背景常態車數（runtime 覆寫 [ambient].count），重新初始化。模擬進行中先擋。"""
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
        """『重新生成人物』：清掉 persona 池並重新初始化（下次 LLM init 會重生整批）。"""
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
        """切換場景（圖層）：設 active → 重新初始化引擎 → 重送 init。模擬進行中先停。"""
        from .. import scenarios
        if key not in {s["key"] for s in scenarios.all_summaries()}:   # 先驗證：無效 key 不可停掉執行中的模擬
            await self.status(f"Unknown scenario: {key}")
            return
        await self._stop_run_task()   # 先等在途那步算完才切全域場景（step 執行中會讀場景）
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
        """宣告散場並開始跑（背景；錯誤只回報前端）。

        在途那步算完後才宣告（鎖 FIFO，先於 run loop 的下一步）。宣告成功且還有步數才自動開跑；
        期間又按了暫停/重設（stop_seq 變了）則不開跑。"""
        try:
            async with self._engine_access():
                if self._replaced:
                    return
                declarable = self.engine.egress_declarable()
                # require_arrivals：沒有車停在球場 → 不宣告、回 None
                fut = asyncio.ensure_future(asyncio.to_thread(self.engine.declare_egress, True))
                try:
                    msg = await asyncio.shield(fut)
                except asyncio.CancelledError:
                    # 被取消：執行緒停不了 → 先暫停，持鎖等它做完才放鎖
                    self.engine.pause()
                    await asyncio.wait({fut})
                    raise
                if msg is not None:
                    await self.status(msg)
                if self.engine.is_initialized:   # 也讓前端按鈕依最新狀態更新（含沒宣告時回到停用）
                    await self.send(self.engine.snapshot_now().to_message())
                start = declarable and self.engine.egress_declared and not self.engine.scheduler.finished
            if start and stop_seq == self._stop_seq and not self._replaced:
                await self._start_run(stop_seq)
        except Exception as e:  # noqa: BLE001
            logger.error("控制指令 declare_egress 失敗：%s", e, exc_info=True)
            await self.status(f"Error: declare_egress failed: {e}")

    async def _ask_safely(self, question: str) -> None:
        """背景問答的外框：錯誤只回報前端（比照 _handle_control），不結束連線。"""
        try:
            await self._ask(question)
        except Exception as e:  # noqa: BLE001
            logger.error("控制指令 ask 失敗：%s", e, exc_info=True)
            await self.status(f"Error: ask failed: {e}")

    async def _ask(self, question: str) -> None:
        """暫停對話查詢（唯讀）：用當前模擬狀態 + LLM 回答；LLM 不可用則回附狀態文字。"""
        if not question.strip():
            return
        async with self._engine_access():   # 只在組狀態文字時持鎖；慢的 LLM 呼叫不持鎖
            ctx = self.engine.chat_context()
        try:
            from llm_server.sim_chat import run_sim_chat
            answer = await asyncio.to_thread(run_sim_chat, ctx, question)
        except Exception as e:  # noqa: BLE001  LLM 不可用 → fallback 附狀態
            logger.warning("sim_chat 失敗：%s", e)
            answer = "(LLM temporarily unavailable; showing current simulation state)\n" + ctx
        await self.send({"type": "chat", "text": answer})

    async def _intervene(self, text: str) -> None:
        """NL 介入：解析指令 → 套用受限動作 → 回報 + 即時更新前端。"""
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
        async with self._engine_access():   # LLM 解析（上面）不持鎖；套用介入要等在途的步算完
            summary = await asyncio.to_thread(
                self.engine.apply_intervention, act["action"], act["town"], act["count"])
            await self.send({"type": "chat", "text": "🛠️ " + summary})
            await self.send(self.engine.snapshot_now().to_message())

    async def _send_analysis(self) -> None:
        """送模擬後交通分析資料給前端（分析面板）。"""
        try:
            async with self._engine_access():
                data = await asyncio.to_thread(self.engine.build_analysis)
            await self.send({"type": "analysis", **data})
        except Exception as e:  # noqa: BLE001
            logger.warning("分析資料產生失敗：%s", e)

    async def _export_gis(self, layer: str) -> None:
        """匯出 GIS 主題圖層 Shapefile（zip）→ 回下載連結。需先初始化（有路網）才能匯出。呼叫端持有引擎鎖。"""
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
        """匯出驗證 CSV（gameday 事件車 + nogameday 全 0 + 參數檔，打包 zip）。

        case = weekend / weekday（決定時間視窗起點與檔名）。需先初始化且已跑過至少一步。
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
        """探測各 vLLM 是否在線（GET /v1/models，會發 HTTP → 放執行緒，不卡事件迴圈）。"""
        try:
            from llm_server import model_registry
            await asyncio.to_thread(model_registry.refresh_availability)
        except Exception as e:  # noqa: BLE001  探測失敗不影響初始化
            logger.warning("vLLM 可用性探測失敗：%s", e)

    async def _send_llm_models(self) -> None:
        """回推目前模型 + 各模型可用性 → 前端重繪下拉（切換被拒時下拉會切回原模型）。"""
        await self.send({"type": "llm_models", "llm": self.engine._llm_init_info()})

    async def _set_llm(self, value: dict) -> None:
        """切換 vLLM 模型（模型名、endpoint、max_model_len 一起切）。

        先探測該模型的 vLLM 是否在線；不在線則保留原模型並告知（否則每批都失敗、靜默退回規則式）。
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
        avail = await asyncio.to_thread(model_registry.refresh_availability)   # 順便更新另一個的狀態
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
        # 切換 rule/llm 決策核心；engine.cfg 與 session cfg 同步
        self.cfg = dataclasses.replace(self.cfg, use_llm=(mode == "llm"))
        self.engine.cfg = self.cfg
