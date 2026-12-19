"""UXsimEngine.reset() 回歸測試：reset 後必須能繼續 step（不可留下 is_initialized=True 但 _world=None）。

舊 bug：UXsimEngine.reset() 先 super().reset()（內部呼叫 initialize → 已建好新 World），
**之後**才把 _world/_veh/_link_by_road/_roads_by_id 等清成空 → 下一次 step() 丟
RuntimeError('UXsim 引擎尚未初始化')。前端 Reset / 重產人物 / 切換場景都走 reset()。

⚠ 刻意在 **dev-crop 小網路**上跑真引擎（同 test_logging_off_equiv.py 的做法），不建全台南 World（~9GB、數分鐘）。
"""

from __future__ import annotations

import dataclasses

import pytest

from llm_abm_simulator import config
from llm_abm_simulator.config import DEFAULT_CONFIG

pytest.importorskip("uxsim")

CROP_KM = 1.5   # 球場周邊小網路：建 World 快，仍有足夠節點讓事件車建車


@pytest.fixture
def ux_engine(monkeypatch):
    """小網路 UXsimEngine（未 initialize）。環境變數覆寫一律移除，確保用本測試的 crop/deltan。"""
    from llm_abm_simulator.simulation.uxsim_engine import UXsimEngine
    monkeypatch.delenv("UXSIM_DEV_CROP_KM", raising=False)
    monkeypatch.delenv("UXSIM_DELTAN", raising=False)
    monkeypatch.setattr(config, "UXSIM_CONFIG",
                        dataclasses.replace(config.UXSIM_CONFIG, dev_crop_km=CROP_KM))
    cfg = dataclasses.replace(DEFAULT_CONFIG, nb_agents=8, max_steps=6, step_minutes=5,
                              use_llm=False, seed=42)
    return UXsimEngine(cfg)


def test_reset_then_step_does_not_raise(ux_engine):
    eng = ux_engine
    eng.initialize()
    assert eng._world is not None and eng._veh, "前置：小網路上應有建好的 World 與車"
    eng.step()
    eng.step()
    old_world = eng._world

    eng.reset()

    # reset 後：仍為已初始化，且 UXsim 後端是「新的」World（不是被清空、也不是沿用舊的）
    assert eng.is_initialized
    assert eng._world is not None, "reset 後 _world 不可為 None（否則下一步 step 會丟 RuntimeError）"
    assert eng._world is not old_world
    assert eng._link_by_road and eng._roads_by_id
    assert eng._veh, "reset 後應為新 agents 重新建車"
    # 車 handle 必須屬於新 World（舊 World 的車不可殘留）
    assert all(v.W is eng._world for v in eng._veh.values())
    # 本次 run 的差分/改道/重生狀態歸零
    assert eng._veh_prog == {}
    assert eng._injected == {}
    assert eng._reroute_cycle == {}
    assert eng._respawn_count == {}

    snap = eng.step()   # 舊 bug：RuntimeError('UXsim 引擎尚未初始化')
    assert snap.cycle == 1, "reset 後週期應從 1 重新開始"


def test_reset_twice_then_step(ux_engine):
    eng = ux_engine
    eng.initialize()
    eng.step()
    eng.reset()
    eng.reset()   # 連按兩次 Reset（前端可能發生）
    assert eng.is_initialized and eng._world is not None
    assert eng.step().cycle == 1
    assert eng.step().cycle == 2


def test_reset_is_deterministic(ux_engine):
    """reset 後同 seed → 與第一次 run 的第一步完全一致（reset 不殘留上一輪狀態）。"""
    eng = ux_engine
    eng.initialize()
    first = [(a.agent_id, round(a.x, 2), round(a.y, 2), str(a.route_status))
             for a in eng.step().agents]
    eng.step()
    eng.reset()
    again = [(a.agent_id, round(a.x, 2), round(a.y, 2), str(a.route_status))
             for a in eng.step().agents]
    assert first == again


def test_reset_clears_previous_decision_log(ux_engine):
    """reset 後、第一步前的快照（如前端 set_view → snapshot_now）不可帶上一輪最後一步的決策日誌。"""
    eng = ux_engine
    eng.initialize()
    eng.step()
    eng._decision_log = [{"agent_id": "stale", "cycle": 99}]   # 模擬上一輪留下的決策日誌
    eng._decision_health = {"triggered": 1, "decided": 1, "fallback": 0, "source": "llm"}
    eng._rag_provenance = [{"source": "stale"}]
    eng.reset()
    assert eng._decision_log == []
    assert eng._decision_health == {}
    assert eng._rag_provenance == []



def test_reset_releases_previous_world_before_building_new(ux_engine, monkeypatch):
    """建新 World 的當下，舊 World 必須已釋放（全市 World ~9GiB；reset 時兩份並存 = 記憶體翻倍）。"""
    import gc
    import weakref
    eng = ux_engine
    eng.initialize()
    eng.step()
    old_ref = weakref.ref(eng._world)
    seen = []
    orig_build = type(eng)._build_world_and_vehicles

    def _spy(self):
        seen.append(old_ref() is None)   # 測試不手動 gc：檢查引擎自己是否已放掉舊 World
        orig_build(self)

    monkeypatch.setattr(type(eng), "_build_world_and_vehicles", _spy)
    # 關掉自動 gc：小網路上自動 gc 常「剛好」先跑掉，全市規模（少量巨大 numpy 陣列）則不保證
    # → 這裡驗的是引擎自己在建新 World 前主動回收（World 有循環參照，只靠引用計數放不掉）。
    gc.disable()
    try:
        eng.reset()
    finally:
        gc.enable()
    assert seen == [True], "建新 World 時舊 World 仍存活（_veh / _link_by_road 未清或未回收）"
    assert eng.step().cycle == 1


def test_legacy_reset_clears_previous_decision_log(small_config):
    """legacy 引擎走同一個 SimulationEngine.initialize → 同樣不帶上一輪決策日誌，且 reset 後照常 step。"""
    from llm_abm_simulator.simulation.engine import SimulationEngine
    eng = SimulationEngine(small_config)
    eng.initialize()
    eng.step()
    eng._decision_log = [{"agent_id": "stale", "cycle": 99}]
    eng._decision_health = {"triggered": 1, "decided": 1, "fallback": 0, "source": "llm"}
    eng._rag_provenance = [{"source": "stale"}]
    eng.reset()
    assert (eng._decision_log, eng._decision_health, eng._rag_provenance) == ([], {}, [])
    assert eng.step().cycle == 1
