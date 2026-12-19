"""agent.py — 車輛 agent 資料模型。

欄位：identity / action_mode 偏好 / 旅程狀態 / 感知狀態 / API & memory。
只持有狀態與狀態轉換（套用 action_mode、記錄 memory、組 payload），不依賴 networkx；
路徑規劃與移動由 ``simulation`` 驅動，使 domain 層可純單元測試。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..config import MemoryConfig, PerceptionContextConfig, SimulationConfig
from .events import RouteStatus

# ---------------------------------------------------------------------------
# 旅次記憶的「質性標籤」設計常數（與 prompt 語意綁定，不從 TOML 調整；
# 調整的是 MemoryConfig 的數值門檻）。詳見 docs/MEMORY_zh-TW.md。
# ---------------------------------------------------------------------------
FEEL_SMOOTH = "smooth"
FEEL_NORMAL = "normal"
FEEL_CONGESTED = "congested"

MOVED_FORWARD = "前進中"
MOVED_SLOW = "緩慢"
MOVED_STALLED = "停滯"

SMOOTH_GOOD = "順暢"
SMOOTH_MID = "中等"
SMOOTH_ROUGH = "不順"

# trip_summary 句型：整趟順暢度 → 一句敘述
_SMOOTHNESS_PHRASE = {
    SMOOTH_GOOD: "mostly smooth",
    SMOOTH_MID: "stop-and-go throughout",
    SMOOTH_ROUGH: "congested for most of the trip",
}

# 環境感知標籤（送 LLM 的當下環境；與 prompt 語意綁定，門檻在 PerceptionContextConfig）
SPEED_FREE = "自由流"
SPEED_SLOW = "略慢"
SPEED_JAM = "壅塞緩行"
SPEED_ARRIVED = "已抵達"
AHEAD_CLEAR = "前方順暢"


def _traffic_feel(proxy: float, is_crowded: bool, cfg: MemoryConfig) -> str:
    """當步壅塞感：congestion_proxy（或 is_crowded 旗標）→ 順暢/普通/壅塞。"""
    if proxy >= cfg.feel_congested_proxy or is_crowded:
        return FEEL_CONGESTED
    if proxy >= cfg.feel_normal_proxy:
        return FEEL_NORMAL
    return FEEL_SMOOTH


def _moved_label(dist_moved_m: float, step_minutes: int, cfg: MemoryConfig) -> str:
    """當步移動感：用「有效速度（km/h）＝實際位移÷週期時間」判定 停滯/緩慢/前進中。

    用速度而非每步公尺數 → 與每步分鐘數無關；等紅燈/卡死（位移≈0）判為停滯。
    """
    eff_kmh = (dist_moved_m / 1000.0) / (step_minutes / 60.0) if step_minutes > 0 else 0.0
    if eff_kmh < cfg.moved_stalled_kmh:
        return MOVED_STALLED
    if eff_kmh < cfg.moved_slow_kmh:
        return MOVED_SLOW
    return MOVED_FORWARD


def _smoothness_label(avg_proxy: float, cfg: MemoryConfig) -> str:
    """整趟順暢度：整趟平均 congestion_proxy → 順暢/中等/不順。"""
    if avg_proxy >= cfg.smoothness_rough_proxy:
        return SMOOTH_ROUGH
    if avg_proxy >= cfg.smoothness_mid_proxy:
        return SMOOTH_MID
    return SMOOTH_GOOD


def _where_label(town: str, road_name: str, road_id: str) -> str:
    """地點到「行政區・路名」粒度；路名為空逐階退到行政區 / road_id。"""
    if town and road_name:
        return f"{town}・{road_name}"
    if town:
        return town
    return road_name or road_id or "未知位置"


def _km_label(distance_m: float, decimals: int) -> str:
    return f"約 {distance_m / 1000:.{decimals}f} 公里"


def speed_status_label(speed_kmh: float, limit_kmh: float, cfg: PerceptionContextConfig) -> str:
    """速度感：speed/速限比 → 自由流/略慢/壅塞緩行（給 LLM 判斷是否在爬）。"""
    if limit_kmh <= 0:
        return SPEED_FREE
    ratio = speed_kmh / limit_kmh
    if ratio >= cfg.speed_free_ratio:
        return SPEED_FREE
    if ratio >= cfg.speed_slow_ratio:
        return SPEED_SLOW
    return SPEED_JAM


def road_ahead_label(distance_m: float, road_name: str) -> str:
    """前方壅塞點描述（distance_m＝距離該壅塞段的公尺）。legacy 引擎用（沿路徑掃描）。"""
    where = road_name or "前方路段"
    return f"前方約 {distance_m / 1000:.1f} 公里後壅塞（{where}）"


def road_ahead_next_label(road_name: str) -> str:
    """下一條 OSM 路段壅塞的質性描述（UXsim 後端用：只看即將進入的下一條路）。"""
    return f"下一條路壅塞（{road_name or '前方路段'}）"


def clean_highway(highway: str) -> str:
    """OSM highway tag 可能是 list 字串表示，取第一個關鍵字。"""
    return highway.split(",")[0].strip().strip("[]'\" ") if highway else ""


@dataclass
class VehicleAgent:
    """單一車輛 agent。"""

    # === identity ===
    agent_id: str
    profile_name: str = ""
    # persona 池索引（init 時由 profile_pool.assign_to_agents 設定）：persona 依此取，不依名字（池內有同名）
    persona_index: int | None = None
    # 角色：event＝去事件地點（球場）的事件車流（可用 LLM 核心）；
    #       ambient＝不指定事件終點的常態背景車流（一律規則式、無記憶；見 docs/AMBIENT_zh-TW.md）。
    role: str = "event"

    # === 旅程起訖 ===
    origin_town: str = ""
    destination_town: str = ""
    vehicle_type: str = "car"

    # === action_mode（mode 名稱 + 一組移動偏好權重；權重/旗標僅 legacy 引擎使用）===
    action_mode: str = "fast"
    desired_speed: float = 40.0          # km/h
    speed_car_preference: float = 45.0
    speed_moto_preference: float = 35.0
    road_type_preference: list[str] = field(default_factory=list)
    route_randomness: float = 0.15
    comfort_weight: float = 0.20
    time_weight: float = 0.45
    distance_weight: float = 0.25
    capacity_weight: float = 0.10
    # action_mode 路徑策略旗標（由 ACTION_MODE_PROFILES 套用；預設關閉＝純最短路徑）
    congestion_penalty: float = 0.0
    avoid_threshold: float = 1.0
    road_class_bias: float = 0.0
    recompute_on_crowded: bool = True
    custom_params: dict[str, Any] = field(default_factory=dict)

    # === 旅程狀態 ===
    route_status: RouteStatus = RouteStatus.CREATED
    waiting_for_origin: bool = False     # True＝尚未進場（分批出發、未到 departure_cycle）；不移動/不算流量/不顯示
    next_road_id: str = "calculating"
    departure_cycle: int = 0             # 進場（開始移動）的週期；分批出發用，0＝開場即出發

    # === 散場（egress）階段（詳見 docs/EGRESS_zh-TW.md）===
    # phase：ingress（往球場）→ dwell（抵達球場停留）→ egress（往家）→ home（已返家）。
    phase: str = "ingress"
    home_node: str | None = None         # 散場目的地節點（出生時設：居住地或出生地）
    home_town: str = ""                  # 散場目的地行政區（顯示/分析用）
    egress_cycle: int | None = None      # 排定的離場週期（宣告散場後錯開分派）
    egress_start_cycle: int | None = None  # 散場那一腿開始移動的週期（量散場旅時）
    egress_arrival_cycle: int | None = None  # 散場抵達家的週期
    # 整趟行走軌跡（點 agent 看路徑用；只對事件車記錄，進場→散場連續累積）
    visited_nodes: list[str] = field(default_factory=list)  # 實際走過的節點序列
    egress_path_split: int = 0            # visited_nodes 中散場起點的索引（前端分段上色用）

    # === 路網位置（公尺座標 EPSG:3826）===
    x: float = 0.0
    y: float = 0.0
    current_node: str | None = None
    destination_node: str | None = None
    current_path: list[str] = field(default_factory=list)
    path_index: int = 0
    edge_progress: float = 0.0          # 已在「目前這條邊」上前進的公尺（支援跨步在長邊上推進）
    current_road_id: str = ""
    current_road_name: str = ""          # 由 engine 從 Road.road_name 帶入（OSM NAME，可能為空）
    current_road_class: str = ""         # 由 engine 從 Road.highway 帶入並清理（primary/secondary/...）
    current_town: str = ""

    # === 感知與移動狀態 ===
    speed_kmh: float = 40.0
    perception_radius: float = 300.0
    is_crowded: bool = False
    waiting_at_signal: bool = False      # 本步是否停在號誌路口等紅燈（由 engine 號誌 gating 設定）
    arrival_cycle: int | None = None     # 抵達的週期（首次抵達時設定一次；供旅行時間分析）
    distance_moved_last_step: float = 0.0
    distance_to_destination: float = 0.0
    nearby_agent_count: int = 0
    congestion_proxy: float = 0.0
    selected_action: str = "none"
    decision_reason: str = ""            # 決策核心選擇此 action_mode 的原因（前端顯示）
    last_decision_cycle: int | None = None  # 上次「重新決策」的週期（前端 inspect / 決策日誌用）
    last_reroute_cycle: int = -(10**9)      # 上次「重算路徑」的週期（reroute cooldown 用；預設極小＝首次必可重算）

    # === 送 LLM 的環境感知質性標籤（由 engine 每步算好填入；詳見 docs/ENVIRONMENT_zh-TW.md）===
    traffic_here: str = ""               # 腳下壅塞感（順暢/普通/壅塞）
    speed_status: str = ""               # 速度感（自由流/略慢/壅塞緩行）
    road_ahead: str = ""                 # 前方路況（沿路徑往前看固定距離）

    # === API & memory ===
    # 單一旅次記憶：running 的 ``summary``（確定性模板）+ 少量聚合量，每步由累積器重算。
    # 詳見 docs/MEMORY_zh-TW.md。
    memory: dict[str, Any] = field(default_factory=dict)
    api_status: str = "not_sent"
    warning_message: str = ""

    # --- 事件觸發決策狀態（規模化用，內部狀態）---
    _prev_congestion_signal: bool = field(default=False, repr=False)  # 上一步是否有壅塞訊號（算上升緣）
    _decision_cooldown_until: int = field(default=0, repr=False)       # 此 cycle 前不重複觸發

    # --- LTM 滾動累積器（內部狀態，不外送 LLM）---
    _start_cycle: int | None = field(default=None, repr=False)
    _prev_mode: str = field(default="", repr=False)
    _prev_distance: float | None = field(default=None, repr=False)
    _mode_switch_count: int = field(default=0, repr=False)
    _congested_spots: list[str] = field(default_factory=list, repr=False)
    _smoothness_sum: float = field(default=0.0, repr=False)
    _smoothness_n: int = field(default=0, repr=False)

    # ------------------------------------------------------------------
    # 工廠：以 config 預設值建立
    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, agent_id: str, cfg: SimulationConfig) -> "VehicleAgent":
        return cls(
            agent_id=agent_id,
            vehicle_type=cfg.default_vehicle_type,
            destination_town=cfg.destination_town_name,
            desired_speed=cfg.default_desired_speed_kmh,
            speed_car_preference=cfg.default_speed_car_kmh,
            speed_moto_preference=cfg.default_speed_moto_kmh,
            road_type_preference=list(cfg.default_road_type_preference),
            route_randomness=cfg.default_route_randomness,
            comfort_weight=cfg.default_comfort_weight,
            time_weight=cfg.default_time_weight,
            distance_weight=cfg.default_distance_weight,
            capacity_weight=cfg.default_capacity_weight,
            perception_radius=cfg.perception_radius_m,
            speed_kmh=cfg.default_desired_speed_kmh,
        )

    # ------------------------------------------------------------------
    # action_mode 套用
    # ------------------------------------------------------------------
    def apply_action_mode(self, payload: dict[str, Any] | str | None) -> None:
        """從決策回應套用 action_mode；缺少的欄位保留原值。

        接受兩種形式：
        - 字串：視為 mode 名稱（例如 "fast"）→ 套用 ACTION_MODE_PROFILES 對應的數值與路徑策略。
        - dict：含 mode_name / move_speed / 各權重等。先依名稱套用 profile
          當基準，再讓 dict 內明確給的數值欄位覆寫（LLM 可細調）。
        """
        if payload is None:
            return
        if isinstance(payload, str):
            self.action_mode = payload or self.action_mode
            self._apply_named_profile(self.action_mode)
            return

        if "mode_name" in payload:
            self.action_mode = str(payload["mode_name"])
            self._apply_named_profile(self.action_mode)
        elif "mode" in payload:
            self.action_mode = str(payload["mode"])
            self._apply_named_profile(self.action_mode)

        _set = self._maybe_set_float
        _set(payload, "move_speed", "desired_speed")
        _set(payload, "speed_car", "speed_car_preference")
        _set(payload, "speed_moto", "speed_moto_preference")
        _set(payload, "route_randomness", "route_randomness")
        _set(payload, "comfort_weight", "comfort_weight")
        _set(payload, "time_weight", "time_weight")
        _set(payload, "distance_weight", "distance_weight")
        _set(payload, "capacity_weight", "capacity_weight")
        if "custom_params" in payload and isinstance(payload["custom_params"], dict):
            self.custom_params = dict(payload["custom_params"])

    def _maybe_set_float(self, payload: dict[str, Any], key: str, attr: str) -> None:
        if key in payload:
            try:
                setattr(self, attr, float(payload[key]))
            except (TypeError, ValueError):
                pass

    def _apply_named_profile(self, mode_name: str) -> None:
        """依 mode 名稱套用 ACTION_MODE_PROFILES 的數值與路徑策略；查無此名則不動。"""
        from ..config import ACTION_MODE_PROFILES

        prof = ACTION_MODE_PROFILES.get(mode_name)
        if prof is None:
            return
        self.desired_speed = prof.desired_speed_kmh
        self.time_weight = prof.time_weight
        self.distance_weight = prof.distance_weight
        self.comfort_weight = prof.comfort_weight
        self.capacity_weight = prof.capacity_weight
        self.congestion_penalty = prof.congestion_penalty
        self.avoid_threshold = prof.avoid_threshold
        self.road_class_bias = prof.road_class_bias
        self.recompute_on_crowded = prof.recompute_on_crowded
        self.route_randomness = prof.route_randomness

    def apply_vehicle_type(self, requested: str) -> None:
        """套用車種；正規化為 "car"/"motorcycle"。相容英文輸入與舊中文值（機車/汽車）。"""
        if not requested:
            return
        low = requested.lower()
        if "機車" in requested or any(k in low for k in ("motorcycle", "motorbike", "scooter", "moped")):
            self.vehicle_type = "motorcycle"
        elif "汽車" in requested or any(k in low for k in ("car", "automobile", "sedan")):
            self.vehicle_type = "car"

    # ------------------------------------------------------------------
    # 權重輸出（給 routing 用）
    # ------------------------------------------------------------------
    def routing_weights(self) -> dict[str, float]:
        """回傳給路徑規劃使用的權重（time/distance/comfort/capacity）。"""
        return {
            "time": self.time_weight,
            "distance": self.distance_weight,
            "comfort": self.comfort_weight,
            "capacity": self.capacity_weight,
        }

    def routing_strategy(self) -> dict[str, Any]:
        """回傳 find_path 用的完整策略：四個權重 + action_mode 路徑策略旗標 + 分散用 salt。"""
        return {
            **self.routing_weights(),
            "congestion_penalty": self.congestion_penalty,
            "avoid_threshold": self.avoid_threshold,
            "road_class_bias": self.road_class_bias,
            "randomness": self.route_randomness,
            "salt": self.agent_id,
        }

    # ------------------------------------------------------------------
    # payload（送 LLM 決策用）
    # ------------------------------------------------------------------
    def build_action_mode_payload(self) -> dict[str, Any]:
        return {
            "mode_name": self.action_mode,
            "move_speed": self.desired_speed,
            "speed_car": self.speed_car_preference,
            "speed_moto": self.speed_moto_preference,
            "road_type_preference": list(self.road_type_preference),
            "route_randomness": self.route_randomness,
            "comfort_weight": self.comfort_weight,
            "time_weight": self.time_weight,
            "distance_weight": self.distance_weight,
            "capacity_weight": self.capacity_weight,
            "custom_params": dict(self.custom_params),
        }

    def build_environment_payload(self) -> dict[str, Any]:
        """agent 當下局部環境（質性、給 LLM 判斷用）。

        欄位由 engine 每步算好填入（traffic_here / speed_status / road_ahead）；
        此處只組裝、不含裸 congestion_proxy。詳見 docs/ENVIRONMENT_zh-TW.md。
        """
        return {
            "current_town": self.current_town,
            "current_road": self._current_road_label(),
            "route_status": str(self.route_status),
            "traffic_here": self.traffic_here,
            "speed_status": self.speed_status,
            "road_ahead": self.road_ahead,
            "nearby_agent_count": self.nearby_agent_count,
            "distance_to_destination_m": round(self.distance_to_destination),
        }

    def _current_road_label(self) -> str:
        """目前道路 → 「路名（等級）」；路名空逐階退到等級 / road_id。"""
        name, cls = self.current_road_name, self.current_road_class
        if name and cls:
            return f"{name}（{cls}）"
        if name:
            return name
        if cls:
            return f"（{cls}）"
        return self.current_road_id or "—"

    def build_api_payload(self) -> dict[str, Any]:
        """每 step 的 agent 狀態 payload（in-process 傳給 llm_server 決策 pipeline）。"""
        return {
            "agent_id": self.agent_id,
            "agent_name": self.profile_name,
            "origin_town": self.origin_town,
            "destination_town": self.destination_town,
            "action_mode": self.action_mode,
            "vehicle_type": self.vehicle_type,
            "environment": self.build_environment_payload(),
            "memory": self.memory,
        }

    # ------------------------------------------------------------------
    # 旅次記憶更新
    # ------------------------------------------------------------------
    def update_memory(self, cycle: int, step_minutes: int, cfg: MemoryConfig) -> None:
        """以累積器確定性重算**單一 memory**（每步呼叫一次；只給事件車）。

        running 的旅次印象 ``summary``（確定性模板每步重算）+ 當下印象 + 少量聚合量；
        全程不含隨機，維持同 seed 同軌跡。
        """
        feel = _traffic_feel(self.congestion_proxy, self.is_crowded, cfg)
        where = _where_label(self.current_town, self.current_road_name, self.current_road_id)
        closer = (
            self._prev_distance is not None
            and self.distance_to_destination < self._prev_distance - 1e-6
        )
        arrived = self.route_status == RouteStatus.ARRIVED

        # --- 滾動更新累積器 ---
        if self._start_cycle is None:
            self._start_cycle = cycle
        if self._prev_mode and self.action_mode != self._prev_mode:
            self._mode_switch_count += 1
        if feel == FEEL_CONGESTED and where not in self._congested_spots \
                and len(self._congested_spots) < cfg.congested_spots_max:
            self._congested_spots.append(where)
        self._smoothness_sum += self.congestion_proxy
        self._smoothness_n += 1
        self._prev_mode = self.action_mode
        self._prev_distance = self.distance_to_destination

        elapsed_steps = cycle - self._start_cycle + 1
        avg_proxy = self._smoothness_sum / max(self._smoothness_n, 1)
        summary = self._compose_summary(elapsed_steps, step_minutes, avg_proxy, closer, arrived, cfg)

        # --- 單一 memory：旅次印象 summary + 當下印象 + 聚合量（固定大小）---
        self.memory = {
            "summary": summary,
            "step": cycle,
            "where": where,
            "traffic_feel": feel,
            "mode_used": self.action_mode,
            "moved": _moved_label(self.distance_moved_last_step, step_minutes, cfg),
            "getting_closer": bool(closer),
            "remaining": _km_label(self.distance_to_destination, cfg.distance_decimals),
            "elapsed": f"約 {elapsed_steps * step_minutes} 分鐘（{elapsed_steps} 步）",
            "congested_spots": list(self._congested_spots),
            "mode_switches": self._mode_switch_count,
            "overall_smoothness": _smoothness_label(avg_proxy, cfg),
        }

    def begin_egress_leg(self, cycle: int, carry_memory: bool = False) -> None:
        """切到散場那一腿。

        - ``egress_start_cycle`` 與 ``egress_path_split`` 一律設定（散場旅時分析、整趟路徑分段用），
          不受 carry_memory 影響。
        - carry_memory=True（跨旅次記憶）：保留進場累積的記憶與累積器，讓散場決策看得到進場經驗。
        - carry_memory=False：重置累積器與 memory，使兩段獨立量測（ablation 對照）。
        """
        self.egress_start_cycle = cycle
        self.egress_path_split = len(self.visited_nodes)
        if carry_memory:
            return
        self._start_cycle = None
        self._prev_distance = None
        self._prev_mode = ""
        self._mode_switch_count = 0
        self._congested_spots = []
        self._smoothness_sum = 0.0
        self._smoothness_n = 0
        self.memory = {}

    def _compose_summary(
        self, elapsed_steps: int, step_minutes: int, avg_proxy: float,
        closer: bool, arrived: bool, cfg: MemoryConfig,
    ) -> str:
        """以累積器確定性拼出一段繁體中文旅次摘要（模板生成）。"""
        parts = [f"From {self.origin_town or 'origin'} to {self.destination_town or 'destination'}"]
        parts.append(_SMOOTHNESS_PHRASE[_smoothness_label(avg_proxy, cfg)])
        if self._congested_spots:
            parts.append("hit congestion around " + ", ".join(self._congested_spots))
        if self._mode_switch_count > 0:
            parts.append(f"switched strategy {self._mode_switch_count} time(s), now using \"{self.action_mode}\"")
        if arrived:
            parts.append("now arrived at the destination")
        else:
            parts.append("approaching the destination" if closer else "progress is slow")
        parts.append(f"traveled ~{elapsed_steps * step_minutes} min")
        return "; ".join(parts) + "."
