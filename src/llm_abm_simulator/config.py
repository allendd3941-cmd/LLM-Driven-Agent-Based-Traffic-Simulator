"""config.py — 模擬器參數的型別化 schema 與載入器。

**可調整參數的唯一真實來源是 ``config/simulation.toml``**（人類可編輯、可寫註解）。
本檔負責：(1) 用 dataclass 定義型別化 schema 與「程式碼預設值」（TOML 缺值時的 fallback）；
(2) 用 Python 內建 ``tomllib`` 載入 TOML 並覆寫成 ``DEFAULT_CONFIG`` / ``UI_CONFIG`` /
``HIGHWAY_SPECS``。TOML 的 key 名稱與此處 dataclass 欄位名一一對應。
"""

from __future__ import annotations

import dataclasses
import logging
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 專案路徑（src/llm_abm_simulator/config.py → 專案根目錄上溯三層）
# ---------------------------------------------------------------------------
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent

DATA_DIR = PROJECT_ROOT / "data"        # 所有資料集中於此（GIS 原始資料 + 衍生路網）
GIS_DIR = DATA_DIR / "gis"              # GIS 原始資料
OUTPUT_DIR = PROJECT_ROOT / "output"    # runtime artifact（persona 池等），gitignored
FRONTEND_DIR = PROJECT_ROOT / "simulation_web" / "frontend"
CONFIG_TOML = PROJECT_ROOT / "config" / "simulation.toml"   # 使用者可編輯的參數檔

# GIS 來源檔（路網不用 shapefile，改由 OSM/synthetic 建）
TOWN_SHP = GIS_DIR / "TOWN_MOI_1140318_3826.shp"
# 球場固定終點：優先用較精準的 _accurate（若存在），否則用 _point。
STADIUM_SHP = (GIS_DIR / "亞太棒球場_accurate.shp") if (GIS_DIR / "亞太棒球場_accurate.shp").exists() \
    else (GIS_DIR / "亞太棒球場_point.shp")
# OSM 下載邊界＝TOWN_MOI 縣界 union（全台南市）。
TOWN_POPULATION_CSV = GIS_DIR / "town_population.csv"   # 各區人口（重力模型需求生成；近似值可替換）
ROAD_GRAPHML = DATA_DIR / "tainan_roads.graphml"   # OSM 路網快取（gitignored；首次執行以 OSMnx 自動建）
VALIDATION_CAMERAS_CSV = DATA_DIR / "validation_cameras.csv"   # 驗證用真實監視器點位（預設偵測器）

# CRS：TOWN_MOI 與球場 point 皆為 EPSG:3826（TWD97 TM Taiwan，公尺）。
# 距離/空間運算一律使用公尺投影座標；前端地圖使用 WGS84。
CRS_METRIC = "EPSG:3826"
CRS_WGS84 = "EPSG:4326"

# 三種 action mode（與 llm_server decision prompt 一致）。只保留能用 UXsim 既有選路參數實現的模式：
# UXsim 唯一方向來源是最短時間樹，沒有路型/距離成本，故無「偏好大路」或「最短距離」模式。
ACTION_MODES = ("fast", "tolerate_congestion", "avoid_congestion")
VEHICLE_TYPES = ("car", "motorcycle")

# 台南市 37 個行政區（mock profile 生成用；以 TOWN_MOI 實際載入為準，此處為 fallback）
TAINAN_DISTRICTS = (
    "中西區", "東區", "南區", "北區", "安平區", "安南區",
    "永康區", "歸仁區", "新化區", "左鎮區", "玉井區", "楠西區",
    "南化區", "仁德區", "關廟區", "龍崎區", "官田區", "麻豆區",
    "佳里區", "西港區", "七股區", "將軍區", "學甲區", "北門區",
    "新營區", "後壁區", "白河區", "東山區", "六甲區", "下營區",
    "柳營區", "鹽水區", "善化區", "大內區", "山上區", "新市區", "安定區",
)


@dataclass(frozen=True)
class SimulationConfig:
    """單次模擬的完整參數集合（不可變）。"""

    # === 模擬時間 ===
    max_steps: int = 36
    step_minutes: int = 5

    # === agent 規模與起訖 ===
    nb_agents: int = 10
    destination_town_name: str = "安定區"   # 球場 point 載入失敗時的 fallback 終點
    default_origin_town: str = "東區"        # 解析失敗時的 fallback 生成行政區
    county_name: str = "臺南市"

    # === 感知 / 移動 / 抵達 ===
    perception_radius_m: float = 300.0
    arrival_distance_threshold_m: float = 50.0   # 抵達容差（公尺）；僅 legacy 引擎用（UXsim 抵達＝走到終點節點）
    # 球場「抵達圈」半徑（公尺）：事件車終點分散到圈內節點（周邊停車場/入口），避免全擠單一節點；
    # 圈內無節點 → 退回單一球場節點。
    arrival_radius_m: float = 800.0
    # 每車從離出發地最近的 K 個圈內節點中以穩定 hash 挑一個（分散同方向車流）；K=1＝只挑最近。
    arrival_gates_per_car: int = 5
    crowded_speed_factor: float = 0.55
    missing_road_speed_cap_kmh: float = 40.0
    crowded_road_threshold: float = 0.5          # congestion_proxy ≥ 此值視為壅塞（觸發重決/重算；UXsim 避塞集合）
    nearby_mode: str = "grid"                    # 鄰近車數估法："grid"（空間網格近似、O(n)）|"exact"（精確全比對、O(n²)）
    town_mode: str = "node"                      # current_town 估法："node"（所在節點所屬區、O(1)）|"exact"（精確位置、O(車數×區數)）

    # === 預設移動偏好 ===
    default_vehicle_type: str = "car"
    default_desired_speed_kmh: float = 40.0
    default_speed_car_kmh: float = 45.0
    default_speed_moto_kmh: float = 35.0
    default_route_randomness: float = 0.15
    default_comfort_weight: float = 0.20
    default_time_weight: float = 0.45
    default_distance_weight: float = 0.25
    default_capacity_weight: float = 0.10
    default_road_type_preference: tuple[str, ...] = ("primary", "secondary", "tertiary", "residential")

    # === 道路壅塞估計與權重 ===
    active_road_min_flow: int = 1
    road_flow_high_threshold: int = 8            # 視覺化：紅色門檻
    road_flow_medium_threshold: int = 3          # 視覺化：橘色門檻

    # === 決策模式 ===
    # LLM 決策在本進程直呼 llm_server pipeline（run_perception / run_decision_making）。
    use_llm: bool = False                        # 程式碼 fallback；實際預設取自 [llm].use_llm（true＝LLM 核心）

    # === 可重現性 ===
    seed: int = 42

    # === 路網來源（graphml → OSM 下載 → synthetic）===
    allow_osm_download: bool = True              # graphml 不存在時是否以 OSMnx 下載並存檔
    synthetic_grid_size: int = 12                # synthetic fallback 網格邊長節點數


@dataclass(frozen=True)
class UIConfig:
    """前端控制範圍（對應 TOML ``[ui]``）。同時驅動後端 clamp 與前端 slider。"""

    speed_min: float = 0.5
    speed_max: float = 5.0
    speed_step: float = 0.5
    speed_default: float = 1.0
    agents_min: int = 5
    agents_max: int = 80        # 同時是後端 set_agents 的 clamp 上限
    agents_step: int = 5
    # 車數 > render_individual_max 時依 zoom/可視範圍裁切（見 engine._visible_agents）。
    render_individual_max: int = 1500
    agent_min_zoom: int = 14
    queue_render: bool = True   # 停在節點的車沿進場道錯開顯示（只改畫面）
    # 時間控制（改了需重設）
    steps_min: int = 6
    steps_max: int = 240
    steps_step: int = 6
    step_minutes_options: tuple[int, ...] = (1, 2, 5, 10)

    def to_payload(self) -> dict[str, Any]:
        """給 engine.init_payload 下發前端（key 與前端 slider 屬性對應）。"""
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class MemoryConfig:
    """agent 旅次記憶（單一 ``memory``）的可調門檻（對應 TOML ``[memory]``）。

    量化感知 → 質性標籤的數值門檻；標籤文字定義在 domain/agent.py（與 prompt 綁定）。
    詳見 docs/MEMORY_zh-TW.md。
    """

    # --- traffic_feel：當步壅塞感（congestion_proxy 介於 0..1）---
    feel_congested_proxy: float = 0.6    # proxy ≥ 此值（或 is_crowded）→「壅塞」
    feel_normal_proxy: float = 0.3       # proxy ≥ 此值 →「普通」；否則「順暢」

    # --- moved：當步移動感（用「有效速度 km/h」＝實際位移÷週期時間，與每步分鐘數無關）---
    moved_stalled_kmh: float = 5.0       # 有效速度 < 此值（km/h）→「停滯」（含等紅燈/卡死）
    moved_slow_kmh: float = 15.0         # < 此值 →「緩慢」；否則「前進中」

    # --- overall_smoothness：整趟順暢度（整趟平均 congestion_proxy）---
    smoothness_rough_proxy: float = 0.6  # 平均 ≥ 此值 →「不順」
    smoothness_mid_proxy: float = 0.3    # 平均 ≥ 此值 →「中等」；否則「順暢」

    # --- 記憶壓縮 ---
    congested_spots_max: int = 5         # 記憶中最多保留幾個塞過的地點
    distance_decimals: int = 1           # remaining 距離顯示的小數位數


@dataclass(frozen=True)
class PerceptionContextConfig:
    """送給 LLM 的「環境感知」可調參數（對應 TOML ``[perception_context]``）。

    質性門檻沿用 MemoryConfig 的 feel_*。詳見 docs/ENVIRONMENT_zh-TW.md。
    """

    hotspots_top_k: int = 5              # 全域 congestion_hotspots 取前幾個行政區
    lookahead_distance_m: float = 2000.0 # 每車 road_ahead 沿路徑往前看的距離（公尺）
    speed_free_ratio: float = 0.8        # speed/速限 ≥ 此值 →「自由流」
    speed_slow_ratio: float = 0.5        # ≥ 此值 →「略慢」；否則「壅塞緩行」


@dataclass(frozen=True)
class ProfileConfig:
    """agent persona「原型池」設定（對應 TOML ``[profile]``）。

    ``pool_size`` 與車數分離：車數超過池大小時以 ``pool[i % len]`` 循環重用。
    """

    pool_size: int = 30                  # persona 原型數上限（建議數百個；車多時循環重用）


@dataclass(frozen=True)
class ScalingConfig:
    """LLM 決策的規模化設定（對應 TOML ``[scaling]``）。詳見 docs/SCALING_zh-TW.md。

    LLM 模式下只在「踩到壅塞/前方塞」時重決 action_mode；觸發的 agent 分批並行送 LLM。
    """

    event_triggered_decisions: bool = True  # False＝每步對全部事件車決策
    cooldown_minutes: float = 10.0           # LLM 決策 cooldown：同車觸發後幾「模擬分鐘」內不重決（與 step_minutes 無關）
    reroute_cooldown_minutes: float = 10.0   # 重算路徑 cooldown：同車幾「模擬分鐘」內不重算路徑
    batch_size: int = 30                     # B：每批最多幾個 agent（吃 context 預算）
    concurrency: int = 4                     # C：同時並行幾批（搭配後端真並行上限）
    cache_network: bool = True               # 跨連線/重設快取已解析的 graphml 圖+節點索引（不改結果）
    init_workers: int = 0                    # init 路由並行程序數（0/1＝單程序；>1 才開 multiprocessing，不改結果）
    parallel_init_min_agents: int = 200      # 車數達此門檻才啟用並行 init（量少時 pool 啟動成本不划算）
    route_trees: bool = True                 # legacy：反向終點樹路由（無 per-car jitter，會改結果）；false＝逐車 find_path
    profile_steps: bool = True               # 每步分段計時（decide/move/reroute/flow/…）印一行；純量測、不改結果。


@dataclass(frozen=True)
class UXsimConfig:
    """UXsim 後端的全域設定（對應 TOML ``[uxsim]``）。詳見 docs/ARCHITECTURE.md。

    UXsim 是預設引擎；設 ``LLM_ABM_ENGINE=legacy`` 時不生效。
    deltan / dev_crop_km 可被環境變數 ``UXSIM_DELTAN`` / ``UXSIM_DEV_CROP_KM`` 覆寫。
    """

    deltan: int = 1                          # 平台聚合單位（1=每車獨立，個體 LLM 必需；成本 ∝ 1/deltan²）
    jam_density: float = 0.2                  # link 堵塞密度 veh/m/lane（FD 校準對象）
    dev_crop_km: float = 0.0                 # 本機開發裁切半徑 km（球場為心；0=全市）
    reaction_time: float = 1.0               # UXsim 跟車反應時間 s（影響 FD/時間步）
    route_choice_principle: str = "homogeneous_DUO"  # 路徑選擇原則
    duo_update_time: float = 600.0           # 路徑重算間隔 s
    duo_update_weight: float = 0.5           # 換到新最短路的強度 λ
    duo_noise: float = 0.01                  # 路徑選擇隨機擾動
    route_choice_update_gradual: bool = False  # 是否逐步更新路徑比例
    instantaneous_TT_timestep_interval: int = 5  # 多久算一次 link 即時旅時（餵選路）
    no_cyclic_routing: bool = False          # 禁止重複經過同節點（防繞圈）
    hard_deterministic_mode: bool = True     # 永遠走最短路、無隨機（可重現；UXsim 預設 False，本專案設 True）
    # 只對實際終點跑 route_search（結果相同；見 simulation/uxsim_sparse_routing.py）；false＝原生 all-pairs。
    sparse_route_search: bool = True
    # -1＝關閉 UXsim 每步每車軌跡記錄（城市尺度會 OOM）；log_t_link 仍保留供 readback。
    # reduce_memory_route_pref＝車結束後刪 route_pref。
    vehicle_logging_interval: int = -1
    reduce_memory_route_pref: bool = True


@dataclass(frozen=True)
class LLMBudgetConfig:
    """LLM token 預算（對應 TOML ``[llm_budget]``）。用來「依 token 預算動態切批」，避免 prompt 溢位。

    每批 prompt ≈ prompt_overhead + batch×(每 agent tokens) + 輸出；引擎據此反推安全 batch size
    （≤ [scaling].batch_size）。詳見 docs/SCALING_zh-TW.md。
    """

    max_model_len: int = 8192          # 對齊 vLLM --max-model-len：單次請求 prompt+輸出 token 上限
    reserve_output_tokens: int = 1024  # 為輸出保留的 token
    prompt_overhead_tokens: int = 800  # 模板+全域等固定開銷估計（token）
    chars_per_token: float = 2.0       # 中英混 JSON 的「字元→token」粗估比（保守）


@dataclass(frozen=True)
class DemandConfig:
    """事件需求生成（出生地分配）設定（對應 TOML ``[demand]``）。詳見 mobility/demand.py、docs/DEMAND_zh-TW.md。

    生產約束重力模型：依各區人口 + 對場館的距離衰減分配事件車出生地（覆寫 persona 的出生地）。
    ``enabled=False`` 或無人口資料 → 保留 persona / 規則式指派。
    """

    enabled: bool = True
    beta: float = 0.08          # 距離衰減係數（越大越偏好近場館的區）；decay=exp 時用於 exp(−beta·d_km)
    decay: str = "exp"          # "exp"（指數）或 "power"（冪次 d_km^(−beta)）
    min_distance_km: float = 0.5  # 距離下限（避免場館同區 d→0 造成權重爆掉）
    # 稀疏終點池：每區 ceil(人口/此值) 個節點，背景/散場終點從池抽（配合 sparse_route_search）；≤0＝停用。
    dest_pool_per_capita: int = 1000


@dataclass(frozen=True)
class AmbientConfig:
    """背景常態交通流設定（對應 TOML ``[ambient]``）。詳見 mobility/demand.py、docs/AMBIENT_zh-TW.md。

    不去球場的常態車流，提供路網基礎負載。起訖以雙邊重力模型抽樣，一律規則式核心、無記憶，
    抵達後換新 OD 重生。無人口資料 → 自動停用。
    """

    enabled: bool = True
    count: int = 40              # 穩態背景車數（前端可調）
    respawn: bool = True         # 抵達後以新 OD 重生（False＝抵達即停）
    max_count: int = 600         # 前端/介入可設的上限


@dataclass(frozen=True)
class DepartureConfig:
    """事件車分批出發（時空需求）設定（對應 TOML ``[departure]``）。詳見 docs/DEMO_FEATURES_zh-TW.md。

    每台事件車在 [0, 視窗] 內依 ``profile`` 抽 ``departure_cycle``（seeded）；之前不移動、不計流量、
    不顯示。背景車不分批。
    """

    window_minutes: int = 0          # 出發視窗（分鐘）；0＝全部同時出發
    profile: str = "uniform"         # uniform（均勻）/ front_loaded（早到多）/ peak（接近開賽尖峰多）


@dataclass(frozen=True)
class EgressConfig:
    """散場（egress）疏運評估設定（對應 TOML ``[egress]``）。詳見 docs/EGRESS_zh-TW.md。

    操作者「宣告散場」後，停留中的事件車在 ``window_minutes`` 內依 ``profile`` 錯開離場回家（seeded）。
    背景車不分階段。
    """

    destination: str = "residence"   # residence（回居住地）| origin（回出生地，來回程）
    window_minutes: int = 5          # 散場錯開視窗（分鐘）：宣告散場後車輛在此視窗內陸續離場
    profile: str = "peak"            # peak（一窩蜂，最前面密集）| uniform（均勻）| gradual（拖長）
    extend_minutes: int = 60         # 宣告散場後 run 最多延長幾分鐘（全部返家即提早結束；0＝不延長）
    carry_ingress_memory: bool = True  # 散場是否保留進場記憶（False＝兩段獨立，ablation 用）


@dataclass(frozen=True)
class RagConfig:
    """RAG 知識庫設定（對應 TOML ``[rag]``）。

    ``preload``：server 啟動時預載的檔案（相對專案根目錄或絕對路徑）；不存在只記警告。
    """

    preload: tuple[str, ...] = ()


@dataclass(frozen=True)
class SignalConfig:
    """紅綠燈號誌系統設定（對應 TOML ``[signals]``）。詳見 spatial/signals.py。

    ``cycle_s`` / ``yellow_s`` 為合成值（無真實時相資料）；號誌節點/相位軸/offset 由 ``build_signals.py``
    寫入 ``data/tainan_signals.json``。停用或檔案不存在 → 無號誌。
    """

    enabled: bool = True
    cycle_s: float = 90.0        # 號誌週期秒（兩相位各佔約一半）
    yellow_s: float = 3.0        # 每相位末尾的黃燈/清道秒（此段兩組皆紅）
    snap_threshold_m: float = 40.0  # 僅記錄用途；實際 snap 門檻在 build_signals 決定


# road_network 的 highway 速限 fallback（TOML [highway_specs] 缺省時用這組）。
# UXsim 的容量/congestion_proxy 由基本圖與 jam 儲容決定，與此處無關。
_DEFAULT_HIGHWAY_SPECS: dict[str, dict[str, float]] = {
    "motorway": {"speed_car": 90, "speed_moto": 70, "lanes": 3},
    "trunk": {"speed_car": 80, "speed_moto": 65, "lanes": 2},
    "primary": {"speed_car": 60, "speed_moto": 50, "lanes": 2},
    "secondary": {"speed_car": 50, "speed_moto": 40, "lanes": 2},
    "tertiary": {"speed_car": 40, "speed_moto": 35, "lanes": 1},
    "residential": {"speed_car": 30, "speed_moto": 30, "lanes": 1},
    "unclassified": {"speed_car": 30, "speed_moto": 30, "lanes": 1},
    "service": {"speed_car": 25, "speed_moto": 25, "lanes": 1},
}
_DEFAULT_HIGHWAY_SPEC = {"speed_car": 40, "speed_moto": 35, "lanes": 1}


@dataclass(frozen=True)
class ActionModeProfile:
    """單一 action_mode 的「數值 + 路徑策略」（對應 TOML ``[action_modes.<name>]``）。

    僅 legacy 引擎使用：weight 決定 routing 成本取向，策略旗標預設關閉（＝純最短路徑）。
    UXsim 只依 mode 名稱翻成選路參數（避塞用 ``crowded_road_threshold``）。詳見 docs/ACTION_MODES_zh-TW.md。
    """

    desired_speed_kmh: float = 40.0
    time_weight: float = 0.45
    distance_weight: float = 0.25
    comfort_weight: float = 0.20
    capacity_weight: float = 0.10
    # --- 路徑策略旗標 ---
    congestion_penalty: float = 0.0      # 額外壅塞懲罰倍率：成本 ×(1 + penalty×congestion)；0=不額外懲罰
    avoid_threshold: float = 1.0         # congestion_proxy > 此值的邊近乎封路（重罰）；≥1=停用（proxy 上限 1）
    road_class_bias: float = 0.0         # >0：幹道打折、小路加罰（偏好大路）；0=不分路型
    recompute_on_crowded: bool = True    # 壅塞時是否重算路徑；False=路徑定了走到底（tolerate）
    route_randomness: float = 0.0        # 每邊成本隨機微擾 ±randomness（seeded，可重現）；用來分散車流


# 三種 action_mode 的內建預設（TOML 缺值時的 fallback；legacy-only）。
_DEFAULT_ACTION_MODE_PROFILES: dict[str, ActionModeProfile] = {
    # 最短時間：時間權重高、無視壅塞、塞了會重算找更快的
    "fast": ActionModeProfile(
        desired_speed_kmh=55.0, time_weight=0.70, distance_weight=0.20,
        comfort_weight=0.05, capacity_weight=0.05, route_randomness=0.05),
    # 時間優先但「不繞路」：成本同 fast，但塞車不重算（走到底）
    "tolerate_congestion": ActionModeProfile(
        desired_speed_kmh=45.0, time_weight=0.55, distance_weight=0.30,
        comfort_weight=0.10, capacity_weight=0.05,
        recompute_on_crowded=False, route_randomness=0.05),
    # 避塞：壅塞重罰 + 對高壅塞邊硬避開、積極重算、高隨機分散車流
    "avoid_congestion": ActionModeProfile(
        desired_speed_kmh=38.0, time_weight=0.20, distance_weight=0.10,
        comfort_weight=0.25, capacity_weight=0.45,
        congestion_penalty=3.0, avoid_threshold=0.6, route_randomness=0.20),
}


# ---------------------------------------------------------------------------
# TOML 載入（唯一真實來源 = config/simulation.toml；缺值/缺檔皆回退到上面的預設）
# ---------------------------------------------------------------------------
def _load_toml(path: Path) -> dict[str, Any]:
    """讀取 TOML；檔案不存在回 {}（純用程式碼預設），解析錯誤則拋出含路徑的清楚訊息。"""
    if not path.exists():
        logger.info("找不到 %s，改用程式碼內建預設值。", path)
        return {}
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"設定檔解析失敗 {path}：{e}") from e


def _overrides_for(cls: type, raw: dict[str, Any], skip_sections: set[str]) -> dict[str, Any]:
    """把所有區段（skip_sections 除外）的 key 攤平，過濾出 cls 的已知欄位。

    TOML key 名稱與 dataclass 欄位名一致；tuple 型欄位的 list 值會轉成 tuple。
    """
    field_types = {f.name: f.type for f in fields(cls)}
    defaults = {f.name: f.default for f in fields(cls)}
    overrides: dict[str, Any] = {}
    for section, body in raw.items():
        if section in skip_sections or not isinstance(body, dict):
            continue
        for key, value in body.items():
            if key not in field_types:
                logger.warning("設定檔出現未知參數 [%s].%s，已忽略。", section, key)
                continue
            # 預設值是 tuple 的欄位（如 default_road_type_preference）：list → tuple
            if isinstance(defaults.get(key), tuple) and isinstance(value, list):
                value = tuple(value)
            overrides[key] = value
    return overrides


def _build_simulation_config(raw: dict[str, Any]) -> SimulationConfig:
    overrides = _overrides_for(SimulationConfig, raw, skip_sections={"ui", "highway_specs", "action_modes", "memory", "perception_context", "profile", "scaling", "signals", "llm_budget", "demand", "ambient", "departure", "egress", "uxsim", "rag"})
    cfg = dataclasses.replace(SimulationConfig(), **overrides)
    if cfg.max_steps <= 0 or cfg.step_minutes <= 0:
        raise ValueError("設定檔 [time].max_steps / step_minutes 必須為正整數")
    if cfg.nearby_mode not in ("grid", "exact"):
        raise ValueError("設定檔 [perception].nearby_mode 必須為 'grid' 或 'exact'")
    if cfg.town_mode not in ("node", "exact"):
        raise ValueError("設定檔 [perception].town_mode 必須為 'node' 或 'exact'")
    return cfg


def _build_memory_config(raw: dict[str, Any]) -> MemoryConfig:
    overrides = {k: v for k, v in raw.get("memory", {}).items()
                 if k in {f.name for f in fields(MemoryConfig)}}
    mem = dataclasses.replace(MemoryConfig(), **overrides)
    if not (mem.feel_normal_proxy <= mem.feel_congested_proxy):
        raise ValueError("設定檔 [memory].feel_normal_proxy 不可大於 feel_congested_proxy")
    if not (mem.moved_stalled_kmh <= mem.moved_slow_kmh):
        raise ValueError("設定檔 [memory].moved_stalled_kmh 不可大於 moved_slow_kmh")
    if mem.congested_spots_max < 0 or mem.distance_decimals < 0:
        raise ValueError("設定檔 [memory].congested_spots_max / distance_decimals 不可為負")
    return mem


def _build_perception_context(raw: dict[str, Any]) -> PerceptionContextConfig:
    overrides = {k: v for k, v in raw.get("perception_context", {}).items()
                 if k in {f.name for f in fields(PerceptionContextConfig)}}
    pc = dataclasses.replace(PerceptionContextConfig(), **overrides)
    if pc.hotspots_top_k < 0 or pc.lookahead_distance_m < 0:
        raise ValueError("設定檔 [perception_context].hotspots_top_k / lookahead_distance_m 不可為負")
    if not (pc.speed_slow_ratio <= pc.speed_free_ratio):
        raise ValueError("設定檔 [perception_context].speed_slow_ratio 不可大於 speed_free_ratio")
    return pc


def _build_profile_config(raw: dict[str, Any]) -> ProfileConfig:
    overrides = {k: v for k, v in raw.get("profile", {}).items()
                 if k in {f.name for f in fields(ProfileConfig)}}
    pc = dataclasses.replace(ProfileConfig(), **overrides)
    if pc.pool_size < 1:
        raise ValueError("設定檔 [profile].pool_size 必須 ≥ 1")
    return pc


def _build_scaling_config(raw: dict[str, Any]) -> ScalingConfig:
    overrides = {k: v for k, v in raw.get("scaling", {}).items()
                 if k in {f.name for f in fields(ScalingConfig)}}
    sc = dataclasses.replace(ScalingConfig(), **overrides)
    if sc.cooldown_minutes < 0 or sc.reroute_cooldown_minutes < 0:
        raise ValueError("設定檔 [scaling]：cooldown_minutes / reroute_cooldown_minutes 不可為負")
    if sc.batch_size < 1 or sc.concurrency < 1:
        raise ValueError("設定檔 [scaling]：batch_size≥1、concurrency≥1")
    if sc.init_workers < 0 or sc.parallel_init_min_agents < 1:
        raise ValueError("設定檔 [scaling]：init_workers≥0、parallel_init_min_agents≥1")
    return sc


def _build_uxsim_config(raw: dict[str, Any]) -> UXsimConfig:
    overrides = {k: v for k, v in raw.get("uxsim", {}).items()
                 if k in {f.name for f in fields(UXsimConfig)}}
    uc = dataclasses.replace(UXsimConfig(), **overrides)
    if uc.deltan < 1:
        raise ValueError("設定檔 [uxsim]：deltan≥1")
    if uc.jam_density <= 0:
        raise ValueError("設定檔 [uxsim]：jam_density>0")
    if uc.duo_update_time <= 0 or uc.duo_update_weight < 0 or uc.duo_noise < 0:
        raise ValueError("設定檔 [uxsim]：duo_update_time>0、duo_update_weight≥0、duo_noise≥0")
    return uc


def _build_demand_config(raw: dict[str, Any]) -> DemandConfig:
    overrides = {k: v for k, v in raw.get("demand", {}).items()
                 if k in {f.name for f in fields(DemandConfig)}}
    d = dataclasses.replace(DemandConfig(), **overrides)
    if d.decay not in ("exp", "power"):
        raise ValueError("設定檔 [demand].decay 必須為 'exp' 或 'power'")
    if d.beta < 0 or d.min_distance_km <= 0:
        raise ValueError("設定檔 [demand].beta 不可為負、min_distance_km 必須為正")
    return d


def _build_ambient_config(raw: dict[str, Any]) -> AmbientConfig:
    overrides = {k: v for k, v in raw.get("ambient", {}).items()
                 if k in {f.name for f in fields(AmbientConfig)}}
    a = dataclasses.replace(AmbientConfig(), **overrides)
    if a.count < 0 or a.max_count < 0:
        raise ValueError("設定檔 [ambient].count / max_count 不可為負")
    return a


def _build_departure_config(raw: dict[str, Any]) -> DepartureConfig:
    overrides = {k: v for k, v in raw.get("departure", {}).items()
                 if k in {f.name for f in fields(DepartureConfig)}}
    d = dataclasses.replace(DepartureConfig(), **overrides)
    if d.window_minutes < 0:
        raise ValueError("設定檔 [departure].window_minutes 不可為負")
    if d.profile not in ("uniform", "front_loaded", "peak"):
        raise ValueError("設定檔 [departure].profile 必須為 'uniform' / 'front_loaded' / 'peak'")
    return d


def _build_llm_budget_config(raw: dict[str, Any]) -> LLMBudgetConfig:
    overrides = {k: v for k, v in raw.get("llm_budget", {}).items()
                 if k in {f.name for f in fields(LLMBudgetConfig)}}
    b = dataclasses.replace(LLMBudgetConfig(), **overrides)
    if b.max_model_len <= 0 or b.chars_per_token <= 0:
        raise ValueError("設定檔 [llm_budget].max_model_len / chars_per_token 必須為正數")
    if b.reserve_output_tokens < 0 or b.prompt_overhead_tokens < 0:
        raise ValueError("設定檔 [llm_budget].reserve_output_tokens / prompt_overhead_tokens 不可為負")
    if b.reserve_output_tokens + b.prompt_overhead_tokens >= b.max_model_len:
        raise ValueError("設定檔 [llm_budget]：reserve_output_tokens + prompt_overhead_tokens 必須 < max_model_len")
    return b


def _build_egress_config(raw: dict[str, Any]) -> EgressConfig:
    overrides = {k: v for k, v in raw.get("egress", {}).items()
                 if k in {f.name for f in fields(EgressConfig)}}
    e = dataclasses.replace(EgressConfig(), **overrides)
    if e.destination not in ("residence", "origin"):
        raise ValueError("設定檔 [egress].destination 必須為 'residence' 或 'origin'")
    if e.window_minutes < 0:
        raise ValueError("設定檔 [egress].window_minutes 不可為負")
    if e.extend_minutes < 0:
        raise ValueError("設定檔 [egress].extend_minutes 不可為負")
    if e.profile not in ("peak", "uniform", "gradual"):
        raise ValueError("設定檔 [egress].profile 必須為 'peak' / 'uniform' / 'gradual'")
    return e


def _build_rag_config(raw: dict[str, Any]) -> RagConfig:
    preload = raw.get("rag", {}).get("preload", [])
    if not isinstance(preload, list) or not all(isinstance(p, str) and p.strip() for p in preload):
        raise ValueError("設定檔 [rag].preload 必須是檔案路徑字串的陣列（可為 []）")
    return RagConfig(preload=tuple(preload))


def _build_signal_config(raw: dict[str, Any]) -> SignalConfig:
    overrides = {k: v for k, v in raw.get("signals", {}).items()
                 if k in {f.name for f in fields(SignalConfig)}}
    sc = dataclasses.replace(SignalConfig(), **overrides)
    if sc.cycle_s <= 0:
        raise ValueError("設定檔 [signals].cycle_s 必須為正數")
    if not (0 <= sc.yellow_s < sc.cycle_s / 2):
        raise ValueError("設定檔 [signals].yellow_s 必須 ≥0 且 < cycle_s/2")
    return sc


def _build_ui_config(raw: dict[str, Any]) -> UIConfig:
    overrides = {k: v for k, v in raw.get("ui", {}).items()
                 if k in {f.name for f in fields(UIConfig)}}
    ui = dataclasses.replace(UIConfig(), **overrides)
    if ui.agents_min > ui.agents_max:
        raise ValueError("設定檔 [ui].agents_min 不可大於 agents_max")
    if ui.speed_min > ui.speed_max:
        raise ValueError("設定檔 [ui].speed_min 不可大於 speed_max")
    if ui.render_individual_max < 0 or ui.agent_min_zoom < 0:
        raise ValueError("設定檔 [ui].render_individual_max / agent_min_zoom 不可為負")
    if ui.steps_min > ui.steps_max or ui.steps_min < 1:
        raise ValueError("設定檔 [ui].steps_min 須 ≥1 且不可大於 steps_max")
    if not ui.step_minutes_options:
        raise ValueError("設定檔 [ui].step_minutes_options 不可為空")
    return ui


def _build_highway_specs(raw: dict[str, Any]) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    specs = raw.get("highway_specs")
    if not isinstance(specs, dict) or not specs:
        return dict(_DEFAULT_HIGHWAY_SPECS), dict(_DEFAULT_HIGHWAY_SPEC)
    table = {k: dict(v) for k, v in specs.items() if isinstance(v, dict) and k != "default"}
    default_spec = dict(specs.get("default", _DEFAULT_HIGHWAY_SPEC))
    return (table or dict(_DEFAULT_HIGHWAY_SPECS)), default_spec


def _build_action_mode_profiles(raw: dict[str, Any]) -> dict[str, ActionModeProfile]:
    """以內建預設為底，用 TOML [action_modes.<name>] 覆寫各 mode；缺的 mode 補回預設。"""
    section = raw.get("action_modes")
    profiles = dict(_DEFAULT_ACTION_MODE_PROFILES)
    if isinstance(section, dict):
        valid = {f.name for f in fields(ActionModeProfile)}
        for name, body in section.items():
            if not isinstance(body, dict):
                continue
            overrides = {k: v for k, v in body.items() if k in valid}
            base = profiles.get(name, ActionModeProfile())
            profiles[name] = dataclasses.replace(base, **overrides)
    return profiles


# ---------------------------------------------------------------------------
# 模組層匯出（載入一次；下游沿用 DEFAULT_CONFIG / UI_CONFIG / HIGHWAY_SPECS）
# ---------------------------------------------------------------------------
_RAW = _load_toml(CONFIG_TOML)

# 預設情境（web 層與測試可直接引用，再以 dataclasses.replace 覆寫）
DEFAULT_CONFIG = _build_simulation_config(_RAW)
UI_CONFIG = _build_ui_config(_RAW)
MEMORY_CONFIG = _build_memory_config(_RAW)
PERCEPTION_CONTEXT = _build_perception_context(_RAW)
PROFILE_CONFIG = _build_profile_config(_RAW)
SCALING_CONFIG = _build_scaling_config(_RAW)
DEMAND_CONFIG = _build_demand_config(_RAW)
AMBIENT_CONFIG = _build_ambient_config(_RAW)
DEPARTURE_CONFIG = _build_departure_config(_RAW)
EGRESS_CONFIG = _build_egress_config(_RAW)
RAG_CONFIG = _build_rag_config(_RAW)
LLM_BUDGET = _build_llm_budget_config(_RAW)
SIGNAL_CONFIG = _build_signal_config(_RAW)
UXSIM_CONFIG = _build_uxsim_config(_RAW)
HIGHWAY_SPECS, DEFAULT_HIGHWAY_SPEC = _build_highway_specs(_RAW)
ACTION_MODE_PROFILES = _build_action_mode_profiles(_RAW)

# runtime 可覆寫的 max_model_len（前端選模型時依該模型 context 設定；None＝用 [llm_budget] 值）
_RUNTIME_MAX_MODEL_LEN: int | None = None


def set_runtime_max_model_len(n: int | None) -> None:
    global _RUNTIME_MAX_MODEL_LEN
    _RUNTIME_MAX_MODEL_LEN = n


def effective_max_model_len() -> int:
    """token 預算切批用的有效 max_model_len（runtime 覆寫優先，否則 [llm_budget]）。"""
    return _RUNTIME_MAX_MODEL_LEN or LLM_BUDGET.max_model_len


def rag_preload_paths(cfg: RagConfig | None = None) -> list[Path]:
    """[rag].preload 解析成絕對路徑（相對路徑以專案根目錄為基準）。cfg=None＝讀當下的 RAG_CONFIG。"""
    cfg = cfg or RAG_CONFIG
    return [PROJECT_ROOT / p for p in cfg.preload]


# runtime 可覆寫的背景車數（前端 slider / NL 介入調整；None＝用 [ambient].count）
_RUNTIME_AMBIENT_COUNT: int | None = None


def set_runtime_ambient_count(n: int | None) -> None:
    global _RUNTIME_AMBIENT_COUNT
    _RUNTIME_AMBIENT_COUNT = n


def effective_ambient_count() -> int:
    """有效背景車數：停用→0；runtime 覆寫優先，否則 [ambient].count，clamp 到 max_count。"""
    if not AMBIENT_CONFIG.enabled:
        return 0
    n = AMBIENT_CONFIG.count if _RUNTIME_AMBIENT_COUNT is None else _RUNTIME_AMBIENT_COUNT
    return max(0, min(int(n), AMBIENT_CONFIG.max_count))


# runtime 可覆寫的進場出發型態／視窗（前端「套用設定」帶入；None＝用 [departure]）
_RUNTIME_DEPARTURE: dict | None = None


def set_runtime_departure(profile: str | None = None, window_minutes: int | None = None) -> None:
    global _RUNTIME_DEPARTURE
    if profile is None and window_minutes is None:
        _RUNTIME_DEPARTURE = None
        return
    _RUNTIME_DEPARTURE = {"profile": profile, "window_minutes": window_minutes}


def effective_departure() -> DepartureConfig:
    """有效進場出發設定：runtime 覆寫優先，否則 [departure]；非法值回退原預設。"""
    d = DEPARTURE_CONFIG
    o = _RUNTIME_DEPARTURE
    if not o:
        return d
    profile = o.get("profile") if o.get("profile") in ("uniform", "front_loaded", "peak") else d.profile
    win = o.get("window_minutes")
    win = d.window_minutes if win is None else max(0, int(win))
    return dataclasses.replace(d, profile=profile, window_minutes=win)


# runtime 可覆寫的散場型態／視窗／目的地（前端「套用設定」帶入；None＝用 [egress]）
_RUNTIME_EGRESS: dict | None = None


def set_runtime_egress(profile: str | None = None, window_minutes: int | None = None,
                       destination: str | None = None, carry_memory: bool | None = None) -> None:
    global _RUNTIME_EGRESS
    if profile is None and window_minutes is None and destination is None and carry_memory is None:
        _RUNTIME_EGRESS = None
        return
    _RUNTIME_EGRESS = {"profile": profile, "window_minutes": window_minutes,
                       "destination": destination, "carry_memory": carry_memory}


def effective_egress() -> EgressConfig:
    """有效散場設定：runtime 覆寫優先，否則 [egress]；非法值回退原預設。"""
    e = EGRESS_CONFIG
    o = _RUNTIME_EGRESS
    if not o:
        return e
    profile = o.get("profile") if o.get("profile") in ("peak", "uniform", "gradual") else e.profile
    dest = o.get("destination") if o.get("destination") in ("residence", "origin") else e.destination
    win = o.get("window_minutes")
    win = e.window_minutes if win is None else max(0, int(win))
    carry = o.get("carry_memory")
    carry = e.carry_ingress_memory if carry is None else bool(carry)
    return dataclasses.replace(e, profile=profile, window_minutes=win, destination=dest,
                               carry_ingress_memory=carry)
