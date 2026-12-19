"""app.py — FastAPI 應用程式（靜態前端 + WebSocket）。

啟動：``uvicorn llm_abm_simulator.web.app:app --host 127.0.0.1 --port 8080``
（對外開放須設 ALLOWED_HOSTS 與 DEMO_TOKEN，見 access.py）。

路由：``/`` 與前端靜態檔、``WS /ws``（模擬即時通訊）、``/healthz``、``/runtime-config.js``，
以及 ``/api/*``（decision 輸出、GIS/驗證檔下載、LLM 模型、RAG、場景上傳、prompts）。
DEMO_TOKEN 設定時，/ws 與修改型 POST /api/* 須帶 token；唯讀 GET 不需要。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .. import config
from . import access
from .websocket import SimulationSession

logger = logging.getLogger(__name__)

# 前端檔一律 no-cache：避免改版後沿用舊 CSS/JS
_NO_CACHE = {"Cache-Control": "no-cache"}


def configure_logging(level: int | None = None) -> None:
    """為本專案 logger 設一個乾淨、有時間戳、帶連線 id 的 console handler。

    層級由 ``LOG_LEVEL`` 決定（預設 INFO）；掛在 ``llm_abm_simulator`` 與 ``llm_server``、關掉 propagate。
    只輸出 stdout，落檔交給 shell 重導向。
    """
    from .logctx import SessionIdFilter
    if level is None:
        level = getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s][sess %(sid)s] %(message)s", "%H:%M:%S"))
    handler.addFilter(SessionIdFilter())   # 注入 record.sid 供 %(sid)s 使用
    for name in ("llm_abm_simulator", "llm_server"):
        lg = logging.getLogger(name)
        lg.handlers = [handler]
        lg.setLevel(level)
        lg.propagate = False


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # 在啟動時而非 import 時設定 logging：否則 import 就關掉 propagate，影響 caplog 測試
    configure_logging()
    access.install_log_redaction()   # uvicorn log 會印出含 ?token= 的路徑 → 遮蔽
    if access.configured_token() == "auto":   # auto 只由 start_demo.sh 換成隨機值
        logger.warning("DEMO_TOKEN=auto 未被展開，token 就是字面值 'auto'；請用 start_demo.sh 或自行設定隨機值")
    elif access.configured_token():
        logger.info("DEMO_TOKEN 已啟用：/ws 與修改型 API 需帶存取 token（token 內容不記錄）")
    from llm_server import rag_store
    rag_store.preload_files(config.rag_preload_paths())   # [rag].preload：預設載入示範知識檔
    yield


# POST body 上限（bytes）；未列者用 _DEFAULT_MAX_BODY。全台南 graphml 約 25 MB。
MAX_BODY_BYTES = {"/api/rag/add": 10 * 2**20, "/api/scenario/upload": 100 * 2**20}
_DEFAULT_MAX_BODY = 2**20


def create_app() -> FastAPI:
    app = FastAPI(title="LLM ABM 交通模擬器", version="0.1.0", lifespan=_lifespan)
    frontend = config.FRONTEND_DIR

    @app.middleware("http")
    async def _check_host(request: Request, call_next):
        # 擋 DNS rebinding（Host 允許清單）；POST 須帶 Content-Length 且不超過上限
        if not access.host_ok(request):
            return JSONResponse({"error": "host not allowed"}, status_code=400)
        if request.method == "POST":
            size = request.headers.get("content-length")
            if size is None or not size.isdigit():
                return JSONResponse({"error": "Content-Length required"}, status_code=411)
            if int(size) > MAX_BODY_BYTES.get(request.url.path, _DEFAULT_MAX_BODY):
                return JSONResponse({"error": "request body too large"}, status_code=413)
        return await call_next(request)

    @app.get("/healthz")
    async def healthz() -> JSONResponse:  # noqa: D401
        return JSONResponse({"status": "ok"})

    @app.get("/")
    async def index() -> FileResponse:
        index_path = frontend / "index.html"
        if not index_path.exists():
            return JSONResponse({"error": "frontend index.html not found"}, status_code=404)
        return FileResponse(index_path, headers=_NO_CACHE)

    @app.get("/runtime-config.js")
    async def runtime_config() -> Response:
        """前端執行期設定。CARTO 底圖 key 由環境變數 CARTO_KEY 提供（start_demo.sh 從 .env 讀入），不寫進 repo。"""
        cfg = {"cartoKey": os.getenv("CARTO_KEY", "").strip()}
        body = f"window.RUNTIME_CONFIG = {json.dumps(cfg)};\n"
        return Response(body, media_type="application/javascript", headers={"Cache-Control": "no-store"})

    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket) -> None:
        # 存取檢查在建立 session 之前：被拒的連線不建引擎、也不接手作用中連線。
        # 先 accept 再以專用 code 關閉，前端才收得到 close code（否則只看到 1006）。
        if not (access.host_ok(websocket) and access.origin_ok(websocket)):
            logger.warning("拒絕跨站或未允許主機的 WebSocket 連線（Origin %s、Host %s）",
                           websocket.headers.get("origin"), websocket.headers.get("host"))
            await websocket.accept()
            await websocket.close(code=access.ORIGIN_CLOSE_CODE, reason="origin or host not allowed")
            return
        if not access.token_ok(websocket):
            logger.warning("拒絕未帶正確 DEMO_TOKEN 的 WebSocket 連線（來源 %s）",
                           websocket.client.host if websocket.client else "?")
            await websocket.accept()
            await websocket.close(code=access.AUTH_CLOSE_CODE, reason="invalid or missing demo token")
            return
        session = SimulationSession(websocket, config.DEFAULT_CONFIG)
        await session.handle()

    @app.get("/api/decision-outputs")
    async def list_decision_outputs() -> JSONResponse:
        """列出 output/ 內所有 decision_making_output_N.txt 的 N（升冪）。"""
        out = config.OUTPUT_DIR
        steps: list[int] = []
        if out.exists():
            for p in out.glob("decision_making_output_*.txt"):
                m = re.search(r"_(\d+)\.txt$", p.name)
                if m:
                    steps.append(int(m.group(1)))
        return JSONResponse({"steps": sorted(steps)})

    @app.get("/api/decision-outputs/{n}")
    async def get_decision_output(n: int) -> JSONResponse:
        """回傳第 N 份 decision_making 原始輸出文字。"""
        p = config.OUTPUT_DIR / f"decision_making_output_{n}.txt"
        if not p.exists():
            return JSONResponse({"error": "not found"}, status_code=404)
        try:
            text = p.read_text(encoding="utf-8")
        except OSError:
            logger.exception("讀取 decision 輸出失敗：%s", p.name)
            return JSONResponse({"error": "read failed"}, status_code=500)   # 不回傳含路徑的例外
        return JSONResponse({"step": n, "text": text})

    @app.get("/api/gis/{name}", response_model=None)
    async def get_gis_export(name: str):
        """下載匯出的 GIS 主題圖層 Shapefile zip（由 WS export_gis 動作產生於 output/）。"""
        # 防路徑穿越：只允許 output/ 內、gis_*.zip 命名的檔案
        if "/" in name or "\\" in name or ".." in name or not re.fullmatch(r"gis_[\w.]+\.zip", name):
            return JSONResponse({"error": "invalid name"}, status_code=400)
        p = config.OUTPUT_DIR / name
        if not p.exists():
            return JSONResponse({"error": "not found"}, status_code=404)
        return FileResponse(p, media_type="application/zip", filename=name)

    @app.get("/api/validation/{name}", response_model=None)
    async def get_validation_export(name: str):
        """下載匯出的驗證 CSV zip（由 WS export_validation 動作產生於 output/）。"""
        # 防路徑穿越：只允許 output/ 內、validation_*.zip 命名的檔案
        if "/" in name or "\\" in name or ".." in name or not re.fullmatch(r"validation_[\w.]+\.zip", name):
            return JSONResponse({"error": "invalid name"}, status_code=400)
        p = config.OUTPUT_DIR / name
        if not p.exists():
            return JSONResponse({"error": "not found"}, status_code=404)
        return FileResponse(p, media_type="application/zip", filename=name)

    @app.get("/api/llm/models")
    async def list_llm_models() -> JSONResponse:
        """列出可選 vLLM 模型（登錄表；實際可用與否取決於對應的 vllm serve 是否在線）。"""
        from llm_server.model_registry import VLLM_MODELS
        return JSONResponse({"backend": "vllm", "models": VLLM_MODELS})

    @app.get("/api/rag/status")
    async def rag_status() -> JSONResponse:
        from llm_server import rag_store
        return JSONResponse(rag_store.stats())

    @app.post("/api/rag/add", dependencies=[Depends(access.require_token)])
    async def rag_add(body: dict) -> JSONResponse:
        """加入一份知識文件（純文字）。body: {name, text}。"""
        from llm_server import rag_store
        text = str(body.get("text", ""))
        if not text.strip():
            return JSONResponse({"error": "text 為空"}, status_code=400)
        # TF-IDF 重算可能數秒：放執行緒
        await asyncio.to_thread(rag_store.add_text, str(body.get("name", "uploaded"))[:200], text)
        return JSONResponse(rag_store.stats())

    @app.post("/api/rag/clear", dependencies=[Depends(access.require_token)])
    async def rag_clear() -> JSONResponse:
        from llm_server import rag_store
        rag_store.clear()
        return JSONResponse(rag_store.stats())

    @app.post("/api/rag/toggle", dependencies=[Depends(access.require_token)])
    async def rag_toggle(body: dict) -> JSONResponse:
        from llm_server import rag_store
        rag_store.enabled = bool(body.get("enabled", True))
        return JSONResponse(rag_store.stats())

    @app.post("/api/scenario/upload", dependencies=[Depends(access.require_token)])
    async def scenario_upload(body: dict) -> JSONResponse:
        """上傳自訂場景（純文字檔內容，不需 multipart）。

        body: {key, name, county_filter, dest_lat, dest_lng, dest_town,
               roads_graphml (我方格式 graphml 文字), population_csv (選填文字)}
        驗證 graphml 可載入且含座標屬性 → 寫檔 + 寫 manifest + 註冊場景。
        """
        import networkx as nx
        from .. import scenarios
        key = re.sub(r"[^A-Za-z0-9_-]", "", str(body.get("key", "")).strip())[:64]
        if not key:
            return JSONResponse({"error": "key 必填（英數）"}, status_code=400)
        if key in scenarios.BUILTIN_KEYS:
            return JSONResponse({"error": f"key {key} 為內建場景，請換一個"}, status_code=400)
        try:
            dest_lat, dest_lng = scenarios.validate_dest(body.get("dest_lat"), body.get("dest_lng"))
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        graphml_text = str(body.get("roads_graphml", ""))
        if not graphml_text.strip():
            return JSONResponse({"error": "roads_graphml 為空"}, status_code=400)
        scenarios.SCENARIOS_DIR.mkdir(parents=True, exist_ok=True)
        gpath = scenarios.SCENARIOS_DIR / f"{key}_roads.graphml"
        tmp = gpath.with_name(gpath.name + ".tmp")   # 驗證通過才取代，失敗不動既有檔
        tmp.write_text(graphml_text, encoding="utf-8")

        def _check() -> nx.Graph:
            # 須為本專案格式（build_roads / build_scenario 產生）：節點有座標屬性
            g = nx.read_graphml(str(tmp))
            n0 = next(iter(g.nodes(data=True)))[1]
            if not {"x_m", "y_m", "lat", "lng"} <= set(n0):
                raise ValueError("節點缺座標屬性（x_m/y_m/lat/lng）")
            return g

        try:
            g = await asyncio.to_thread(_check)
        except Exception as e:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            return JSONResponse({"error": f"graphml 不合格式：{str(e)[:160]}"}, status_code=400)
        os.replace(tmp, gpath)

        manifest = {
            "key": key, "name": str(body.get("name", key))[:120],
            "county_filter": str(body.get("county_filter", "臺南|台南"))[:200],
            "road_graphml": str(gpath),
            "dest_lat": dest_lat, "dest_lng": dest_lng,
            "dest_town": str(body.get("dest_town", ""))[:50],
            "center_lat": dest_lat or 23.06, "center_lng": dest_lng or 120.23,
            "zoom": 12,
        }
        pop = str(body.get("population_csv", ""))
        if pop.strip():
            ppath = scenarios.SCENARIOS_DIR / f"{key}_pop.csv"
            ppath.write_text(pop, encoding="utf-8")
            manifest["population_csv"] = str(ppath)
        import json as _json
        (scenarios.SCENARIOS_DIR / f"{key}.json").write_text(
            _json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        scenarios.register_manifest(manifest)
        return JSONResponse({"ok": True, "scenarios": scenarios.all_summaries(),
                             "nodes": g.number_of_nodes(), "edges": g.number_of_edges()})

    @app.get("/api/prompts")
    async def get_prompts() -> JSONResponse:
        """目前可編輯的 prompt（label / 預設 / 目前值 / 是否覆寫）。"""
        from llm_server import agent_profile, decision_making, prompt_store  # noqa: F401  觸發註冊
        return JSONResponse(prompt_store.snapshot())

    # 靜態前端檔：掛在 /static 與根層級
    if frontend.exists():
        app.mount("/static", StaticFiles(directory=str(frontend)), name="static")

        @app.get("/{filename}")
        async def frontend_file(filename: str) -> FileResponse:
            target = frontend / filename
            if target.exists() and target.is_file():
                return FileResponse(target, headers=_NO_CACHE)
            return JSONResponse({"error": "not found"}, status_code=404)

    logger.info("FastAPI app 建立完成，frontend=%s", frontend)
    return app


app = create_app()
