"""FastAPI application: static frontend, WebSocket endpoint and HTTP API.

Run with ``uvicorn llm_abm_simulator.web.app:app --host 127.0.0.1 --port 8080``. Set ALLOWED_HOSTS and
DEMO_TOKEN before exposing it to a network (see access.py).

Routes: ``/`` and the frontend files, ``WS /ws`` (live simulation), ``/healthz``, ``/runtime-config.js``
and ``/api/*`` (decision outputs, GIS/validation downloads, LLM models, RAG, scenario upload, prompts).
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

# Always revalidate frontend files, so an update never runs with stale CSS/JS
_NO_CACHE = {"Cache-Control": "no-cache"}


def configure_logging(level: int | None = None) -> None:
    """Attach a timestamped console handler with the connection id to the project loggers.

    The level comes from ``LOG_LEVEL`` (default INFO). Output goes to stdout only; redirect it in the
    shell to keep a log file.
    """
    from .logctx import SessionIdFilter
    if level is None:
        level = getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s][sess %(sid)s] %(message)s", "%H:%M:%S"))
    handler.addFilter(SessionIdFilter())  # provides record.sid for %(sid)s
    for name in ("llm_abm_simulator", "llm_server"):
        lg = logging.getLogger(name)
        lg.handlers = [handler]
        lg.setLevel(level)
        lg.propagate = False


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # Configure at startup, not on import: disabling propagate on import would break caplog tests
    configure_logging()
    access.install_log_redaction()  # uvicorn logs paths that include ?token=
    if access.configured_token() == "auto":  # only start_demo.sh expands it to a random value
        logger.warning("DEMO_TOKEN=auto 未被展開，token 就是字面值 'auto'；請用 start_demo.sh 或自行設定隨機值")
    elif access.configured_token():
        logger.info("DEMO_TOKEN 已啟用：/ws 與修改型 API 需帶存取 token（token 內容不記錄）")
    from llm_server import rag_store
    rag_store.preload_files(config.rag_preload_paths())  # [rag].preload: demo knowledge files
    yield


# Maximum POST body in bytes (default: _DEFAULT_MAX_BODY). The full Tainan graphml is about 25 MB
MAX_BODY_BYTES = {"/api/rag/add": 10 * 2**20, "/api/scenario/upload": 100 * 2**20}
_DEFAULT_MAX_BODY = 2**20


def create_app() -> FastAPI:
    app = FastAPI(title="LLM ABM 交通模擬器", version="0.1.0", lifespan=_lifespan)
    frontend = config.FRONTEND_DIR

    @app.middleware("http")
    async def _check_host(request: Request, call_next):
        # Block DNS rebinding (Host allow-list); a POST needs a Content-Length within the limit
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
        """Serve runtime settings to the frontend.

        The CARTO basemap key comes from the CARTO_KEY environment variable (start_demo.sh reads it from
        .env) and is never committed to the repo.
        """
        cfg = {"cartoKey": os.getenv("CARTO_KEY", "").strip()}
        body = f"window.RUNTIME_CONFIG = {json.dumps(cfg)};\n"
        return Response(body, media_type="application/javascript", headers={"Cache-Control": "no-store"})

    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket) -> None:
        # Check access before creating a session: a rejected connection must not build an engine or
        # take over the active connection. Accept first, then close with the dedicated code;
        # otherwise the browser only sees 1006.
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
        """List the N of every output/decision_making_output_N.txt, in ascending order."""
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
        """Return the raw text of decision output N."""
        p = config.OUTPUT_DIR / f"decision_making_output_{n}.txt"
        if not p.exists():
            return JSONResponse({"error": "not found"}, status_code=404)
        try:
            text = p.read_text(encoding="utf-8")
        except OSError:
            logger.exception("讀取 decision 輸出失敗：%s", p.name)
            return JSONResponse({"error": "read failed"}, status_code=500)  # the exception contains paths
        return JSONResponse({"step": n, "text": text})

    @app.get("/api/gis/{name}", response_model=None)
    async def get_gis_export(name: str):
        """Download an exported GIS layer (Shapefile zip written to output/ by the WS export_gis action)."""
        # Prevent path traversal: only gis_*.zip inside output/
        if "/" in name or "\\" in name or ".." in name or not re.fullmatch(r"gis_[\w.]+\.zip", name):
            return JSONResponse({"error": "invalid name"}, status_code=400)
        p = config.OUTPUT_DIR / name
        if not p.exists():
            return JSONResponse({"error": "not found"}, status_code=404)
        return FileResponse(p, media_type="application/zip", filename=name)

    @app.get("/api/validation/{name}", response_model=None)
    async def get_validation_export(name: str):
        """Download a validation CSV zip (written to output/ by the WS export_validation action)."""
        # Prevent path traversal: only validation_*.zip inside output/
        if "/" in name or "\\" in name or ".." in name or not re.fullmatch(r"validation_[\w.]+\.zip", name):
            return JSONResponse({"error": "invalid name"}, status_code=400)
        p = config.OUTPUT_DIR / name
        if not p.exists():
            return JSONResponse({"error": "not found"}, status_code=404)
        return FileResponse(p, media_type="application/zip", filename=name)

    @app.get("/api/llm/models")
    async def list_llm_models() -> JSONResponse:
        """List the registered vLLM models; one is usable only while its vllm serve is online."""
        from llm_server.model_registry import VLLM_MODELS
        return JSONResponse({"backend": "vllm", "models": VLLM_MODELS})

    @app.get("/api/rag/status")
    async def rag_status() -> JSONResponse:
        from llm_server import rag_store
        return JSONResponse(rag_store.stats())

    @app.post("/api/rag/add", dependencies=[Depends(access.require_token)])
    async def rag_add(body: dict) -> JSONResponse:
        """Add a plain-text knowledge document. body: {name, text}."""
        from llm_server import rag_store
        text = str(body.get("text", ""))
        if not text.strip():
            return JSONResponse({"error": "text 為空"}, status_code=400)
        # Recomputing TF-IDF can take seconds, so run it in a thread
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
        """Register an uploaded scenario (file contents as text, no multipart).

        body: {key, name, county_filter, dest_lat, dest_lng, dest_town,
               roads_graphml (GraphML text in this project's format), population_csv (optional text)}

        The GraphML must load and carry coordinate attributes before the files and manifest are written.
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
        tmp = gpath.with_name(gpath.name + ".tmp")  # replaces the existing file only after validation
        tmp.write_text(graphml_text, encoding="utf-8")

        def _check() -> nx.Graph:
            # Requires the format of build_roads / build_scenario, in which nodes carry coordinates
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
        """Return the editable prompts (label, default, current value, whether overridden)."""
        from llm_server import agent_profile, decision_making, prompt_store  # noqa: F401  registers prompts
        return JSONResponse(prompt_store.snapshot())

    # Static frontend files, served under /static and at the root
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
