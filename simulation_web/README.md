# simulation_web — frontend

A dependency-free Leaflet single-page app, served by the FastAPI backend in
[`src/llm_abm_simulator/web/`](../src/llm_abm_simulator/web). Run the app as described in the
top-level [`README.md`](../README.md) and open <http://localhost:8080>.

| File | Purpose |
| --- | --- |
| `frontend/index.html` | Layout: control panel, map, charts, chat |
| `frontend/index.css` | Light GIS / ops-console design system |
| `frontend/app.js` | WebSocket connection and message dispatch |
| `frontend/map.js` | Leaflet map: district boundaries, road congestion, vehicles, stadium, detectors |
| `frontend/charts.js` | Chart.js live charts and post-run analysis |
| `frontend/simulation.js` | Control panel, agent inspector, chat (Ask / Intervene), RAG upload |
| `frontend/i18n.js` | UI language (English by default) |
| `frontend/demo-auth.js` | Optional demo access token (`DEMO_TOKEN`) |

The frontend talks to the backend over `ws://<host>/ws`; message payloads such as `state_update` are
defined in `src/llm_abm_simulator/domain/state.py`. Runtime settings (the optional CARTO basemap key)
are served from `/runtime-config.js` and never stored in the repository.
