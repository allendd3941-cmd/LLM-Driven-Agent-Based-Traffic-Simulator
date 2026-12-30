# Demo Guide

What each part of the web demo does. For setup see the [README](../README.md); for the design see
[ARCHITECTURE.md](ARCHITECTURE.md). The frontend sends WebSocket messages of the form `control{action, value}`;
uploads and downloads use HTTP. The UI is in English by default; set `window.LANG = "zh"` before `i18n.js` loads
for Chinese.

## Layout

- **Top bar:** Start / Pause / Step / Reset, run status, connection status.
- **Left panel:** Simulation Settings, Traffic Detectors, Decision Core, Arrival / Departure Timing, Layers,
  Event Phase.
- **Map:** KPI bar, legend and the Assistant button. Clicking an event vehicle opens the inspector (mode, last
  decision and its reason, trip summary, persona) and draws the path travelled so far.
- **Bottom panel:** Live, Analysis and Log tabs.

Changes to vehicle counts, cycles, timing and detectors take effect together when you press **Apply Settings**,
which re-initialises the simulation. Reset a running simulation first.

## Decision core

- **LLM** (default) decides from persona and perception. Only vehicles that hit congestion call it (see
  [AGENT_DECISIONS.md](AGENT_DECISIONS.md#scaling)).
- **Rule-based** is deterministic and needs no GPU. It also sets the initial mode of every vehicle; when an LLM
  call fails, the affected vehicles keep their current mode.

Switching affects event vehicles only; background vehicles are always rule-based. The LLM-only controls are
hidden while the rule-based core is selected.

- **LLM Model** switches between Qwen2.5-7B-Instruct and Qwen2.5-1.5B-Instruct for every LLM use. Offline models
  are disabled in the list.
- **Regenerate Personas** rebuilds the persona pool (`[profile].pool_size`).
- **Prompts** edits the persona and decision prompts live; empty text restores the default. Decisions still go
  through a JSON schema, so an edited prompt cannot break parsing.

## RAG knowledge base

**Upload Documents** accepts plain text, Markdown and CSV up to 10 MB. Relevant passages are added to the decision
and persona prompts; the rule-based core does not use them. A fictional sample document (`[rag].preload`) is
loaded at startup.

Retrieval uses TF-IDF over character n-grams, which works for Chinese and English. Each decision batch builds
three queries (situation, task, persona) and fuses the results into the top 4 passages. The decision log shows
which passages a batch used; click one for its text and score.

## Assistant

- **Ask** answers questions about the current state (step, arrivals, traffic, hotspots, vehicles at red lights)
  and does not change the simulation.
- **Intervene** turns a sentence into one of two actions. A keyword parser runs first; the LLM is asked only when
  the action or district is not recognised.
  - *Demand surge*, e.g. `Send 300 vehicles from 永康區`: adds event vehicles, 1–1000 per command and at most
    5000 per run.
  - *Avoid area*: penalises links within 2500 m of the district centroid. It affects routing only in the
    legacy engine; the UXsim engine just records it.

## Arrival and egress

Event vehicles leave home over a configurable window and appear on the map when they depart. **Declare Egress
Start** ends the game: parked vehicles leave within the egress window and drive home. The options, including
whether the ingress memory carries over, are described in [DEMAND.md](DEMAND.md#egress).

## Traffic detectors

Drag the camera icon onto the map; it snaps to the nearest road within 1.5 km. Detectors count each vehicle
entering the link by type and source. By default the 55 validation cameras are loaded (see
[DATA.md](DATA.md#detectors-and-validation-cameras)).

## Analysis

The Analysis tab fills in when the run ends, or on request:

1. **Event layer:** arrival curve, travel times, origins compared with the gravity model, signal stops.
2. **Network layer:** volume over time, level of service, bottleneck links by V/C, event share of the load.
3. **Egress layer:** evacuation curve, travel times, home districts, clearance time (90% home).
4. **Traffic detectors:** counts per detector as a table and curves.
5. **GIS export** as shapefiles and 6. **validation CSV** for comparison with camera data (see
   [DATA.md](DATA.md#exports)).

Charts can be saved as PNG and the time series as CSV. Level of service is mapped from the congestion proxy, not
HCM-calibrated.

## Scenarios

Two scenarios are built in: `tainan_stadium` (default) and `tainan_station`. A new city can be added from the
command line (needs network access):

```bash
python -m llm_abm_simulator.spatial.build_scenario --key kaohsiung_arena --name "Kaohsiung Arena" \
  --county 高雄 --dest-lat 22.669 --dest-lng 120.302 --dest-town 左營區 --population <population.csv>
```

The result in `data/scenarios/` is registered at the next start. The bundled population file covers Tainan only,
so other cities need a `town_name,population` CSV. **Upload Scenario** does the same from the browser (up to
100 MB) for a graphml produced by `build_scenario` or `build_roads`; other OSM files are not supported.

## Large-scale rendering

Up to `[ui].render_individual_max` vehicles (default 1500) are all drawn. Above that, only road congestion is
shown when zoomed out (below `[ui].agent_min_zoom`), and only vehicles inside the viewport when zoomed in.
Statistics and charts always cover all vehicles.

With `[ui].queue_render`, vehicles waiting at a red light are drawn staggered along the approach. This changes the
display only.

## Logs

The decision log lists each LLM decision with its reason and counts triggered, decided and fallback vehicles.
Fallback vehicles got no usable decision and kept their mode; many of them point to unparseable LLM output. Raw
JSON is written to `output/`. The system log records actions, steps, connection events and errors.

## Basemaps

With `CARTO_KEY` in `.env`: CARTO Positron (default), dark and Voyager. Without it: OpenStreetMap (default) and
Esri imagery. The layer control also adjusts brightness, contrast and saturation.

## Access control

- **Hosts:** only local names are accepted by default. Add others with `ALLOWED_HOSTS` (comma-separated; `*`
  disables the check).
- **WebSocket origin:** a browser's Origin must match the host. Clients that send no Origin are allowed.
- **`DEMO_TOKEN`** (optional): `/ws` then requires `?token=`, and state-changing requests require the
  `X-Demo-Token` header. Read-only requests do not. Tokens are redacted from logs. `start_demo.sh` accepts
  `DEMO_TOKEN=auto`.

## Interface reference

| Action or route | Purpose |
| --- | --- |
| `set_mode` `"rule"` / `"llm"`, `set_llm` `{model}` | Decision core and model |
| `apply_config`, `set_ambient`, `set_scenario`, `set_view` | Settings, scenario, viewport |
| `set_prompt` `{name, text}`, `GET /api/prompts` | Prompt editor |
| `intervene`, `clear_intervention`, `declare_egress`, `analysis`, `get_agent_path` | Runtime actions |
| `GET /api/llm/models` | Model availability |
| `GET /api/rag/status`, `POST /api/rag/{add,clear,toggle}` | RAG store |
| `POST /api/scenario/upload` | Scenario upload |
| `GET /api/gis/<name>`, `GET /api/validation/<name>` | Downloads |
