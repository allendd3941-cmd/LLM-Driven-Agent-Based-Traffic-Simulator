# LLM-Driven Mesoscopic Traffic ABM on a Real City Road Network

**Accepted to ACM SIGSPATIAL 2026 — Demo Track**

An interactive demo of large-language-model agents making spatially-grounded travel decisions on the
real OpenStreetMap road network of **Tainan, Taiwan** (all 37 districts, ~15.8k nodes / ~42.5k links).
Thousands of vehicles converge on the Asia-Pacific Baseball Stadium for a game and leave again
afterwards. Each event vehicle perceives congestion around and ahead of it, keeps a human-like trip
memory, and is given a behavioural strategy by an LLM. Traffic physics, queueing and route choice run
in [UXsim](https://github.com/toruseo/UXsim), and everything streams live to a web map.

![Demo screenshot](docs/images/demo.png)

---

## Highlights

- **Real geography at city scale.** The full Tainan drive network from OSM, clipped to the official
  county boundary, with gravity-model demand from all 37 districts. The network is built automatically
  on first run.
- **LLM decides strategy, the simulator decides paths.** The LLM assigns each agent one of three
  behavioural modes: `fast`, `avoid_congestion` or `tolerate_congestion`. Each mode maps onto UXsim's
  own route-choice parameters, so routes stay physically consistent and the project runs no shortest-path
  code of its own.
- **Spatial perception in natural language.** Agents receive compact qualitative labels: traffic here,
  speed versus limit, the next road toward the goal, district-level hotspots and a city-wide trend.
- **Single fixed-size trip memory.** A running impression plus trip aggregates, built deterministically.
- **Event-triggered, token-budgeted LLM calls.** Only vehicles that hit congestion re-decide, in parallel
  batches sized to the model's context window, so LLM cost scales with decision events rather than with
  agents × steps.
- **Retrieval-augmented decisions.** Upload documents such as event traffic plans; a TF-IDF retriever
  injects relevant passages into decision prompts. A fictional sample document is preloaded.
- **Talk to the simulation.** *Ask* answers questions about the current state; *Intervene* turns a
  sentence like `Send 300 vehicles from 永康區` into a live demand surge.
- **Never crashes on stage.** Any LLM failure falls back to a deterministic rule-based core, which is also
  the comparison baseline.
- **Analysis and export.** Live KPIs and charts, a post-run network analysis (volume, LOS, bottlenecks),
  55 default detectors at real camera locations, and shapefile / validation-CSV export.

## Quick start

Requirements: **Python ≥ 3.12** and [**uv**](https://docs.astral.sh/uv/). The first run downloads the
road network from OSM (network access needed once, ~1 min).

### Full demo with LLM agents (GPU server)

```bash
uv sync
uv venv .vllm-env && uv pip install --python .vllm-env vllm ninja   # vLLM in its own environment
uv run python -m llm_abm_simulator.spatial.build_roads        # build the road network once
cp .env.example .env         # optional: add a CARTO basemap key
./start_demo.sh
```

`start_demo.sh` checks the environment, starts two vLLM servers (Qwen2.5-7B-Instruct on `:8001`,
Qwen2.5-1.5B-Instruct on `:8002`; ~32 GB of GPU memory for both, or `SMALL_MODEL= ./start_demo.sh` for
7B only), waits until they are ready, and starts the web app on `127.0.0.1:8080`. It prints an SSH
tunnel command for viewing from a laptop; Ctrl+C stops everything it started. The comments at the top
of the script list all options.

The app accepts only `localhost` by default. To serve it on a LAN, run
`WEB_HOST=0.0.0.0 DEMO_TOKEN=auto ./start_demo.sh`: the script adds this machine's IP to `ALLOWED_HOSTS`, and
the token is then required for the WebSocket and every upload or setting change.

### Without a GPU (rule-based agents)

```bash
uv sync
uv run uvicorn llm_abm_simulator.web.app:app --host 127.0.0.1 --port 8080
```

Open <http://localhost:8080> (the first load downloads the road network). Choose **Rule-based** under
*Decision core*, set *Event Vehicles* (e.g. 3000) and *Background Traffic*, press **Apply Settings**, then
**Start**. To make rule-based the startup default, set `use_llm = false` under `[llm]` in
`config/simulation.toml`.

## Using the demo

| Control | What it does |
| --- | --- |
| Start / Pause / Step / Reset | Run the simulation (1 step = 1 simulated minute). |
| Event vehicles / Background traffic | Set the number of event vehicles and ambient background traffic, then *Apply Settings*. |
| Decision core | Switch between the LLM and the rule-based core at runtime. |
| LLM model | Switch between the 7B and 1.5B models; offline models are disabled. |
| Click a vehicle | Persona, trip memory, current mode and the LLM's stated reason; its inbound (blue) and outbound (pink) path. |
| Chat → Ask | Questions about the current state, answered from simulation data. |
| Chat → Intervene | `Send N vehicles from <district>` adds vehicles mid-run (district names in Chinese, e.g. 東區). |
| Upload documents | Add files to the RAG store, toggle retrieval, or clear it. |
| Declare Egress Start | End the game and watch spectators leave for home. |
| Export | Road LOS / volume / congestion shapefiles and per-camera validation CSVs. |

## Architecture

```mermaid
flowchart LR
    UI["Browser<br/>Leaflet + Chart.js"] <-->|WebSocket| WS["FastAPI session"]
    WS --> ENG["UXsimEngine<br/>(UXsim World)"]
    ENG --> DEC["Decision core<br/>rule-based / LLM"]
    DEC --> PIPE["llm_server<br/>persona · perception · decision · RAG"]
    PIPE -->|structured JSON| VLLM["vLLM<br/>Qwen2.5 7B / 1.5B"]
```

Each step reads UXsim's state back into perception labels and memory, lets vehicles that hit congestion
re-decide, maps their `action_mode` onto UXsim route choice, and advances UXsim by one minute.
City-scale performance relies on sparse destination pools with sparse route search, and on turning off
UXsim's per-step trajectory logging; equivalence with the native behaviour is covered by tests.
Details are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

| `action_mode` | UXsim mapping |
| --- | --- |
| `fast` | Dynamic user-optimal (DUO) shortest-time routing |
| `avoid_congestion` | DUO plus avoiding links above the congestion threshold, without stranding vehicles |
| `tolerate_congestion` | Current route frozen; no re-routing |

## Configuration

Everything is set in [`config/simulation.toml`](config/simulation.toml), with no code edits.

| Section | Controls |
| --- | --- |
| `[time]`, `[agents]` | Step length, run length, number of event vehicles |
| `[llm]`, `[llm_budget]`, `[scaling]` | LLM or rule-based core, context budget, batching and parallelism |
| `[perception]`, `[perception_context]`, `[memory]` | Congestion thresholds and qualitative label cut-offs |
| `[action_modes.*]` | The three behavioural modes |
| `[profile]` | Persona pool |
| `[demand]`, `[ambient]`, `[departure]`, `[egress]` | Gravity demand, background traffic, arrival and departure timing |
| `[uxsim]`, `[network]`, `[highway_specs.*]`, `[roads]`, `[signals]` | Simulation backend, network and road classes |
| `[rag]` | Documents preloaded into the retriever |
| `[reproducibility]`, `[ui]` | Seed, frontend defaults |

LLM endpoints and the optional CARTO key go in `.env` (see [`.env.example`](.env.example)).
`LLM_ABM_ENGINE=legacy` switches to the original hand-written engine as a baseline.

## Project structure

```
config/simulation.toml        all simulation parameters
data/                         GIS layers, traffic signals, validation cameras, RAG sample
src/llm_abm_simulator/
  domain/                     agents, roads, towns, snapshots
  spatial/                    road network, UXsim world builder, signals, GIS export
  mobility/demand.py          gravity-model demand
  decisions/                  rule-based core, LLM adapter, response parsing, persona pool
  simulation/                 engine, UXsim engine, sparse routing, metrics
  web/                        FastAPI app, WebSocket session, access token
src/llm_server/               LLM pipeline: personas, perception, decisions, RAG, chat, intervention
simulation_web/frontend/      Leaflet single-page app
scripts/                      benchmarks and analysis helpers
tests/                        pytest suite
start_demo.sh                 one-command GPU demo launcher
Dockerfile                    container for the web app
```

## Tests

```bash
uv sync --extra dev
uv run pytest
```

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): system design and the UXsim backend.
- [`docs/DATA.md`](docs/DATA.md): data sources, licences and export formats.
- Design notes in Traditional Chinese: [overview](docs/OVERVIEW_zh-TW.md),
  [behavioural modes](docs/ACTION_MODES_zh-TW.md), [perception](docs/ENVIRONMENT_zh-TW.md),
  [memory](docs/MEMORY_zh-TW.md), [demand](docs/DEMAND_zh-TW.md),
  [background traffic](docs/AMBIENT_zh-TW.md), [egress](docs/EGRESS_zh-TW.md),
  [LLM scaling](docs/SCALING_zh-TW.md), [demo features](docs/DEMO_FEATURES_zh-TW.md).

## Limitations

- Traffic signals are located from open data, but their timing is synthetic; Tainan publishes no phase
  timing.
- Road capacity is derived from UXsim jam density and OSM lane counts. OSM lane and speed tags are
  incomplete, so many roads use class defaults; this is not an HCM-calibrated capacity.
- District populations are approximate.
- The sample RAG document is fictional.

## License and data

Code, prompts and documentation are released under the [MIT License](LICENSE). Data keeps its original
licence: road network © OpenStreetMap contributors (ODbL); district boundaries and traffic signals are
Taiwan government open data (Open Government Data License); validation camera locations come from the
iTraView intersection camera list. See [`docs/DATA.md`](docs/DATA.md).
