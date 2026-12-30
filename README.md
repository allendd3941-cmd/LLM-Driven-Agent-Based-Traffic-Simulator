# LLM-Driven Mesoscopic Traffic ABM on a Real City Road Network

**Accepted to ACM SIGSPATIAL 2026 — Demo Track**

An interactive demo of large-language-model agents making spatially-grounded travel decisions on the
real OpenStreetMap road network of **Tainan, Taiwan** (all 37 districts, ~15.8k nodes / ~42.5k links).
Thousands of vehicles converge on the Asia-Pacific Baseball Stadium for a game and leave again afterwards.
Each event vehicle perceives the congestion around it, remembers its trip, and gets a behavioural strategy
from an LLM. Traffic physics and route choice run in [UXsim](https://github.com/toruseo/UXsim), and the result
streams live to a web map.

![Demo screenshot](docs/images/demo.png)

## Highlights

- The full Tainan drive network from OSM, clipped to the official county boundary, with gravity-model
  demand from all 37 districts.
- The LLM chooses a strategy, not a path: `fast`, `avoid_congestion` or `tolerate_congestion`. Each maps onto
  UXsim's own route-choice parameters.
- Agents perceive traffic as short qualitative labels (here, next road, district hotspots, city trend) and
  keep one fixed-size trip memory.
- Only vehicles that hit congestion call the LLM, in parallel batches, so cost follows the number of decision
  events rather than agents × steps.
- Uploaded documents such as event traffic plans are retrieved (TF-IDF) into the decision prompts.
- A chat panel answers questions about the current state and turns `Send 300 vehicles from 永康區` into a live
  demand surge.
- A deterministic rule-based core is the comparison baseline and sets each vehicle's initial strategy; if an LLM
  call fails, vehicles keep the strategy they have.
- Post-run analysis (volume, level of service, bottlenecks), 55 detectors at real camera locations, and
  shapefile / CSV export.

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
| Start / Pause / Step / Reset | Run the simulation (1 step = 1 simulated minute) |
| Event Vehicles / Background Traffic | Set vehicle counts, then *Apply Settings* |
| Decision Core, LLM Model | Switch between LLM and rule-based, and between the 7B and 1.5B models |
| Click a vehicle | Persona, trip memory, current mode, the LLM's stated reason and the path travelled |
| Chat: Ask / Intervene | Ask about the current state, or add vehicles mid-run (district names in Chinese, e.g. 東區) |
| Declare Egress Start | End the game and send spectators home |

Every control is described in [`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md).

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
re-decide, maps their `action_mode` onto UXsim route choice, and advances UXsim by one minute. See
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Configuration

All parameters are in [`config/simulation.toml`](config/simulation.toml).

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
tests/                        pytest suite
start_demo.sh                 one-command GPU demo launcher
Dockerfile                    container for the web app
```

## Tests

```bash
uv run --extra dev pytest
```

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): system design, the UXsim backend, limitations.
- [`docs/AGENT_DECISIONS.md`](docs/AGENT_DECISIONS.md): action modes, perception, memory, and scaling the LLM layer.
- [`docs/DEMAND.md`](docs/DEMAND.md): event demand, staged departure, background traffic, egress.
- [`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md): what each control in the web demo does.
- [`docs/DATA.md`](docs/DATA.md): data sources, licences and export formats.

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
