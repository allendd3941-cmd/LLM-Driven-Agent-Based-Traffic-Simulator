# Architecture

How the LLM-driven traffic ABM is put together: a [UXsim](https://github.com/toruseo/UXsim) mesoscopic
traffic simulation of the whole Tainan City road network, an LLM behaviour layer on top of it, and a
FastAPI + Leaflet web demo. For setup and usage see the top-level [`README.md`](../README.md).

## System overview

```mermaid
flowchart LR
    subgraph Browser
        UI["Leaflet map + Chart.js<br/>control panel · chat (Ask / Intervene)<br/>RAG upload · GIS / CSV export"]
    end
    subgraph Server["FastAPI (uvicorn)"]
        WS["web/websocket.py<br/>SimulationSession per connection"]
        ENG["simulation/uxsim_engine.py<br/>UXsimEngine (facade over UXsim World)"]
        DEC["decisions/<br/>rule-based core · LLM adapter"]
        PIPE["llm_server/<br/>persona · perception · decision<br/>RAG · chat · intervention"]
    end
    VLLM["vLLM (OpenAI-compatible)<br/>Qwen2.5-7B-Instruct :8001<br/>Qwen2.5-1.5B-Instruct :8002"]
    UI <-->|WebSocket /ws| WS
    WS --> ENG
    ENG --> DEC
    DEC -->|in-process call| PIPE
    PIPE -->|HTTP, structured outputs| VLLM
```

- **One process.** The simulator calls the `llm_server` pipeline in-process; there is no separate
  decision server. The only network hop is to vLLM.
- **Two selectable models.** One vLLM process serves one model, so the 7B and 1.5B models run as two
  servers. The frontend's *LLM model* dropdown switches the whole pipeline between them at runtime
  (`llm_server/model_registry.py`; availability is probed with `GET /v1/models`).
- **Graceful degradation.** If the LLM is unreachable, times out, or returns unparseable output, the
  affected batch falls back to the deterministic rule-based core; the demo never stops.

## Packages

### `llm_abm_simulator` (the simulator)

| Module | Responsibility |
| --- | --- |
| `domain/` | Pure data models: `agent` (state, `action_mode`, `role`, single trip `memory`), `road`, `town`, `state` (snapshots), `events`. No I/O. |
| `spatial/` | `road_network` (OSM graphml → graph + `Road`s; auto-download on first run), `uxsim_builder` (graphml → UXsim `World`), `signals`, `gis_loader`, `gis_export` (shapefile export), `geojson`, `build_roads` / `build_signals` / `build_scenario` CLIs. `routing.py` is used only by the legacy engine. |
| `mobility/` | `demand` — gravity model for event-car origins (population × distance decay) and ambient OD pairs. |
| `decisions/` | `registry` (selectable cores), `mock_policy` (rule-based core), `llm_adapter` (in-process call into `llm_server`), `response_parser`, `profile_pool` (stable persona pool). |
| `simulation/` | `engine` (base engine: per-step loop, perception features, hotspots/trend, memory, analysis, snapshots), `uxsim_engine` (UXsim backend), `uxsim_sparse_routing` (sparse route search), `scheduler`, `metrics`, `profiling`. |
| `web/` | `app` (FastAPI: static frontend, `/ws`, RAG / GIS / export routes), `websocket` (one `SimulationSession` per connection; steps run off the event loop), `access` (optional demo token). |
| `config.py` | Typed dataclasses loaded from `config/simulation.toml` — the single source of truth for tunables. |

### `llm_server` (the LLM pipeline)

| Module | Responsibility |
| --- | --- |
| `agent_profile.py` | Generates agent personas (identity, traits, mode preferences). |
| `perception.py` | **Deterministic template, no LLM call** — turns the simulator's qualitative state into a compact per-agent + global summary. |
| `decision_making.py` | Builds the decision prompt and calls the LLM with a JSON schema; returns each agent's `action_mode` and a short `reason`. |
| `llm_client.py` | vLLM transport (OpenAI-compatible chat completions); constrained decoding via top-level `structured_outputs`. |
| `llm_config.py` / `model_registry.py` | Endpoints and timeouts from `.env`; registry of the two served models. |
| `rag_store.py` | Opt-in TF-IDF retrieval (`char_wb` 2–4-grams, cosine similarity); multi-query + Reciprocal Rank Fusion; preloads `[rag].preload` on startup. |
| `rag_query.py` | Builds the per-batch retrieval queries (situation / task / persona) from simulation state. |
| `sim_chat.py` | Read-only Q&A about the current simulation state (*Ask*). |
| `sim_intervene.py` | Natural-language interventions (*Intervene*); keyword parser first, LLM fallback. |
| `json_utils.py` | Salvages malformed LLM JSON object by object. |
| `prompts/` | System, decision-making and persona prompt templates. |

## Per-step data flow

One simulation step is one minute of simulated time.

```mermaid
sequenceDiagram
    participant UI as Browser
    participant WS as SimulationSession
    participant ENG as UXsimEngine
    participant DEC as Decision core
    participant LLM as vLLM

    UI->>WS: control (start / pause / step / intervene …)
    loop each step
        ENG->>ENG: read back UXsim state → perception labels, memory
        ENG->>DEC: event-triggered re-decisions (congestion underfoot / ahead)
        alt LLM core
            DEC->>LLM: batched prompt (persona + perception [+ RAG context])
            LLM-->>DEC: JSON {action_mode, reason} per agent
        else rule-based core, LLM failure, or ambient car
            DEC-->>ENG: deterministic decision
        end
        ENG->>ENG: map action_mode → UXsim route-choice parameters
        ENG->>ENG: UXsim exec_simulation(until next minute)
        ENG-->>WS: snapshot (agents, road congestion, KPIs)
        WS-->>UI: state_update
    end
```

## UXsim backend

### Facade

The web layer, the decision cores and `llm_server` depend only on the `SimulationEngine` public interface
and `SimulationState` snapshots. `UXsimEngine` subclasses `SimulationEngine` and replaces only the
internals — movement, queueing and route choice — with a UXsim `World`. The original hand-written engine
remains available as a baseline with `LLM_ABM_ENGINE=legacy`.

UXsim is pure Python and mesoscopic (Newell's simplified car-following, i.e. kinematic wave with a
triangular fundamental diagram), so queues and spillback come from the traffic physics rather than
from a hand-tuned congestion factor.

### Decisions → routes: the LLM picks a strategy, not a path

The LLM outputs an `action_mode`. Each mode maps onto UXsim's own route-choice parameters; the project
computes no shortest paths of its own.

| `action_mode` | UXsim parameters | Effect |
| --- | --- | --- |
| `fast` | `route_choice_principle="homogeneous_DUO"`, no prefer/avoid sets | Follows UXsim's dynamic shortest-time routing. |
| `avoid_congestion` | DUO + `set_links_avoid(congested links)` | Detours around links whose occupancy exceeds `crowded_road_threshold`; recomputed after a cooldown. Every node keeps at least one non-avoided exit, so vehicles cannot get stranded. |
| `tolerate_congestion` | frozen copy of `route_pref` + principle `"fixed"` | Keeps its current route and does not re-route. |

Congestion is measured as UXsim occupancy: `congestion_proxy = min(1, vehicles / (kappa × length))`,
where `kappa` is the per-lane jam density × lanes. The same capacity feeds the map colouring, the
perception labels and the exported V/C and LOS layers.

### City-scale performance

The full network has ~15.8k nodes and ~42.5k links. Three changes make it run at city scale:

- **Sparse destinations + sparse route search** (`simulation/uxsim_sparse_routing.py`). UXsim's DUO update
  runs an all-pairs Dijkstra over every node. Instead, destinations are drawn from a per-district pool
  (`[demand].dest_pool_per_capita`), and route search runs only from the destinations currently in use.
  The resulting `route_pref` is element-wise identical to the native all-pairs result
  (`tests/test_sparse_routing.py`).
- **Readback without `traveled_route()`.** Edge entries per step are read from `veh.log_t_link`
  instead of rebuilding routes, which removed a linear `get_link` search that took ~93% of readback time
  (`tests/test_readback_edges.py`).
- **Trajectory logging off** (`[uxsim].vehicle_logging_interval = -1`). UXsim logs every vehicle at every
  time step by default, which caused out-of-memory kills at ~73k vehicles. Turning it off is proven not to
  change edge sequences, detector counts or positions (`tests/simulator/test_logging_off_equiv.py`).

### Perception on UXsim

Perception reads UXsim directly: occupancy, speed ratio (`veh.v` ÷ free-flow speed), nearby vehicle
count, district hotspots and the city-wide trend. Because UXsim decides routes node by node, *road
ahead* looks at the next link toward the destination in UXsim's shortest-time tree.

## Decision cores

- **LLM** (`[llm].use_llm = true`, the demo default): `llm_adapter` slices the persona pool, builds the
  deterministic perception text, optionally adds retrieved RAG context, and calls `decision_making`.
  The batch size is derived from the model's context budget (`[llm_budget]`).
- **Rule-based**: `mock_policy` chooses modes from congestion, distance and vehicle type. It is fully
  reproducible and serves as the baseline. It can be selected from the frontend at runtime.
- **Ambient (background) cars** always use the rule-based core and keep no memory
  (see `AMBIENT_zh-TW.md`).

## Cross-cutting properties

- **Determinism.** Seeded RNGs throughout; with the rule-based core, the same seed gives the same run.
  LLM text is the only non-deterministic input.
- **Robustness.** Malformed JSON is salvaged per object; LLM timeouts degrade per batch; personas are
  generated once into a stable pool and reused.
- **Configuration.** All tunables live in `config/simulation.toml`; `config.py` defaults are the fallback.
- **Privacy of keys.** The CARTO basemap key and the demo token come from the environment (`.env`), never
  from the repository.

## Design notes (Traditional Chinese)

| Doc | Topic |
| --- | --- |
| [`OVERVIEW_zh-TW.md`](OVERVIEW_zh-TW.md) | Contribution summary and doc map |
| [`ACTION_MODES_zh-TW.md`](ACTION_MODES_zh-TW.md) | The three behavioural modes |
| [`ENVIRONMENT_zh-TW.md`](ENVIRONMENT_zh-TW.md) | Spatial perception for the LLM |
| [`MEMORY_zh-TW.md`](MEMORY_zh-TW.md) | Single fixed-size trip memory |
| [`DEMAND_zh-TW.md`](DEMAND_zh-TW.md) | Gravity-model demand and arrival gates |
| [`AMBIENT_zh-TW.md`](AMBIENT_zh-TW.md) | Background traffic |
| [`EGRESS_zh-TW.md`](EGRESS_zh-TW.md) | Post-game egress |
| [`SCALING_zh-TW.md`](SCALING_zh-TW.md) | Scaling the LLM layer; vLLM launch flags |
| [`DEMO_FEATURES_zh-TW.md`](DEMO_FEATURES_zh-TW.md) | Demo feature reference |
| [`DATA.md`](DATA.md) | Data sources, licences and export formats |
