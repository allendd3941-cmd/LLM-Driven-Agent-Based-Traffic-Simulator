# Architecture

A [UXsim](https://github.com/toruseo/UXsim) mesoscopic traffic simulation of the whole Tainan City road
network, an LLM layer that gives event vehicles their route strategies, and a FastAPI + Leaflet web demo. For
setup and usage see the [README](../README.md).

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

- The simulator calls the `llm_server` pipeline in-process; the only network hop is to vLLM.
- One vLLM process serves one model, so the 7B and 1.5B models run as two servers. The *LLM Model* dropdown
  switches the whole pipeline between them at runtime.
- If the LLM is unreachable, times out or returns unparseable output, the affected vehicles keep their current
  mode. The initial mode comes from the rule-based core, so a run completes without an LLM.

## Packages

### `llm_abm_simulator` (simulator)

| Module | Responsibility |
| --- | --- |
| `domain/` | Data models without I/O: `agent` (state, `action_mode`, trip memory), `road`, `town`, `state` (snapshots), `events` |
| `spatial/` | `road_network` (OSM graphml, downloaded on first run), `uxsim_builder` (graphml to UXsim `World`), `signals`, `gis_loader`, `gis_export`, and the `build_roads` / `build_signals` / `build_scenario` CLIs. `routing` is used only by the legacy engine. |
| `mobility/demand.py` | Gravity models for event-vehicle origins and background OD pairs |
| `decisions/` | `registry` (selectable cores), `mock_policy` (rule-based core), `llm_adapter` (call into `llm_server`), `response_parser`, `profile_pool` (personas) |
| `simulation/` | `engine` (step loop, perception, memory, analysis, snapshots), `uxsim_engine` (UXsim backend), `uxsim_sparse_routing`, `scheduler`, `metrics`, `profiling` |
| `web/` | `app` (static frontend, `/ws`, upload and export routes), `websocket` (one `SimulationSession` per connection, steps run off the event loop), `access` (host allowlist, demo token) |
| `config.py` | Typed dataclasses loaded from `config/simulation.toml`; their defaults are the fallback |

### `llm_server` (LLM pipeline)

| Module | Responsibility |
| --- | --- |
| `agent_profile.py` | Generates personas (identity, traits, mode preferences) |
| `perception.py` | Deterministic template that turns the simulator state into text; no LLM call |
| `decision_making.py` | Builds the decision prompt and returns `action_mode` and `reason` per agent |
| `llm_client.py` | vLLM transport (chat completions with structured outputs) |
| `llm_config.py`, `model_registry.py` | Endpoints and timeouts from `.env`; registry of the two models |
| `rag_store.py`, `rag_query.py` | TF-IDF retrieval and the per-batch queries |
| `sim_chat.py`, `sim_intervene.py` | *Ask* and *Intervene* |
| `prompt_store.py`, `prompts/` | Runtime prompt edits and the default templates |
| `json_utils.py` | Salvages malformed LLM JSON object by object |

### `simulation_web/frontend`

A Leaflet single-page app without a build step: `app.js` (WebSocket and message dispatch), `simulation.js`
(control panel, inspector, chat, uploads), `map.js`, `charts.js`, `i18n.js` (UI language) and `demo-auth.js`
(optional access token).

## Simulation step

One step is one minute of simulated time by default (`[time].step_minutes`).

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
        ENG->>DEC: vehicles that hit congestion
        alt LLM core
            DEC->>LLM: batched prompt (persona + perception [+ RAG context])
            LLM-->>DEC: JSON {action_mode, reason} per agent
        else rule-based core or background vehicle
            DEC-->>ENG: deterministic decision
        else LLM failure
            DEC-->>ENG: no decision, vehicles keep their mode
        end
        ENG->>ENG: map action_mode → UXsim route-choice parameters
        ENG->>ENG: UXsim exec_simulation(until next step)
        ENG-->>WS: snapshot (agents, road congestion, KPIs)
        WS-->>UI: state_update
    end
```

How vehicles perceive, decide and remember is covered in [AGENT_DECISIONS.md](AGENT_DECISIONS.md); where they
come from and go to, in [DEMAND.md](DEMAND.md).

## UXsim backend

The web layer, the decision cores and `llm_server` depend only on the `SimulationEngine` interface and
`SimulationState` snapshots. `UXsimEngine` subclasses `SimulationEngine` and replaces movement, queueing and
route choice with a UXsim `World`. The earlier hand-written engine is kept as a baseline
(`LLM_ABM_ENGINE=legacy`).

UXsim implements Newell's simplified car-following model (kinematic wave with a triangular fundamental
diagram), so queues and spillback come from the traffic physics.

Congestion is measured as occupancy: `congestion_proxy = min(1, vehicles / (kappa × length))`, where `kappa` is
the per-lane jam density × lanes. The same capacity feeds the map colours, the perception labels and the
exported V/C and LOS layers.

### City-scale performance

The full network has about 15.8k nodes and 42.5k links. Three changes make it run interactively:

- **Sparse route search** (`simulation/uxsim_sparse_routing.py`). UXsim's DUO update runs an all-pairs Dijkstra.
  Here destinations come from a bounded pool per district, and the search runs only for destinations in use.
  The resulting `route_pref` is element-wise identical to the native one (`tests/test_sparse_routing.py`).
- **Readback from `veh.log_t_link`** instead of `traveled_route()`, which avoids a linear link lookup that took
  about 93% of readback time (`tests/test_readback_edges.py`).
- **Trajectory logging off** (`[uxsim].vehicle_logging_interval = -1`). Logging every vehicle at every time step
  ran out of memory at about 73k vehicles. Edge sequences, detector counts and positions are unchanged
  (`tests/simulator/test_logging_off_equiv.py`).

## Determinism

All random draws use `[reproducibility].seed`. With the rule-based core the same seed gives the same run; with
the LLM core only the model's output varies, since perception and memory are deterministic templates. The
large-scale approximations `nearby_mode` and `town_mode` can be set to `exact`.

## Limitations

- Tainan publishes signal locations but no timing plans; the signal timings in `[signals]` are synthetic.
- District populations are approximate.
- LOS and capacity are derived from `congestion_proxy`, not calibrated against the HCM.
- Natural-language intervention supports a restricted action set, and `avoid_area` affects routing only in the
  legacy engine.
- Retrieval is TF-IDF, not semantic embeddings.
- With more vehicles than persona archetypes, vehicles share names.
- Scenario upload accepts only graphml in this project's format.
