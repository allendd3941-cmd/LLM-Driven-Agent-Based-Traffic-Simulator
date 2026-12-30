# Agent Decisions

What the LLM decides for event vehicles ([action modes](#action-modes)), what it sees
([perception](#perception)), what it remembers ([memory](#memory)), and how this scales to thousands of agents
([scaling](#scaling)). For the overall system see [ARCHITECTURE.md](ARCHITECTURE.md).

Perception and memory are deterministic templates without LLM calls; each decision batch makes exactly one LLM
call. Background vehicles always use the rule-based core and keep no memory.

Label values are constants in `src/llm_abm_simulator/domain/agent.py` and are shown as the code emits them;
some are Chinese, with an English gloss below.

## Action modes

The decision core returns only a mode name; the engine turns it into route choice.

| Mode | Meaning | UXsim setting |
|---|---|---|
| `fast` | Wants to go faster | `homogeneous_DUO` with no prefer/avoid sets (shortest time) |
| `avoid_congestion` | Detours around congestion | DUO + `set_links_avoid` for links with `congestion_proxy ≥ [perception].crowded_road_threshold` (default 0.6). Every node keeps at least one exit, so vehicles cannot get stuck. |
| `tolerate_congestion` | Accepts congestion | Freezes the current `route_pref` with principle `"fixed"`; no re-routing |

A mode change applies on the next step. `avoid_congestion` also recomputes its avoid set when the vehicle is in
congestion and `[scaling].reroute_cooldown_minutes` have passed since the last recompute. Background vehicles
always use plain DUO. Implementation: `_inject_routes`, `_apply_action_mode` and `_safe_congested_avoid_set` in
`simulation/uxsim_engine.py`.

At low congestion the modes may take the same route; differences appear once congestion builds up.

### Legacy engine

With `LLM_ABM_ENGINE=legacy` the project computes its own Dijkstra paths (`spatial/routing.py`), and each mode is
a set of weights and flags under `[action_modes.<mode>]`. These settings have no effect on UXsim.

```
edge_cost = length × (
    w_time     · (length / speed) / 100
  + w_distance · 1
  + w_comfort  · (1 + congestion × 1.5)
  + w_capacity · (1 + congestion × 2.0)
)
```

| Flag | Effect | Off value |
|---|---|---|
| `congestion_penalty` | Cost × (1 + penalty × congestion) | `0.0` |
| `avoid_threshold` | Edges with `congestion_proxy` above this cost ×25 | `1.0` |
| `road_class_bias` | Above 0, discounts arterials and penalises minor roads | `0.0` |
| `recompute_on_crowded` | Recompute the path when congested | `true` |
| `route_randomness` | Deterministic per-edge cost perturbation (± this value) that spreads traffic | `0.0` |

With `[scaling].route_trees = true` (default), routes come from one reverse shortest-path tree per mode and
destination, so `route_randomness` no longer varies per vehicle. The weights are demo settings, not calibrated
against measured data.

## Perception

The LLM sees the road ahead, the spread of congestion, the vehicle's own speed and its current road, all as
qualitative labels to keep the prompt short.

### Global environment

Sent once per step, independent of the number of agents (`engine._llm_environment`):

| Field | Content |
|---|---|
| `cycle`, `destination_town` | Current cycle and event destination |
| `overall_traffic` | `smooth` / `normal` / `congested`, from the average `congestion_proxy` and the `[memory]` `feel_*` thresholds |
| `congestion_trend` | `improving` / `steady` / `worsening`, against the previous step (threshold ±0.02) |
| `congestion_hotspots` | Up to `hotspots_top_k` congested districts, each `{town, level, crowded_roads}` |

Hotspots are aggregated from the agents' districts and roads, so the cost is O(agents) and the network is not
scanned.

### Per-vehicle view

| Field | Content |
|---|---|
| `current_road` | Road name and class; falls back to class or road ID if unnamed |
| `traffic_here` | `smooth` / `normal` / `congested` on the current link |
| `speed_status` | `自由流` (free-flow) / `略慢` (slightly slow) / `壅塞緩行` (crawling) / `已抵達` (arrived), from speed ÷ limit |
| `road_ahead` | UXsim: whether the next link toward the destination is congested, `下一條路壅塞（<road>）` or `前方順暢` (clear ahead). Legacy: scans the path for `lookahead_distance_m`. |

```jsonc
"current_road": "南科九路（secondary）",
"traffic_here": "normal",
"speed_status": "略慢",
"road_ahead": "下一條路壅塞（南科路）"
```

A link counts as congested here when `congestion_proxy ≥ [memory].feel_congested_proxy`. The other thresholds are
in `[perception_context]`. `llm_server/perception.py` composes these fields into the text of the decision prompt.

## Memory

Each event vehicle keeps one fixed-size memory, updated every step rather than appended to. It records
impressions a person would recall ("jammed around there, changed strategy twice, took about half an hour")
instead of raw numbers. The `summary` comes from a template, never from the LLM.

```jsonc
{
  "summary": "From 官田區 to 安定區; mostly smooth; hit congestion around 善化區; switched strategy 2 time(s), now using \"avoid_congestion\"; approaching the destination; traveled ~30 min.",
  "step": 30,
  "where": "善化區・南科九路",        // district and road
  "traffic_feel": "normal",         // smooth / normal / congested
  "mode_used": "avoid_congestion",
  "moved": "前進中",                 // moving / 緩慢 (slow) / 停滯 (stalled)
  "getting_closer": true,
  "remaining": "約 7.6 公里",        // about 7.6 km
  "elapsed": "約 30 分鐘（30 步）",   // about 30 min (30 steps)
  "congested_spots": ["善化區"],     // deduplicated, at most congested_spots_max
  "mode_switches": 2,
  "overall_smoothness": "順暢"       // smooth / 中等 (moderate) / 不順 (rough)
}
```

| Impression | Source | `[memory]` thresholds |
|---|---|---|
| `traffic_feel` | `congestion_proxy` | `feel_congested_proxy`, `feel_normal_proxy` |
| `moved` | Displacement ÷ step time (km/h), so waiting at a red light counts as stalled | `moved_stalled_kmh`, `moved_slow_kmh` |
| `overall_smoothness` | Average `congestion_proxy` over the trip | `smoothness_rough_proxy`, `smoothness_mid_proxy` |

`agent.update_memory()` writes the memory each step and `run_perception` reads `memory.summary` into the prompt.
The inspector's *Trip summary* shows the same text. Whether the ingress memory carries over to egress is set by
`[egress].carry_ingress_memory` (see [DEMAND.md](DEMAND.md#egress)).

## Scaling

LLM cost follows the number of decision events, not agents × steps.

### Event-triggered decisions

An event vehicle calls the LLM only on the rising edge of a congestion signal: its current link becomes
congested, or congestion appears on the road ahead. Red lights, cruising, arrival and waiting to depart never
trigger a call.

- After a trigger the vehicle cannot trigger again for `[scaling].cooldown_minutes` of simulated time, nor within
  the same congestion episode.
- The initial mode comes from the rule-based core, so starting a run makes no per-vehicle LLM calls.
- The rule-based core decides for every event vehicle each step.
- `[scaling].event_triggered_decisions = false` makes the LLM decide for all event vehicles every step; on failure
  the rule-based core decides that step.

### Batched inference

Triggered vehicles are split into batches that are sent in parallel within the step:

- Batch size = `min([scaling].batch_size, safe size derived from [llm_budget])`, so prompts stay within
  `max_model_len` (an estimate). `python -m llm_abm_simulator.calibrate` measures `chars_per_token` more accurately.
- Concurrent requests = `min([scaling].concurrency, number of batches)`. vLLM queues anything above
  `--max-num-seqs`.
- Results are applied in a fixed vehicle order after all batches return. Vehicles in a failed batch keep their
  current mode.
- The step-wide road state precedes the batch-specific part of the prompt, so vLLM can cache the shared prefix.

### Running vLLM

`./start_demo.sh` starts both servers; its header lists the options. To start one manually (Linux + GPU, in its
own environment):

```bash
uv venv .vllm-env --python 3.12
uv pip install --python .vllm-env vllm ninja
source .vllm-env/bin/activate
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 \
  --port 8001 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.95 \
  --max-num-seqs 64 \
  --enable-prefix-caching
```

- Keep `--host 127.0.0.1`: vLLM has no authentication.
- Activate `.vllm-env` rather than using `uv run`, which switches to the project environment and fails with
  `Failed to spawn: vllm`.
- `ninja` is needed to compile the FlashInfer kernels at startup. If `nvcc` is missing, set
  `VLLM_USE_FLASHINFER_SAMPLER=0`.
- When both models share a GPU, their `--gpu-memory-utilization` values must sum to less than 1 (the script uses
  0.70 + 0.20).
- `--max-model-len` must be at least `[llm_budget].max_model_len`.
- Models must be in HF format. Very new GPUs (e.g. RTX 5090) need a recent vLLM and a CUDA 12.8+ build of torch.

Endpoints are set in `.env`: `VLLM_URL`, `VLLM_SMALL_URL` and optionally `VLLM_MODEL` (startup default, 7B if unset).

### Engine scaling

| Item | Approach | Setting |
|---|---|---|
| Placing vehicles | Each node is assigned to a district once with an `STRtree` | |
| Nearby vehicle count | Metre grid, O(vehicles); used in perception and the inspector | `[perception].nearby_mode = "grid" \| "exact"` |
| Current district | Lookup by node; may be off by one district at borders | `[perception].town_mode = "node" \| "exact"` |
| Rendering | Above a vehicle count, only the viewport is sent (see [DEMO_GUIDE.md](DEMO_GUIDE.md#large-scale-rendering)) | `[ui].render_individual_max` |
| Network cache | Parsed graphml shared across connections and resets | `[scaling].cache_network` |
| Parallel route initialisation (legacy engine) | Multiprocessing | `[scaling].init_workers`, `parallel_init_min_agents` |

None of these change vehicle trajectories with the rule-based core.
