# Travel Demand

- **Event vehicles** drive to the stadium. Their origins come from an attraction-constrained gravity model
  ([event demand](#event-demand)) and their departures are staggered ([staged departure](#staged-departure)).
- **Background vehicles** provide the base network load. Their OD pairs come from a production-constrained
  gravity model ([background traffic](#background-traffic)).
- After the operator declares egress, event vehicles drive home ([egress](#egress)).

All sampling uses the engine's seeded RNG, so the same seed gives the same demand. The timing settings below can
also be changed in the *Arrival / Departure Timing* card.

## Event demand

The origin district is drawn independently of the persona: the persona pool needs only a few hundred archetypes,
and origins follow whatever population data the scenario provides.

```
weight_i = population_i × f(d_i)
  f(d) = exp(−beta · d_km)      (decay = "exp", default)
       = d_km^(−beta)           (decay = "power")
  P_i  = weight_i / Σ weight     (probability of drawing district i)
```

`d_i` is the distance from the centroid of district i to the stadium (EPSG:3826), floored at `min_distance_km`.
Each vehicle draws one district from `P` and starts at a random road node in it.

```toml
[demand]
enabled = true        # false → fall back to the default origin assignment
beta = 0.08           # distance decay; larger = more concentrated near the stadium
decay = "exp"         # "exp" or "power"
min_distance_km = 0.5
dest_pool_per_capita = 1000  # 0 or negative = off
```

Populations are read from `data/gis/town_population.csv` (see [DATA.md](DATA.md#district-population)). Without
population data, gravity sampling is skipped.

### Destination pool

Background destinations and egress homes are drawn from `ceil(population / dest_pool_per_capita)` distinct random
nodes per district. This bounds the number of destinations UXsim has to route to (see
[ARCHITECTURE.md](ARCHITECTURE.md#city-scale-performance)). The pool uses its own RNG, so it does not affect the
other draws; origins can still be any node in the district.

### Arrival circle

An event vehicle's destination is a road node within `arrival_radius_m` (600 m) of the stadium, standing in for
nearby car parks and entrances. One of the `arrival_gates_per_car` (default 5) circle nodes nearest to the origin
is picked by a stable hash, so vehicles from the same direction do not pile onto one node. If the circle contains
no nodes, the stadium node is used. A larger radius reduces convergence on the core but makes "arrived" looser.

`arrival_distance_threshold_m` is a different setting, used only by the legacy engine.

## Staged departure

Each event vehicle has a `departure_cycle`. Until then it does not move, is not counted in the flow and is not
drawn (KPI *Not Departed*). Background vehicles are not staged.

```toml
[departure]
window_minutes = 30      # 0 = everyone departs at once
profile = "uniform"      # uniform | front_loaded (more early) | peak (more near game start)
```

## Background traffic

Background vehicles give event vehicles a loaded network to react to. They use the rule-based core, never call
the LLM, keep no memory and cannot be inspected.

- **OD pairs** (`demand.sample_od_pairs`): origin i ∝ `population_i`, destination j ∝ `population_j × f(d_ij)` with
  j ≠ i, using `[demand].beta` and `decay`.
- **Respawn:** a vehicle that arrives starts a new trip from where it is, which keeps the flow steady.
- Without population data, background traffic is disabled.

```toml
[ambient]
enabled = true
count = 0            # vehicles kept on the network; can be set in the frontend
respawn = true       # false = stop on arrival
max_count = 100000   # upper limit for the frontend
```

### Two-layer analysis

`build_analysis` reports event vehicles and the network separately:

- **Event layer** (event vehicles only): arrival curve, travel times, origins compared with the gravity
  expectation, signal stops.
- **Network layer** (all moving vehicles): flow over time by source, level of service A–F, the links with the
  highest peak V/C, and the event vehicles' share of the load in vehicle·steps.

## Egress

```
ingress (to the stadium) → dwell (parked) → egress (driving home) → home
```

Parked vehicles are not counted in the network flow. Egress starts only when the operator presses *Declare Egress
Start*; there is no automatic schedule.

```toml
[egress]
destination = "residence"   # residence | origin
window_minutes = 5          # vehicles leave within this window
profile = "peak"            # peak (most leave at once) | uniform | gradual (skewed late)
extend_minutes = 60         # extra run time after the declaration; 0 = no extension
# carry_ingress_memory      # default true (config.py)
```

- **Destination:** `residence` uses the persona's `residential_location` mapped to a district. Vehicles without a
  usable one, including all rule-based vehicles, draw a district in proportion to population. `origin` returns to
  the starting point. Homes are fixed when the vehicle is created.
- **Memory:** with `carry_ingress_memory = true` the ingress memory stays available to egress decisions; with
  `false` the two legs are independent. Running the same seed both ways isolates the effect.
- **Analysis:** evacuation curve, egress travel times, home districts, and the clearance time (minutes from the
  declaration until 90% of the vehicles that reached the stadium are home).

Egress is a single trip home. A run ends at most `extend_minutes` after `max_steps`, so vehicles still on the road
by then leave the clearance time incomplete.

## Code map

| Topic | Code |
| --- | --- |
| Gravity models, residence sampling | `mobility/demand.py` |
| Destination pool, arrival circle | `engine._build_dest_pool`, `_build_arrival_nodes`, `_assign_arrival_node` |
| Background vehicles | `engine._build_ambient_agents`, `uxsim_engine._respawn_arrived_ambient_ux` |
| Egress | `engine._assign_home`, `declare_egress`, `_handle_egress`, `_egress_analysis` |
| Network layer | `engine._network_analysis` |
