# Data and Output Policy

Where the data comes from, how it is used, and what the simulator exports.

## GIS Data

`data/gis/` contains the spatial inputs:

| Layer | Content | Source |
| --- | --- | --- |
| `TOWN_MOI_1140318_3826.*` | Township (district) boundaries, TWD97 / TM2 (EPSG:3826) | Ministry of the Interior township boundary open data (Open Government Data License) |
| `亞太棒球場_accurate.*`, `亞太棒球場_point.*` | Asia-Pacific Baseball Stadium footprint and point (the event destination) | Digitised for this project |
| `town_population.csv` | Approximate population per district | See below |

The GIS files are not covered by the repository MIT License; they remain subject to their original
licences.

## Township Population Data

`data/gis/town_population.csv` (`town_name,population`) feeds the gravity-model demand generation
that assigns each agent's origin township (see `docs/DEMAND_zh-TW.md`).

- **Values are approximate (~2023 magnitude)** — adequate for the model's *relative* weighting. Official
  figures (MOI household registration / Tainan City civil affairs monthly report) can be dropped in with
  the same `town_name,population` format; no code change needed.
- If the file is missing or all populations are 0, demand generation is skipped and the existing
  origin assignment is kept.

## Road Network (full Tainan City)

`data/tainan_roads.graphml` is the OSM **drive** network for the **whole Tainan City** (all 37
districts, ≈15.8k nodes / 42.5k edges, ≈24 MB), built by clipping the OSMnx download to the TOWN_MOI
county boundary (`gis_loader.load_county_boundary_wgs84`).

- **Git-ignored** (too large to track). **Auto-built on first run** (`road_network.load_road_network`
  → OSMnx download → save; `osmnx` is a base dependency), so network access is needed only the first time.
  To rebuild: delete the file or run `python -m llm_abm_simulator.spatial.build_roads`.
- For an offline machine, build it elsewhere and copy `data/tainan_roads.graphml` over.

### Speed limit, lanes, and capacity

Per-edge attributes are derived at build time from OSM and `config/simulation.toml` `[highway_specs]`:

- **Lanes** — read from the OSM `lanes` tag when present (two-way streets split per direction ≈ `lanes/2`),
  falling back to the highway-class default when absent. **OSM lane coverage is partial**, so many edges use
  the class default — an approximation, not surveyed lane counts.
- **Speed** — read from the OSM `maxspeed` tag when present (mph converted to km/h), else the class estimate.
  Motorcycle speed keeps the class car/moto ratio. Also partial coverage.
- **Capacity** — on the UXsim backend each link's storage is `kappa × length`, where
  `kappa = [uxsim].jam_density (per lane) × lanes`. The same value is the denominator of
  `congestion_proxy` (occupancy), the map colouring and the exported V/C and LOS layers.
  **Not an HCM-calibrated capacity (veh/hr)** — it is a physical jam-storage proxy.

## Analysis Exports (GIS shapefiles + detectors)

After a run, the demo can export **thematic GIS layers** (for QGIS/ArcGIS, e.g. a city traffic bureau):
road **service level (LOS, A–F)**, **volume** (cumulative passages by car/moto/event/ambient), and
**congestion** (peak proxy), plus a **detector** point layer. These are produced by
`engine.gis_road_records()` / `gis_detector_records()` → `spatial/gis_export.py` (geopandas
`to_file(driver="ESRI Shapefile")`), zipped and served via `GET /api/gis/<name>`.

- **CRS** EPSG:4326 (with `.prj`/`.cpg`); field names ≤10 chars (DBF limit).
- **Detectors** are default-bundled (the 55 validation cameras, see below) and/or user-placed, on-road
  (snapped) **passive counters** — they count vehicle **passages** by replaying every edge each vehicle
  traverses per step (independent of `step_minutes`), broken down by vehicle type × role; they do not
  affect the simulation (deterministic, reproducible).
- Written under `output/` (git-ignored).

## Scenario Bundles

Swappable-scenario bundles are written to `data/scenarios/` by
`python -m llm_abm_simulator.spatial.build_scenario` — each is a `<key>.json` manifest plus a
`<key>_roads.graphml` (OSM-derived, like the GIS data; large networks may need Git LFS or gitignore).
The built-in default (Tainan stadium) needs no manifest and uses `data/tainan_roads.graphml`.
See `docs/DEMO_FEATURES_zh-TW.md`.

## Traffic Signal Data

`data/traffic_light/` holds the scripts that collect traffic-signal data from Taiwan government open data
(e.g. data.gov.tw); see [`data/traffic_light/README.md`](../data/traffic_light/README.md). Treat the data like
the GIS data above — check source, attribution and the Open Government Data License before reuse.

- **Committed:** `data/tainan_signals.json` — the runtime signal artifact (signalised network nodes + phase
  axis + offset), built by `python -m llm_abm_simulator.spatial.build_signals`.
- **Git-ignored:** `raw/`, `processed/`, `shapefile/`, `metadata/`, `logs/` (the source `.dbf` files exceed
  GitHub's 100 MB limit). Needed only to rebuild the artifact.
- **Caveat:** Tainan has signal **point locations but no real phase timing** (timing exists only for
  Taipei/Penghu and does not join by ID). The simulation therefore uses **synthetic** cycle/yellow
  values from `[signals]` (see `spatial/signals.py`); do not present them as real signal timing.

## Validation Cameras (default detectors)

`data/validation_cameras.csv` (`device_group_id,camera_name,lon,lat,distance_to_stadium_km`) bundles the
**55 iTraView intersection cameras within 5 km of the stadium** — the set used for case-based validation
against real traffic counts. `device_group_id` is the camera UUID and matches `device_group_id` in the
observed report CSVs, i.e. the join key for pairing each real camera with its simulated counterpart.

- Loaded by `gis_loader.load_default_detectors()` → `[{lat, lng, ext_id, ext_name}, …]` and set as the
  **default detectors** on every web session (`SimulationSession`), so the demo monitors these 55 points
  out of the box. Each registered detector carries `ext_id` (the camera UUID) so its simulated passage
  counts map back to the matching real camera.
- Manual place/clear in the frontend still works; applying frontend detectors overrides the default set.
- If the file is missing, sessions start with no detectors. Cameras farther than the snap threshold from any
  road are skipped at registration, so the active count can be slightly below 55.

**Exporting validation CSVs.** The "匯出驗證 CSV" control (`export_validation` WS action →
`engine.export_validation_csv(case)`, `case` ∈ {weekend, weekday}) writes a zip with
`<case>_gameday.csv` (per-camera 5-minute passage counts keyed by `device_group_id`),
`<case>_nogameday.csv` (same structure, all zeros — the model has no event traffic on a non-game day) and
`<case>_run_params.csv` (run parameters). `case` sets the clock window start (14:00 / 16:30) and the file names.
Flow columns: `doc_count` = event vehicles, `total_count` = event + background, `background_count` =
`total_count − doc_count`; the first six columns (`camera_name,device_group_id,stream_id,time_start,doc_count,avg_speed`)
keep a fixed name and order. These CSVs feed an external validation script that is not included in this repository.

## Generated Outputs

`output/` holds local runtime artifacts (persona pool, LLM outputs, GIS/validation exports). It is git-ignored;
do not commit prompts, API responses or logs from it.

## Repository License Boundary

- Source code, documentation, prompts, and curated examples: MIT License.
- GIS files: original data source license.
- Local generated outputs under `output/`: not versioned.
- Third-party dependencies: each package keeps its own license.
