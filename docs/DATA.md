# Data

Where the data comes from, how it is used, and what the simulator exports.

| Data | Content | Source |
| --- | --- | --- |
| `data/gis/TOWN_MOI_1140318_3826.*` | District boundaries, TWD97 / TM2 (EPSG:3826) | Ministry of the Interior open data (Open Government Data License) |
| `data/gis/亞太棒球場_accurate.*` | Asia-Pacific Baseball Stadium destination point | Digitised for this project |
| `data/gis/town_population.csv` | Approximate population per district | See [below](#district-population) |
| `data/tainan_roads.graphml` | OSM drive network, built on first run (not in the repository) | © OpenStreetMap contributors (ODbL) |
| `data/tainan_signals.json` | Signalised network nodes | Taiwan government open data, supplemented with OpenStreetMap |
| `data/validation_cameras.csv` | 55 intersection cameras within 5 km of the stadium | iTraView intersection camera list |
| `data/rag/` | Fictional traffic plan used as the default RAG document | Written for this project |

The repository's MIT License covers code, prompts and documentation. Data keeps its original licence.

## District population

`town_population.csv` (`town_name,population`; lines starting with `#` are comments) feeds the gravity model
described in [DEMAND.md](DEMAND.md#event-demand). The values are approximate (about 2023) and serve only as
relative weights. Official household registration figures can be dropped in using the same format.

## Road network

`data/tainan_roads.graphml` covers all 37 districts of Tainan City (about 15.8k nodes, 42.5k edges, 24 MB),
clipped to the county boundary. It is downloaded with OSMnx on first run. To rebuild it, run
`python -m llm_abm_simulator.spatial.build_roads`. For an offline machine, build it elsewhere and copy the file.

Edge attributes are derived at build time from OSM and `[highway_specs]`:

- **Lanes:** the OSM `lanes` tag (halved per direction on two-way streets), otherwise the road-class default.
- **Speed:** the OSM `maxspeed` tag, otherwise the road-class default. Motorcycle speed keeps the class ratio.
- **Capacity:** `kappa × length`, where `kappa = [uxsim].jam_density × lanes`. This is jam storage, not an
  HCM capacity in vehicles per hour.

OSM coverage of both tags is partial, so many edges use class defaults.

## Traffic signals

Tainan publishes signal locations but no phase timing, so the simulation uses synthetic timings from
`[signals]`: UXsim splits `cycle_s` into two equal phases, and `yellow_s` affects only the legacy engine and the
map display. Do not present them as real timing.

The simulator needs only `data/tainan_signals.json`. To rebuild it, install the pipeline's own dependencies and
run the scripts from the repository root:

```bash
pip install -r data/traffic_light/requirements.txt
python data/traffic_light/scripts/discover_sources.py
python data/traffic_light/scripts/download_raw_data.py
python data/traffic_light/scripts/build_shapefiles.py
python data/traffic_light/scripts/validate_outputs.py
```

Then, in the main project environment:

```bash
python -m llm_abm_simulator.spatial.build_signals   # options: --threshold (snap distance, m), --cycle
```

The pipeline collects signal locations and, where published, phase records for all of Taiwan. Its outputs under
`data/traffic_light/` (`raw/`, `processed/`, `shapefile/`, `metadata/`, `logs/`) are git-ignored; the source
catalogue, coverage report, data dictionary and quality notes are in `metadata/`. Most cities publish no phase
timing, and OpenStreetMap points are flagged as unofficial.

## Detectors and validation cameras

`data/validation_cameras.csv` (`device_group_id,camera_name,lon,lat,distance_to_stadium_km`) is loaded as the
default detector set of every session. `device_group_id` is the camera's UUID and joins simulated counts with the
real camera reports. Cameras too far from any road are skipped, so the active count can be slightly below 55.
Detectors placed in the frontend replace the default set.

Detectors are passive: they count each vehicle entering the link, by vehicle type and source, and do not affect
the simulation.

## Exports

**GIS layers** (`GET /api/gis/<name>`): zipped shapefiles in EPSG:4326 for level of service (A–F), volume,
congestion and detectors. Field names are at most 10 characters (DBF limit).

**Validation CSV** (`GET /api/validation/<name>`): a zip for the weekend or weekday case, with the clock window
starting at 14:00 or 16:30 respectively:

| File | Content |
| --- | --- |
| `<case>_gameday.csv` | Passages per camera and 5-minute interval, keyed by `device_group_id` |
| `<case>_nogameday.csv` | Same structure, all zeros (there is no event traffic without a game) |
| `<case>_run_params.csv` | Run parameters |

`doc_count` counts event vehicles, `total_count` all vehicles, and `background_count` the difference. The script
that compares these files with camera data is not part of this repository.

Exports, the persona pool and LLM outputs are written to `output/`, which is git-ignored.

## Scenario bundles

`python -m llm_abm_simulator.spatial.build_scenario` writes a manifest `<key>.json` and a network
`<key>_roads.graphml` to `data/scenarios/`. See [DEMO_GUIDE.md](DEMO_GUIDE.md#scenarios).
