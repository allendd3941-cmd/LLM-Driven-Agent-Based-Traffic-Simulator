"""GIS loading, road network construction, routing, signals and GeoJSON output.

- ``gis_loader``: districts, event destination, county boundary and default detectors, with CRS conversion.
- ``road_network``: network loading (graphml, OSM download or synthetic grid) and spatial queries.
- ``routing``: weighted shortest paths for the legacy engine.
- ``signals``: signal phases at runtime.
- ``uxsim_builder``: conversion of the network to a UXsim World.
- ``geojson`` / ``gis_export``: road layer for the frontend and shapefile export.
"""

from __future__ import annotations
