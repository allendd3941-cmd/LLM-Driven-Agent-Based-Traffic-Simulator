"""spatial — GIS 載入、路網建構、路徑規劃與 GeoJSON 輸出。

封裝 geopandas / networkx / shapely 細節：
- ``gis_loader``   載入 TOWN_MOI（篩縣市）、事件終點、縣界，含 CRS 轉換。
- ``road_network`` 建立路網（OSM graphml / synthetic fallback）與空間查詢。
- ``routing``      加權最短路徑與動態權重。
- ``geojson``      towns / roads / agents → GeoJSON（WGS84）供前端使用。
"""

from __future__ import annotations
