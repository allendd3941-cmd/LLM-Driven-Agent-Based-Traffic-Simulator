# 臺灣紅綠燈點位與時相資料整理

下載政府開放資料（及 OpenStreetMap 補充點位）的號誌點位與時相，整理成標準化 CSV 與 Shapefile。
模擬執行時只需要已提交的 `data/tainan_signals.json`；本資料夾的腳本只在要重建資料時使用。

## 重現流程

這些腳本的相依套件與主專案分開安裝。在專案根目錄執行：

```bash
pip install -r data/traffic_light/requirements.txt
python data/traffic_light/scripts/discover_sources.py
python data/traffic_light/scripts/download_raw_data.py
python data/traffic_light/scripts/build_shapefiles.py
python data/traffic_light/scripts/validate_outputs.py
```

接著（在主專案環境）由點位 Shapefile 重建模擬用號誌檔：

```bash
python -m llm_abm_simulator.spatial.build_signals   # 選項：--threshold（snap 距離 m）、--cycle
```

## 輸出檔案

以下目錄（`raw/`、`processed/`、`shapefile/`、`metadata/`、`logs/`）皆在 `.gitignore`，不進 repo；
只有 `data/tainan_signals.json` 會提交。

- `processed/traffic_light_points_full.csv`：完整欄位點位表。
- `processed/traffic_light_phase_records_full.csv`：完整欄位時相/時段表。
- `shapefile/traffic_light_points.*`：去重後點位 Shapefile。
- `shapefile/traffic_light_phase_records.*`：可定位時相/時段 Shapefile。
- `metadata/sources_catalog.csv`：來源目錄與下載狀態。
- `metadata/source_candidates.csv`：政府資料開放平臺目錄掃描出的候選來源。
- `metadata/coverage_report.csv`：各縣市涵蓋情形。
- `metadata/data_dictionary.csv`：Shapefile 短欄位與完整欄位對照。
- `metadata/quality_report.md`：品質、缺漏與限制說明。
- `logs/download_log.txt`：下載來源、HTTP 狀態、時間、檔案大小、錯誤原因。

## 來源限制

不宣稱涵蓋全臺完整號誌時相：多數縣市未公開相位順序、綠/黃/全紅秒數與感應式邏輯。
OpenStreetMap 點位為非官方補充，已在欄位中標示。

## 欄位與座標

Shapefile 欄位名 ≤ 10 字元，完整欄位與說明見 `metadata/data_dictionary.csv`。
Shapefile 皆為 WGS84 / EPSG:4326，附 `.prj` 與 `.cpg`。
