# Filling Google Street View Gaps in Pedestrian Green View (CMU)

Code and processed tabular datasets for predicting pedestrian eye-level Green View Index (GVI) across Google Street View (GSV) coverage gaps on a 10 m grid of Chiang Mai University (CMU), Thailand (`20,455` cells; `1,610` GSV-covered training locations; `18,845` gap cells; `79` independent smartphone pedestrian field sites).

## Model Summary (`M2-C Hybrid`)

- **Predictors (16, coordinate-free):**
  - 10 month-matched Sentinel-2 surface reflectance descriptors at 25 m circular buffer (`NDVI_b25`, `B2`–`B8`, `B11`, `B12`)
  - 2 built-up/soil indices from 25 m buffer-mean bands (`NDBI_b25`, `BSI_b25`)
  - 4 2D OpenStreetMap (OSM) morphometrics (`bldg_frac_25m`, `imperv_frac_25m`, `imperv_frac_50m`, `log_dist_bldg`)
- **Architecture:** Fixed convex ensemble `0.65 * Ridge(alpha=10.0, StandardScaler) + 0.35 * RandomForestRegressor(n_estimators=400, max_depth=8, min_samples_leaf=5, max_features=0.5, random_state=42)`, base predictions clipped to `[0, 100]`.
- **Validation:** 12-cluster geographic K-means (`random_state=42`) allocated to 5-fold spatial `GroupKFold`, plus independent off-road smartphone field validation (`n = 79`: `47` near-GSV `<= 50 m`, `32` isolated GSV gaps `> 50 m`).
- **Locked Metrics (`paper/locked_numbers.json`):**
  - Spatial GroupKFold CV: `R² = 0.487`, `RMSE = 8.921 pp`, `MAE = 7.065 pp`
  - Independent Field Survey (`n = 79`): `R² = 0.633`, `RMSE = 11.46 pp`, `MAE = 9.03 pp`, `MAPE = 19.47%` (`0.546` near-GSV; `0.696` in `> 50 m` gaps)
- **Interactive Web Map (`docs/predicted_gvi_map.html`):**
  - Wall-to-wall 20,455-cell M2-C prediction rendered on OpenStreetMap tiles (regenerated via `python3 cache/render_m2c_web_map.py`). Once GitHub Pages is enabled on `main` → `/docs`, it is served at `https://city-context-lab.github.io/GVI/predicted_gvi_map.html`.

## Quick Verification (No API Keys Required)

Reproduce the locked metric checks directly on the included processed CSVs:

```bash
pip install -r requirements.txt
python3 cache/reviewer_replay.py check
```

Re-run the spatial CV head-to-head benchmark (including the localized 4-band + land-cover Falchetta analogue) and spectral/OSM ablations on the processed CSVs:

```bash
python3 cache/run_falchetta_headtohead.py
python3 cache/run_falchetta_ablation.py
```

## Repository Contents

- **Grid & Feature Extraction:**
  - `create_cmu_grid.py` — 10 m UTM Zone 47N (`EPSG:32647`) campus grid (`20,455` cells)
  - `compute_gvi_segformer.py`, `compute_validation_gvi.py`, `extract_validation_gps.py` — SegFormer-B5 (`nvidia/segformer-b5-finetuned-cityscapes-1024-1024`, middle-60% crop) GVI & RapidOCR GPS extraction
  - `extract_sentinel_month_matched.py`, `extract_sentinel_buffers.py`, `extract_extra_features.py` — Google Earth Engine Sentinel-2 & ESA WorldCover v200 extraction
- **Modelling, Validation & Replay:**
  - `create_s2_osm_outputs.py` — 1 m OSM rasterization, FFT focal fractions, Euclidean distance transform, and locked M2-C field & campus predictions
  - `compare_month_matched_ml.py`, `compare_buffer_ml.py`, `ablation_features.py`, `predict_campus_gvi_2022q4.py`
  - `cache/reviewer_replay.py`, `cache/run_falchetta_headtohead.py`, `cache/run_falchetta_ablation.py`, `cache/redraw_s5_figures.py`
- **Processed Datasets (`.csv` & `paper/locked_numbers.json`):**
  - `cmu_master_grid_polygon_10m.csv`, `cmu_verified_gsv_list_v2.csv`, `cmu_gvi_final_results.csv`
  - `cmu_ml_training_month_matched.csv`, `cmu_ml_training_s2_osm.csv`, `cmu_ml_training_data.csv`, `cmu_ml_training_enriched.csv`
  - `validation_gvi.csv`, `validation_sentinel_month_matched.csv`, `validation_vs_model_s2_osm.csv`
  - `campus_gvi_predicted_s2_osm.csv`, `cache/cmu_falchetta_headtohead.csv`, `cache/cmu_falchetta_ablation.csv`

## Reviewer Colab notebook

`Colab/polishedpaper.ipynb` reruns the paper pipeline in Google Colab. Tables and maps are read from Google Drive, not from the CSVs committed in this repository. Before the first cell that calls Earth Engine, Mapbox, or the Street View metadata API, add these Colab secrets (the notebook does not contain the key values):

- `MAPBOX_TOKEN`
- `GOOGLE_API_KEY`

Earth Engine must be authenticated in that Colab account. The notebook initializes project `gvi17-518008`; a reviewer should substitute their own Earth Engine project.

Drive layout the notebook expects:

- `/content/drive/MyDrive/SecondPaperGVI/Polished_paper/DataPaper` — grid, month-matched Sentinel training table, `m2c_features.csv`, field tables, campus prediction, Falchetta tables, and the HTML maps
- `/content/drive/MyDrive/SecondPaperGVI/Polished_paper/Field_Photo` — 320 smartphone field photographs (`TimePhoto_*.jpg`)

`GSVimages` is the Street View download folder used while building `cmu_gvi_final_results.csv`. Those images are not part of the shared Drive package. Derived GVI values are in `DataPaper/cmu_gvi_final_results.csv`.

## API Keys & Data Licensing Notes

- **No secrets included:** Scripts that optionally render Mapbox basemaps read `MAPBOX_TOKEN` from the environment (or an untracked local `mapbox_token.txt`). Google Earth Engine extraction scripts require an authenticated `earthengine-api` session.
- **Google Street View:** Raw GSV imagery is **not** included in accordance with Google Maps Platform terms; derived location-level GVI tables are provided instead.
- **Third-Party Data Attributions:**
  - Contains modified Copernicus Sentinel data (2020–2026).
  - Map data © OpenStreetMap contributors (ODbL).
  - Static map basemaps (where rendered via Mapbox): © Mapbox, © OpenStreetMap contributors.
