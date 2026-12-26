# Filling Google Street View Gaps in Pedestrian Green View (CMU)

Reviewer notebook for the Chiang Mai University pedestrian Green View Index study. The analysis runs from derived measurements without a personal Drive mount, raw photographs, Earth Engine access or API keys.

## Reproduce the analysis

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/city-context-lab/GVI/blob/main/Colab/CMU_GVI_Reviewer.ipynb)

1. Open the notebook above, or upload [CMU_GVI_Reviewer.ipynb](Colab/CMU_GVI_Reviewer.ipynb) to Google Colab. Use a fresh CPU runtime.
2. Choose **Runtime → Run all**. The first cell downloads only the nine reference CSVs and checks their SHA-256 digests before training. No folder shortcut or path edits are needed.
3. Check the two flags in section 7. Save `CMU_GVI_<run>.zip` before disconnecting. If your browser blocks the download, use the Colab Files pane.

If Google Drive limits downloads, upload these files unchanged from [DataPaper](https://drive.google.com/drive/folders/1kEFsQ5ONYw-XlCNUcbQ8cRUh0BG9NaHW?usp=drive_link) to `/content/DataPaper` and rerun. The notebook reuses verified files and stops on mismatches. Replace a mismatched file manually; do not substitute the older tree fractions.

- `cmu_gvi_final_results.csv`, `m2c_features.csv`, `validation_field_m2c.csv`
- `falchetta_green_train.csv`, `falchetta_year_bands.csv`, `falchetta_tree_train_v2.csv`, `falchetta_tree_field_v2.csv`
- `campus_gvi_predicted_m2c.csv`, `campus_s2_202210_202303_partial.csv`

## Check the results

The ZIP contains 16 CSVs in `Main_Tables/` and `Supplementary_Tables/`, five figures (PDF and PNG) and seven LaTeX table fragments in `plates/`, plus `manifest.json` with input hashes, runtime versions and map provenance.

- `matches_headline` checks the sample counts, 2,000 valid resamples per comparison and rounded R² values: M2-C spatial 0.486, field 0.663, gap 0.737; analogue field 0.683.
- `matches_reference` also checks the original input hashes, archived map source and all seven printed table fragments. It does not compare figure pixels or unrounded predictions. If false, see `different_tables` in the manifest. Small numerical differences can change the last reported decimal even when headline scores agree.
- `matches_cluster_table` checks the cluster-number sensitivity results (5 to 30 K-means clusters) against Supplementary Table S5. It may be false outside Colab, because clusters of equal size can be assigned to folds in a different order.

Reference Colab environment: Python 3.13.18, NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3, scikit-learn 1.6.1, LightGBM 4.6.0 and Matplotlib 3.10.0. The notebook uses the runtime's scientific stack and installs LightGBM and pyproj if missing.

The reference run uses 1,610 training locations and 79 independent field sites (47 within 50 m of a verified GSV sample, 32 farther away). Of 20,455 grid cells, 18,845 lack direct labels; only 7,190 are unlabelled and farther than 50 m. The analogue is selected by spatial cross-validation. The bootstrap resamples individual sites, not spatial blocks.

## Paper figures

`coverage`, `validation` and `surface` are the main figures; `folds` and `importance` are supplementary. The campus grid uses 10 m cells in UTM zone 47N. Models are refitted and evaluated, but the paper's campus surface is **archived**, not recomputed when the model changes. New campus inference is a separate experiment requiring `campus_features_16.csv` and `full_campus = True` in section 1.

The default figures use a neutral campus background. To add Mapbox Streets, set a `MAPBOX_TOKEN` in **Colab Secrets**, grant notebook access and set `USE_MAPBOX = True` in the first cell before running. This requests 20 tiles under your own Mapbox account. Never paste a token into the notebook. Live tiles may differ from the paper. If available, the original 512 px tiles in `/content/map_tiles/` (`z16_X_Y.png`, X 50780–50783, Y 29280–29284) take precedence. The ZIP excludes the tile cache. The basemap does not affect training or metrics.

## Interactive map

Opening this link loads the campus map in the browser. Turn Sentinel-2 and predicted GVI on or off from the layer control.

https://city-context-lab.github.io/GVI/cmu_gap_compare_map.html

GitHub Pages serves the page from `docs/cmu_gap_compare_map.html` in this repository. The basemap uses OpenStreetMap tiles.

## Data notes

`Colab/polishedpaper.ipynb` is a legacy working notebook, not the v2 reproduction workflow. Raw Google Street View imagery is not included. Derived GVI tables are provided on Drive instead. Sentinel-2 inputs are modified Copernicus data (2020–2026). Land cover: ESA WorldCover 2021 v200. Map data are © OpenStreetMap contributors. Optional street basemap © Mapbox and © OpenStreetMap contributors.
