# Filling Google Street View Gaps in Pedestrian Green View (CMU)

Reviewer notebook for the Chiang Mai University pedestrian Green View Index study. The pipeline runs in Google Colab. Tables, maps, and field photos live on Google Drive, not in this repository.

## Interactive map

Opening this link loads the campus map in the browser. Turn Sentinel-2 and predicted GVI on or off from the layer control.

https://tuntunutycc.github.io/cmu-gvi-map/

The same HTML file is stored in this repository at `docs/cmu_gap_compare_map.html`. The lab organization has GitHub Pages turned off, so the interactive page is served from the personal site above. The basemap uses OpenStreetMap tiles.

## Notebook

`Colab/polishedpaper.ipynb`

Before the cells that call Earth Engine, Mapbox, or the Street View metadata API, add these Colab secrets. The notebook does not contain the key values.

- `MAPBOX_TOKEN`
- `GOOGLE_API_KEY`

Earth Engine must be authenticated in that Colab account. The notebook initializes project `gvi17-518008`. A reviewer should substitute their own Earth Engine project.

## Google Drive

- [DataPaper](https://drive.google.com/drive/folders/1kEFsQ5ONYw-XlCNUcbQ8cRUh0BG9NaHW?usp=drive_link) — grid, month-matched Sentinel training table, `m2c_features.csv`, field tables, campus prediction, Falchetta tables, and the HTML maps
- [Field_Photo](https://drive.google.com/drive/folders/1uoWq9T3q5MxcThz1gM3LR83hPCDzKC4d?usp=drive_link) — smartphone field photographs (`TimePhoto_*.jpg`)

Inside Colab the notebook reads those folders at:

- `/content/drive/MyDrive/SecondPaperGVI/Polished_paper/DataPaper`
- `/content/drive/MyDrive/SecondPaperGVI/Polished_paper/Field_Photo`

`GSVimages` is the Street View download folder used while building `cmu_gvi_final_results.csv`. Those images are not in the shared Drive folders. Derived GVI values are in [DataPaper](https://drive.google.com/drive/folders/1kEFsQ5ONYw-XlCNUcbQ8cRUh0BG9NaHW?usp=drive_link) as `cmu_gvi_final_results.csv`.

## Data notes

Raw Google Street View imagery is not included. Derived GVI tables are provided on Drive instead. Sentinel-2 inputs are modified Copernicus data (2020–2026). Map data are © OpenStreetMap contributors. Mapbox basemaps are © Mapbox and © OpenStreetMap contributors.
