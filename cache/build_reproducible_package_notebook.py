#!/usr/bin/env python3
"""Build CMU_GVI_Complete_Research_Pipeline.ipynb inside cmu_gvi_reproducible_package/."""

from __future__ import annotations

from pathlib import Path
import sys
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path("/Users/ttw/development/GVI")
sys.path.insert(0, str(ROOT / "cache"))
import build_step_by_step_notebook as base_nb

PKG_DIR = ROOT / "cmu_gvi_reproducible_package"
OUT_NB = PKG_DIR / "CMU_GVI_Complete_Research_Pipeline.ipynb"


INTRO_CELL = new_markdown_cell(
    """# CMU Green View Index (GVI) — Complete Reproducible Research Pipeline
## *Filling Google Street View Gaps in Pedestrian Green View: Integrating Sentinel-2 Reflectance and OpenStreetMap Urban Morphology with Independent Field Validation*

ဒီ Notebook တစ်ခုတည်းမှာ သုတေသနတစ်ခုလုံးရဲ့ အစအဆုံး Pipeline ကို တခြား Researcher များ အလွယ်တကူ ပြန်လည်အသုံးပြုနိုင်အောင် (Reproducible Research Package အဖြစ်) စနစ်တကျ စုစည်းထားပါသည်—

- **Section 0 (Data Acquisition & Pre-processing — Commented Reference Code):**
  1. `0.1`: CMU ကျောင်းဝင်း 10 m × 10 m Grid ($20,455$ cells) တည်ဆောက်ခြင်း
  2. `0.2`: Google Street View (GSV) အရပ်လေးမျက်နှာ ($0^\\circ, 90^\\circ, 180^\\circ, 270^\\circ$) ဓာတ်ပုံ ၆,၄၃၆ ပုံ ဒေါင်းလုဒ်ဆွဲခြင်း *(Comment ပိတ်ထားသည်)*
  3. `0.3`: SegFormer-B5 (Cityscapes) + Middle-60% Vertical Crop ဖြင့် GSV GVI တွက်ချက်ခြင်း *(Comment ပိတ်ထားသည်)*
  4. `0.4`: Google Earth Engine (GEE) မှ Month-Matched ($\pm 2$ လ) Sentinel-2 15 m / 25 m Buffer Bands ဆွဲထုတ်ခြင်း *(Comment ပိတ်ထားသည်)*
  5. `0.5`: 2026 ကွင်းဆင်း စမတ်ဖုန်းဓာတ်ပုံများမှ RapidOCR GPS ဖတ်ယူခြင်းနှင့် SegFormer-B5 GVI တွက်ချက်ခြင်း *(Comment ပိတ်ထားသည်)*
- **Step 1:** `data/` Folder မှ Pre-extracted Datasets များ ဖတ်ယူစစ်ဆေးခြင်း ($n=1,610$ Training & $n=79$ Field Validation)
- **Step 2:** Spatial 5-Fold GroupKFold (12 KMeans Clusters) vs. Random 5-Fold Split (25 m Buffer Leakage စစ်ဆေးခြင်း)
- **Step 3:** Stage 1 (Method 1) — Sentinel-2 Spectral-Only Models (`Ridge`, Forward Selection, `RF`, `LightGBM`)
- **Step 4:** Stage 2 Feature Engineering — Built-up Spectral Indices (`NDBI`, `BSI`) နှင့် OpenStreetMap 1 m UTM Morphology Masks
- **Step 5:** Stage 2 (Method 2) — Sentinel-2 + OSM Linear `Ridge` နှင့် Linear + Non-Linear Hybrid Ensemble (`0.65 Ridge + 0.35 RF`)
- **Step 6:** Stage 1 vs. Stage 2 တိုက်ရိုက် နှိုင်းယှဉ်ချက် (`ΔR²`, `ΔRMSE`, `ΔMAE` နှင့် Diagnostic Plots)
- **Step 7:** Baseline စာတမ်း (၃) စောင် (`Falchetta & Hammad, 2025`; `Duan et al., 2025`; `Sun et al., 2026`) နှင့် CMU Dataset ပေါ်တွင် တိုက်ရိုက် နှိုင်းယှဉ်ချက်
- **Step 8:** ကျောင်းဝင်းတစ်ခုလုံး ($20,455$ cells) အတွက် Continuous Gap-Fill GVI Mapping နှင့် Prioritized Pedestrian Sampling Plan""",
    id="pkg-intro",
)

SETUP_CELL = new_code_cell(
    """from pathlib import Path
import os
import zipfile
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

# Google Colab သို့မဟုတ် Local တွင် data/ folder ကို အလိုအလျောက် ရှာဖွေချိတ်ဆက်ခြင်း
for zname in ["data.zip", "colab_data.zip", "cmu_gvi_reproducible_package.zip"]:
    if Path(zname).exists() and not Path("data").exists():
        with zipfile.ZipFile(zname, "r") as zf:
            zf.extractall(".")
        print(f"Extracted {zname}")

if Path("data").exists():
    DATA_DIR = Path("data").resolve()
elif Path("/Users/ttw/development/GVI/cmu_gvi_reproducible_package/data").exists():
    DATA_DIR = Path("/Users/ttw/development/GVI/cmu_gvi_reproducible_package/data")
elif Path("colab_data").exists():
    DATA_DIR = Path("colab_data").resolve()
else:
    DATA_DIR = Path.cwd()

pd.set_option("display.max_columns", 25)
pd.set_option("display.width", 120)
print("Using DATA_DIR:", DATA_DIR)
print("\\nAvailable datasets in DATA_DIR:")
for p in sorted(DATA_DIR.iterdir()):
    print(f"  - {p.name:42s} ({p.stat().st_size / 1024:,.1f} KB)")""",
    id="pkg-setup",
)

ACQUISITION_MD = new_markdown_cell(
    """---
## Section 0: Upstream Data Acquisition & Pre-Processing (Commented Reference Code)

> **မှတ်ချက် (For Reproducibility):**  
> အောက်ပါ Cell (၄) ခုသည် မူရင်း 10 m Campus Grid တည်ဆောက်ခြင်း၊ Google Street View (GSV) ဓာတ်ပုံ ၆,၄၃၆ ပုံ ဒေါင်းလုဒ်ဆွဲခြင်း၊ SegFormer-B5 ဖြင့် GVI တွက်ချက်ခြင်း၊ နှင့် Google Earth Engine (GEE) မှ Sentinel-2 bands ဆွဲထုတ်ခြင်းတို့၏ ကုဒ်အပြည့်အစုံ ဖြစ်ပါသည်။  
> ပုံထောင်ချီ ဒေါင်းလုဒ်ဆွဲရန် မလိုအပ်စေရန် အဆိုပါ ကုဒ်များကို **Comment (`#`) ပိတ်ထားပြီး**၊ ၎င်းတို့မှ ထွက်ရှိထားပြီးသား CSV ဖိုင်များကို `data/` folder ထဲမှ တိုက်ရိုက် ဖတ်ယူစစ်ဆေးပြထားပါသည်။""",
    id="sec0-md",
)

ACQ_GRID_CODE = new_code_cell(
    """# ==============================================================================
# [0.1] 10 m × 10 m Campus Grid Generation (UTM Zone 47N, EPSG:32647)
# ==============================================================================
# import geopandas as gpd
# import osmnx as ox
# from shapely.geometry import Point
#
# campus_gdf = ox.geocode_to_gdf("Chiang Mai University, Thailand")
# polygon_utm = campus_gdf.to_crs(epsg=32647).geometry.iloc[0]
# minx, miny, maxx, maxy = polygon_utm.bounds
# pts = [
#     Point(x, y)
#     for x in np.arange(minx, maxx, 10.0)
#     for y in np.arange(miny, maxy, 10.0)
#     if polygon_utm.contains(Point(x, y))
# ]
# gdf_pts = gpd.GeoDataFrame(geometry=pts, crs="EPSG:32647").to_crs("EPSG:4326")
# df_master = pd.DataFrame({
#     "grid_id": [f"cmu_grid_{i+1:05d}" for i in range(len(gdf_pts))],
#     "lat": gdf_pts.geometry.y,
#     "lon": gdf_pts.geometry.x,
# })
# df_master.to_csv(DATA_DIR / "cmu_master_grid_polygon_10m.csv", index=False)

# Load pre-generated 10 m master grid (20,455 cells) & verified GSV metadata (1,610 cells)
master_grid = pd.read_csv(DATA_DIR / "cmu_master_grid_polygon_10m.csv")
verified_gsv = pd.read_csv(DATA_DIR / "cmu_verified_gsv_list_v2.csv")
print(f"Master 10 m campus grid : {len(master_grid):,} cells")
print(f"Verified GSV locations  : {len(verified_gsv):,} cells ({len(master_grid) - len(verified_gsv):,} unmapped gap cells)")
display(master_grid.head(3))""",
    id="sec0-grid",
)

ACQ_DOWNLOAD_SEG_CODE = new_code_cell(
    """# ==============================================================================
# [0.2] GSV Cardinal Image Download (0°, 90°, 180°, 270°; 6,436 JPEGs) — COMMENTED OUT
# ==============================================================================
# import urllib.request
# from concurrent.futures import ThreadPoolExecutor
#
# def download_gsv_cardinal(lat: float, lon: float, grid_id: str, api_key: str, out_dir: Path):
#     for heading in (0, 90, 180, 270):
#         url = (
#             f"https://maps.googleapis.com/maps/api/streetview"
#             f"?size=640x640&location={lat},{lon}&heading={heading}&pitch=0&fov=90&key={api_key}"
#         )
#         urllib.request.urlretrieve(url, out_dir / f"{grid_id}_h{heading}.jpg")

# ==============================================================================
# [0.3] SegFormer-B5 Semantic Segmentation (Middle-60% Crop) — COMMENTED OUT
# ==============================================================================
# import torch
# from PIL import Image
# from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
#
# MODEL_ID = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
# VEGETATION_IDS = {8, 9}  # Cityscapes: 8 = vegetation (trees/shrubs), 9 = terrain (grass)
# processor = SegformerImageProcessor.from_pretrained(MODEL_ID)
# model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID).eval()
#
# def compute_cell_gvi(image_paths: list[Path]) -> float:
#     cropped = []
#     for p in image_paths:
#         im = Image.open(p).convert("RGB")
#         w, h = im.size
#         cropped.append(im.crop((0, int(h * 0.2), w, int(h * 0.8))))  # Middle 60% vertical crop
#     inputs = processor(images=cropped, return_tensors="pt")
#     with torch.no_grad():
#         logits = model(**inputs).logits
#         labels = torch.nn.functional.interpolate(
#             logits, size=cropped[0].size[::-1], mode="bilinear", align_corners=False
#         ).argmax(dim=1).cpu().numpy()
#     return float(np.isin(labels, list(VEGETATION_IDS)).sum() / labels.size * 100.0)

# Load pre-computed SegFormer-B5 GVI table (n = 1,610 GSV cells) and 2026 Field GVI table (n = 80 groups)
gsv_gvi_df = pd.read_csv(DATA_DIR / "cmu_gvi_final_results.csv")
field_gvi_df = pd.read_csv(DATA_DIR / "validation_gvi.csv")
print(f"Pre-computed GSV GVI cells   : n = {len(gsv_gvi_df):,} | Mean = {gsv_gvi_df['gvi_value'].mean():.2f}%")
print(f"Pre-computed Field GVI stops : n = {len(field_gvi_df):,} ({field_gvi_df['lat'].notna().sum()} with GPS) | Mean = {field_gvi_df['gvi_value'].mean():.2f}%")""",
    id="sec0-segformer",
)

ACQ_GEE_CODE = new_code_cell(
    """# ==============================================================================
# [0.4] Google Earth Engine (GEE) Month-Matched (±2 Months) Sentinel-2 Extraction — COMMENTED OUT
# ==============================================================================
# import ee
# ee.Initialize()
# BANDS = ["NDVI", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B11", "B12"]
#
# def extract_month_matched_s2(start_date: str, end_date: str, fc_buffers: ee.FeatureCollection):
#     s2 = (
#         ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
#         .filterDate(start_date, end_date)
#         .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40))
#         .median()
#     )
#     ndvi = s2.normalizedDifference(["B8", "B4"]).rename("NDVI")
#     return s2.addBands(ndvi).select(BANDS).reduceRegions(
#         collection=fc_buffers, reducer=ee.Reducer.mean(), scale=10
#     )

print("Upstream GEE extraction code is preserved above for reference; pre-extracted CSVs in `data/` are used below.")""",
    id="sec0-gee",
)

STEP8_MD = new_markdown_cell(
    """---
## Step 8: ကျောင်းဝင်းတစ်ခုလုံး ($20,455$ Cells) အတွက် Continuous Gap-Fill GVI Mapping နှင့် Prioritized Sampling Plan

နောက်ဆုံးအဆင့်အနေဖြင့် အကောင်းဆုံးရရှိသော **Stage 2 (`S2 + BuiltIdx + 4 OSM Hybrid: 0.65 Ridge + 0.35 RF`)** မော်ဒယ်ကို CMU ကျောင်းဝင်းတစ်ခုလုံး၏ 10 m grid cell **$20,455$ ခုလုံး** (GSV ရှိသော `1,610` ကွက် + GSV မရောက်သော `18,845` ကွက်) ပေါ်တွင် ခန့်မှန်းပြီး Stage 1 (`10-band S2 Ridge`) မြေပုံနှင့် ဘေးချင်းယှဉ် ပုံဆွဲကြည့်ပါမည်။""",
    id="s8-md",
)

STEP8_CODE = new_code_cell(
    """# Fit Stage 1 (10-band S2 Ridge) and Stage 2 (16-feature S2+OSM Hybrid) on all 1,610 GSV cells
# and predict across all 20,455 campus cells
campus_full = add_spectral_built_indices(campus_df, sfx="")
for b in BANDS:
    campus_full[f"{b}_b25"] = campus_full[b]
campus_full = attach_osm_features(campus_full)

X_tr_m1_full = train_df[S2_25M_COLS].to_numpy(float)
X_tr_m2_full = train_df[FEAT_16_COLS].to_numpy(float)
y_tr_full = train_df["gvi_value"].to_numpy(float)

X_ca_m1 = campus_full[S2_25M_COLS].to_numpy(float)
X_ca_m2 = campus_full[FEAT_16_COLS].to_numpy(float)

m1_full_model = make_pipeline(StandardScaler(), Ridge(alpha=3.0)).fit(X_tr_m1_full, y_tr_full)
m2_r_full = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X_tr_m2_full, y_tr_full)
m2_rf_full = m2_rf_fn().fit(X_tr_m2_full, y_tr_full)

campus_full["pred_stage1_s2_only"] = np.clip(m1_full_model.predict(X_ca_m1), 0.0, 100.0)
campus_full["pred_stage2_s2_osm"] = (
    0.65 * np.clip(m2_r_full.predict(X_ca_m2), 0.0, 100.0)
    + 0.35 * np.clip(m2_rf_full.predict(X_ca_m2), 0.0, 100.0)
)

gsv_lookup = pd.read_csv(DATA_DIR / "cmu_gvi_final_results.csv")[["grid_id", "gvi_value"]].rename(columns={"gvi_value": "observed_gvi"})
campus_full = campus_full.merge(gsv_lookup, on="grid_id", how="left")
campus_full["gsv_covered"] = campus_full["observed_gvi"].notna()

print(f"Total campus 10 m cells : {len(campus_full):,} (GSV-covered: {campus_full['gsv_covered'].sum():,}, Unmapped gaps: {(~campus_full['gsv_covered']).sum():,})")
print(f"Stage 1 (S2-Only) Gap GVI Mean ± SD : {campus_full.loc[~campus_full['gsv_covered'], 'pred_stage1_s2_only'].mean():.1f}% ± {campus_full.loc[~campus_full['gsv_covered'], 'pred_stage1_s2_only'].std():.1f}%")
print(f"Stage 2 (S2+OSM)  Gap GVI Mean ± SD : {campus_full.loc[~campus_full['gsv_covered'], 'pred_stage2_s2_osm'].mean():.1f}% ± {campus_full.loc[~campus_full['gsv_covered'], 'pred_stage2_s2_osm'].std():.1f}%")

gaps = campus_full[~campus_full["gsv_covered"]]
covered = campus_full[campus_full["gsv_covered"]]

fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.8), dpi=135, sharex=True, sharey=True)
for ax, col, title in [
    (axes[0], "pred_stage1_s2_only", "(a) Stage 1 Gap-Fill Map: Sentinel-2 Only (Ridge α=3)"),
    (axes[1], "pred_stage2_s2_osm", "(b) Stage 2 Gap-Fill Map: Sentinel-2 + OSM Hybrid"),
]:
    sc = ax.scatter(gaps["lon"], gaps["lat"], c=gaps[col], cmap="YlGnBu", vmin=25, vmax=75, s=2.2, linewidths=0)
    ax.scatter(covered["lon"], covered["lat"], c="#64748b", s=3.5, linewidths=0, label="GSV road cells (n=1,610)")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="lower left", fontsize=8, frameon=True)

cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
cbar.set_label("Predicted Eye-Level GVI in Unmapped Gaps (%)", fontsize=9)
plt.tight_layout()
plt.show()""",
    id="s8-code",
)


def main() -> None:
    # Reuse the verified cells from build_step_by_step_notebook.py (skipping its first 3 setup cells)
    tail_cells = base_nb.CELLS[3:]
    all_cells = [
        INTRO_CELL,
        SETUP_CELL,
        ACQUISITION_MD,
        ACQ_GRID_CODE,
        ACQ_DOWNLOAD_SEG_CODE,
        ACQ_GEE_CODE,
        *tail_cells,
        STEP8_MD,
        STEP8_CODE,
    ]
    nb = new_notebook(
        cells=all_cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
    )
    nbformat.write(nb, OUT_NB)
    print(f"Wrote {OUT_NB} ({len(all_cells)} cells)")


if __name__ == "__main__":
    main()
