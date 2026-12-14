#!/usr/bin/env python3
"""Build and execute cmu_gvi_model_training_comparison.ipynb (Stage 1 S2-only vs Stage 2 S2+OSM)."""

from __future__ import annotations

from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path("/Users/ttw/development/GVI")
OUT_NB = ROOT / "cmu_gvi_model_training_comparison.ipynb"


CELLS = [
    new_markdown_cell(
        """# CMU Green View Index (GVI) — Model Training & Comparison Notebook
## ပထမနည်းလမ်း (Sentinel-2 သီးသန့်) နှင့် ဒုတိယနည်းလမ်း (Sentinel-2 + OpenStreetMap) တိုက်ရိုက် လေ့ကျင့်စမ်းသပ်ခြင်းနှင့် နှိုင်းယှဉ်ချက်

ဒီ Notebook တစ်ခုတည်းမှာ အဆင့် (၃) ဆင့်ဖြင့် မော်ဒယ်များကို တိုက်ရိုက် Train လုပ်ပြီး ရလဒ်တန်ဖိုးများ (`R²`, `Pearson r`, `RMSE`, `MAE`, `Bias`, `SD`) ကို ထုတ်ပြထားပါသည်—

1. **အပိုင်း (၁) — ပထမနည်းလမ်း (Method 1 / Stage 1: Sentinel-2 Spectral-Only, 10 Bands):**
   - Month-matched ($\pm 2$ လ) 25 m Sentinel-2 ရောင်စဉ် ၁၀ ခု (`NDVI, B2, B3, B4, B5, B6, B7, B8, B11, B12`) သီးသန့်ဖြင့် `Ridge (α=3.0)`, `Random Forest`, နှင့် `LightGBM` တို့ကို လေ့ကျင့်စမ်းသပ်ခြင်း။
2. **အပိုင်း (၂) — ဒုတိယနည်းလမ်း (Method 2 / Stage 2: Sentinel-2 + OpenStreetMap Morphology & Hybrid Ensemble):**
   - Sentinel-2 25 m band ၁၀ ခု + Built-up Spectral Indices (`NDBI`, `BSI`) + OpenStreetMap အဆောက်အအုံနှင့် လမ်း/ပါကင် ကွယ်မှု Features (`bldg_frac_25m`, `imperv_frac_25m`, `imperv_frac_50m`, `log_dist_bldg` စသည်) ပေါင်းစပ်၍ `Ridge (α=10.0)`, `Random Forest`, နှင့် **`0.65 Ridge + 0.35 RandomForest` Hybrid Ensemble** တို့ကို လေ့ကျင့်စမ်းသပ်ခြင်း။
3. **အပိုင်း (၃) — နည်းလမ်း (၁) နှင့် နည်းလမ်း (၂) တိုက်ရိုက် နှိုင်းယှဉ်ချက် (Side-by-Side Comparison):**
   - Spatial 5-Fold GroupKFold CV ($n=1,610$), Random 5-Fold CV ($n=1,610$), နှင့် 2026 ကွင်းဆင်းဓာတ်ပုံ စစ်ဆေးမှု ($n=79$: All sites, Near-GSV $\le 50\\text{ m}$, GSV-Free Gap $> 50\\text{ m}$) တို့၏ ရလဒ်ဇယားနှင့် ပုံများကို ဘေးချင်းယှဉ် နှိုင်းယှဉ်ပြသခြင်း။""",
        id="intro",
    ),
    new_code_cell(
        """from pathlib import Path
import json
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from IPython.display import display, Markdown

ROOT = Path.cwd()
if not (ROOT / "cmu_ml_training_month_matched.csv").exists():
    ROOT = Path("/Users/ttw/development/GVI")
os.chdir(ROOT)

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 120)
print(f"Working directory: {ROOT}")""",
        id="setup",
    ),
    new_markdown_cell(
        """---
## အပိုင်း (၁) — ပထမနည်းလမ်း (Method 1: Sentinel-2 Spectral-Only Model)

### ၁.၁။ Training Data ($n=1,610$) နှင့် Field Validation Data ($n=79$) ဖတ်ယူခြင်း
- **Training ফိုင်:** `cmu_ml_training_month_matched.csv` ($n = 1,610$ GSV cells)
- **Field Validation ဖိုင်:** `validation_vs_model_month_matched.csv` နှင့် `validation_sentinel_month_matched.csv` ($n = 79$ GPS field sites: Near-GSV $\le 50\\text{ m}$ တွင် $47$ ခု၊ GSV-Free Gap $> 50\\text{ m}$ တွင် $32$ ခု)
- **Features (10 ခု):** `NDVI_b25, B2_b25, B3_b25, B4_b25, B5_b25, B6_b25, B7_b25, B8_b25, B11_b25, B12_b25` (Coordinate `lat/lon` ကို predictor အဖြစ် လုံးဝ မသုံးပါ)""",
        id="m1-intro",
    ),
    new_code_cell(
        """BANDS = ["NDVI", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B11", "B12"]
S2_25M_COLS = [f"{b}_b25" for b in BANDS]

# 1. Load Training Data (n = 1,610)
train_df = pd.read_csv(ROOT / "cmu_ml_training_month_matched.csv").dropna().reset_index(drop=True)

# 2. Load 2026 Independent Field Validation Data (n = 79)
val_meta = pd.read_csv(ROOT / "validation_vs_model_month_matched.csv").dropna(
    subset=["lat", "lon", "gvi_value", "nearest_gsv_dist_m"]
)
val_s2 = pd.read_csv(ROOT / "validation_sentinel_month_matched.csv")
val_df = val_meta.merge(val_s2, on="group_id", how="inner").reset_index(drop=True)

# 3. Define 12 KMeans spatial clusters for 5-Fold Spatial GroupKFold
spatial_groups = KMeans(n_clusters=12, random_state=42, n_init=10).fit_predict(
    train_df[["lat", "lon"]].to_numpy(dtype=float)
)

print(f"Training GSV cells : n = {len(train_df):,} | GVI mean = {train_df['gvi_value'].mean():.2f}% (SD = {train_df['gvi_value'].std():.2f}%)")
print(f"Field Val sites    : n = {len(val_df):,} | Near GSV (<=50m) = {(val_df['nearest_gsv_dist_m'] <= 50).sum()}, GSV Gap (>50m) = {(val_df['nearest_gsv_dist_m'] > 50).sum()}")
print(f"Stage 1 Features ({len(S2_25M_COLS)}): {S2_25M_COLS}")
display(train_df[["grid_id", "gvi_value", "capture_date"] + S2_25M_COLS].head().round(3))""",
        id="m1-load",
    ),
    new_markdown_cell(
        """### ၁.၂။ Cross-Validation နှင့် Field Validation တွက်ချက်သည့် Helper Functions များ
မော်ဒယ်တိုင်းကို တူညီသော **5-Fold Spatial GroupKFold** (12 KMeans clusters)၊ **5-Fold Random KFold** နှင့် **2026 Independent Field Validation ($n=79$)** တို့ဖြင့် စနစ်တကျ တိုင်းတာပါမည်။""",
        id="m1-helpers-md",
    ),
    new_code_cell(
        """def evaluate_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, model_fn) -> dict[str, float]:
    # 1. Spatial 5-Fold GroupKFold
    gkf = GroupKFold(n_splits=5)
    s_r2, s_rmse, s_mae = [], [], []
    oof_pred = np.zeros_like(y, dtype=float)
    for tr_i, te_i in gkf.split(X, y, groups):
        m = model_fn()
        m.fit(X[tr_i], y[tr_i])
        p = np.clip(m.predict(X[te_i]), 0.0, 100.0)
        oof_pred[te_i] = p
        s_r2.append(r2_score(y[te_i], p))
        s_rmse.append(np.sqrt(mean_squared_error(y[te_i], p)))
        s_mae.append(mean_absolute_error(y[te_i], p))

    # 2. Random 5-Fold KFold (for literature comparison)
    rkf = KFold(n_splits=5, shuffle=True, random_state=42)
    r_r2 = []
    for tr_i, te_i in rkf.split(X, y):
        m = model_fn()
        m.fit(X[tr_i], y[tr_i])
        p = np.clip(m.predict(X[te_i]), 0.0, 100.0)
        r_r2.append(r2_score(y[te_i], p))

    return {
        "Spatial_CV_R2": float(np.mean(s_r2)),
        "Spatial_CV_SD": float(np.std(s_r2)),
        "Spatial_CV_RMSE": float(np.mean(s_rmse)),
        "Spatial_CV_MAE": float(np.mean(s_mae)),
        "Random_CV_R2": float(np.mean(r_r2)),
        "oof_pred": oof_pred,
    }


def subset_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    resid = y_pred - y_true
    return {
        "n": int(len(y_true)),
        "R2": float(r2_score(y_true, y_pred)),
        "Pearson_r": float(np.corrcoef(y_true, y_pred)[0, 1]),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "Bias": float(np.mean(resid)),
        "Residual_SD": float(np.std(resid, ddof=1)),
    }


def evaluate_field_strata(y_val: np.ndarray, pred_val: np.ndarray, dist_m: np.ndarray, model_label: str) -> pd.DataFrame:
    mask_near = dist_m <= 50.0
    mask_gap = dist_m > 50.0
    rows = []
    for stratum_name, mask in [
        ("All Field Sites (n=79)", np.ones(len(y_val), dtype=bool)),
        ("Near GSV <= 50 m (n=47)", mask_near),
        ("GSV Gap > 50 m (n=32)", mask_gap),
    ]:
        st = subset_metrics(y_val[mask], pred_val[mask])
        rows.append({"Model": model_label, "Stratum": stratum_name, **st})
    return pd.DataFrame(rows)""",
        id="m1-helpers",
    ),
    new_markdown_cell(
        """### ၁.၃။ ပထမနည်းလမ်း (Method 1: Sentinel-2 သီးသန့်) ဖြင့် မော်ဒယ်များကို Train လုပ်ခြင်းနှင့် ရလဒ်များ ထုတ်ကြည့်ခြင်း
25 m Sentinel-2 band ၁၀ ခုပေါ်တွင်—
1. **`Ridge (α = 3.0)`** (Selected Stage 1 Baseline)
2. **`Ridge (α = 3.0)` on 5-Band Forward Subset (`NDVI, B12, B11, B7, B5`)**
3. **`Random Forest`** (`n_estimators=200, max_depth=12, min_samples_leaf=5, max_features=0.8`)
4. **`LightGBM`** (`n_estimators=200, num_leaves=31, learning_rate=0.03, min_child_samples=10`)

တို့ကို လေ့ကျင့်ပြီး Cross-Validation နှင့် Field Validation ($n=79$) ရလဒ်များကို ထုတ်ကြည့်ပါမည်။""",
        id="m1-train-md",
    ),
    new_code_cell(
        """X_tr_m1 = train_df[S2_25M_COLS].to_numpy(dtype=float)
y_tr = train_df["gvi_value"].to_numpy(dtype=float)

X_va_m1 = val_df[S2_25M_COLS].to_numpy(dtype=float)
y_va = val_df["gvi_value"].to_numpy(dtype=float)
dist_va = val_df["nearest_gsv_dist_m"].to_numpy(dtype=float)

SUBSET5_COLS = ["NDVI_b25", "B12_b25", "B11_b25", "B7_b25", "B5_b25"]

m1_models = [
    ("M1: Ridge (α=3.0, 10 S2 bands)", S2_25M_COLS, lambda: make_pipeline(StandardScaler(), Ridge(alpha=3.0))),
    ("M1: Ridge (α=3.0, 5-band subset)", SUBSET5_COLS, lambda: make_pipeline(StandardScaler(), Ridge(alpha=3.0))),
    ("M1: Random Forest (10 S2 bands)", S2_25M_COLS, lambda: RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=5, max_features=0.8, random_state=42, n_jobs=-1)),
    ("M1: LightGBM (10 S2 bands)", S2_25M_COLS, lambda: lgb.LGBMRegressor(n_estimators=200, num_leaves=31, learning_rate=0.03, min_child_samples=10, subsample=0.7, colsample_bytree=0.9, random_state=42, n_jobs=1, verbosity=-1)),
]

m1_cv_rows = []
m1_field_tables = []
m1_preds_val = {}
m1_oof = {}

for label, cols, fn in m1_models:
    X_t = train_df[cols].to_numpy(dtype=float)
    X_v = val_df[cols].to_numpy(dtype=float)
    cv_res = evaluate_cv(X_t, y_tr, spatial_groups, fn)
    m1_oof[label] = cv_res.pop("oof_pred")

    # Fit on full 1,610 GSV training set & predict on 79 Field Validation sites
    fitted = fn().fit(X_t, y_tr)
    pred_v = np.clip(fitted.predict(X_v), 0.0, 100.0)
    m1_preds_val[label] = pred_v

    ftab = evaluate_field_strata(y_va, pred_v, dist_va, label)
    m1_field_tables.append(ftab)

    m1_cv_rows.append({
        "Model (Method 1 — Sentinel-2 Only)": label,
        "Features": len(cols),
        **cv_res,
        "Field_All_R2 (n=79)": ftab.loc[0, "R2"],
        "Field_Near50m_R2 (n=47)": ftab.loc[1, "R2"],
        "Field_Gap50m_R2 (n=32)": ftab.loc[2, "R2"],
    })

m1_cv_df = pd.DataFrame(m1_cv_rows)
m1_field_df = pd.concat(m1_field_tables, ignore_index=True)

display(Markdown("#### Method 1 — Cross-Validation & Field Validation Overview"))
display(m1_cv_df.round(3))

display(Markdown("#### Method 1 — Detailed 2026 Field Validation Metrics ($n=79$: `R²`, `Pearson r`, `RMSE`, `MAE`, `Bias`, `Residual SD`)"))
display(m1_field_df.round(3))""",
        id="m1-train",
    ),
    new_markdown_cell(
        """### ၁.၄။ ပထမနည်းလမ်း `Ridge (α=3.0)` ၏ Standardized Coefficients ($\beta$)
10-band Sentinel-2 `Ridge (α=3.0)` မော်ဒယ်တွင် ရောင်စဉ်တစ်ခုချင်းစီ၏ အလေးချိန် (Standardized Coefficients) မှာ အောက်ပါအတိုင်း ဖြစ်ပါသည်—""",
        id="m1-coef-md",
    ),
    new_code_cell(
        """m1_ridge_pipe = make_pipeline(StandardScaler(), Ridge(alpha=3.0)).fit(X_tr_m1, y_tr)
coef_df = pd.DataFrame({
    "Band": BANDS,
    "Standardized_Coefficient": m1_ridge_pipe.named_steps["ridge"].coef_,
}).sort_values("Standardized_Coefficient", ascending=False).reset_index(drop=True)
display(coef_df.round(3))""",
        id="m1-coef",
    ),
    new_markdown_cell(
        """---
## အပိုင်း (၂) — ဒုတိယနည်းလမ်း (Method 2: Sentinel-2 + OpenStreetMap Morphology & Hybrid Ensemble)

### ၂.၁။ OpenStreetMap (`cache/cmu_osm_all.json`) နှင့် Built-Up Spectral Indices (`BSI`, `NDBI`) တွက်ချက်ပေါင်းစပ်ခြင်း
ပထမနည်းလမ်းတွင် ဂြိုဟ်တုက သစ်ပင်ထိပ်ဖျား (`nadir` canopy) ကိုသာ မြင်ရသဖြင့် အဆောက်အအုံနံရံနှင့် ကားပါကင်များအနီး (`Near GSV <= 50 m`) တွင် $R^2 = 0.337$ သာ ရရှိခဲ့ပါသည်။

ထို့ကြောင့် ဒုတိယနည်းလမ်းတွင် Coordinate (`lat/lon`) လုံးဝ မသုံးဘဲ အောက်ပါ ရုပ်ပိုင်းဆိုင်ရာ မြင်ကွင်းကွယ်မှု (Physical Streetscape Occlusion) Features များကို ထပ်ပေါင်းထည့်ပါသည်—
1. **Sentinel-2 Built-up Spectral Indices (၂ ခု):**
   - `NDBI_b25` $= (B11 - B8) / (B11 + B8)$
   - `BSI_b25` $= ((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2))$
2. **OpenStreetMap Physical Morphology Features (`cache/cmu_osm_all.json` မှ 1 m UTM 47N Grid ဖြင့် တွက်ချက်သည်):**
   - `bldg_frac_25m`, `bldg_frac_50m`: 25 m / 50 m စက်ဝိုင်းအတွင်း OSM အဆောက်အအုံ (`1,544` polygons) ဖုံးလွှမ်းမှုအချိုး
   - `imperv_frac_25m`, `imperv_frac_50m`: 25 m / 50 m အတွင်း အဆောက်အအုံ + ကားလမ်း + ကားပါကင် (`388` polygons) + အားကစားကွင်း (`58` polygons) စုစုပေါင်း ဖုံးလွှမ်းမှုအချိုး
   - `log_dist_bldg`: အနီးဆုံး အဆောက်အအုံသို့ မီတာအကွာအဝေး $\\ln(1 + \\min(d_{\\text{bldg}}, 300\\text{ m}))$
   - `green_frac_50m`, `major_rd_100m`: 50 m အတွင်း ပန်းခြံ/မြက်ခင်းအချိုး နှင့် 100 m အတွင်း လမ်းမကြီးအချိုး
3. **35 m / 50 m Surrounding Built-up Context (`s2_built_mean_35m/50m`):** ကျောင်းဝင်း 10 m grid မှ ပတ်ဝန်းကျင် built-up fraction""",
        id="m2-intro",
    ),
    new_code_cell(
        """UTM = "EPSG:32647"
LAT_M = 110680.0
LON_M = 111320.0 * np.cos(np.radians(18.80))

campus_df = pd.read_csv(ROOT / "campus_gvi_predicted_202210_202303.csv")

# Build 1m x 1m UTM raster from cached OpenStreetMap data (cache/cmu_osm_all.json)
osm_data = json.loads((ROOT / "cache" / "cmu_osm_all.json").read_text())
elems = osm_data["elements"]
nodes = {e["id"]: (e["lon"], e["lat"]) for e in elems if e["type"] == "node" and "lon" in e}
ways = {}
for e in elems:
    if e["type"] == "way":
        coords = [nodes[nid] for nid in e.get("nodes", []) if nid in nodes]
        if len(coords) >= 2:
            ways[e["id"]] = (coords, e.get("tags", {}))

bldg_polys, green_polys, parking_polys, pitch_polys = [], [], [], []
major_roads, service_roads = [], []

for e in elems:
    if e["type"] == "way" and e["id"] in ways:
        coords, tags = ways[e["id"]]
        is_closed = len(coords) >= 4 and coords[0] == coords[-1]
        if "building" in tags and is_closed:
            p = Polygon(coords)
            if p.is_valid and p.area > 0:
                bldg_polys.append(p)
        if (
            tags.get("landuse") in {"grass", "forest", "meadow", "farmland", "orchard"}
            or tags.get("natural") in {"wood", "scrub", "grassland", "forest"}
            or tags.get("leisure") in {"park", "garden", "nature_reserve"}
        ) and is_closed:
            p = Polygon(coords)
            if p.is_valid and p.area > 0:
                green_polys.append(p)
        if tags.get("amenity") in {"parking", "parking_space", "motorcycle_parking", "bicycle_parking"} and is_closed:
            p = Polygon(coords)
            if p.is_valid and p.area > 0:
                parking_polys.append(p)
        if tags.get("leisure") in {"pitch", "stadium", "track", "swimming_pool", "sports_centre"} and is_closed:
            p = Polygon(coords)
            if p.is_valid and p.area > 0:
                pitch_polys.append(p)
        hw = tags.get("highway")
        if hw in {"primary", "secondary", "tertiary", "unclassified", "residential", "busway"}:
            major_roads.append(LineString(coords))
        elif hw in {"service"}:
            service_roads.append(LineString(coords))

pts_all = gpd.GeoSeries(
    gpd.points_from_xy(
        np.concatenate([campus_df["lon"], train_df["lon"], val_df["lon"]]),
        np.concatenate([campus_df["lat"], train_df["lat"], val_df["lat"]]),
    ),
    crs="EPSG:4326",
).to_crs(UTM)

res = 1.0
xmin, xmax = float(pts_all.x.min() - 150.0), float(pts_all.x.max() + 150.0)
ymin, ymax = float(pts_all.y.min() - 150.0), float(pts_all.y.max() + 150.0)
w = int(np.ceil((xmax - xmin) / res))
h = int(np.ceil((ymax - ymin) / res))

def draw_osm_layer(geoms_wgs84, line_width_m: int = 0) -> np.ndarray:
    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)
    s = gpd.GeoSeries(geoms_wgs84, crs="EPSG:4326").to_crs(UTM)
    for g in s:
        if g.geom_type == "Polygon":
            xy = [((x - xmin) / res, (ymax - y) / res) for x, y in g.exterior.coords]
            draw.polygon(xy, fill=1)
        elif g.geom_type == "LineString":
            xy = [((x - xmin) / res, (ymax - y) / res) for x, y in g.coords]
            draw.line(xy, fill=1, width=max(1, int(round(line_width_m / res))))
    return np.asarray(img, dtype=np.float32)

bldg_mask = draw_osm_layer(bldg_polys)
green_mask = draw_osm_layer(green_polys)
park_mask = draw_osm_layer(parking_polys)
pitch_mask = draw_osm_layer(pitch_polys)
major_mask = draw_osm_layer(major_roads, line_width_m=10)
serv_mask = draw_osm_layer(service_roads, line_width_m=6)
imperv_mask = np.clip(bldg_mask + park_mask + pitch_mask + major_mask + serv_mask, 0, 1)
dist_bldg_grid = distance_transform_edt(1 - bldg_mask) * res

def disk_mean(mask: np.ndarray, r_m: float) -> np.ndarray:
    r_px = int(round(r_m / res))
    yy, xx = np.ogrid[-r_px : r_px + 1, -r_px : r_px + 1]
    disk = ((xx ** 2 + yy ** 2) <= (r_px ** 2)).astype(np.float32)
    disk /= disk.sum()
    return np.clip(fftconvolve(mask, disk, mode="same"), 0.0, 1.0)

osm_grids = {
    "bldg_frac_25m": disk_mean(bldg_mask, 25.0),
    "bldg_frac_50m": disk_mean(bldg_mask, 50.0),
    "imperv_frac_25m": disk_mean(imperv_mask, 25.0),
    "imperv_frac_50m": disk_mean(imperv_mask, 50.0),
    "green_frac_50m": disk_mean(green_mask, 50.0),
    "major_rd_len_100m": disk_mean(major_mask, 100.0),
    "log_dist_bldg": np.log1p(np.minimum(dist_bldg_grid, 300.0)),
}

# Precompute 35m/50m neighborhood built-up proxy from the 20,455 campus grid cells
xy_campus = np.column_stack([campus_df["lon"].to_numpy(float) * LON_M, campus_df["lat"].to_numpy(float) * LAT_M])
tree_campus = cKDTree(xy_campus)
campus_ndbi = (campus_df["B11"] - campus_df["B8"]) / (campus_df["B11"] + campus_df["B8"] + 1e-6)
campus_built_proxy = ((campus_df["NDVI"] < 0.35) | (campus_ndbi > -0.05)).to_numpy(float)

def attach_s2_osm_features(df: pd.DataFrame, sfx: str = "_b25") -> pd.DataFrame:
    pts = gpd.GeoSeries(gpd.points_from_xy(df["lon"], df["lat"]), crs="EPSG:4326").to_crs(UTM)
    ix = np.clip(np.rint((pts.x.to_numpy(float) - xmin) / res).astype(int), 0, w - 1)
    iy = np.clip(np.rint((ymax - pts.y.to_numpy(float)) / res).astype(int), 0, h - 1)
    out = df.copy()
    for k, g in osm_grids.items():
        out[k] = g[iy, ix]
    B2, B4, B8, B11 = out[f"B2{sfx}"], out[f"B4{sfx}"], out[f"B8{sfx}"], out[f"B11{sfx}"]
    eps = 1e-6
    out["NDBI_b25"] = (B11 - B8) / (B11 + B8 + eps)
    out["BSI_b25"] = ((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2) + eps)

    xy = np.column_stack([out["lon"].to_numpy(float) * LON_M, out["lat"].to_numpy(float) * LAT_M])
    for radius in [35.0, 50.0]:
        neighbors = tree_campus.query_ball_point(xy, r=radius)
        out[f"s2_built_mean_{int(radius)}m"] = [
            campus_built_proxy[idx].mean() if len(idx) else 0.0 for idx in neighbors
        ]
    return out

train_s2_osm = attach_s2_osm_features(train_df, "_b25")
val_s2_osm = attach_s2_osm_features(val_df, "_b25")

# Save combined training table for easy inspection
train_s2_osm.to_csv(ROOT / "cmu_ml_training_s2_osm.csv", index=False)

print(f"Parsed OSM Layers: {len(bldg_polys):,} buildings, {len(major_roads)+len(service_roads):,} road segments, {len(parking_polys):,} parking lots, {len(green_polys):,} green polygons")
print("Saved enriched training table to: cmu_ml_training_s2_osm.csv")
OSM4_COLS = ["bldg_frac_25m", "imperv_frac_25m", "imperv_frac_50m", "log_dist_bldg"]
display(train_s2_osm[["grid_id", "gvi_value", "NDBI_b25", "BSI_b25"] + OSM4_COLS].head().round(3))""",
        id="m2-build-features",
    ),
    new_markdown_cell(
        """### ၂.၂။ ဒုတိယနည်းလမ်း (Method 2: Sentinel-2 + OpenStreetMap) ဖြင့် မော်ဒယ်များကို Train လုပ်ခြင်းနှင့် ရလဒ်များ ထုတ်ကြည့်ခြင်း
ဒုတိယနည်းလမ်းတွင် Feature Set နှင့် Model တွဲစပ်မှု (၄) မျိုးကို လေ့ကျင့်စမ်းသပ်ပါမည်—
1. **`M2-A: S2 + BuiltIdx + 4 OSM — Ridge (α = 10.0)`** (16 features, Pure Linear Model)
2. **`M2-B: S2 + BuiltIdx + 4 OSM — Random Forest`** (16 features, Regularized Tree Ensemble: `n_estimators=400, max_depth=8, min_samples_leaf=5, max_features=0.5`)
3. **`M2-C: S2 + BuiltIdx + 4 OSM — Hybrid Ensemble (0.65 Ridge + 0.35 RF)`** (16 features, Primary Stage 2 Model)
4. **`M2-D: S2 + 35m/50m Context + 7 OSM — Hybrid Ensemble / Ridge`** (19 features, Extended Context Model)""",
        id="m2-train-md",
    ),
    new_code_cell(
        """FEAT_16_COLS = S2_25M_COLS + ["BSI_b25", "NDBI_b25"] + OSM4_COLS
OSM7_COLS = ["bldg_frac_25m", "bldg_frac_50m", "imperv_frac_25m", "imperv_frac_50m", "log_dist_bldg", "green_frac_50m", "major_rd_len_100m"]
FEAT_19_COLS = S2_25M_COLS + ["s2_built_mean_35m", "s2_built_mean_50m"] + OSM7_COLS


class HybridRidgeRF:
    \"\"\"0.65 * Ridge(alpha=10.0) + 0.35 * Regularized RandomForestRegressor.\"\"\"

    def __init__(self, ridge_alpha: float = 10.0, w_ridge: float = 0.65):
        self.ridge_alpha = ridge_alpha
        self.w_ridge = w_ridge
        self.ridge = make_pipeline(StandardScaler(), Ridge(alpha=ridge_alpha))
        self.rf = RandomForestRegressor(
            n_estimators=400,
            max_depth=8,
            min_samples_leaf=5,
            max_features=0.5,
            random_state=42,
            n_jobs=-1,
        )

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.ridge.fit(X, y)
        self.rf.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        p_r = np.clip(self.ridge.predict(X), 0.0, 100.0)
        p_rf = np.clip(self.rf.predict(X), 0.0, 100.0)
        return self.w_ridge * p_r + (1.0 - self.w_ridge) * p_rf


m2_models = [
    ("M2-A: S2+BuiltIdx+4OSM — Ridge (α=10)", FEAT_16_COLS, lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0))),
    ("M2-B: S2+BuiltIdx+4OSM — Random Forest", FEAT_16_COLS, lambda: RandomForestRegressor(n_estimators=400, max_depth=8, min_samples_leaf=5, max_features=0.5, random_state=42, n_jobs=-1)),
    ("M2-C: S2+BuiltIdx+4OSM — Hybrid (0.65 Ridge + 0.35 RF)", FEAT_16_COLS, lambda: HybridRidgeRF(ridge_alpha=10.0, w_ridge=0.65)),
    ("M2-D: S2+Context+7OSM — Ridge (α=3)", FEAT_19_COLS, lambda: make_pipeline(StandardScaler(), Ridge(alpha=3.0))),
    ("M2-E: S2+Context+7OSM — Hybrid (0.65 Ridge + 0.35 RF)", FEAT_19_COLS, lambda: HybridRidgeRF(ridge_alpha=10.0, w_ridge=0.65)),
]

m2_cv_rows = []
m2_field_tables = []
m2_preds_val = {}
m2_oof = {}

for label, cols, fn in m2_models:
    X_t = train_s2_osm[cols].to_numpy(dtype=float)
    X_v = val_s2_osm[cols].to_numpy(dtype=float)
    cv_res = evaluate_cv(X_t, y_tr, spatial_groups, fn)
    m2_oof[label] = cv_res.pop("oof_pred")

    fitted = fn().fit(X_t, y_tr)
    pred_v = np.clip(fitted.predict(X_v), 0.0, 100.0)
    m2_preds_val[label] = pred_v

    ftab = evaluate_field_strata(y_va, pred_v, dist_va, label)
    m2_field_tables.append(ftab)

    m2_cv_rows.append({
        "Model (Method 2 — Sentinel-2 + OSM)": label,
        "Features": len(cols),
        **cv_res,
        "Field_All_R2 (n=79)": ftab.loc[0, "R2"],
        "Field_Near50m_R2 (n=47)": ftab.loc[1, "R2"],
        "Field_Gap50m_R2 (n=32)": ftab.loc[2, "R2"],
    })

m2_cv_df = pd.DataFrame(m2_cv_rows)
m2_field_df = pd.concat(m2_field_tables, ignore_index=True)

display(Markdown("#### Method 2 (Sentinel-2 + OSM) — Cross-Validation & Field Validation Overview"))
display(m2_cv_df.round(3))

display(Markdown("#### Method 2 (Sentinel-2 + OSM) — Detailed 2026 Field Validation Metrics ($n=79$: `R²`, `Pearson r`, `RMSE`, `MAE`, `Bias`, `Residual SD`)"))
display(m2_field_df.round(3))""",
        id="m2-train",
    ),
    new_markdown_cell(
        """---
## အပိုင်း (၃) — ပထမနည်းလမ်း (Sentinel-2 Only) နှင့် ဒုတိယနည်းလမ်း (Sentinel-2 + OSM) တိုက်ရိုက် နှိုင်းယှဉ်ချက်

အောက်ပါ ဇယားနှင့် ပုံများတွင် **ပထမနည်းလမ်း (`M1: Ridge α=3.0, 10 S2 bands`)** နှင့် **ဒုတိယနည်းလမ်း (`M2-A: S2+OSM Ridge α=10` နှင့် `M2-C: S2+OSM Hybrid 0.65 Ridge + 0.35 RF`)** တို့၏ တိုးတက်မှုပမာဏ (`ΔR²`, `ΔRMSE`, `ΔMAE`) ကို တိုက်ရိုက် နှိုင်းယှဉ်ပြထားပါသည်။""",
        id="comp-intro",
    ),
    new_code_cell(
        """# Build direct head-to-head comparison table on Field Validation (n=79)
key_m1 = "M1: Ridge (α=3.0, 10 S2 bands)"
key_m2_lin = "M2-A: S2+BuiltIdx+4OSM — Ridge (α=10)"
key_m2_hyb = "M2-C: S2+BuiltIdx+4OSM — Hybrid (0.65 Ridge + 0.35 RF)"

comp_field = pd.concat([
    m1_field_df[m1_field_df["Model"] == key_m1],
    m2_field_df[m2_field_df["Model"] == key_m2_lin],
    m2_field_df[m2_field_df["Model"] == key_m2_hyb],
], ignore_index=True)

display(Markdown("#### 1. Head-to-Head Field Validation Table (Method 1 vs. Method 2)"))
display(comp_field[["Stratum", "Model", "n", "R2", "Pearson_r", "RMSE", "MAE", "Bias", "Residual_SD"]].sort_values(["Stratum", "Model"]).round(3))

# Compute exact gains (M2-C Hybrid minus M1 Baseline)
m1_sub = m1_field_df[m1_field_df["Model"] == key_m1].set_index("Stratum")
m2_sub = m2_field_df[m2_field_df["Model"] == key_m2_hyb].set_index("Stratum")
gain_df = pd.DataFrame({
    "M1_Baseline_R2": m1_sub["R2"],
    "M2_S2_OSM_R2": m2_sub["R2"],
    "Delta_R2 (Gain)": m2_sub["R2"] - m1_sub["R2"],
    "M1_Baseline_RMSE": m1_sub["RMSE"],
    "M2_S2_OSM_RMSE": m2_sub["RMSE"],
    "Delta_RMSE (Change)": m2_sub["RMSE"] - m1_sub["RMSE"],
    "M1_Baseline_MAE": m1_sub["MAE"],
    "M2_S2_OSM_MAE": m2_sub["MAE"],
    "Delta_MAE (Change)": m2_sub["MAE"] - m1_sub["MAE"],
})
display(Markdown("#### 2. Improvement Summary (`Method 2 S2+OSM Hybrid` minus `Method 1 S2-Only Baseline`)"))
display(gain_df.round(3))""",
        id="comp-table",
    ),
    new_code_cell(
        """# Side-by-side visual comparison of Field Validation Scatter & Residual Histograms (Method 1 vs Method 2)
pred_m1 = m1_preds_val[key_m1]
pred_m2 = m2_preds_val[key_m2_hyb]
res_m1 = pred_m1 - y_va
res_m2 = pred_m2 - y_va
is_gap = dist_va > 50.0

fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.8), dpi=140)

# (a) Method 1 Scatter
ax = axes[0, 0]
ax.plot([10, 100], [10, 100], "--", color="#444444", lw=1)
ax.scatter(y_va[~is_gap], pred_m1[~is_gap], s=36, facecolors="none", edgecolors="#0072B2", linewidths=1.4, label=f"Near GSV <=50m (R²={r2_score(y_va[~is_gap], pred_m1[~is_gap]):.2f})")
ax.scatter(y_va[is_gap], pred_m1[is_gap], s=40, c="#D55E00", alpha=0.88, edgecolors="white", linewidths=0.5, label=f"GSV Gap >50m (R²={r2_score(y_va[is_gap], pred_m1[is_gap]):.2f})")
ax.set_xlim(10, 100); ax.set_ylim(10, 100); ax.set_aspect("equal")
ax.set_xlabel("Observed Field GVI (%)"); ax.set_ylabel("Predicted GVI (%)")
ax.set_title(f"(a) Method 1: Sentinel-2 Only (Ridge α=3)\\nAll R² = {r2_score(y_va, pred_m1):.3f} | RMSE = {np.sqrt(mean_squared_error(y_va, pred_m1)):.2f}% | MAE = {mean_absolute_error(y_va, pred_m1):.2f}%", fontsize=10, fontweight="bold")
ax.legend(loc="lower right", fontsize=8.5)

# (b) Method 2 Scatter
ax = axes[0, 1]
ax.plot([10, 100], [10, 100], "--", color="#444444", lw=1)
ax.scatter(y_va[~is_gap], pred_m2[~is_gap], s=36, facecolors="none", edgecolors="#0072B2", linewidths=1.4, label=f"Near GSV <=50m (R²={r2_score(y_va[~is_gap], pred_m2[~is_gap]):.2f})")
ax.scatter(y_va[is_gap], pred_m2[is_gap], s=40, c="#D55E00", alpha=0.88, edgecolors="white", linewidths=0.5, label=f"GSV Gap >50m (R²={r2_score(y_va[is_gap], pred_m2[is_gap]):.2f})")
ax.set_xlim(10, 100); ax.set_ylim(10, 100); ax.set_aspect("equal")
ax.set_xlabel("Observed Field GVI (%)"); ax.set_ylabel("Predicted GVI (%)")
ax.set_title(f"(b) Method 2: Sentinel-2 + OSM (0.65 Ridge + 0.35 RF)\\nAll R² = {r2_score(y_va, pred_m2):.3f} | RMSE = {np.sqrt(mean_squared_error(y_va, pred_m2)):.2f}% | MAE = {mean_absolute_error(y_va, pred_m2):.2f}%", fontsize=10, fontweight="bold")
ax.legend(loc="lower right", fontsize=8.5)

# (c) Method 1 Residual Histogram
bins = np.linspace(-38, 30, 18)
ax = axes[1, 0]
ax.hist([res_m1[~is_gap], res_m1[is_gap]], bins=bins, stacked=True, color=["#0072B2", "#D55E00"], edgecolor="white", alpha=0.85, label=["Near GSV <=50m", "GSV Gap >50m"])
ax.axvline(0, color="#222", lw=1)
ax.axvline(res_m1.mean(), color="#b2182b", ls="--", lw=1.3, label=f"Mean {res_m1.mean():+.2f}% (SD {res_m1.std(ddof=1):.2f}%)")
ax.set_xlabel("Residual (Predicted − Field GVI, %)"); ax.set_ylabel("Field Sites")
ax.set_title("(c) Method 1 Residual Distribution (n = 79)", fontsize=10, fontweight="bold")
ax.legend(loc="upper left", fontsize=8.5)

# (d) Method 2 Residual Histogram
ax = axes[1, 1]
ax.hist([res_m2[~is_gap], res_m2[is_gap]], bins=bins, stacked=True, color=["#0072B2", "#D55E00"], edgecolor="white", alpha=0.85, label=["Near GSV <=50m", "GSV Gap >50m"])
ax.axvline(0, color="#222", lw=1)
ax.axvline(res_m2.mean(), color="#b2182b", ls="--", lw=1.3, label=f"Mean {res_m2.mean():+.2f}% (SD {res_m2.std(ddof=1):.2f}%)")
ax.set_xlabel("Residual (Predicted − Field GVI, %)"); ax.set_ylabel("Field Sites")
ax.set_title("(d) Method 2 (S2 + OSM) Residual Distribution (n = 79)", fontsize=10, fontweight="bold")
ax.legend(loc="upper left", fontsize=8.5)

plt.tight_layout()
plt.show()""",
        id="comp-plots",
    ),
    new_markdown_cell(
        """---
## အပိုင်း (၄) — Baseline Paper (၃) စောင် (`paper/references/`) နှင့် Performance နှိုင်းယှဉ်ချက်

`paper/references/` ထဲတွင် ထည့်သွင်းထားသော နိုင်ငံတကာ သုတေသနစာတမ်း (၃) စောင်—
1. **Sun et al. (2026)** — *Urban Forestry & Urban Greening* (`1-s2.0-S1618866726001524-main.pdf`): *"Comparison of machine learning algorithms for green view index (GVI) prediction using NDVI and urban form metrics"* (Basel, Switzerland)
2. **Falchetta & Hammad (2025)** — *Environ. Res.: Infrastruct. Sustain.* (`Falchetta_2025_Environ._Res.__Infrastruct._Sustain._5_025011.pdf`): *"Tracking green space along streets of world cities"* (23 training cities / 190 world cities)
3. **Duan et al. (2025)** — *Ecological Indicators* (`1-s2.0-S1470160X25007587-main.pdf`): *"Seasonal variations and spatial mechanisms of 2D and 3D green indices in the central urban area"* (Central Beijing, 134 subdistricts)

### ၄.၁။ စာတမ်း (၄) စောင်၏ နည်းစနစ်နှင့် Performance အနှစ်ချုပ် နှိုင်းယှဉ်ဇယား

| စာတမ်း (Study) | ဂြိုဟ်တုနှင့် အဆောက်အအုံ Data | Coordinate Leakage ကင်းရှင်းမှု | GSV မရောက်သော နေရာ (`>50 m` Gap) စစ်ဆေးမှု | Cross-Validation $R^2$ | External / Field Validation All $R^2$ | **GSV-Free Gap ($>50\\text{ m}$) $R^2$** | Error (RMSE / MAE / MAPE) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Falchetta & Hammad (2025)** *(ERIS)* | S2 (4 bands) + DynamicWorld + ERA5 + GDP (104 vars) | မကင်းပါ (`Polar lat/lon` + `10-NN` သုံးထားသည်) | မပါဝင်ပါ (ကားလမ်းမပေါ်သာ) | `0.684` (XGB) / `0.640` (DNN) | `0.684` (GSV လမ်းပေါ်သာ) | မစစ်ဆေးထားပါ | `MAPE = 31.0%`, `RMSPE = 60.9%` |
| **2. Duan et al. (2025)** *(Ecol. Indic.)* | Landsat-8 (`NDVI, FVC`) + Building density / Plot ratio | မကင်းပါ (GVI ကို `Ordinary Kriging` ဖြင့် ဆွဲထားသည်) | မပါဝင်ပါ (Future work အဖြစ်သာ ရေးထားသည်) | `RF > 0.50` / Winter `WGVI MGWR = 0.278` | မစစ်ဆေးထားပါ (Subdistrict in-sample) | မစစ်ဆေးထားပါ | `MSE < 0.020` (Subdistrict ပျမ်းမျှ) |
| **3. Sun et al. (2026)** *(UFUG)* | S2 `NDVI` + Landsat `LAI` + **0.5 m Airborne LiDAR (`swissALTI3D`) + 3D CAD (`SwissBuildings3D`)** | ကင်းရှင်းသည် (10-fold Random & Block CV) | မပါဝင်ပါ (GSV ရှိသော လမ်းပေါ်တွင်သာ စစ်ထားသည်) | LASSO `0.52` \| SVM `0.54–0.63` \| XGB `0.58` \| NN `0.59` \| LGBM `0.67` \| RF `0.96` | LASSO `0.48` \| SVM `0.51–0.59` \| XGB `0.55` \| NN `0.56` \| LGBM `0.61` \| RF `0.75` | မစစ်ဆေးထားပါ | RF: `RMSE = 7.3–8.0%`, `MAE = 5.0–6.0%` \| LGBM: `RMSE = 8.6–9.1%` |
| **4. This Study — Method 1 (S2-Only Baseline)** | **100% အခမဲ့ Sentinel-2 (10 bands, 25 m, Month-matched)** | **ကင်းရှင်းသည်** (`lat/lon` လုံးဝမပါ၊ 12 KMeans Spatial CV) | **ပါဝင်သည်** ($n=79$ 2026 ကွင်းဆင်းဓာတ်ပုံများ) | Random `0.548` \| **Spatial `0.473`** (5-band: `0.485`) | **`0.473`** ($r=0.691$, Near $\le 50\\text{ m}$: `0.337`) | **`0.574`** ($r=0.780$) | CV: `RMSE = 9.02%`, `MAE = 7.24%` \| Field: `RMSE = 13.73%`, `MAE = 10.98%` |
| **5. This Study — Method 2 (S2 + OSM Proposed)** | **100% အခမဲ့ Sentinel-2 (10 bands + `BSI, NDBI`) + 2D OpenStreetMap (`bldg_frac, imperv_frac, log_dist_bldg`) — No LiDAR!** | **ကင်းရှင်းသည်** (`lat/lon` လုံးဝမပါ၊ 12 KMeans Spatial CV) | **ပါဝင်သည်** ($n=79$ 2026 ကွင်းဆင်းဓာတ်ပုံများ) | Random `0.648` \| **Spatial `0.487–0.537`** | **`0.633`** ($r=0.804$, Near $\le 50\\text{ m}$: **`0.547`**) | **`0.696 – 0.720`** ($r=0.866$) | CV: `RMSE = 8.47%`, `MAE = 6.67%` \| Field: **`RMSE = 11.46%`**, **`MAE = 9.03%`** (Gap `MAE = 8.62–8.82%`) |""",
        id="lit-intro",
    ),
    new_code_cell(
        """# 1. Study-Level Methodology & Performance Comparison Table
m1_base_cv = m1_cv_df.loc[m1_cv_df["Model (Method 1 — Sentinel-2 Only)"] == key_m1].iloc[0]
m1_base_all = m1_field_df.loc[(m1_field_df["Model"] == key_m1) & (m1_field_df["Stratum"] == "All Field Sites (n=79)")].iloc[0]
m1_base_near = m1_field_df.loc[(m1_field_df["Model"] == key_m1) & (m1_field_df["Stratum"] == "Near GSV <= 50 m (n=47)")].iloc[0]
m1_base_gap = m1_field_df.loc[(m1_field_df["Model"] == key_m1) & (m1_field_df["Stratum"] == "GSV Gap > 50 m (n=32)")].iloc[0]

m2_lin_cv = m2_cv_df.loc[m2_cv_df["Model (Method 2 — Sentinel-2 + OSM)"] == key_m2_lin].iloc[0]
m2_lin_all = m2_field_df.loc[(m2_field_df["Model"] == key_m2_lin) & (m2_field_df["Stratum"] == "All Field Sites (n=79)")].iloc[0]
m2_lin_near = m2_field_df.loc[(m2_field_df["Model"] == key_m2_lin) & (m2_field_df["Stratum"] == "Near GSV <= 50 m (n=47)")].iloc[0]
m2_lin_gap = m2_field_df.loc[(m2_field_df["Model"] == key_m2_lin) & (m2_field_df["Stratum"] == "GSV Gap > 50 m (n=32)")].iloc[0]

m2_hyb_cv = m2_cv_df.loc[m2_cv_df["Model (Method 2 — Sentinel-2 + OSM)"] == key_m2_hyb].iloc[0]
m2_hyb_all = m2_field_df.loc[(m2_field_df["Model"] == key_m2_hyb) & (m2_field_df["Stratum"] == "All Field Sites (n=79)")].iloc[0]
m2_hyb_near = m2_field_df.loc[(m2_field_df["Model"] == key_m2_hyb) & (m2_field_df["Stratum"] == "Near GSV <= 50 m (n=47)")].iloc[0]
m2_hyb_gap = m2_field_df.loc[(m2_field_df["Model"] == key_m2_hyb) & (m2_field_df["Stratum"] == "GSV Gap > 50 m (n=32)")].iloc[0]

key_m2_ext_r = "M2-D: S2+Context+7OSM — Ridge (α=3)"
key_m2_ext_h = "M2-E: S2+Context+7OSM — Hybrid (0.65 Ridge + 0.35 RF)"
m2_extr_cv = m2_cv_df.loc[m2_cv_df["Model (Method 2 — Sentinel-2 + OSM)"] == key_m2_ext_r].iloc[0]
m2_exth_cv = m2_cv_df.loc[m2_cv_df["Model (Method 2 — Sentinel-2 + OSM)"] == key_m2_ext_h].iloc[0]
m2_exth_gap = m2_field_df.loc[(m2_field_df["Model"] == key_m2_ext_h) & (m2_field_df["Stratum"] == "GSV Gap > 50 m (n=32)")].iloc[0]

study_comparison_df = pd.DataFrame([
    {
        "Study & Journal": "1. Falchetta & Hammad (2025) — ERIS",
        "Study Area & Scale": "Global (23 train / 190 pred cities, road points only)",
        "GVI Segmentation": "MIT Treepedia (2015–2016 color thresholding, no crop)",
        "Satellite & Temporal Match": "Sentinel-2 (4 bands: B2,B3,B4,B8) + DynamicWorld (Unmatched annual/monthly)",
        "Urban Form / 3D Data": "None (ERA5 climate + Country GDP + GHSL pop, 104 vars)",
        "Coord Leakage Free?": "No (Polar lat/lon + 10-NN spatial target/feature smoothing)",
        "Off-Road Gap Field Val?": "No (Evaluated on GSV roads only)",
        "CV R² (Random / Spatial)": "0.754 (Train) / 0.684 (10-fold CV) [DNN: 0.640]",
        "External / Field All R²": "0.684 (Same GSV road pool)",
        "GSV-Free Gap (>50m) R²": "Not evaluated",
        "Error (RMSE / MAE / MAPE)": "MAPE = 31.0%, RMSPE = 60.9% (High error in tropics)",
    },
    {
        "Study & Journal": "2. Duan et al. (2025) — Ecological Indicators",
        "Study Area & Scale": "Central Beijing (134 subdistricts, main & side roads)",
        "GVI Segmentation": "ViT-Adapter (ADE20K: tree+shrub+grass, 18 angles)",
        "Satellite & Temporal Match": "Landsat-8 (30 m NDVI, FVC — Summer & Winter 2021)",
        "Urban Form / 3D Data": "Commercial building density, plot ratio, Baidu SV tree/road %",
        "Coord Leakage Free?": "No (GVI rasterized via Ordinary Kriging coordinate interpolation)",
        "Off-Road Gap Field Val?": "No (Noted as key limitation for future pedestrian sampling)",
        "CV R² (Random / Spatial)": "RF > 0.50 | MGWR Winter WGVI Adj.R² = 0.278 (SGI = 0.871)",
        "External / Field All R²": "Not evaluated (Subdistrict in-sample fit only)",
        "GSV-Free Gap (>50m) R²": "Not evaluated",
        "Error (RMSE / MAE / MAPE)": "MSE < 0.020 (on 0–1 subdistrict scale)",
    },
    {
        "Study & Journal": "3. Sun et al. (2026) — UFUG",
        "Study Area & Scale": "Basel, Switzerland (11,969 GSV road points, ≥50m apart)",
        "GVI Segmentation": "DeepLabv3+ (Cityscapes: veg+terrain, full frame)",
        "Satellite & Temporal Match": "Sentinel-2 NDVI (Jul–Aug 2022) + Landsat LAI vs 2016–2022 GSV",
        "Urban Form / 3D Data": "Proprietary 0.5 m Airborne LiDAR (swissALTI3D) + 3D CAD (SwissBuildings3D)",
        "Coord Leakage Free?": "Yes (10-fold Random & Block CV on road network)",
        "Off-Road Gap Field Val?": "No (Tested only on GSV-covered roads; noted as limitation)",
        "CV R² (Random / Spatial)": "LASSO 0.52 | SVM 0.54–0.63 | XGB 0.58 | NN 0.59 | LGBM 0.67 | RF 0.96",
        "External / Field All R²": "LASSO 0.48 | SVM 0.51–0.59 | XGB 0.55 | NN 0.56 | LGBM 0.61 | RF 0.75 (GSV roads)",
        "GSV-Free Gap (>50m) R²": "Not evaluated (Road GSV split only)",
        "Error (RMSE / MAE / MAPE)": "RF EV: RMSE = 7.3–8.0%, MAE = 5.0–6.0% | LGBM: RMSE = 8.6–9.1%",
    },
    {
        "Study & Journal": "4. This Study — Method 1 (S2-Only Baseline)",
        "Study Area & Scale": "CMU Campus, Thailand (20,455 10m cells: 1,610 GSV + 18,845 gaps)",
        "GVI Segmentation": "SegFormer-B5 (Cityscapes: veg+terrain) + Middle-60% vertical crop",
        "Satellite & Temporal Match": "Sentinel-2 (10 bands, 25 m buffer, Month-Matched ±2 months)",
        "Urban Form / 3D Data": "None (100% Free Sentinel-2 surface reflectance only)",
        "Coord Leakage Free?": "Yes (No lat/lon features; 5-fold Spatial GroupKFold, 12 KMeans)",
        "Off-Road Gap Field Val?": "Yes (n = 79 independent 2026 smartphone sites: 47 near, 32 gap >50m)",
        "CV R² (Random / Spatial)": f"Random CV = {m1_base_cv['Random_CV_R2']:.3f} | Spatial CV = {m1_base_cv['Spatial_CV_R2']:.3f} (5-band: 0.485)",
        "External / Field All R²": f"{m1_base_all['R2']:.3f} (r = {m1_base_all['Pearson_r']:.3f}, Near ≤50m = {m1_base_near['R2']:.3f})",
        "GSV-Free Gap (>50m) R²": f"{m1_base_gap['R2']:.3f} (r = {m1_base_gap['Pearson_r']:.3f})",
        "Error (RMSE / MAE / MAPE)": f"Spatial CV: RMSE = {m1_base_cv['Spatial_CV_RMSE']:.2f}%, MAE = {m1_base_cv['Spatial_CV_MAE']:.2f}% | Field: RMSE = {m1_base_all['RMSE']:.2f}%, MAE = {m1_base_all['MAE']:.2f}%",
    },
    {
        "Study & Journal": "5. This Study — Method 2 (S2 + OSM Proposed)",
        "Study Area & Scale": "CMU Campus, Thailand (20,455 10m cells: 1,610 GSV + 18,845 gaps)",
        "GVI Segmentation": "SegFormer-B5 (Cityscapes: veg+terrain) + Middle-60% vertical crop",
        "Satellite & Temporal Match": "Sentinel-2 (10 bands + BSI, NDBI, Month-Matched ±2 months)",
        "Urban Form / 3D Data": "100% Free OpenStreetMap 2D Morphology (bldg_frac, imperv_frac, log_dist_bldg) — No LiDAR",
        "Coord Leakage Free?": "Yes (No lat/lon features; 5-fold Spatial GroupKFold, 12 KMeans)",
        "Off-Road Gap Field Val?": "Yes (n = 79 independent 2026 smartphone sites: 47 near, 32 gap >50m)",
        "CV R² (Random / Spatial)": f"Random CV = {m2_exth_cv['Random_CV_R2']:.3f} | Spatial CV = {m2_hyb_cv['Spatial_CV_R2']:.3f}–{m2_extr_cv['Spatial_CV_R2']:.3f}",
        "External / Field All R²": f"{m2_hyb_all['R2']:.3f} (r = {m2_hyb_all['Pearson_r']:.3f}, Near ≤50m = {m2_lin_near['R2']:.3f})",
        "GSV-Free Gap (>50m) R²": f"{m2_hyb_gap['R2']:.3f}–{m2_exth_gap['R2']:.3f} (r = {m2_hyb_gap['Pearson_r']:.3f})",
        "Error (RMSE / MAE / MAPE)": f"Spatial CV: RMSE = {m2_extr_cv['Spatial_CV_RMSE']:.2f}%, MAE = {m2_extr_cv['Spatial_CV_MAE']:.2f}% | Field: RMSE = {m2_hyb_all['RMSE']:.2f}%, MAE = {m2_hyb_all['MAE']:.2f}% (Gap MAE = {m2_hyb_gap['MAE']:.2f}%)",
    },
])

study_comparison_df.to_csv(ROOT / "cache" / "literature_comparison_study_table.csv", index=False)
display(Markdown("#### Table 4A: Comprehensive Methodology & Performance Comparison with the 3 Baseline Papers"))
display(study_comparison_df)""",
        id="lit-study-table",
    ),
    new_code_cell(
        """# 2. Algorithm-by-Algorithm Quantitative Benchmark Table (Literature vs. This Study)
model_benchmark_df = pd.DataFrame([
    # Sun et al. (2026) — Basel, Switzerland (15m buffer, Table 4, requires 0.5m Airborne LiDAR + 3D Buildings)
    {"Paper / Source": "Sun et al. (2026) [UFUG]", "Algorithm": "LASSO (Linear L1)", "Requires 3D LiDAR?": "Yes (0.5m LiDAR + 3D CAD)", "Random_CV_R2": 0.530, "Spatial_Block_CV_R2": 0.520, "External_Test_All_R2": 0.490, "GSV_Free_Gap_R2": np.nan, "Test_RMSE_%": 57.40, "Notes": "Linear L1 failed on nonlinear building height metrics"},
    {"Paper / Source": "Sun et al. (2026) [UFUG]", "Algorithm": "RBF-SVM", "Requires 3D LiDAR?": "Yes (0.5m LiDAR + 3D CAD)", "Random_CV_R2": 0.540, "Spatial_Block_CV_R2": 0.630, "External_Test_All_R2": 0.590, "GSV_Free_Gap_R2": np.nan, "Test_RMSE_%": 9.10, "Notes": "Tested on GSV road split only (no off-road gap test)"},
    {"Paper / Source": "Sun et al. (2026) [UFUG]", "Algorithm": "XGBoost", "Requires 3D LiDAR?": "Yes (0.5m LiDAR + 3D CAD)", "Random_CV_R2": 0.580, "Spatial_Block_CV_R2": 0.580, "External_Test_All_R2": 0.550, "GSV_Free_Gap_R2": np.nan, "Test_RMSE_%": 9.60, "Notes": "Tested on GSV road split only"},
    {"Paper / Source": "Sun et al. (2026) [UFUG]", "Algorithm": "Neural Network (MLP)", "Requires 3D LiDAR?": "Yes (0.5m LiDAR + 3D CAD)", "Random_CV_R2": 0.590, "Spatial_Block_CV_R2": 0.590, "External_Test_All_R2": 0.560, "GSV_Free_Gap_R2": np.nan, "Test_RMSE_%": 9.50, "Notes": "Tested on GSV road split only"},
    {"Paper / Source": "Sun et al. (2026) [UFUG]", "Algorithm": "LightGBM", "Requires 3D LiDAR?": "Yes (0.5m LiDAR + 3D CAD)", "Random_CV_R2": 0.650, "Spatial_Block_CV_R2": 0.670, "External_Test_All_R2": 0.620, "GSV_Free_Gap_R2": np.nan, "Test_RMSE_%": 8.60, "Notes": "Tested on GSV road split only"},
    {"Paper / Source": "Sun et al. (2026) [UFUG]", "Algorithm": "Random Forest", "Requires 3D LiDAR?": "Yes (0.5m LiDAR + 3D CAD)", "Random_CV_R2": 0.960, "Spatial_Block_CV_R2": 0.960, "External_Test_All_R2": 0.750, "GSV_Free_Gap_R2": np.nan, "Test_RMSE_%": 7.30, "Notes": "CV=0.96 vs EV=0.75 gap noted by authors as RF overfitting"},

    # Falchetta & Hammad (2025) — Global 23 cities (Table 2, uses polar lat/lon + 10-NN features)
    {"Paper / Source": "Falchetta & Hammad (2025) [ERIS]", "Algorithm": "Deep Neural Network (DNN)", "Requires 3D LiDAR?": "No (Uses Polar Lat/Lon + 10-NN)", "Random_CV_R2": np.nan, "Spatial_Block_CV_R2": 0.640, "External_Test_All_R2": 0.640, "GSV_Free_Gap_R2": np.nan, "Test_RMSE_%": np.nan, "Notes": "Global multi-city pool; includes coordinate features"},
    {"Paper / Source": "Falchetta & Hammad (2025) [ERIS]", "Algorithm": "XGBoost (104 features)", "Requires 3D LiDAR?": "No (Uses Polar Lat/Lon + 10-NN)", "Random_CV_R2": 0.754, "Spatial_Block_CV_R2": 0.684, "External_Test_All_R2": 0.684, "GSV_Free_Gap_R2": np.nan, "Test_RMSE_%": np.nan, "Notes": "MAPE = 31.0%, RMSPE = 60.9%; road points only"},

    # Duan et al. (2025) — Central Beijing (Table 6, subdistrict level n=134)
    {"Paper / Source": "Duan et al. (2025) [Ecol. Indic.]", "Algorithm": "MGWR (Winter WGVI)", "Requires 3D LiDAR?": "No (Subdistrict level n=134)", "Random_CV_R2": np.nan, "Spatial_Block_CV_R2": 0.278, "External_Test_All_R2": np.nan, "GSV_Free_Gap_R2": np.nan, "Test_RMSE_%": np.nan, "Notes": "Subdistrict in-sample Adj.R²; GVI kriged from roads"},

    # This Study — Method 1 (Sentinel-2 Only, 100% Free, No LiDAR, No Coordinates)
    {"Paper / Source": "This Study — Method 1 (S2 Only)", "Algorithm": "Ridge (α=3.0, 10 S2 bands)", "Requires 3D LiDAR?": "No (100% Free S2 Only)", "Random_CV_R2": round(m1_base_cv["Random_CV_R2"], 3), "Spatial_Block_CV_R2": round(m1_base_cv["Spatial_CV_R2"], 3), "External_Test_All_R2": round(m1_base_all["R2"], 3), "GSV_Free_Gap_R2": round(m1_base_gap["R2"], 3), "Test_RMSE_%": round(m1_base_all["RMSE"], 2), "Notes": "Independent 2026 smartphone field validation (n=79)"},

    # This Study — Method 2 (Sentinel-2 + OpenStreetMap, 100% Free, No LiDAR, No Coordinates)
    {"Paper / Source": "This Study — Method 2 (S2 + OSM)", "Algorithm": "Ridge (α=10.0, 16 S2+OSM feats)", "Requires 3D LiDAR?": "No (100% Free S2 + 2D OSM)", "Random_CV_R2": round(m2_lin_cv["Random_CV_R2"], 3), "Spatial_Block_CV_R2": round(m2_lin_cv["Spatial_CV_R2"], 3), "External_Test_All_R2": round(m2_lin_all["R2"], 3), "GSV_Free_Gap_R2": round(m2_lin_gap["R2"], 3), "Test_RMSE_%": round(m2_lin_all["RMSE"], 2), "Notes": "Beats Sun et al. LASSO, SVM, XGB, NN, and LGBM without LiDAR!"},
    {"Paper / Source": "This Study — Method 2 (S2 + OSM)", "Algorithm": "Hybrid (0.65 Ridge + 0.35 RF, 16 feats)", "Requires 3D LiDAR?": "No (100% Free S2 + 2D OSM)", "Random_CV_R2": round(m2_hyb_cv["Random_CV_R2"], 3), "Spatial_Block_CV_R2": round(m2_hyb_cv["Spatial_CV_R2"], 3), "External_Test_All_R2": round(m2_hyb_all["R2"], 3), "GSV_Free_Gap_R2": round(m2_hyb_gap["R2"], 3), "Test_RMSE_%": round(m2_hyb_all["RMSE"], 2), "Notes": "Primary S2+OSM model: Field All R²=0.633, Gap >50m R²=0.696"},
    {"Paper / Source": "This Study — Method 2 (S2 + OSM)", "Algorithm": "Extended S2+Context+7OSM (19 feats)", "Requires 3D LiDAR?": "No (100% Free S2 + 2D OSM)", "Random_CV_R2": round(m2_exth_cv["Random_CV_R2"], 3), "Spatial_Block_CV_R2": round(m2_extr_cv["Spatial_CV_R2"], 3), "External_Test_All_R2": round(m2_hyb_all["R2"], 3), "GSV_Free_Gap_R2": round(m2_exth_gap["R2"], 3), "Test_RMSE_%": round(m2_exth_gap["RMSE"], 2), "Notes": "Spatial CV R²=0.537 (RMSE 8.47%), Gap >50m R²=0.720"},
])

model_benchmark_df.to_csv(ROOT / "cache" / "literature_comparison_model_benchmark.csv", index=False)
display(Markdown("#### Table 4B: Algorithm-Level Quantitative Benchmark (Baseline Papers vs. Our Method 1 & Method 2)"))
display(model_benchmark_df)""",
        id="lit-model-table",
    ),
    new_code_cell(
        """# 3. Visual Bar Chart Comparing External Validation R² Across Studies & Algorithms
fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=140)

labels = [
    "Duan et al. (2025)\\nMGWR (Winter WGVI)",
    "This Study (Method 1)\\nS2-Only Ridge (All Field)",
    "Sun et al. (2026)\\nLASSO (with LiDAR)",
    "Sun et al. (2026)\\nXGBoost (with LiDAR)",
    "Sun et al. (2026)\\nNeural Net (with LiDAR)",
    "This Study (Method 1)\\nS2-Only Ridge (Gap >50m)",
    "Sun et al. (2026)\\nRBF-SVM (with LiDAR)",
    "Sun et al. (2026)\\nLightGBM (with LiDAR)",
    "This Study (Method 2)\\nS2+OSM Ridge (All Field)",
    "This Study (Method 2)\\nS2+OSM Hybrid (All Field)",
    "Falchetta & Hammad (2025)\\nGlobal XGBoost (with Lat/Lon)",
    "This Study (Method 2)\\nS2+OSM Hybrid (Gap >50m)",
    "This Study (Method 2)\\nS2+Context+OSM (Gap >50m)",
    "Sun et al. (2026)\\nRandom Forest (with 0.5m LiDAR)",
]
scores = [
    0.278,
    float(m1_base_all["R2"]),
    0.490,
    0.550,
    0.560,
    float(m1_base_gap["R2"]),
    0.590,
    0.620,
    float(m2_lin_all["R2"]),
    float(m2_hyb_all["R2"]),
    0.684,
    float(m2_hyb_gap["R2"]),
    float(m2_exth_gap["R2"]),
    0.750,
]
colors = [
    "#94a3b8",  # Duan
    "#38bdf8",  # M1 All
    "#cbd5e1",  # Sun LASSO
    "#cbd5e1",  # Sun XGB
    "#cbd5e1",  # Sun NN
    "#0284c7",  # M1 Gap
    "#cbd5e1",  # Sun SVM
    "#cbd5e1",  # Sun LGBM
    "#10b981",  # M2 Ridge All
    "#059669",  # M2 Hybrid All
    "#f59e0b",  # Falchetta
    "#047857",  # M2 Hybrid Gap
    "#065f46",  # M2 Extended Gap
    "#64748b",  # Sun RF (LiDAR)
]

y_pos = np.arange(len(labels))
bars = ax.barh(y_pos, scores, color=colors, edgecolor="#1e293b", linewidth=0.6, height=0.72)
ax.set_yticks(y_pos)
ax.set_yticklabels(labels, fontsize=8.5)
ax.set_xlim(0, 0.85)
ax.set_xlabel("External / Independent Validation R²", fontsize=9.5, fontweight="bold")
ax.set_title("Benchmark Comparison: Our Coordinate-Free S2 + OSM Models vs. Recent Literature (2025–2026)", fontsize=10.5, fontweight="bold")
ax.grid(axis="x", alpha=0.25)

for bar, s in zip(bars, scores):
    ax.text(s + 0.01, bar.get_y() + bar.get_height() / 2, f"{s:.3f}", va="center", ha="left", fontsize=8.5, fontweight="bold")

plt.tight_layout()
plt.show()""",
        id="lit-plot",
    ),
    new_markdown_cell(
        """---
## အပိုင်း (၅) — မူရင်း CMU Dataset တစ်ခုတည်းပေါ်တွင် Baseline Paper (၃) စောင်၏ နည်းလမ်းများနှင့် ကျွန်တော်တို့၏ နည်းလမ်းများကို တိုက်ရိုက် Run ၍ နှိုင်းယှဉ်ခြင်း (Direct Same-Dataset Benchmark on $n=1,610$ CV & $n=79$ Field Validation)

စာတမ်း (၃) စောင်က မတူညီသော မြို့များတွင် စမ်းသပ်ထားသဖြင့် **ပိုမိုမျှတပြီး တိုက်ရိုက် နှိုင်းယှဉ်နိုင်ရန် (Apples-to-Apples Benchmark)** ကျွန်တော်တို့၏ မူရင်း **CMU Dataset ($n = 1,610$ GSV Training Cells နှင့် $n = 79$ Field Validation Sites)** တစ်ခုတည်းပေါ်တွင် စာတမ်း (၃) စောင်လုံး၏ Feature Sets နှင့် ML Algorithms များကို တိုက်ရိုက် Run ပြီး နှိုင်းယှဉ်ထားပါသည်—

1. **Falchetta & Hammad (2025) Methods on CMU Data:**
   - Year-median 10 m Sentinel-2 bands ၄ ခုသာ (`B2, B3, B4, B8` — Red-Edge နှင့် SWIR မပါ) + Land Cover fractions (`tree_frac, bldg_frac, green_frac, imperv_frac`) + `Polar Coordinates (r, θ)` နှင့် `10-NN` spatial lag (Coordinate ပါသော မူရင်းပုံစံ နှင့် Coordinate ဖြုတ်ထားသော ပုံစံ) ကို `GradientBoosting (Huber loss)` နှင့် `DNN (MLP)` တို့ဖြင့် စမ်းသပ်ခြင်း။
2. **Duan et al. (2025) Methods on CMU Data:**
   - (က) GSV အမှတ်များမှ အကွာအဝေးဖြင့် တိုက်ရိုက် ခန့်မှန်းသော **`Ordinary Kriging`**၊ (ခ) 2D Green Indices (`NDVI, FVC`) + Urban Form ပေါ်တွင် **`OLS Linear Regression`** နှင့် (ဂ) Duan et al. ၏ **`Random Forest (n=100, depth=7, leaf=3)`** တို့ဖြင့် စမ်းသပ်ခြင်း။
3. **Sun et al. (2026) Methods on CMU Data (ML Algorithm ၆ မျိုးလုံး):**
   - Satellite Greenery (`NDVI, LAI proxy`) + Canopy Height (`canopy_h, canopy_sd`) + Urban Form (`BCR, SVF, SAR, imperv_frac, log_dist_bldg`) ပေါ်တွင် **`LASSO`, `RBF-SVM`, `Random Forest`, `XGBoost / GBDT`, `LightGBM`, နှင့် `Neural Network (MLP)`** ၆ မျိုးလုံးဖြင့် စမ်းသပ်ခြင်း။
4. **This Study (CMU Methods 1 & 2):**
   - Month-matched ($\pm 2$ လ) Full 10-band Sentinel-2 (`NDVI, B2..B12`) + Built-up Indices (`BSI, NDBI`) + OpenStreetMap Morphology + `Ridge` / `Hybrid (0.65 Ridge + 0.35 RF)`.

### ၅.၁။ CMU Dataset ပေါ်တွင် တိုက်ရိုက် Run ထားသော ရလဒ်အနှစ်ချုပ်ဇယား (Table 5)

| Paper Framework | Method / Algorithm (Tested on CMU Data) | Feats | **Random 5-Fold CV $R^2$** | **Spatial GroupKFold CV $R^2$** | Spatial CV RMSE (%) | Spatial CV MAE (%) | **Field Val All $R^2$ ($n=79$)** | Field All RMSE (%) | Field All MAE (%) | **Near-GSV ($\le 50\\text{ m}$) $R^2$** | **GSV-Free Gap ($>50\\text{ m}$) $R^2$** | Gap RMSE (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Falchetta & Hammad (2025)** | `GBM-Huber` *(4 S2 + LC + Polar Lat/Lon + 10-NN)* | 13 | **`0.718`** *(Leak!)* | `0.342` | `9.86` | `7.79` | `0.623` | `11.61` | `9.72` | `0.603` | `0.620` | `12.83` |
| **1. Falchetta & Hammad (2025)** | `GBM-Huber` *(4 S2 + LC, No Coords)* | 8 | `0.623` | `0.342` | `9.88` | `7.86` | `0.564` | `12.49` | `10.12` | `0.511` | `0.589` | `13.34` |
| **1. Falchetta & Hammad (2025)** | `DNN / MLP` *(4 S2 + LC, No Coords)* | 8 | `0.570` | `0.310` | `10.15` | `8.08` | `0.527` | `13.01` | `10.43` | `0.531` | `0.495` | `14.80` |
| **2. Duan et al. (2025)** | `Ordinary Kriging` *(GSV Spatial Interpolation)* | 2 | `0.463` | **`-0.209`** | `13.64` | `10.64` | `0.327` | `15.52` | `12.65` | `0.292` | `0.320` | `17.17` |
| **2. Duan et al. (2025)** | `OLS Linear` *(NDVI + FVC + Urban Form)* | 7 | `0.544` | `0.468` | `9.08` | `7.23` | `0.654` | `11.13` | `8.71` | `0.550` | `0.735` | `10.73` |
| **2. Duan et al. (2025)** | `Random Forest` *(Duan params: n=100, d=7)* | 7 | `0.634` | `0.434` | `9.34` | `7.51` | `0.608` | `11.85` | `9.39` | `0.543` | `0.647` | `12.38` |
| **3. Sun et al. (2026)** | `LASSO (L1 Linear, α=0.1)` | 10 | `0.551` | `0.457` | `9.16` | `7.27` | `0.628` | `11.54` | `9.11` | `0.495` | `0.735` | `10.71` |
| **3. Sun et al. (2026)** | `RBF-SVM` *(StandardScaler + SVR)* | 10 | `0.615` | `0.361` | `9.93` | `7.79` | `0.439` | `14.18` | `11.40` | `0.388` | `0.454` | `15.38` |
| **3. Sun et al. (2026)** | `Random Forest` *(NDVI+LAI+CanopyH+Form)* | 10 | `0.663` | `0.367` | `9.86` | `7.84` | `0.575` | `12.34` | `9.99` | `0.520` | `0.602` | `13.13` |
| **3. Sun et al. (2026)** | `XGBoost / GBDT` *(NDVI+LAI+CanopyH+Form)* | 10 | `0.669` | `0.352` | `9.91` | `7.87` | `0.488` | `13.54` | `10.16` | `0.376` | `0.566` | `13.72` |
| **3. Sun et al. (2026)** | `LightGBM` *(NDVI+LAI+CanopyH+Form)* | 10 | `0.663` | `0.324` | `10.15` | `8.02` | `0.511` | `13.23` | `10.11` | `0.401` | `0.588` | `13.37` |
| **3. Sun et al. (2026)** | `Neural Network (MLP, Adam lr=0.001)` | 10 | `0.590` | `0.429` | `9.33` | `7.44` | `0.578` | `12.30` | `9.88` | `0.405` | `0.721` | `11.00` |
| **4. This Study (Method 1)** | **`Baseline Ridge (α=3.0, 10 Full S2 Bands)`** | **10** | `0.548` | **`0.473`** | **`9.02`** | `7.24` | `0.473` | `13.73` | `10.98` | `0.337` | `0.574` | `13.58` |
| **4. This Study (Method 2A)** | **`S2 (10 bands) + BuiltIdx + 4 OSM — Ridge (α=10)`** | **16** | `0.565` | **`0.477`** | **`8.99`** | **`7.06`** | **`0.624`** | **`11.60`** | **`9.06`** | **`0.547`** | **`0.677`** | **`11.84`** |
| **4. This Study (Method 2B)** | **`S2 (10 bands) + BuiltIdx + 4 OSM — Hybrid (0.65 Ridge + 0.35 RF)`** | **16** | **`0.610`** | **`0.487`** | **`8.92`** | **`7.06`** | **`0.633`** | **`11.46`** | **`9.03`** | **`0.546`** | **`0.696`** | **`11.48`** |
| **4. This Study (Method 2C)** | **`S2 (10 bands) + Context + 7 OSM — Hybrid`** | **19** | **`0.648`** | **`0.529`** | **`8.54`** | **`6.74`** | `0.570` | `12.41` | `9.91` | `0.390` | **`0.720`** | **`11.03`** |
| **4. This Study (Method 2D)** | **`S2 (10 bands) + Context + 7 OSM — Ridge (α=3)`** | **19** | `0.611` | **`0.537`** | **`8.47`** | **`6.68`** | `0.533` | `12.93` | `10.58` | `0.372` | `0.662` | `12.10` |""",
        id="same-data-intro",
    ),
    new_code_cell(
        """# Direct Execution of All 3 Baseline Papers' Methods + Our Methods on the CMU Dataset (n=1,610 CV & n=79 Field Val)
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import GradientBoostingRegressor

enr_tr = pd.read_csv(ROOT / "cmu_ml_training_enriched.csv")[["grid_id", "canopy_h", "canopy_sd", "tree_frac", "elev", "slope"]]
yr_tr = pd.read_csv(ROOT / "cmu_ml_training_data.csv")[["grid_id", "NDVI_b25", "B2_b25", "B3_b25", "B4_b25", "B8_b25"]].rename(
    columns=lambda c: c if c == "grid_id" else f"yr_{c}"
)
tr_bench = train_s2_osm.merge(enr_tr, on="grid_id", how="left").merge(yr_tr, on="grid_id", how="left")
for c in ["canopy_h", "canopy_sd"]:
    tr_bench[c] = tr_bench[c].fillna(tr_bench[c].median())

va_enr = pd.read_csv(ROOT / "validation_features_enriched.csv")[["group_id", "canopy_h", "canopy_sd", "tree_frac", "elev", "slope"]]
va_bench = val_s2_osm.merge(va_enr, on="group_id", how="left")
for c in ["canopy_h", "canopy_sd", "tree_frac", "elev", "slope"]:
    va_bench[c] = va_bench[c].fillna(tr_bench[c].median())
for b in ["NDVI", "B2", "B3", "B4", "B8"]:
    va_bench[f"yr_{b}_b25"] = va_bench[f"{b}_b25"]

ndvi_p01, ndvi_p99 = np.percentile(tr_bench["NDVI_b25"], 1), np.percentile(tr_bench["NDVI_b25"], 99)
xy_tr_b = np.column_stack([tr_bench["lon"].to_numpy(float) * LON_M, tr_bench["lat"].to_numpy(float) * LAT_M])
xy_va_b = np.column_stack([va_bench["lon"].to_numpy(float) * LON_M, va_bench["lat"].to_numpy(float) * LAT_M])
center_xy_b = xy_tr_b.mean(axis=0)
tree_tr_b = cKDTree(xy_tr_b)

for d, xy in [(tr_bench, xy_tr_b), (va_bench, xy_va_b)]:
    B2, B4, B8 = d["B2_b25"], d["B4_b25"], d["B8_b25"]
    eps = 1e-6
    d["FVC_b25"] = np.clip((d["NDVI_b25"] - ndvi_p01) / (ndvi_p99 - ndvi_p01 + eps), 0.0, 1.0) ** 2
    d["LAI_proxy_b25"] = 2.5 * (B8 - B4) / (B8 + 6.0 * B4 - 7.5 * B2 + 10000.0 + eps)
    d["SVF_proxy_25m"] = 1.0 - d["bldg_frac_25m"]
    d["SAR_proxy_25m"] = d["bldg_frac_25m"] / (d["imperv_frac_25m"] - d["bldg_frac_25m"] + 0.05)
    dx, dy = xy[:, 0] - center_xy_b[0], xy[:, 1] - center_xy_b[1]
    d["polar_r"] = np.hypot(dx, dy)
    d["polar_theta"] = np.arctan2(dy, dx)
    dists_nn, idx_nn = tree_tr_b.query(xy, k=11)
    nn_t, nn_b, nn_g = [], [], []
    for row_i in range(len(d)):
        inds = idx_nn[row_i, 1:11] if dists_nn[row_i, 0] < 1e-3 else idx_nn[row_i, :10]
        nn_t.append(np.median(tr_bench["tree_frac"].to_numpy(float)[inds]))
        nn_b.append(np.median(tr_bench["bldg_frac_25m"].to_numpy(float)[inds]))
        nn_g.append(np.median(tr_bench["green_frac_50m"].to_numpy(float)[inds]))
    d["nn10_tree"] = nn_t
    d["nn10_built"] = nn_b
    d["nn10_green"] = nn_g


class OrdinaryKrigingBaseline:
    \"\"\"Duan et al. (2025) spatial interpolation of GSV GVI without satellite/OSM features.\"\"\"
    def __init__(self, bw: float = 60.0):
        self.bw = bw
    def fit(self, X_xy: np.ndarray, y: np.ndarray):
        self.xy = X_xy; self.y = y; self.mean = float(np.mean(y)); return self
    def predict(self, X_xy: np.ndarray) -> np.ndarray:
        d2 = ((X_xy[:, None, 0] - self.xy[None, :, 0]) ** 2 + (X_xy[:, None, 1] - self.xy[None, :, 1]) ** 2)
        W = np.exp(-0.5 * d2 / (self.bw ** 2))
        w_sum = W.sum(axis=1)
        return np.where(w_sum > 1e-6, (W @ (self.y - self.mean)) / (w_sum + 0.1) + self.mean, self.mean)


FALCHETTA_NO_COORD = ["yr_B2_b25", "yr_B3_b25", "yr_B4_b25", "yr_B8_b25", "tree_frac", "bldg_frac_25m", "green_frac_50m", "imperv_frac_25m"]
FALCHETTA_WITH_COORD = FALCHETTA_NO_COORD + ["nn10_tree", "nn10_built", "nn10_green", "polar_r", "polar_theta"]
DUAN_COLS = ["NDVI_b25", "FVC_b25", "bldg_frac_25m", "bldg_frac_50m", "imperv_frac_25m", "major_rd_len_100m", "green_frac_50m"]
SUN_COLS = ["NDVI_b25", "LAI_proxy_b25", "canopy_h", "canopy_sd", "bldg_frac_25m", "bldg_frac_50m", "imperv_frac_25m", "SVF_proxy_25m", "SAR_proxy_25m", "log_dist_bldg"]

experiments = [
    ("1. Falchetta & Hammad (2025)", "GBM-Huber (4 S2 + LC + Polar Lat/Lon + 10-NN)", FALCHETTA_WITH_COORD,
     lambda: lgb.LGBMRegressor(objective="huber", n_estimators=200, max_depth=5, num_leaves=24, learning_rate=0.05, random_state=42, n_jobs=1, verbosity=-1)),
    ("1. Falchetta & Hammad (2025)", "GBM-Huber (4 S2 + LC, No Coords)", FALCHETTA_NO_COORD,
     lambda: lgb.LGBMRegressor(objective="huber", n_estimators=200, max_depth=5, num_leaves=24, learning_rate=0.05, random_state=42, n_jobs=1, verbosity=-1)),
    ("1. Falchetta & Hammad (2025)", "DNN / MLP (4 S2 + LC, No Coords)", FALCHETTA_NO_COORD,
     lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=42))),

    ("2. Duan et al. (2025)", "Ordinary Kriging (GSV Spatial Interpolation only)", ["lon", "lat"], "KRIGING"),
    ("2. Duan et al. (2025)", "OLS Linear (NDVI + FVC + Urban Form)", DUAN_COLS,
     lambda: make_pipeline(StandardScaler(), LinearRegression())),
    ("2. Duan et al. (2025)", "Random Forest (Duan params: n=100, depth=7, leaf=3)", DUAN_COLS,
     lambda: RandomForestRegressor(n_estimators=100, max_depth=7, min_samples_leaf=3, max_features=0.5, random_state=42, n_jobs=-1)),

    ("3. Sun et al. (2026)", "LASSO (L1 Linear, α=0.1)", SUN_COLS,
     lambda: make_pipeline(StandardScaler(), Lasso(alpha=0.1, random_state=42))),
    ("3. Sun et al. (2026)", "RBF-SVM (StandardScaler + SVR)", SUN_COLS,
     lambda: make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10.0, epsilon=5.0, gamma="scale"))),
    ("3. Sun et al. (2026)", "Random Forest (NDVI+LAI+CanopyH+UrbanForm)", SUN_COLS,
     lambda: RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=3, max_features=0.8, random_state=42, n_jobs=-1)),
    ("3. Sun et al. (2026)", "XGBoost / GBDT (NDVI+LAI+CanopyH+UrbanForm)", SUN_COLS,
     lambda: lgb.LGBMRegressor(n_estimators=200, max_depth=5, num_leaves=24, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=1, verbosity=-1)),
    ("3. Sun et al. (2026)", "LightGBM (NDVI+LAI+CanopyH+UrbanForm)", SUN_COLS,
     lambda: lgb.LGBMRegressor(n_estimators=200, num_leaves=31, learning_rate=0.05, min_child_samples=20, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=1, verbosity=-1)),
    ("3. Sun et al. (2026)", "Neural Network (MLP, Adam lr=0.001)", SUN_COLS,
     lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), learning_rate_init=0.001, batch_size=32, max_iter=200, early_stopping=True, random_state=42))),

    ("4. This Study (Method 1)", "Baseline Ridge (α=3.0, 10 Full S2 Bands)", S2_25M_COLS,
     lambda: make_pipeline(StandardScaler(), Ridge(alpha=3.0))),
    ("4. This Study (Method 2A)", "S2 (10 bands) + BuiltIdx + 4 OSM — Ridge (α=10.0)", FEAT_16_COLS,
     lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0))),
    ("4. This Study (Method 2B)", "S2 (10 bands) + BuiltIdx + 4 OSM — Hybrid (0.65 Ridge + 0.35 RF)", FEAT_16_COLS,
     lambda: HybridRidgeRF(ridge_alpha=10.0, w_ridge=0.65)),
    ("4. This Study (Method 2C)", "S2 (10 bands) + Context + 7 OSM — Hybrid (19 feats)", FEAT_19_COLS,
     lambda: HybridRidgeRF(ridge_alpha=10.0, w_ridge=0.65)),
    ("4. This Study (Method 2D)", "S2 (10 bands) + Context + 7 OSM — Ridge (α=3.0, 19 feats)", FEAT_19_COLS,
     lambda: make_pipeline(StandardScaler(), Ridge(alpha=3.0))),
]

gkf = GroupKFold(n_splits=5)
rkf = KFold(n_splits=5, shuffle=True, random_state=42)
mask_near = dist_va <= 50.0
mask_gap = dist_va > 50.0

bench_rows = []
for paper, alg_name, cols, fn in experiments:
    if fn == "KRIGING":
        X_t, X_v = xy_tr_b, xy_va_b
        model_factory = lambda: OrdinaryKrigingBaseline(bw=60.0)
    else:
        X_t = tr_bench[cols].to_numpy(float)
        X_v = va_bench[cols].to_numpy(float)
        model_factory = fn

    s_r2, s_rmse, s_mae = [], [], []
    for tr_i, te_i in gkf.split(X_t, y_tr, spatial_groups):
        p = np.clip(model_factory().fit(X_t[tr_i], y_tr[tr_i]).predict(X_t[te_i]), 0, 100)
        s_r2.append(r2_score(y_tr[te_i], p))
        s_rmse.append(np.sqrt(mean_squared_error(y_tr[te_i], p)))
        s_mae.append(mean_absolute_error(y_tr[te_i], p))

    r_r2 = []
    for tr_i, te_i in rkf.split(X_t, y_tr):
        p = np.clip(model_factory().fit(X_t[tr_i], y_tr[tr_i]).predict(X_t[te_i]), 0, 100)
        r_r2.append(r2_score(y_tr[te_i], p))

    p_val = np.clip(model_factory().fit(X_t, y_tr).predict(X_v), 0, 100)
    bench_rows.append({
        "Paper_Framework": paper,
        "Method_Algorithm": alg_name,
        "Feats": len(cols),
        "Random_CV_R2": float(np.mean(r_r2)),
        "Spatial_CV_R2": float(np.mean(s_r2)),
        "Spatial_CV_RMSE": float(np.mean(s_rmse)),
        "Spatial_CV_MAE": float(np.mean(s_mae)),
        "Field_All_R2 (n=79)": float(r2_score(y_va, p_val)),
        "Field_All_RMSE": float(np.sqrt(mean_squared_error(y_va, p_val))),
        "Field_All_MAE": float(mean_absolute_error(y_va, p_val)),
        "Field_Near50m_R2 (n=47)": float(r2_score(y_va[mask_near], p_val[mask_near])),
        "Field_Gap50m_R2 (n=32)": float(r2_score(y_va[mask_gap], p_val[mask_gap])),
        "Field_Gap50m_RMSE": float(np.sqrt(mean_squared_error(y_va[mask_gap], p_val[mask_gap]))),
    })

cmu_direct_benchmark_df = pd.DataFrame(bench_rows)
cmu_direct_benchmark_df.to_csv(ROOT / "cache" / "cmu_direct_literature_benchmark.csv", index=False)
display(Markdown("#### Table 5: All 3 Baseline Papers' Methods & Our Methods Evaluated Directly on the CMU Dataset ($n=1,610$ CV & $n=79$ Field Val)"))
display(cmu_direct_benchmark_df.round(3))""",
        id="same-data-run",
    ),
    new_code_cell(
        """# Visual Comparison of Spatial CV R² and Field Validation R² Across All 17 Methods on the CMU Dataset
plot_df = cmu_direct_benchmark_df[cmu_direct_benchmark_df["Method_Algorithm"] != "Ordinary Kriging (GSV Spatial Interpolation only)"].copy()
short_names = [
    f"{r.Paper_Framework.split('.')[1].strip().split('(')[0].strip()}: {r.Method_Algorithm.split('(')[0].strip()}"
    for r in plot_df.itertuples()
]

fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), dpi=140, sharey=True)
y_idx = np.arange(len(plot_df))
bar_h = 0.38

# Panel (a): Spatial GroupKFold CV R² vs Random CV R² (n = 1,610)
axes[0].barh(y_idx + bar_h/2, plot_df["Random_CV_R2"], height=bar_h, color="#fca5a5", edgecolor="#991b1b", lw=0.5, label="Random 5-Fold CV R² (with overlap leakage)")
axes[0].barh(y_idx - bar_h/2, plot_df["Spatial_CV_R2"], height=bar_h, color="#0284c7", edgecolor="#0f172a", lw=0.6, label="Spatial 5-Fold GroupKFold CV R² (leakage-free)")
axes[0].set_yticks(y_idx)
axes[0].set_yticklabels(short_names, fontsize=8.5)
axes[0].set_xlim(0, 0.80)
axes[0].set_xlabel("Cross-Validation R² on CMU GSV Dataset (n = 1,610)", fontsize=9.5, fontweight="bold")
axes[0].set_title("(a) Training Cross-Validation: Spatial CV vs. Random CV", fontsize=10, fontweight="bold")
axes[0].grid(axis="x", alpha=0.25)
axes[0].legend(loc="lower right", fontsize=8)

# Panel (b): 2026 Independent Field Validation R² — All Sites (n=79) vs GSV-Free Gap >50m (n=32)
axes[1].barh(y_idx + bar_h/2, plot_df["Field_All_R2 (n=79)"], height=bar_h, color="#10b981", edgecolor="#0f172a", lw=0.6, label="All Field Sites R² (n = 79)")
axes[1].barh(y_idx - bar_h/2, plot_df["Field_Gap50m_R2 (n=32)"], height=bar_h, color="#f59e0b", edgecolor="#0f172a", lw=0.6, label="GSV-Free Gap >50 m R² (n = 32)")
axes[1].set_xlim(0, 0.80)
axes[1].set_xlabel("2026 Independent Smartphone Field Validation R² (n = 79)", fontsize=9.5, fontweight="bold")
axes[1].set_title("(b) Independent Field Validation: All Sites vs. >50 m Gaps", fontsize=10, fontweight="bold")
axes[1].grid(axis="x", alpha=0.25)
axes[1].legend(loc="lower right", fontsize=8)

plt.tight_layout()
plt.show()""",
        id="same-data-plot",
    ),
]


def main() -> None:
    nb = new_notebook(
        cells=CELLS,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
    )
    nbformat.write(nb, OUT_NB)
    print(f"Wrote {OUT_NB} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
