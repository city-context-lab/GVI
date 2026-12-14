#!/usr/bin/env python3
"""Align cmu_gvi_step_by_step_tutorial.ipynb with the 2026-11-16 freeze paper.

Replaces Step 7 (Huber / Duan / Sun 17-model sandbag) with the paper analogue,
adds ablation / feature-importance / locked field+campus-map steps.
"""
from __future__ import annotations

import json
from pathlib import Path

NB = Path("/Users/ttw/development/GVI/cmu_gvi_step_by_step_tutorial.ipynb")


def split_src(text: str) -> list[str]:
    if not text.endswith("\n"):
        text += "\n"
    return text.splitlines(keepends=True)


def md(cell_id: str, source: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": split_src(source),
    }


def code(cell_id: str, source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": split_src(source),
    }


HEADER = r"""# CMU Green View Index (GVI) — Step-by-Step Model Development & Testing
## တစ်ဆင့်ချင်း နားလည်လွယ်အောင် ရေးသားထားသော သင်ခန်းစာနှင့် စမ်းသပ်ချက် Notebook (`1 Cell = 1 Concept`)

ဒီ Notebook ကို အဆင့် (၁၀) ဆင့်ဖြင့် တစ်ဆင့်ချင်း Run ရင်း၊ စစ်ဆေးမေးမြန်းရင်း တည်ဆောက်သွားပါမည်—

- **[x] Step 1:** Data ဖတ်ယူခြင်းနှင့် စစ်ဆေးခြင်း (Understanding the Raw Training & Field Validation Data)
- **[x] Step 2:** ဘာကြောင့် Spatial GroupKFold (12 KMeans Clusters) သုံးရသလဲ? (Random Split vs. Spatial Split Leakage စစ်ဆေးခြင်း)
- **[x] Step 3:** ပထမနည်းလမ်း — Sentinel-2 သီးသန့်ဖြင့် Train လုပ်ခြင်း (Method 1: Spectral-Only Models)
- **[x] Step 4:** ဒုတိယနည်းလမ်းအတွက် Feature အသစ်များ တွက်ထုတ်ခြင်း (Built-up Indices & OpenStreetMap Morphology)
- **[x] Step 5:** ဒုတိယနည်းလမ်း — Sentinel-2 + OSM & Hybrid Ensemble ဖြင့် Train လုပ်ခြင်း (Method 2)
- **[x] Step 6:** Method 1 နှင့် Method 2 တိုက်ရိုက် နှိုင်းယှဉ်ချက် (Head-to-Head Evaluation)
- **[x] Step 7:** စာမူထဲက Falchetta open analogue (4-band + LC LightGBM, coords မပါ)
- **[x] Step 8:** Feature ablations (SWIR / OSM blocks — Ridge, Hybrid မဟုတ်)
- **[x] Step 9:** Feature importance (M2 Ridge coefficients + RF permutation)
- **[x] Step 10:** စာမူ lock — field table (saved CSV), campus GVI maps, သုံးခု S2 windows

**စာမူ lock (2026-11-16):** champion က **16-feat Hybrid** `0.65 Ridge(α=10) + 0.35 RF` (`n_jobs=1`)။ Field ဇယား `R² = 0.633 / 0.546 / 0.696` က `validation_vs_model_s2_osm.csv` ရဲ့ `predicted_gvi` (fresh RF fit မဟုတ်)။ Falchetta analogue က 4-band + land-cover LightGBM ဖြစ်ပြီး **original multi-city \(R^2=0.684\) ကို benchmark မလုပ်**။ 19-feat Hybrid က product မဟုတ်။ GSV / SegFormer / GEE / live OSM ပြန်မဒေါင်းပါ။ Step 7–10 က locked CSV တွေကို တိုက်ရိုက် ဖတ်သောကြောင့် Step 4 OSM raster ကို ကျော်ပြီး Run နိုင်သည်။"""

S5_3 = r"""### Step 5.3 — Extended 19-Feature Context Set (`S2 + 35m/50m Context + 7 OSM`) စမ်းသပ်ခြင်း

25 m Sentinel-2 band ၁၀ ခုထဲသို့ ပတ်ဝန်းကျင် 35 m / 50 m built-up context (`s2_built_mean_35m, s2_built_mean_50m`) နှင့် OSM Features ၇ ခု (`OSM7_COLS`) စုစုပေါင်း **Feature ၁၉ ခု** ထည့်သွင်းလိုက်သောအခါ Spatial CV / Gap field က 16-feat ထက် မြင့်နိုင်သည်။

> **စာမူ lock:** ဒီ 19-feat Hybrid ကို **product / champion အဖြစ် မသုံးပါ**။ Near-GSV field က ပိုဆိုးတတ်ပြီး feature set ကို field survey ပေါ်မှာ မရွေးထားပါ။ Overleaf freeze က **16-feat Hybrid** သာ ဖြစ်သည်။ အောက်ပါ Cell က နှိုင်းယှဉ်ကြည့်ရန်သာ။"""

S7_1_MD = r"""---
## Step 7: စာမူထဲက Falchetta open analogue (`tab:triangulated_benchmark`)

စာမူ Discussion 5.2 တွင် Falchetta & Hammad (2025) ၏ **original 104-variable global model** ကို ပြန်မရိုက်ပါ။ Original multi-city \(R^2=0.684\) ကို ကျွန်တော်တို့ field MAE/MAPE နှင့် **တိုက်ရိုက် မယှဉ်**။

ယင်းအစား CMU train \(n=1{,}610\) နှင့် field \(n=79\) **တစ်ခုတည်း** ပေါ်တွင် open-data **method-class analogue** ကို ထားသည်—

- Predictors: Sentinel-2 **B2, B3, B4, B8** + land-cover fractions (`tree_frac`, `bldg_frac_25m`, `green_frac_50m`, `imperv_frac_25m`)
- **မပါ:** ERA5, GDP, Dynamic World, **latitude / longitude** (spatial identity ပြန်မဝင်အောင်)
- Learners စမ်းပြီးသား: Ridge, LightGBM, MLP — စာမူဇယားက **အကောင်းဆုံး analogue = month-matched LightGBM**
- တူညီသော Spatial GroupKFold (12 KMeans → 5 folds)

အောက်ပါ Cell သည် locked CSV များမှ analogue ကို ပြန် fit သည်။ Hybrid **field** ကော်လံအတွက် စာမူသည် saved `predicted_gvi` ကို သုံးသည် (RF third-decimal drift မလိုချင်လို့)။

Duan / Sun / Huber+polar ၁၇-မော်ဒယ် စမ်းသပ်ချက်ဟောင်းသည် ဒီစာမူတွင် **မပါ**။ ယင်းကို `cmu_gvi_model_training_comparison.ipynb` တွင်သာ ကြည့်ပါ။"""

S7_1_CODE = r'''from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from IPython.display import display, Markdown
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

if "DATA_DIR" not in globals():
    if Path("colab_data").exists():
        DATA_DIR = Path("colab_data").resolve()
    elif Path("/Users/ttw/development/GVI/colab_data").exists():
        DATA_DIR = Path("/Users/ttw/development/GVI/colab_data")
    else:
        DATA_DIR = Path.cwd()

S2_10 = [
    "NDVI_b25", "B2_b25", "B3_b25", "B4_b25", "B5_b25",
    "B6_b25", "B7_b25", "B8_b25", "B11_b25", "B12_b25",
]
FEAT_16 = S2_10 + ["NDBI_b25", "BSI_b25", "bldg_frac_25m", "imperv_frac_25m", "imperv_frac_50m", "log_dist_bldg"]
FAL_MM_LC = ["B2_b25", "B3_b25", "B4_b25", "B8_b25", "tree_frac", "bldg_frac_25m", "green_frac_50m", "imperv_frac_25m"]
PAPER_SPATIAL = {"M1 Ridge": 0.473, "Analogue LGBM": 0.330, "M2-C Hybrid": 0.487}
PAPER_FIELD = {"M1 Ridge": (0.473, 0.574), "Analogue LGBM": (0.578, 0.662), "M2-C Hybrid": (0.633, 0.696)}


def add_built(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    eps = 1e-6
    out["NDBI_b25"] = (out["B11_b25"] - out["B8_b25"]) / (out["B11_b25"] + out["B8_b25"] + eps)
    out["BSI_b25"] = (
        (out["B11_b25"] + out["B4_b25"]) - (out["B8_b25"] + out["B2_b25"])
    ) / ((out["B11_b25"] + out["B4_b25"]) + (out["B8_b25"] + out["B2_b25"]) + eps)
    return out


class HybridRidgeRF:
    def __init__(self, ridge_alpha: float = 10.0, w_ridge: float = 0.65):
        self.w_ridge = w_ridge
        self.ridge = make_pipeline(StandardScaler(), Ridge(alpha=ridge_alpha))
        self.rf = RandomForestRegressor(
            n_estimators=400, max_depth=8, min_samples_leaf=5,
            max_features=0.5, random_state=42, n_jobs=1,
        )

    def fit(self, X, y):
        self.ridge.fit(X, y)
        self.rf.fit(X, y)
        return self

    def predict(self, X):
        return self.w_ridge * np.clip(self.ridge.predict(X), 0, 100) + (
            1.0 - self.w_ridge
        ) * np.clip(self.rf.predict(X), 0, 100)


def load_paper_tables():
    tr = pd.read_csv(DATA_DIR / "cmu_ml_training_month_matched.csv").dropna().reset_index(drop=True)
    osm = pd.read_csv(DATA_DIR / "cmu_ml_training_s2_osm.csv")[
        ["grid_id", "bldg_frac_25m", "imperv_frac_25m", "imperv_frac_50m", "green_frac_50m", "log_dist_bldg"]
    ]
    yr = pd.read_csv(DATA_DIR / "cmu_ml_training_data.csv")[
        ["grid_id", "B2_b25", "B3_b25", "B4_b25", "B8_b25"]
    ].rename(columns=lambda c: c if c == "grid_id" else f"yr_{c}")
    enr = pd.read_csv(DATA_DIR / "cmu_ml_training_enriched.csv")[["grid_id", "tree_frac"]]
    tr = add_built(tr.merge(osm, on="grid_id", how="left").merge(yr, on="grid_id", how="left").merge(enr, on="grid_id", how="left"))

    val_meta = pd.read_csv(DATA_DIR / "validation_vs_model_month_matched.csv").dropna(
        subset=["lat", "lon", "gvi_value", "nearest_gsv_dist_m"]
    )
    val_s2 = pd.read_csv(DATA_DIR / "validation_sentinel_month_matched.csv")
    val_osm = pd.read_csv(DATA_DIR / "validation_vs_model_s2_osm.csv")[
        ["group_id", "bldg_frac_25m", "imperv_frac_25m", "imperv_frac_50m", "log_dist_bldg", "predicted_gvi"]
    ]
    va_enr = pd.read_csv(DATA_DIR / "validation_features_enriched.csv")[["group_id", "tree_frac"]]
    va = add_built(
        val_meta[["group_id", "lat", "lon", "gvi_value", "nearest_gsv_dist_m"]].merge(val_s2, on="group_id", how="inner")
        .merge(val_osm, on="group_id", how="left").merge(va_enr, on="group_id", how="left")
    )
    for b in ["B2", "B3", "B4", "B8"]:
        va[f"yr_{b}_b25"] = va[f"{b}_b25"]

    tr["spatial_cluster"] = KMeans(n_clusters=12, random_state=42, n_init=10).fit_predict(tr[["lat", "lon"]].to_numpy(float))
    xy_tr = np.column_stack([tr["lon"] * 111320.0 * np.cos(np.radians(18.80)), tr["lat"] * 110680.0])
    xy_va = np.column_stack([va["lon"] * 111320.0 * np.cos(np.radians(18.80)), va["lat"] * 110680.0])
    va["green_frac_50m"] = tr["green_frac_50m"].to_numpy(float)[cKDTree(xy_tr).query(xy_va, k=1)[1]]
    med = float(tr["tree_frac"].median())
    tr["tree_frac"] = tr["tree_frac"].fillna(med)
    va["tree_frac"] = va["tree_frac"].fillna(med)
    return tr, va


def eval_locked(tr, va, cols, make):
    Xt, Xv = tr[cols].to_numpy(float), va[cols].to_numpy(float)
    y_tr, y_va = tr["gvi_value"].to_numpy(float), va["gvi_value"].to_numpy(float)
    groups = tr["spatial_cluster"].to_numpy(int)
    dist = va["nearest_gsv_dist_m"].to_numpy(float)
    near, gap = dist <= 50.0, dist > 50.0
    s_r2, s_rmse, s_mae = [], [], []
    for tr_i, te_i in GroupKFold(n_splits=5).split(Xt, y_tr, groups):
        p = np.clip(make().fit(Xt[tr_i], y_tr[tr_i]).predict(Xt[te_i]), 0, 100)
        s_r2.append(r2_score(y_tr[te_i], p))
        s_rmse.append(np.sqrt(mean_squared_error(y_tr[te_i], p)))
        s_mae.append(mean_absolute_error(y_tr[te_i], p))
    p_va = np.clip(make().fit(Xt, y_tr).predict(Xv), 0, 100)
    return {
        "Spatial_CV_R2": float(np.mean(s_r2)),
        "Spatial_CV_RMSE": float(np.mean(s_rmse)),
        "Spatial_CV_MAE": float(np.mean(s_mae)),
        "Field_All_R2": float(r2_score(y_va, p_va)),
        "Field_Near_R2": float(r2_score(y_va[near], p_va[near])),
        "Field_Gap_R2": float(r2_score(y_va[gap], p_va[gap])),
        "_pred_va": p_va,
    }


tr_lock, va_lock = load_paper_tables()
print(f"Locked tables  train n={len(tr_lock):,}  field n={len(va_lock):,}  DATA_DIR={DATA_DIR}")
'''

S7_2_MD = r"""### Step 7.2 — Same-dataset analogue vs M1 Ridge vs M2-C Hybrid (စာမူ Table)

စာမူဇယားတွင် Hybrid **field** ကော်လံသည် saved CSV ဖြစ်သည်။ Spatial CV က ပြန် fit သောကိန်း (Hybrid \(R^2 \approx 0.487\)) နှင့် ကိုက်သည်။ \(n=79\) ကြောင့် field \(\Delta R^2\) ကို significance test အဖြစ် မဖတ် — bootstrap 95% CI က 0 ကို ခြုံသည်။"""

S7_2_CODE = r'''lgb_fn = lambda: lgb.LGBMRegressor(
    n_estimators=300, max_depth=6, num_leaves=31, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=1, verbosity=-1,
)
ridge_m1 = lambda: make_pipeline(StandardScaler(), Ridge(alpha=3.0))

print("Fitting analogue LightGBM (month-matched 4-band + LC)…")
rec_fal = eval_locked(tr_lock, va_lock, FAL_MM_LC, lgb_fn)
print("Fitting M1 Ridge (10-band)…")
rec_m1 = eval_locked(tr_lock, va_lock, S2_10, ridge_m1)
print("Fitting M2-C Hybrid (16-feat, n_jobs=1) for Spatial CV…")
rec_hyb = eval_locked(tr_lock, va_lock, FEAT_16, HybridRidgeRF)

y_va = va_lock["gvi_value"].to_numpy(float)
p_saved = va_lock["predicted_gvi"].to_numpy(float)
dist = va_lock["nearest_gsv_dist_m"].to_numpy(float)
near, gap = dist <= 50.0, dist > 50.0

paper_tbl = pd.DataFrame([
    {
        "Model": "Falchetta analogue (4-band + LC LightGBM)",
        "Spatial_CV_R2": rec_fal["Spatial_CV_R2"],
        "Field_All_R2": rec_fal["Field_All_R2"],
        "Gap_R2": rec_fal["Field_Gap_R2"],
        "Paper_Spatial": 0.330, "Paper_Field": 0.578, "Paper_Gap": 0.662,
    },
    {
        "Model": "M1: Ridge (10-band S2)",
        "Spatial_CV_R2": rec_m1["Spatial_CV_R2"],
        "Field_All_R2": rec_m1["Field_All_R2"],
        "Gap_R2": rec_m1["Field_Gap_R2"],
        "Paper_Spatial": 0.473, "Paper_Field": 0.473, "Paper_Gap": 0.574,
    },
    {
        "Model": "M2-C: Hybrid (16 S2+OSM)  [field = saved CSV]",
        "Spatial_CV_R2": rec_hyb["Spatial_CV_R2"],
        "Field_All_R2": float(r2_score(y_va, p_saved)),
        "Gap_R2": float(r2_score(y_va[gap], p_saved[gap])),
        "Paper_Spatial": 0.487, "Paper_Field": 0.633, "Paper_Gap": 0.696,
    },
])
display(Markdown("#### `tab:triangulated_benchmark` — re-run vs paper rounding"))
display(paper_tbl.round(3))
print(
    "Fresh Hybrid field R² (not used in the paper table): "
    f"all={rec_hyb['Field_All_R2']:.3f}  near={rec_hyb['Field_Near_R2']:.3f}  gap={rec_hyb['Field_Gap_R2']:.3f}"
)


def bootstrap_r2_diff(y, p_a, p_b, rng, n_boot=2000):
    diffs = np.empty(n_boot)
    n = len(y)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = r2_score(y[idx], p_a[idx]) - r2_score(y[idx], p_b[idx])
    return float(diffs.mean()), *np.percentile(diffs, [2.5, 97.5])

mean_d, lo, hi = bootstrap_r2_diff(y_va, p_saved, rec_fal["_pred_va"], np.random.default_rng(42))
mean_g, lo_g, hi_g = bootstrap_r2_diff(y_va[gap], p_saved[gap], rec_fal["_pred_va"][gap], np.random.default_rng(42))
print(f"Hybrid(saved) − analogue, field ΔR² = {mean_d:+.3f}  (95% boot CI {lo:+.3f} to {hi:+.3f})")
print(f"Hybrid(saved) − analogue, gap   ΔR² = {mean_g:+.3f}  (95% boot CI {lo_g:+.3f} to {hi_g:+.3f})")
print("n=79 is underpowered: CI includes 0. Do not treat Gap 0.696 as a significance test.")
print("Original Falchetta multi-city R²=0.684 is context only — not a benchmark.")
'''

S7_3_MD = r"""### Step 7.3 — Analogue ဇယားကို ဘယ်လို ဖတ်ရမလဲ

- Spatial CV တွင် analogue ~\(0.33\)၊ random K-fold က ~\(0.63\) အထိ ခုန်တတ်သည် → road-network leakage နှင့် ကိုက်သည်။
- M1 10-band Ridge က OSM မပါဘဲ Spatial CV \(0.473\) ရပြီးသား (SWIR ကြောင့် — Step 8)။
- M2-C က Spatial CV နည်းနည်းသာ တက် (`0.487`)၊ field point estimate က analogue `0.578` → `0.633`။
- **မလုပ်ရ:** original Falchetta \(R^2=0.684\) / MAPE 31% ကို ကျွန်တော်တို့ field နှင့် တန်းစီခြင်း။ Huber GBM + polar lat/lon analogue က sandbag ဖြစ်ပြီး စာမူမှ ဖြုတ်ထားသည်။"""

S8_1_MD = r"""---
## Step 8: Feature ablations (`subsec:ablation`)

စာမူ ablation သည် **Ridge** ဖြင့် feature group တွေကို ဖြုတ်ကြည့်ခြင်း ဖြစ်သည် (Hybrid ကို ပြန်မချိန်)။ 16-feat matrix ကို field survey ပေါ်မှာ မချုံ့ပါ။

စာမူက ပြောသည့် အချက်များ—
- SWIR (B11, B12) ဖြုတ် → Spatial \(0.473 \to 0.423\), field \(0.473 \to 0.336\)
- 4-band visible–NIR Spatial ~\(0.36\)–\(0.39\)
- Forward 5-band Spatial \(0.485\) — **product မဟုတ်** (same-fold selection)
- OSM-only Spatial \(0.15\)
- `imperv_frac` ဖြုတ် → field \(0.624 \to 0.595\), gap \(0.677 \to 0.628\)
- `bldg_frac` ဖြုတ် → နီးပါး မပြောင်း (collinear)"""

S8_1_CODE = r'''SWIR = ["B11_b25", "B12_b25"]
REDGE = ["B5_b25", "B6_b25", "B7_b25"]
BUILT = ["NDBI_b25", "BSI_b25"]
OSM4 = ["bldg_frac_25m", "imperv_frac_25m", "imperv_frac_50m", "log_dist_bldg"]
S2_5 = ["NDVI_b25", "B12_b25", "B11_b25", "B7_b25", "B5_b25"]
FAL_YR = ["yr_B2_b25", "yr_B3_b25", "yr_B4_b25", "yr_B8_b25"]
FAL_MM = ["B2_b25", "B3_b25", "B4_b25", "B8_b25"]

ridge3 = lambda: make_pipeline(StandardScaler(), Ridge(alpha=3.0))
ridge10 = lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0))

ablation_specs = [
    ("A", "4-band year-median (B2,B3,B4,B8)", FAL_YR, ridge3, "spatial ~0.36"),
    ("A", "4-band month-matched", FAL_MM, ridge3, "spatial ~0.39"),
    ("A", "10-band minus SWIR (no B11,B12)", [c for c in S2_10 if c not in SWIR], ridge3, "0.473 → 0.423"),
    ("A", "10-band minus red-edge", [c for c in S2_10 if c not in REDGE], ridge3, None),
    ("A", "Forward 5-band (NOT the product)", S2_5, ridge3, "spatial 0.485; not nested"),
    ("A", "M1: 10-band month-matched S2", S2_10, ridge3, "paper 0.473 / 0.473"),
    ("B", "OSM 4 only (no satellite)", OSM4, ridge10, "spatial 0.15"),
    ("B", "S2 + BuiltIdx (NDBI,BSI)", S2_10 + BUILT, ridge10, None),
    ("B", "S2 + 4 OSM (no BuiltIdx)", S2_10 + OSM4, ridge10, None),
    ("B", "Full 16 Ridge (S2+BuiltIdx+OSM)", FEAT_16, ridge10, "field 0.624 / gap 0.677"),
    ("B", "Full 16 minus bldg_frac", S2_10 + BUILT + ["imperv_frac_25m", "imperv_frac_50m", "log_dist_bldg"], ridge10, "almost unchanged"),
    ("B", "Full 16 minus imperv_frac", S2_10 + BUILT + ["bldg_frac_25m", "log_dist_bldg"], ridge10, "field 0.595 / gap 0.628"),
]

rows = []
for i, (grp, name, cols, make, note) in enumerate(ablation_specs, 1):
    print(f"[{i:02d}/{len(ablation_specs)}] {name}")
    rec = eval_locked(tr_lock, va_lock, cols, make)
    rec.pop("_pred_va", None)
    rows.append({"Group": grp, "Ablation": name, "Paper_note": note, **rec})

abl_df = pd.DataFrame(rows)
display(Markdown("#### A. Spectral-band ablations (Ridge α=3)"))
display(abl_df[abl_df["Group"] == "A"].drop(columns=["Group"]).round(3))
display(Markdown("#### B. OSM / built-index blocks (Ridge α=10)"))
display(abl_df[abl_df["Group"] == "B"].drop(columns=["Group"]).round(3))
'''

S9_1_MD = r"""---
## Step 9: Feature importance (`fig_feature_importance`)

စာမူ Figure — (a) M2 Ridge **standardized coefficients** (signs သော့ခတ်)၊ (b) M2 RF **permutation** importance (top 10)။

Locked Ridge digits: NDVI **+13.53**, B12 **−7.88**, `imperv_frac_25m` **−1.84**, `log_dist_bldg` **+1.66**။

M1 RF NDVI 47.8% နှင့် M2 impurity 28.7% တို့သည် figure/older impurity table မှ ဖြစ်ပြီး CSV-lock မဟုတ်။ OSM အဆင့် (NDBI, `log_dist`, `imperv_25`, `bldg_25`) top-10 ဝင်သည် ဆိုသော **ဇာတ်လမ်း** က သော့ခတ်သည်။"""

S9_1_CODE = r'''from sklearn.inspection import permutation_importance

X16 = tr_lock[FEAT_16].to_numpy(float)
y16 = tr_lock["gvi_value"].to_numpy(float)
ridge_m2 = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X16, y16)
coef = pd.Series(ridge_m2.named_steps["ridge"].coef_, index=FEAT_16)

rf_m2 = RandomForestRegressor(
    n_estimators=400, max_depth=8, min_samples_leaf=5,
    max_features=0.5, random_state=42, n_jobs=1,
).fit(X16, y16)
perm = permutation_importance(rf_m2, X16, y16, n_repeats=10, random_state=42, n_jobs=1)
imp = pd.Series(perm.importances_mean, index=FEAT_16)
impurity = pd.Series(rf_m2.feature_importances_, index=FEAT_16)

lock_rows = pd.DataFrame({
    "Feature": ["NDVI_b25", "B12_b25", "imperv_frac_25m", "log_dist_bldg"],
    "Paper": [13.53, -7.88, -1.84, 1.66],
    "Recompute": [
        coef["NDVI_b25"], coef["B12_b25"], coef["imperv_frac_25m"], coef["log_dist_bldg"],
    ],
})
display(Markdown("#### M2 Ridge standardized coefficients (locked signs/digits)"))
display(lock_rows.round(3))
print(f"M2 RF impurity NDVI = {100 * impurity['NDVI_b25']:.1f}%  (paper 28.7% is figure-derived, not CSV-locked)")
print("Permutation top 10 (mean |ΔR²|):")
display(imp.sort_values(ascending=False).head(10).round(4).to_frame("perm_importance"))

LABEL = {
    "NDVI_b25": "NDVI", "B2_b25": "B2", "B3_b25": "B3", "B4_b25": "B4",
    "B5_b25": "B5", "B6_b25": "B6", "B7_b25": "B7", "B8_b25": "B8",
    "B11_b25": "B11", "B12_b25": "B12", "NDBI_b25": "NDBI", "BSI_b25": "BSI",
    "bldg_frac_25m": "bldg_frac_25m", "imperv_frac_25m": "imperv_frac_25m",
    "imperv_frac_50m": "imperv_frac_50m", "log_dist_bldg": "log_dist_bldg",
}
fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.8), dpi=140)
top_c = coef.reindex(coef.abs().sort_values().index)
colors = ["#D55E00" if v < 0 else "#0072B2" for v in top_c]
axes[0].barh([LABEL[i] for i in top_c.index], top_c.values, color=colors, height=0.72)
axes[0].axvline(0, color="#444444", lw=0.8)
axes[0].set_title("(a) M2 Ridge standardized coefficients")
axes[0].set_xlabel("Coefficient")
top_i = imp.sort_values().tail(10)
axes[1].barh([LABEL[i] for i in top_i.index], top_i.values, color="#0072B2", height=0.72)
axes[1].set_title("(b) M2 RF permutation importance (top 10)")
axes[1].set_xlabel("Mean |ΔR²|")
fig.tight_layout()
plt.show()
'''

S10_1_MD = r"""---
## Step 10: စာမူ lock — field table, campus maps, သုံးခု Sentinel-2 windows

### Step 10.1 — `tab:field_validation` ကို saved predictions မှ ပြန်တွက်ခြင်း

စာမူ field \(R^2=0.633 / 0.546 / 0.696\) က `validation_vs_model_s2_osm.csv` column `predicted_gvi` ဖြစ်သည်။ Fresh Hybrid fit က third decimal မှာ လှုပ်နိုင်သည် (`n_jobs`, feature join order)။ Paper MAE 9.06 / MAPE 19.55 သည် ဒီ CSV (9.03 / 19.47) ထက် 0.03–0.08 ပိုပြီး rounding ချန်ထားသည်။ Gap \(R^2\) ကို 0.697 သို့ **မပြန်ပြောင်းရ**။

Gap \(n=32\) ကြောင့် Near vs Gap ကွာခြားချက်ကို significance test အဖြစ် မဖတ်ပါ။"""

S10_1_CODE = r'''va_saved = pd.read_csv(DATA_DIR / "validation_vs_model_s2_osm.csv")
y = va_saved["gvi_value"].to_numpy(float)
p = va_saved["predicted_gvi"].to_numpy(float)
d = va_saved["nearest_gsv_dist_m"].to_numpy(float)
near, gap = d <= 50.0, d > 50.0

def stratum_row(name, mask):
    yt, yp = y[mask], p[mask]
    return {
        "Spatial Stratum": name,
        "n": int(mask.sum()),
        "R2": float(r2_score(yt, yp)),
        "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
        "MAE": float(mean_absolute_error(yt, yp)),
        "MAPE": float(mean_absolute_percentage_error(yt, yp) * 100.0),
    }

field_lock = pd.DataFrame([
    stratum_row("Overall Field Sites", np.ones(len(y), dtype=bool)),
    stratum_row("Near GSV (≤ 50 m)", near),
    stratum_row("GSV Gap (> 50 m)", gap),
])
field_lock["Paper_R2"] = [0.633, 0.546, 0.696]
field_lock["Paper_MAE"] = [9.06, 9.21, 8.83]
display(Markdown("#### `tab:field_validation` from saved `predicted_gvi`"))
display(field_lock.round(3))
print("Paper uses these CSV R² values (0.633 / 0.546 / 0.696). Do not swap in a fresh RF fit.")
'''

S10_2_MD = r"""### Step 10.2 — Campus-wide GVI maps (`fig_gap_map_*`) နှင့် သုံးခု S2 windows

GSV ရှိသော cell 1,610 ခုက empirical labels။ ကျန် 18,845 ခုက spatial gaps။ Campus map တစ်ခုလုံးကို M2-C ဖြင့် ခန့်မှန်းထားသည် (`campus_gvi_predicted_s2_osm.csv`, \(n=20{,}455\))။ GEE ပြန်မထုတ် — saved composite ကိုသာ ဖတ်သည်။

စာမူ Methods တွင် Sentinel-2 **windows သုံးခု** ရှိသည် (bug မဟုတ်)။

| Window | ဘယ်အခါ | ရက်စွဲ |
|---|---|---|
| Training features | GSV month \(\pm 2\) months | cell တစ်ခုချင်း |
| Campus map | Oct 2022 – Feb 2023 median | 20,455 cells |
| Field prediction | Jul 1 – Sep 30 2026 | 79 sites |"""

S10_2_CODE = r'''campus = pd.read_csv(DATA_DIR / "campus_gvi_predicted_s2_osm.csv")
n_gsv = 1610
print(f"Campus cells = {len(campus):,}  (paper 20,455); GSV-absent ≈ {len(campus) - n_gsv:,} (paper 18,845)")
print("predicted_gvi column present:", "predicted_gvi" in campus.columns)

rgb = np.column_stack([campus["B4"], campus["B3"], campus["B2"]]).astype(float)
lo, hi = np.nanpercentile(rgb, [2, 98], axis=0)
rgb = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)
vmin, vmax = np.percentile(campus["predicted_gvi"], [2, 98])

fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.6), dpi=140)
axes[0].scatter(campus["lon"], campus["lat"], c=rgb, s=2.4, linewidths=0, rasterized=True)
axes[0].set_title("(a) Sentinel-2 median composite (Oct 2022–Feb 2023)")
axes[0].set_aspect("equal"); axes[0].set_axis_off()
sc = axes[1].scatter(
    campus["lon"], campus["lat"], c=campus["predicted_gvi"],
    cmap="YlGn", vmin=vmin, vmax=vmax, s=2.4, linewidths=0, rasterized=True,
)
axes[1].set_title("(b) Predicted GVI (campus-wide M2-C)")
axes[1].set_aspect("equal"); axes[1].set_axis_off()
fig.colorbar(sc, ax=axes[1], fraction=0.035, pad=0.02, label="Predicted GVI (%)")
fig.tight_layout()
plt.show()

z = campus[(campus["lon"].between(98.948, 98.956)) & (campus["lat"].between(18.794, 18.802))]
fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=140)
sc = ax.scatter(
    z["lon"], z["lat"], c=z["predicted_gvi"],
    cmap="YlGn", vmin=vmin, vmax=vmax, s=8, linewidths=0, rasterized=True,
)
ax.set_title("(c) Predicted GVI (zoomed pedestrian core)")
ax.set_aspect("equal"); ax.set_axis_off()
fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02, label="Predicted GVI (%)")
fig.tight_layout()
plt.show()

display(Markdown(
    "Interactive map (paper Data Availability): "
    "https://tuntunutycc.github.io/gvi_fromgsv/predicted_gvi_map.html"
))
'''

S10_3_MD = r"""### Step 10.3 — ဒီ Notebook နဲ့ စာမူ တွဲဖတ်ပုံ

| စာမူ | ဒီ Notebook |
|---|---|
| Spatial CV table | Step 5 + Step 7.2 (Hybrid spatial \(0.487\)) |
| Field table \(0.633/0.546/0.696\) | **Step 10.1 saved CSV** (Step 5/6 fresh fit က နီးစပ်သော်လည်း lock မဟုတ်) |
| Falchetta analogue table | **Step 7** (Huber/Duan/Sun မဟုတ်) |
| Ablation paragraph | **Step 8** |
| Feature-importance figure | **Step 9** |
| Campus 3-panel maps | **Step 10.2** |
| 19-feat Hybrid | Step 5.3 — **product မဟုတ်** |

CLI တို: `python3 cache/reviewer_replay.py check`။ GSV / SegFormer / GEE / `create_s2_osm_outputs.py` (live OSM) ကို ပြန်မ run ရ။"""


def source_text(cell: dict) -> str:
    src = cell.get("source", [])
    return "".join(src) if isinstance(src, list) else str(src)


def main() -> None:
    nb = json.loads(NB.read_text())
    cells = nb["cells"]
    by_id = {c.get("id"): i for i, c in enumerate(cells)}

    cells[by_id["header"]] = md("header", HEADER)
    cells[by_id["s5-3-md"]] = md("s5-3-md", S5_3)

    i = by_id["s5-2-code"]
    cells[i]["source"] = split_src(source_text(cells[i]).replace("n_jobs=-1", "n_jobs=1"))

    # Replace Step 7 (three md + three code) with paper analogue, then append 8–10.
    new_step7 = [
        md("s7-1-md", S7_1_MD),
        code("s7-1-code", S7_1_CODE),
        md("s7-2-md", S7_2_MD),
        code("s7-2-code", S7_2_CODE),
        md("s7-3-md", S7_3_MD),
    ]
    start = by_id["s7-1-md"]
    end = by_id["s7-3-code"] + 1
    rest = cells[end:]
    cells[:] = cells[:start] + new_step7 + [
        md("s8-1-md", S8_1_MD),
        code("s8-1-code", S8_1_CODE),
        md("s9-1-md", S9_1_MD),
        code("s9-1-code", S9_1_CODE),
        md("s10-1-md", S10_1_MD),
        code("s10-1-code", S10_1_CODE),
        md("s10-2-md", S10_2_MD),
        code("s10-2-code", S10_2_CODE),
        md("s10-3-md", S10_3_MD),
    ] + rest

    NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print(f"Wrote {NB}  cells={len(cells)}")


if __name__ == "__main__":
    main()
