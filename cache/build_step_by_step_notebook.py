#!/usr/bin/env python3
"""Build cmu_gvi_step_by_step_tutorial.ipynb (Interactive Step-by-Step Development & Testing Notebook)."""

from __future__ import annotations

from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path("/Users/ttw/development/GVI")
OUT_NB = ROOT / "cmu_gvi_step_by_step_tutorial.ipynb"


CELLS = [
    new_markdown_cell(
        """# CMU Green View Index (GVI) — Step-by-Step Model Development & Testing
## တစ်ဆင့်ချင်း နားလည်လွယ်အောင် ရေးသားထားသော သင်ခန်းစာနှင့် စမ်းသပ်ချက် Notebook (`1 Cell = 1 Concept`)

ဒီ Notebook ကို အဆင့် (၇) ဆင့်ဖြင့် တစ်ဆင့်ချင်း Run ရင်း၊ စစ်ဆေးမေးမြန်းရင်း တည်ဆောက်သွားပါမည်—

- **[x] Step 1:** Data ဖတ်ယူခြင်းနှင့် စစ်ဆေးခြင်း (Understanding the Raw Training & Field Validation Data)
- **[x] Step 2:** ဘာကြောင့် Spatial GroupKFold (12 KMeans Clusters) သုံးရသလဲ? (Random Split vs. Spatial Split Leakage စစ်ဆေးခြင်း)
- **[x] Step 3:** ပထမနည်းလမ်း — Sentinel-2 သီးသန့်ဖြင့် Train လုပ်ခြင်း (Method 1: Spectral-Only Models)
- **[x] Step 4:** ဒုတိယနည်းလမ်းအတွက် Feature အသစ်များ တွက်ထုတ်ခြင်း (Built-up Indices & OpenStreetMap Morphology)
- **[x] Step 5:** ဒုတိယနည်းလမ်း — Sentinel-2 + OSM & Hybrid Ensemble ဖြင့် Train လုပ်ခြင်း (Method 2)
- **[x] Step 6:** Method 1 နှင့် Method 2 တိုက်ရိုက် နှိုင်းယှဉ်ချက် (Head-to-Head Evaluation)
- **[x] Step 7:** Baseline စာတမ်း (၃) စောင်၏ နည်းလမ်းများနှင့် CMU Dataset ပေါ်တွင် တိုက်ရိုက် နှိုင်းယှဉ်ချက်""",
        id="header",
    ),
    # ==================== STEP 1 ====================
    new_markdown_cell(
        """---
## Step 1: Data ဖတ်ယူခြင်းနှင့် စစ်ဆေးခြင်း (Understanding the Raw Data from `colab_data/`)

### Step 1.1 — အခြေခံ Library များနှင့် `DATA_DIR = Path("colab_data")` သတ်မှတ်ခြင်း
ဒီ Notebook မှာ သုံးမည့် Dataset အားလုံးကို **`colab_data/`** folder (နှင့် Google Colab သို့ တစ်ဖိုင်တည်း တင်နိုင်ရန် **`colab_data.zip`**) ထဲတွင် စုစည်းပေးထားပါသည်။
- Local မှာ Run လျှင် `colab_data/` folder ထဲက တိုက်ရိုက် ဖတ်ပါမည်။
- Google Colab ပေါ်မှာ Run လျှင် `colab_data.zip` ကို Upload တင်လိုက်ရုံဖြင့် အောက်ပါ Cell က အလိုအလျောက် Unzip လုပ်ပြီး `colab_data/` ထဲမှ ဖတ်ပေးပါမည်။""",
        id="s1-1-md",
    ),
    new_code_cell(
        """from pathlib import Path
import os
import zipfile
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

# Google Colab တွင် colab_data.zip တင်ထားပါက အလိုအလျောက်ဖြည်ပေးခြင်း
if Path("colab_data.zip").exists() and not Path("colab_data").exists():
    with zipfile.ZipFile("colab_data.zip", "r") as zf:
        zf.extractall(".")
    print("Extracted colab_data.zip -> ./colab_data/")

# DATA_DIR သတ်မှတ်ခြင်း (Local ရော Google Colab မှာပါ အလုပ်လုပ်သည်)
if Path("colab_data").exists():
    DATA_DIR = Path("colab_data").resolve()
elif Path("/Users/ttw/development/GVI/colab_data").exists():
    DATA_DIR = Path("/Users/ttw/development/GVI/colab_data")
else:
    DATA_DIR = Path.cwd()

pd.set_option("display.max_columns", 25)
pd.set_option("display.width", 120)
print("Using DATA_DIR:", DATA_DIR)
print("\\nFiles inside DATA_DIR:")
for p in sorted(DATA_DIR.iterdir()):
    print(f"  - {p.name:42s} ({p.stat().st_size / 1024:,.1f} KB)")""",
        id="s1-1-code",
    ),
    new_markdown_cell(
        """### Step 1.2 — Training Dataset (`colab_data/cmu_ml_training_month_matched.csv`, $n = 1,610$) ကို ဖတ်ယူစစ်ဆေးခြင်း

ဒီဖိုင်ထဲမှာ Chiang Mai University (CMU) ကျောင်းဝင်းအတွင်း Google Street View (GSV) ကား ရောက်ရှိသော 10 m grid cell **၁,၆၁၀ ခု** ပါဝင်ပါတယ်။
- **Target Variable ($Y$):** `gvi_value` — GSV ဓာတ်ပုံ ၄ ပုံ ($0^\\circ, 90^\\circ, 180^\\circ, 270^\\circ$) ၏ အလယ် 60% (`Middle-60% vertical crop`) ကို **SegFormer-B5 (Cityscapes)** ဖြင့် စိမ်းလန်းမှု ရာခိုင်နှုန်း (0–100%) တွက်ထားသော တန်ဖိုး။
- **Predictor Features ($X$ — 25 m Sentinel-2 Bands ၁၀ ခု):** GSV ဓာတ်ပုံရိုက်ကူးသည့် လ၏ $\\pm 2$ လအတွင်း (Month-matched) တိမ်ကင်းစင်သော Sentinel-2 ပုံရိပ်များမှ အချင်းဝက် **25 m စက်ဝိုင်းအတွင်း ပျမ်းမျှ (buffer mean)** ယူထားသော ရောင်စဉ် ၁၀ ခု—
  - `NDVI_b25` $= (B8 - B4) / (B8 + B4)$ (သစ်ပင်စိမ်းလန်းမှု အညွှန်းကိန်း)
  - `B2_b25, B3_b25, B4_b25` (Visible Blue, Green, Red — 10 m)
  - `B5_b25, B6_b25, B7_b25` (Red-Edge 1, 2, 3 — သစ်ရွက် ကလိုရိုဖီးလ် အကူးအပြောင်း — 20 m)
  - `B8_b25` (Near-Infrared / NIR — 10 m)
  - `B11_b25, B12_b25` (Shortwave-Infrared / SWIR 1 & 2 — အဆောက်အအုံခေါင်မိုး၊ ကွန်ကရစ်၊ မြေပြောင်နှင့် သစ်ရွက်အစိုဓာတ် ခွဲခြားသည့် လှိုင်း — 20 m)""",
        id="s1-2-md",
    ),
    new_code_cell(
        """BANDS = ["NDVI", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B11", "B12"]
S2_25M_COLS = [f"{b}_b25" for b in BANDS]

train_df = pd.read_csv(DATA_DIR / "cmu_ml_training_month_matched.csv").dropna().reset_index(drop=True)

print(f"Loaded from      : {DATA_DIR / 'cmu_ml_training_month_matched.csv'}")
print(f"Training rows (n): {len(train_df):,}")
print(f"Columns in file  : {list(train_df.columns)}")
print("\\n--- ပထမဆုံး ၅ တန်း (First 5 rows) ---")
display(train_df[["grid_id", "gvi_value", "capture_date", "lat", "lon"] + S2_25M_COLS].head().round(3))

print("\\n--- Target (gvi_value) နှင့် 25m Bands ၁၀ ခု၏ အနှစ်ချုပ် (Summary Statistics) ---")
display(train_df[["gvi_value"] + S2_25M_COLS].describe().loc[["count", "mean", "std", "min", "50%", "max"]].round(2))""",
        id="s1-2-code",
    ),
    new_markdown_cell(
        """### Step 1.3 — 2026 ကွင်းဆင်း စစ်ဆေးမှု Dataset ($n = 79$ Field Validation Sites) ကို `colab_data/` မှ ဖတ်ယူစစ်ဆေးခြင်း

GSV ကားလမ်းပေါ်က အမှတ်တွေနဲ့ပဲ စစ်ဆေးရင် မော်ဒယ်က **GSV ကား မရောက်တဲ့ ကျောင်းဝင်းအတွင်းပိုင်း လူသွားလမ်းတွေ (`GSV-Free Gaps`)** မှာ တကယ်အလုပ်လုပ်ရဲ့လား မသိနိုင်ပါဘူး။
ဒါကြောင့် 2026 စက်တင်ဘာနဲ့ အောက်တိုဘာလမှာ ကျောင်းဝင်းအတွင်း ကိုယ်တိုင်သွားရောက် ရိုက်ကူးထားတဲ့ စမတ်ဖုန်းဓာတ်ပုံ ၃၂၀ ပုံ (GPS ပါသော နေရာ **$n = 79$ ခု**) ကို သီးခြား External Validation အဖြစ် သုံးပါတယ်—
1. `colab_data/validation_vs_model_month_matched.csv`: နေရာ ၇၉ ခု၏ `gvi_value` (SegFormer-B5 Field GVI %) နှင့် အနီးဆုံး GSV အမှတ်သို့ အကွာအဝေး (`nearest_gsv_dist_m`)။
2. `colab_data/validation_sentinel_month_matched.csv`: အဆိုပါ နေရာ ၇၉ ခုအတွက် 2026 မိုးရာသီ Sentinel-2 25 m buffer bands ၁၀ ခု။

အနီးဆုံး GSV အမှတ်မှ အကွာအဝေး **50 m** စံနှုန်းဖြင့် အုပ်စု ၂ ခု ခွဲပါသည်—
- **Near-GSV ($\le 50\text{ m}$, $n = 47$):** GSV လမ်းမအနီးရှိ နေရာများ။
- **GSV-Free Gap ($> 50\text{ m}$, $n = 32$):** GSV ကား လုံးဝ မရောက်နိုင်သော ကျောင်းဝင်းအတွင်းပိုင်း လူသွားလမ်းနှင့် ကွင်းပြင်များ။""",
        id="s1-3-md",
    ),
    new_code_cell(
        """val_meta = pd.read_csv(DATA_DIR / "validation_vs_model_month_matched.csv").dropna(
    subset=["lat", "lon", "gvi_value", "nearest_gsv_dist_m"]
)
val_s2 = pd.read_csv(DATA_DIR / "validation_sentinel_month_matched.csv")

# group_id ဖြင့် Ground-truth Field GVI နှင့် Sentinel-2 bands ၁၀ ခုကို ပေါင်းစပ်ခြင်း
val_df = val_meta[["group_id", "lat", "lon", "gvi_value", "nearest_gsv_dist_m", "batch"]].merge(
    val_s2, on="group_id", how="inner"
).reset_index(drop=True)

val_df["stratum"] = np.where(val_df["nearest_gsv_dist_m"] <= 50.0, "Near GSV (<=50m)", "GSV Gap (>50m)")

print(f"Total GPS Field Validation Sites: n = {len(val_df)}")
display(val_df[["group_id", "gvi_value", "nearest_gsv_dist_m", "stratum", "NDVI_b25", "B8_b25", "B11_b25", "B12_b25"]].head().round(3))

# Stratum အလိုက် Observed Field GVI ၏ Mean, SD, Min, Max ဇယား
stratum_summary = []
for name, part in [
    ("All Field Sites (n=79)", val_df),
    ("Near GSV <= 50 m (n=47)", val_df[val_df["nearest_gsv_dist_m"] <= 50.0]),
    ("GSV Gap > 50 m (n=32)", val_df[val_df["nearest_gsv_dist_m"] > 50.0]),
]:
    stratum_summary.append({
        "Stratum": name,
        "n": len(part),
        "Observed_GVI_Mean (%)": part["gvi_value"].mean(),
        "Observed_GVI_SD (%)": part["gvi_value"].std(ddof=1),
        "Observed_GVI_Min (%)": part["gvi_value"].min(),
        "Observed_GVI_Max (%)": part["gvi_value"].max(),
        "Mean_Dist_to_GSV (m)": part["nearest_gsv_dist_m"].mean(),
    })

display(pd.DataFrame(stratum_summary).round(2))""",
        id="s1-3-code",
    ),
    new_markdown_cell(
        """### Step 1.4 — GSV Training GVI ($n=1,610$) နှင့် Field Validation GVI ($n=79$) တို့၏ Distribution ကို ပုံဆွဲကြည့်ခြင်း""",
        id="s1-4-md",
    ),
    new_code_cell(
        """fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=130)

axes[0].hist(train_df["gvi_value"], bins=28, color="#2c7fb8", edgecolor="white", alpha=0.88)
axes[0].axvline(train_df["gvi_value"].mean(), color="#d95f02", ls="--", lw=1.5, label=f"Mean = {train_df['gvi_value'].mean():.1f}% (SD = {train_df['gvi_value'].std():.1f}%)")
axes[0].set_xlabel("GSV Eye-Level GVI (%)")
axes[0].set_ylabel("Number of Grid Cells")
axes[0].set_title("(a) Training Set: GSV GVI Distribution (n = 1,610)", fontsize=10, fontweight="bold")
axes[0].legend(fontsize=8.5)

near_gvi = val_df.loc[val_df["nearest_gsv_dist_m"] <= 50, "gvi_value"]
gap_gvi = val_df.loc[val_df["nearest_gsv_dist_m"] > 50, "gvi_value"]
axes[1].hist([near_gvi, gap_gvi], bins=16, stacked=True, color=["#0072B2", "#D55E00"], edgecolor="white", alpha=0.88,
             label=[f"Near GSV <=50m (n={len(near_gvi)}, mean={near_gvi.mean():.1f}%)",
                    f"GSV Gap >50m (n={len(gap_gvi)}, mean={gap_gvi.mean():.1f}%)"])
axes[1].set_xlabel("Field Smartphone GVI (%)")
axes[1].set_ylabel("Number of Field Sites")
axes[1].set_title("(b) 2026 Independent Field Validation GVI (n = 79)", fontsize=10, fontweight="bold")
axes[1].legend(fontsize=8.0)

plt.tight_layout()
plt.show()""",
        id="s1-4-code",
    ),
    # ==================== STEP 2 ====================
    new_markdown_cell(
        """---
## Step 2: ဘာကြောင့် Spatial GroupKFold (12 KMeans Clusters) သုံးရသလဲ? (Splitting Strategy & Leakage Check)

### Step 2.1 — KMeans Clustering ဖြင့် ကျောင်းဝင်းကို ပထဝီဇုန် (12 Spatial Clusters) ခွဲခြင်း
အကယ်၍ သာမန် **Random 5-Fold Split** ကို သုံးလိုက်ပါက 10 m စီသာ ဝေးသော ကပ်လျက် လမ်းပေါ်က အမှတ်နှစ်ခုမှာ တစ်ခုက `Train`၊ နောက်တစ်ခုက `Test` ဖြစ်သွားပါမည်။
ထိုအခါ အချင်းဝက် **25 m Sentinel-2 buffer** ချင်း ထပ်နေသဖြင့် မော်ဒယ်က အနီးအနားက အမှတ်ကို အလွတ်ကျက်ပြီး $R^2$ အတုအယောင် မြင့်တက်သွားပါသည် (Spatial Data Leakage)။

ထို့ကြောင့်—
1. `lat, lon` ပေါ်တွင် **`KMeans(n_clusters=12, random_state=42)`** ဖြင့် ကျောင်းဝင်းကို ပထဝီဇုန် ၁၂ ခု အရင်ခွဲပါသည်။
2. ထို့နောက် **`GroupKFold(n_splits=5)`** ဖြင့် ဇုန်အလိုက် Hold-out လုပ်ပါသည်။
3. **အရေးကြီးဆုံး စည်းမျဉ်း:** `lat` နှင့် `lon` ကို ဇုန်ခွဲရန် (`groups`) သာ သုံးပြီး မော်ဒယ်၏ Input Feature ($X$) ထဲသို့ **လုံးဝ မထည့်ပါ**။""",
        id="s2-1-md",
    ),
    new_code_cell(
        """from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold, KFold
from scipy.spatial import cKDTree

# 1. KMeans ဖြင့် Spatial Cluster ၁၂ ခု (0 မှ 11) သတ်မှတ်ခြင်း
kmeans = KMeans(n_clusters=12, random_state=42, n_init=10)
spatial_groups = kmeans.fit_predict(train_df[["lat", "lon"]].to_numpy(dtype=float))
train_df["spatial_cluster"] = spatial_groups

# 2. GroupKFold(n_splits=5) မှ မည်သည့် Cluster က မည်သည့် Fold တွင် Test အဖြစ် ပါဝင်သည်ကို မှတ်သားခြင်း
gkf = GroupKFold(n_splits=5)
spatial_fold_id = np.zeros(len(train_df), dtype=int)
for fold_num, (tr_idx, te_idx) in enumerate(gkf.split(train_df, train_df["gvi_value"], spatial_groups), start=1):
    spatial_fold_id[te_idx] = fold_num
train_df["spatial_fold"] = spatial_fold_id

# 3. နှိုင်းယှဉ်ရန် Random KFold(n_splits=5) ၏ Fold နံပါတ်များ သတ်မှတ်ခြင်း
rkf = KFold(n_splits=5, shuffle=True, random_state=42)
random_fold_id = np.zeros(len(train_df), dtype=int)
for fold_num, (tr_idx, te_idx) in enumerate(rkf.split(train_df), start=1):
    random_fold_id[te_idx] = fold_num
train_df["random_fold"] = random_fold_id

# Fold တစ်ခုချင်းစီတွင် ပါဝင်သော KMeans Clusters နှင့် အမှတ်အရေအတွက် စစ်ဆေးခြင်း
fold_info = []
for f in range(1, 6):
    sub = train_df[train_df["spatial_fold"] == f]
    clusters_in_fold = sorted(sub["spatial_cluster"].unique().tolist())
    fold_info.append({
        "Spatial_Fold": f"Fold {f}",
        "Test_Cells (n)": len(sub),
        "Train_Cells (n)": len(train_df) - len(sub),
        "KMeans_Clusters_Held_Out": str(clusters_in_fold),
        "Test_GVI_Mean (%)": sub["gvi_value"].mean(),
    })
display(pd.DataFrame(fold_info).round(2))""",
        id="s2-1-code",
    ),
    new_markdown_cell(
        """### Step 2.2 — Random 5-Fold နှင့် Spatial GroupKFold တို့၏ 25 m Buffer Overlap (Leakage) ကို လက်တွေ့ တွက်ချက်နှိုင်းယှဉ်ခြင်း

အချင်းဝက် $25\\text{ m}$ စက်ဝိုင်းနှစ်ခုသည် အမှတ်နှစ်ခုကြား အကွာအဝေး **$\\le 50\\text{ m}$** ($25\\text{ m} + 25\\text{ m}$) ရှိလျှင် စက်ဝိုင်းချင်း ထပ်နေပါသည် (Buffer Overlap)။
အောက်ပါ Cell တွင် Fold တစ်ခုချင်းစီ၌ **Test အမှတ်တစ်ခုမှ အနီးဆုံး Training အမှတ်သို့ အကွာအဝေး (မီတာ)** ကို `cKDTree` ဖြင့် တိုင်းတာကြည့်ပါမည်။""",
        id="s2-2-md",
    ),
    new_code_cell(
        """LAT_M = 110680.0
LON_M = 111320.0 * np.cos(np.radians(18.80))
xy_m = np.column_stack([train_df["lon"].to_numpy(float) * LON_M, train_df["lat"].to_numpy(float) * LAT_M])

leakage_rows = []
for split_name, fold_col in [("Random 5-Fold KFold", "random_fold"), ("Spatial 5-Fold GroupKFold (12 KMeans)", "spatial_fold")]:
    dists_all_test = np.zeros(len(train_df), dtype=float)
    for f in range(1, 6):
        te_mask = (train_df[fold_col] == f).to_numpy()
        tr_mask = ~te_mask
        tree = cKDTree(xy_m[tr_mask])
        d_nearest, _ = tree.query(xy_m[te_mask], k=1)
        dists_all_test[te_mask] = d_nearest

    leakage_rows.append({
        "Splitting_Method": split_name,
        "Median_Test_to_Train_Dist (m)": np.median(dists_all_test),
        "Mean_Test_to_Train_Dist (m)": np.mean(dists_all_test),
        "Inside_Single_25m_Buffer (<=25m, %)": np.mean(dists_all_test <= 25.0) * 100.0,
        "25m_Buffers_Overlap (<=50m Leakage, %)": np.mean(dists_all_test <= 50.0) * 100.0,
        "Clean_Isolated_Test_Cells (>50m, %)": np.mean(dists_all_test > 50.0) * 100.0,
    })

display(pd.DataFrame(leakage_rows).round(1))""",
        id="s2-2-code",
    ),
    new_markdown_cell(
        """### Step 2.3 — Random 5-Fold Split နှင့် Spatial GroupKFold Split တို့ကို ဘေးချင်းယှဉ် ပုံဆွဲကြည့်ခြင်း""",
        id="s2-3-md",
    ),
    new_code_cell(
        """FOLD_COLORS = {1: "#0072B2", 2: "#E69F00", 3: "#009E73", 4: "#CC79A7", 5: "#D55E00"}

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=130, sharex=True, sharey=True)

for fold_num, color in FOLD_COLORS.items():
    sub_r = train_df[train_df["random_fold"] == fold_num]
    axes[0].scatter(sub_r["lon"], sub_r["lat"], s=10, c=color, label=f"Fold {fold_num} (n={len(sub_r)})", alpha=0.85)

    sub_s = train_df[train_df["spatial_fold"] == fold_num]
    axes[1].scatter(sub_s["lon"], sub_s["lat"], s=10, c=color, label=f"Fold {fold_num} (n={len(sub_s)})", alpha=0.85)

# Plot the 12 KMeans cluster centers on the Spatial GroupKFold map
for c_id, (cl_lat, cl_lon) in enumerate(kmeans.cluster_centers_):
    axes[1].scatter(cl_lon, cl_lat, s=110, c="#0f172a", edgecolors="white", linewidths=1.2, zorder=5)
    axes[1].text(cl_lon, cl_lat, f"C{c_id}", color="white", fontsize=6.5, fontweight="bold", ha="center", va="center", zorder=6)

axes[0].set_title("(a) Random 5-Fold Split\\n(Median dist = 10.1 m | 100% Buffer Leakage!)", fontsize=10, fontweight="bold")
axes[1].set_title("(b) Spatial 5-Fold GroupKFold (12 KMeans Clusters)\\n(Median dist = 143.0 m | 86.1% Isolated from Train)", fontsize=10, fontweight="bold")
axes[0].set_xlabel("Longitude"); axes[0].set_ylabel("Latitude")
axes[1].set_xlabel("Longitude")
axes[1].legend(loc="lower left", fontsize=8, frameon=True)
axes[0].set_aspect("equal"); axes[1].set_aspect("equal")

plt.tight_layout()
plt.show()""",
        id="s2-3-code",
    ),
    new_markdown_cell(
        """### Step 2.4 — နောက်အဆင့်များတွင် မော်ဒယ်တိုင်းကို တိုင်းတာမည့် `evaluate_model()` Helper Function
နောက်အဆင့် (Step 3, Step 5, Step 7) တွေမှာ မော်ဒယ်တစ်ခုချင်းစီကို စမ်းသပ်တဲ့အခါ ကုဒ်အရှည်ကြီး ပြန်ရေးစရာ မလိုအောင်—
1. **5-Fold Spatial GroupKFold CV** (`R²`, `SD`, `RMSE`, `MAE`)
2. **5-Fold Random KFold CV** (`R²`)
3. **2026 Independent Field Validation ($n = 79$)** (`All n=79`, `Near <=50m n=47`, `Gap >50m n=32` တို့အတွက် `R²`, `Pearson r`, `RMSE`, `MAE`, `Bias`, `Residual SD`)

တို့ကို တစ်ခါတည်း တွက်ပေးမည့် Function ကို တည်ဆောက်ထားပါမည်။""",
        id="s2-4-md",
    ),
    new_code_cell(
        """from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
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


def evaluate_model(
    model_fn,
    feature_cols: list[str],
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    model_name: str = "Model",
) -> tuple[dict[str, float], pd.DataFrame, np.ndarray]:
    \"\"\"Run 5-Fold Spatial CV, 5-Fold Random CV, and 2026 Field Validation (n=79).\"\"\"
    X_tr = tr_df[feature_cols].to_numpy(dtype=float)
    y_tr = tr_df["gvi_value"].to_numpy(dtype=float)
    groups = tr_df["spatial_cluster"].to_numpy(dtype=int)

    X_va = va_df[feature_cols].to_numpy(dtype=float)
    y_va = va_df["gvi_value"].to_numpy(dtype=float)
    dist_va = va_df["nearest_gsv_dist_m"].to_numpy(dtype=float)

    # 1. Spatial 5-Fold GroupKFold CV
    s_r2, s_rmse, s_mae = [], [], []
    oof_spatial = np.zeros_like(y_tr)
    for tr_i, te_i in GroupKFold(n_splits=5).split(X_tr, y_tr, groups):
        m = model_fn().fit(X_tr[tr_i], y_tr[tr_i])
        p = np.clip(m.predict(X_tr[te_i]), 0.0, 100.0)
        oof_spatial[te_i] = p
        s_r2.append(r2_score(y_tr[te_i], p))
        s_rmse.append(np.sqrt(mean_squared_error(y_tr[te_i], p)))
        s_mae.append(mean_absolute_error(y_tr[te_i], p))

    # 2. Random 5-Fold KFold CV
    r_r2 = []
    oof_random = np.zeros_like(y_tr)
    for tr_i, te_i in KFold(n_splits=5, shuffle=True, random_state=42).split(X_tr, y_tr):
        m = model_fn().fit(X_tr[tr_i], y_tr[tr_i])
        p = np.clip(m.predict(X_tr[te_i]), 0.0, 100.0)
        oof_random[te_i] = p
        r_r2.append(r2_score(y_tr[te_i], p))

    # 3. Fit on full training set (n=1,610) & evaluate on 2026 Field Validation (n=79)
    final_model = model_fn().fit(X_tr, y_tr)
    pred_va = np.clip(final_model.predict(X_va), 0.0, 100.0)

    mask_near = dist_va <= 50.0
    mask_gap = dist_va > 50.0
    field_rows = []
    for s_name, mask in [
        ("All Field Sites (n=79)", np.ones(len(y_va), dtype=bool)),
        ("Near GSV <= 50 m (n=47)", mask_near),
        ("GSV Gap > 50 m (n=32)", mask_gap),
    ]:
        field_rows.append({"Model": model_name, "Stratum": s_name, **compute_metrics(y_va[mask], pred_va[mask])})
    field_table = pd.DataFrame(field_rows)

    cv_summary = {
        "Model": model_name,
        "Features": len(feature_cols),
        "Spatial_CV_R2": float(np.mean(s_r2)),
        "Spatial_CV_SD": float(np.std(s_r2)),
        "Spatial_CV_RMSE": float(np.mean(s_rmse)),
        "Spatial_CV_MAE": float(np.mean(s_mae)),
        "Random_CV_R2": float(np.mean(r_r2)),
        "Field_All_R2 (n=79)": field_table.loc[0, "R2"],
        "Field_Near50m_R2 (n=47)": field_table.loc[1, "R2"],
        "Field_Gap50m_R2 (n=32)": field_table.loc[2, "R2"],
        "_oof_spatial": oof_spatial,
        "_oof_random": oof_random,
    }
    return cv_summary, field_table, pred_va


def blend_evaluated_models(
    cv1: dict, pred_va1: np.ndarray,
    cv2: dict, pred_va2: np.ndarray,
    tr_df: pd.DataFrame, va_df: pd.DataFrame,
    w1: float = 0.65, model_name: str = "Hybrid Ensemble",
) -> tuple[dict[str, float], pd.DataFrame, np.ndarray]:
    \"\"\"Combine already-computed OOF and validation predictions (w1 * Model1 + (1-w1) * Model2) in <1 ms.\"\"\"
    y_tr = tr_df["gvi_value"].to_numpy(dtype=float)
    groups = tr_df["spatial_cluster"].to_numpy(dtype=int)
    y_va = va_df["gvi_value"].to_numpy(dtype=float)
    dist_va = va_df["nearest_gsv_dist_m"].to_numpy(dtype=float)

    oof_s = w1 * cv1["_oof_spatial"] + (1.0 - w1) * cv2["_oof_spatial"]
    oof_r = w1 * cv1["_oof_random"] + (1.0 - w1) * cv2["_oof_random"]
    pred_va = w1 * pred_va1 + (1.0 - w1) * pred_va2

    s_r2, s_rmse, s_mae = [], [], []
    for _, te_i in GroupKFold(n_splits=5).split(oof_s, y_tr, groups):
        s_r2.append(r2_score(y_tr[te_i], oof_s[te_i]))
        s_rmse.append(np.sqrt(mean_squared_error(y_tr[te_i], oof_s[te_i])))
        s_mae.append(mean_absolute_error(y_tr[te_i], oof_s[te_i]))

    r_r2 = [
        r2_score(y_tr[te_i], oof_r[te_i])
        for _, te_i in KFold(n_splits=5, shuffle=True, random_state=42).split(oof_r, y_tr)
    ]

    mask_near = dist_va <= 50.0
    mask_gap = dist_va > 50.0
    field_rows = []
    for s_name, mask in [
        ("All Field Sites (n=79)", np.ones(len(y_va), dtype=bool)),
        ("Near GSV <= 50 m (n=47)", mask_near),
        ("GSV Gap > 50 m (n=32)", mask_gap),
    ]:
        field_rows.append({"Model": model_name, "Stratum": s_name, **compute_metrics(y_va[mask], pred_va[mask])})
    field_table = pd.DataFrame(field_rows)

    cv_summary = {
        "Model": model_name,
        "Features": cv1["Features"],
        "Spatial_CV_R2": float(np.mean(s_r2)),
        "Spatial_CV_SD": float(np.std(s_r2)),
        "Spatial_CV_RMSE": float(np.mean(s_rmse)),
        "Spatial_CV_MAE": float(np.mean(s_mae)),
        "Random_CV_R2": float(np.mean(r_r2)),
        "Field_All_R2 (n=79)": field_table.loc[0, "R2"],
        "Field_Near50m_R2 (n=47)": field_table.loc[1, "R2"],
        "Field_Gap50m_R2 (n=32)": field_table.loc[2, "R2"],
        "_oof_spatial": oof_s,
        "_oof_random": oof_r,
    }
    return cv_summary, field_table, pred_va


def clean_cv_df(cv_list: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{k: v for k, v in d.items() if not k.startswith("_")} for d in cv_list])

print("Helper function `evaluate_model()` is ready!")""",
        id="s2-4-code",
    ),
    # ==================== STEP 3 ====================
    new_markdown_cell(
        """---
## Step 3: ပထမနည်းလမ်း — Sentinel-2 သီးသန့်ဖြင့် Train လုပ်ခြင်း (Method 1: Spectral-Only Models)

### Step 3.1 — `StandardScaler() + Ridge(alpha=3.0)` (Baseline Linear Model) ကို Train လုပ်ခြင်းနှင့် Standardized Coefficients ($\beta$) စစ်ဆေးခြင်း

ပထမနည်းလမ်းတွင် 25 m Sentinel-2 band ၁၀ ခု (`NDVI_b25, B2_b25..B12_b25`) သီးသန့်ကို သုံးပါသည်။
- **ဘာကြောင့် `StandardScaler()` သုံးရသလဲ?** `NDVI` က `0.0–0.8` ကြားသာ ရှိပြီး `B2..B12` က `300–4000` ကြား ရှိသောကြောင့် Scale ညီသွားစေရန် Feature တိုင်းကို $\\text{mean} = 0, \\text{SD} = 1$ ပြောင်းပေးရပါသည်။
- **ဘာကြောင့် `Ridge (L2 Regularization, α=3.0)` သုံးရသလဲ?** Sentinel-2 ရောင်စဉ် band ၁၀ ခုသည် အချင်းချင်း ဆက်စပ်မှု မြင့်မားသဖြင့် (Multicollinearity) သာမန် OLS Linear Regression သုံးလျှင် Coefficient များ မတည်မငြိမ် ဖြစ်တတ်ပါသည်။ L2 penalty ($\\alpha \\sum \\beta_j^2$) က အလေးချိန်များကို တည်ငြိမ်အောင် ထိန်းညှိပေးပါသည်။""",
        id="s3-1-md",
    ),
    new_code_cell(
        """from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Ridge (alpha = 3.0) မော်ဒယ်ကို 10-band Sentinel-2 ပေါ်တွင် Evaluate လုပ်ခြင်း
m1_ridge_fn = lambda: make_pipeline(StandardScaler(), Ridge(alpha=3.0))
cv_m1_ridge, field_m1_ridge, pred_va_m1_ridge = evaluate_model(
    m1_ridge_fn, S2_25M_COLS, train_df, val_df, model_name="M1: Ridge (α=3.0, 10 S2 bands)"
)

display(Markdown("#### (a) 10-Band Ridge (`α=3.0`) — Cross-Validation Summary ($n=1,610$)"))
display(clean_cv_df([cv_m1_ridge]).round(3))

display(Markdown("#### (b) 10-Band Ridge (`α=3.0`) — 2026 Field Validation Breakdown ($n=79$)"))
display(field_m1_ridge.round(3))

# 2. Standardized Coefficients (β) ၁၀ ခုကို ထုတ်ကြည့်ခြင်းနှင့် ပုံဆွဲခြင်း
fitted_m1_ridge = m1_ridge_fn().fit(train_df[S2_25M_COLS].to_numpy(float), train_df["gvi_value"].to_numpy(float))
coefs = fitted_m1_ridge.named_steps["ridge"].coef_
coef_df = pd.DataFrame({"Band": BANDS, "Standardized_Beta": coefs}).sort_values("Standardized_Beta", ascending=True)

fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=130)
colors = ["#dc2626" if v < 0 else "#059669" for v in coef_df["Standardized_Beta"]]
bars = ax.barh(coef_df["Band"], coef_df["Standardized_Beta"], color=colors, edgecolor="#1e293b", height=0.68)
ax.axvline(0, color="#334155", lw=1)
ax.set_xlabel("Standardized Ridge Coefficient (β)")
ax.set_title("Standardized Coefficients of 10-Band 25 m Ridge (α = 3.0)", fontsize=10, fontweight="bold")
for bar, v in zip(bars, coef_df["Standardized_Beta"]):
    offset = 0.4 if v >= 0 else -0.4
    ha = "left" if v >= 0 else "right"
    ax.text(v + offset, bar.get_y() + bar.get_height()/2, f"{v:+.2f}", va="center", ha=ha, fontsize=8.5, fontweight="bold")
ax.set_xlim(-16, 18)
plt.tight_layout()
plt.show()""",
        id="s3-1-code",
    ),
    new_markdown_cell(
        """### Step 3.2 — Greedy Forward Feature Selection (Band တစ်ခုချင်းစီ ထပ်ပေါင်းပြီး $R^2$ တိုးလာပုံ စစ်ဆေးခြင်း)

`NDVI` တစ်ခုတည်း သုံးလျှင် Spatial CV $R^2$ ဘယ်လောက်ရသလဲ၊ ကျန်တဲ့ SWIR (`B12, B11`) နဲ့ Red-Edge (`B7, B5`) band တွေ တစ်ဆင့်ချင်း ထပ်ပေါင်းထည့်လိုက်တဲ့အခါ $R^2$ ဘယ်လို တက်လာသလဲ ဆိုတာကို စစ်ဆေးကြည့်ပါမည်။""",
        id="s3-2-md",
    ),
    new_code_cell(
        """remaining = list(S2_25M_COLS)
selected = []
forward_rows = []

X_all = train_df[S2_25M_COLS]
y_all = train_df["gvi_value"].to_numpy(float)
groups_all = train_df["spatial_cluster"].to_numpy(int)

for step in range(1, 6):
    best_col, best_r2, best_rmse = None, -1e9, None
    for cand in remaining:
        cols_try = selected + [cand]
        X_try = train_df[cols_try].to_numpy(float)
        r2s, rmses = [], []
        for tr_i, te_i in GroupKFold(n_splits=5).split(X_try, y_all, groups_all):
            m = make_pipeline(StandardScaler(), Ridge(alpha=3.0)).fit(X_try[tr_i], y_all[tr_i])
            p = np.clip(m.predict(X_try[te_i]), 0.0, 100.0)
            r2s.append(r2_score(y_all[te_i], p))
            rmses.append(np.sqrt(mean_squared_error(y_all[te_i], p)))
        if np.mean(r2s) > best_r2:
            best_r2 = float(np.mean(r2s))
            best_rmse = float(np.mean(rmses))
            best_col = cand
    selected.append(best_col)
    remaining.remove(best_col)
    forward_rows.append({
        "Step": step,
        "Added_Band": best_col.replace("_b25", ""),
        "Active_Subset": ", ".join(c.replace("_b25", "") for c in selected),
        "Spatial_CV_R2": best_r2,
        "Spatial_CV_RMSE": best_rmse,
    })

forward_rows.append({
    "Step": 10,
    "Added_Band": "(Full 10-band set)",
    "Active_Subset": ", ".join(BANDS),
    "Spatial_CV_R2": cv_m1_ridge["Spatial_CV_R2"],
    "Spatial_CV_RMSE": cv_m1_ridge["Spatial_CV_RMSE"],
})

display(pd.DataFrame(forward_rows).round(3))""",
        id="s3-2-code",
    ),
    new_markdown_cell(
        """### Step 3.3 — Non-Linear Tree Ensembles (`Random Forest` နှင့် `LightGBM`) ကို Train လုပ်ပြီး `Ridge` နှင့် နှိုင်းယှဉ်ခြင်း

ယခု တူညီသော 25 m Sentinel-2 band ၁၀ ခုပေါ်တွင် **`Random Forest`** နှင့် **`LightGBM`** တို့ကို Train လုပ်ပြီး `Ridge` နှင့် နှိုင်းယှဉ်ကြည့်ပါမည်—
- **သတိပြုရန် အချက်:** `Random_CV_R2` (Buffer ချင်းထပ်နေသော Random Split) တွင် `Random Forest` (`0.595`) နှင့် `LightGBM` (`0.588`) တို့က `Ridge` (`0.548`) ထက် မြင့်သယောင် ရှိသော်လည်း၊
- **Leakage ကင်းရှင်းသော `Spatial_CV_R2`** တွင် `Random Forest` က `0.422` နှင့် `LightGBM` က `0.403` သို့ ပြုတ်ကျသွားပြီး **`Ridge (α=3.0)` (`0.473`)** က အသာစီး ရရှိပါသည်။""",
        id="s3-3-md",
    ),
    new_code_cell(
        """from sklearn.ensemble import RandomForestRegressor
import lightgbm as lgb

m1_rf_fn = lambda: RandomForestRegressor(
    n_estimators=200, max_depth=12, min_samples_leaf=5, max_features=0.8, random_state=42, n_jobs=-1
)
m1_lgb_fn = lambda: lgb.LGBMRegressor(
    n_estimators=200, num_leaves=31, learning_rate=0.03, min_child_samples=10,
    subsample=0.7, colsample_bytree=0.9, random_state=42, n_jobs=1, verbosity=-1
)

cv_m1_sub5, field_m1_sub5, pred_va_m1_sub5 = evaluate_model(
    m1_ridge_fn, ["NDVI_b25", "B12_b25", "B11_b25", "B7_b25", "B5_b25"],
    train_df, val_df, model_name="M1: Ridge (α=3.0, 5-band subset)"
)
cv_m1_rf, field_m1_rf, pred_va_m1_rf = evaluate_model(
    m1_rf_fn, S2_25M_COLS, train_df, val_df, model_name="M1: Random Forest (10 S2 bands)"
)
cv_m1_lgb, field_m1_lgb, pred_va_m1_lgb = evaluate_model(
    m1_lgb_fn, S2_25M_COLS, train_df, val_df, model_name="M1: LightGBM (10 S2 bands)"
)

m1_cv_summary_df = clean_cv_df([cv_m1_ridge, cv_m1_sub5, cv_m1_rf, cv_m1_lgb])
m1_field_all_df = pd.concat([field_m1_ridge, field_m1_sub5, field_m1_rf, field_m1_lgb], ignore_index=True)

display(Markdown("#### Method 1 (Sentinel-2 Only) — Model Tournament Summary"))
display(m1_cv_summary_df.round(3))""",
        id="s3-3-code",
    ),
    new_markdown_cell(
        """### Step 3.4 — Method 1 ၏ အားနည်းချက်ကို ရှာဖွေခြင်း (Why Near-GSV $\\le 50\\text{ m}$ has $R^2 = 0.337$?)

Method 1 (`10-band S2 Ridge`) သည် GSV မရောက်သော ကျောင်းဝင်းအတွင်းပိုင်း (`GSV Gap > 50 m`, $n=32$) တွင် **$R^2 = 0.574$ ($r = 0.780$)** အထိ ကောင်းမွန်သော်လည်း၊ လမ်းဘေးအနီး (`Near GSV <= 50 m`, $n=47$) တွင် **$R^2 = 0.337$** သာ ရရှိပါသည်။

အောက်ပါ Scatter Plot နှင့် အမှားအကြီးဆုံး (Top Over-Predicted) နေရာများကို စစ်ဆေးကြည့်သောအခါ—
- ဂြိုဟ်တုက အပေါ်စီးက ကြည့်သဖြင့် သစ်ပင်အုပ် (`NDVI`) မြင့်သော နေရာများကို GVI မြင့်မည်ဟု ခန့်မှန်းသော်လည်း၊
- မြေပြင်တွင် အဆောက်အအုံနံရံများ၊ ကားပါကင်များနှင့် အမိုးပါသော လူသွားလမ်းများက လူ့မျက်စိမြင်ကွင်းကို ကွယ်ထားသဖြင့် (`Street Canyon / Building Occlusion`) မော်ဒယ်က `+18%` မှ `+25%` အထိ ပိုခန့်မှန်းမိနေကြောင်း တွေ့ရပါသည်။
- **ဒါကြောင့် Step 4 မှာ အဲဒီ အဆောက်အအုံနဲ့ ကားပါကင် ကွယ်မှုကို တိုင်းတာပေးမယ့် Built-up Indices နဲ့ OpenStreetMap Features တွေကို ထပ်ပေါင်းထည့်ပါမယ်!**""",
        id="s3-4-md",
    ),
    new_code_cell(
        """val_diag = val_df[["group_id", "stratum", "nearest_gsv_dist_m", "gvi_value", "NDVI_b25"]].copy()
val_diag["predicted_m1_ridge"] = pred_va_m1_ridge
val_diag["residual_m1"] = val_diag["predicted_m1_ridge"] - val_diag["gvi_value"]

print("--- Method 1 မှ အမှားအကြီးဆုံး ပိုခန့်မှန်းမိသော (Top 6 Over-Predicted) Field Sites ---")
display(val_diag.sort_values("residual_m1", ascending=False).head(6).round(2))

# Scatter & Residual Plot for Method 1
is_gap = val_df["nearest_gsv_dist_m"].to_numpy(float) > 50.0
y_va = val_df["gvi_value"].to_numpy(float)
res_m1 = pred_va_m1_ridge - y_va

fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=130)

axes[0].plot([10, 100], [10, 100], "--", color="#444444", lw=1, label="1:1 line")
axes[0].scatter(y_va[~is_gap], pred_va_m1_ridge[~is_gap], s=38, facecolors="none", edgecolors="#0072B2", linewidths=1.4,
                label="Near GSV <=50m (n=47): R² = 0.337")
axes[0].scatter(y_va[is_gap], pred_va_m1_ridge[is_gap], s=42, c="#D55E00", alpha=0.88, edgecolors="white", linewidths=0.5,
                label="GSV Gap >50m (n=32): R² = 0.574")
axes[0].set_xlim(10, 100); axes[0].set_ylim(10, 100); axes[0].set_aspect("equal")
axes[0].set_xlabel("Observed Field GVI (%)"); axes[0].set_ylabel("Predicted GVI (%)")
axes[0].set_title("(a) Method 1 Field Scatter (All R² = 0.473, RMSE = 13.73%)", fontsize=9.8, fontweight="bold")
axes[0].legend(loc="lower right", fontsize=8.2)

axes[1].axhline(0, color="#334155", lw=1)
axes[1].scatter(pred_va_m1_ridge[~is_gap], res_m1[~is_gap], s=38, facecolors="none", edgecolors="#0072B2", linewidths=1.4, label="Near GSV <=50m")
axes[1].scatter(pred_va_m1_ridge[is_gap], res_m1[is_gap], s=42, c="#D55E00", alpha=0.88, edgecolors="white", linewidths=0.5, label="GSV Gap >50m")
axes[1].set_xlabel("Predicted GVI (%)"); axes[1].set_ylabel("Residual (Predicted − Field GVI, %)")
axes[1].set_title("(b) Method 1 Residuals (Notice +15% to +25% Over-Prediction Near Buildings)", fontsize=9.5, fontweight="bold")
axes[1].legend(loc="lower left", fontsize=8.2)

plt.tight_layout()
plt.show()""",
        id="s3-4-code",
    ),
    # ==================== STEP 4 ====================
    new_markdown_cell(
        """---
## Step 4: ဒုတိယနည်းလမ်းအတွက် Feature အသစ်များ တွက်ထုတ်ခြင်း (Feature Engineering: Built-up Spectral Indices & OpenStreetMap Morphology)

Step 3.4 မှာ တွေ့ခဲ့ရတဲ့အတိုင်း ဂြိုဟ်တုက သစ်ပင်ထိပ်ဖျား (`nadir` view) ကိုသာ မြင်ရသဖြင့် အဆောက်အအုံနံရံ၊ ကားလမ်းနှင့် ကားပါကင်များက လူ့မျက်စိမြင်ကွင်းကို ကွယ်နေသော (`Street Canyon / Building Occlusion`) နေရာများတွင် အမှားကြီးနေပါသည်။
ဒါကို Coordinate (`lat/lon`) လုံးဝ မသုံးဘဲ ဖြေရှင်းရန် အောက်ပါ Feature အသစ်များကို တစ်ဆင့်ချင်း တည်ဆောက်ပါမည်—

### Step 4.1 — Sentinel-2 Built-Up Spectral Indices (`NDBI_b25` နှင့် `BSI_b25`) တွက်ထုတ်ခြင်း
ရှိပြီးသား 25 m Sentinel-2 band များထဲမှ အဆောက်အအုံခေါင်မိုး၊ ကွန်ကရစ်လမ်းသား နှင့် မြေပြောင်များကို ခွဲခြားပေးသည့် Normalized Spectral Indices (၂) ခုကို တွက်ထုတ်ပါသည်—
1. **Normalized Difference Built-up Index (`NDBI_b25`):**
   $$\\mathrm{NDBI}_{25\\text{m}} = \\frac{\\mathrm{B11}_{25\\text{m}} - \\mathrm{B8}_{25\\text{m}}}{\\mathrm{B11}_{25\\text{m}} + \\mathrm{B8}_{25\\text{m}}}$$
2. **Bare Soil / Building Index (`BSI_b25`):**
   $$\\mathrm{BSI}_{25\\text{m}} = \\frac{(\\mathrm{B11}_{25\\text{m}} + \\mathrm{B4}_{25\\text{m}}) - (\\mathrm{B8}_{25\\text{m}} + \\mathrm{B2}_{25\\text{m}})}{(\\mathrm{B11}_{25\\text{m}} + \\mathrm{B4}_{25\\text{m}}) + (\\mathrm{B8}_{25\\text{m}} + \\mathrm{B2}_{25\\text{m}})}$$""",
        id="s4-1-md",
    ),
    new_code_cell(
        """def add_spectral_built_indices(df: pd.DataFrame, sfx: str = "_b25") -> pd.DataFrame:
    out = df.copy()
    B2 = out[f"B2{sfx}"]
    B4 = out[f"B4{sfx}"]
    B8 = out[f"B8{sfx}"]
    B11 = out[f"B11{sfx}"]
    eps = 1e-6
    out["NDBI_b25"] = (B11 - B8) / (B11 + B8 + eps)
    out["BSI_b25"] = ((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2) + eps)
    return out

train_df = add_spectral_built_indices(train_df, "_b25")
val_df = add_spectral_built_indices(val_df, "_b25")

for col in ["NDBI_b25", "BSI_b25"]:
    r_tr = np.corrcoef(train_df[col], train_df["gvi_value"])[0, 1]
    r_va = np.corrcoef(val_df[col], val_df["gvi_value"])[0, 1]
    print(f"{col:10s} | Correlation with GSV GVI (n=1,610): r = {r_tr:+.3f} | Correlation with Field GVI (n=79): r = {r_va:+.3f}")

display(train_df[["grid_id", "gvi_value", "NDVI_b25", "NDBI_b25", "BSI_b25"]].head().round(3))""",
        id="s4-1-code",
    ),
    new_markdown_cell(
        """### Step 4.2 — `colab_data/cmu_osm_all.json` မှ OpenStreetMap အဆောက်အအုံ၊ လမ်း နှင့် ကားပါကင် Layers များကို 1 m UTM Grid သို့ ပြောင်းခြင်း

`colab_data/cmu_osm_all.json` ဖိုင်ထဲတွင် CMU ကျောင်းဝင်းနှင့် ပတ်ဝန်းကျင်ရှိ OpenStreetMap elements ပေါင်း **28,273 ခု** ပါဝင်ပါသည်။
၎င်းထဲမှ—
- အဆောက်အအုံ Polygons (`building=*`): **1,544 ခု**
- ကားလမ်းမကြီး (`highway=primary/secondary/tertiary/residential/unclassified/busway`): **466 ခု** (အကျယ် 10 m)
- လမ်းသွယ် (`highway=service`): **524 ခု** (အကျယ် 6 m)
- ကားပါကင် Polygons (`amenity=parking*`): **388 ခု**
- အားကစားကွင်း Polygons (`leisure=pitch/stadium*`): **58 ခု**
- ပန်းခြံ/မြက်ခင်း/သစ်တော Polygons (`landuse/natural/leisure`): **117 ခု**

တို့ကို ဆွဲထုတ်ပြီး **UTM Zone 47N (`EPSG:32647`) $1\\text{ m} \\times 1\\text{ m}$ Raster Mask** အဖြစ် ပြောင်းလဲကာ ပုံဆွဲကြည့်ပါမည်။""",
        id="s4-2-md",
    ),
    new_code_cell(
        """import json
import geopandas as gpd
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from scipy.signal import fftconvolve
from shapely.geometry import LineString, Polygon

UTM = "EPSG:32647"
campus_df = pd.read_csv(DATA_DIR / "campus_gvi_predicted_202210_202303.csv")

osm_data = json.loads((DATA_DIR / "cmu_osm_all.json").read_text())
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

print(f"Parsed OSM features: Buildings = {len(bldg_polys)}, Major roads = {len(major_roads)}, Service roads = {len(service_roads)}, Parking = {len(parking_polys)}, Pitches = {len(pitch_polys)}, Green spaces = {len(green_polys)}")

# Create 1m x 1m UTM grid covering the entire campus + 150m margin
pts_all = gpd.GeoSeries(
    gpd.points_from_xy(
        np.concatenate([campus_df["lon"], train_df["lon"], val_df["lon"]]),
        np.concatenate([campus_df["lat"], train_df["lat"], val_df["lat"]]),
    ),
    crs="EPSG:4326",
).to_crs(UTM)

res = 1.0  # 1 meter per pixel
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

# Impervious surface mask = union of buildings, roads, parking lots, and sports pitches
imperv_mask = np.clip(bldg_mask + park_mask + pitch_mask + major_mask + serv_mask, 0, 1)

# Euclidean distance (m) to the nearest building footprint
dist_bldg_grid = distance_transform_edt(1 - bldg_mask) * res

# Visualize the 1m UTM OSM raster layers
fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), dpi=130)
axes[0].imshow(bldg_mask, cmap="Greys", origin="upper")
axes[0].set_title(f"(a) OSM Building Footprints\\n({len(bldg_polys)} buildings on 1 m UTM grid)", fontsize=9.5, fontweight="bold")
axes[0].axis("off")

axes[1].imshow(imperv_mask, cmap="OrRd", origin="upper")
axes[1].set_title("(b) Total Impervious Surface Mask\\n(Buildings + Roads + Parking + Pitches)", fontsize=9.5, fontweight="bold")
axes[1].axis("off")

im2 = axes[2].imshow(np.minimum(dist_bldg_grid, 150.0), cmap="viridis", origin="upper")
axes[2].set_title("(c) Distance to Nearest Building (m)\\n(Euclidean Distance Transform)", fontsize=9.5, fontweight="bold")
axes[2].axis("off")
fig.colorbar(im2, ax=axes[2], fraction=0.04, pad=0.02, label="Meters (capped at 150 m)")

plt.tight_layout()
plt.show()""",
        id="s4-2-code",
    ),
    new_markdown_cell(
        """### Step 4.3 — 25 m / 50 m Circular Disk Convolution ဖြင့် အမှတ်တိုင်းအတွက် OSM Morphology Features တွက်ထုတ်ခြင်း

အပေါ်က $1\\text{ m} \\times 1\\text{ m}$ Raster Mask ပေါ်တွင် အချင်းဝက် **25 m** နှင့် **50 m** စက်ဝိုင်း (`disk_mean`) ဖြင့် ပျမ်းမျှယူလိုက်သောအခါ အမှတ်တစ်ခုချင်းစီ၏ ပတ်လည်တွင် အဆောက်အအုံနှင့် ကွန်ကရစ် ဘယ်နှစ်ရာခိုင်နှုန်း ဖုံးလွှမ်းနေသလဲ ဆိုတာကို အတိအကျ ရရှိပါသည်—
- **`bldg_frac_25m`, `bldg_frac_50m`:** 25 m / 50 m အတွင်း အဆောက်အအုံ ဖုံးလွှမ်းမှုအချိုး ($0\\text{–}1$)
- **`imperv_frac_25m`, `imperv_frac_50m`:** 25 m / 50 m အတွင်း စုစုပေါင်း Impervious surface ဖုံးလွှမ်းမှုအချိုး ($0\\text{–}1$)
- **`log_dist_bldg`:** အနီးဆုံး အဆောက်အအုံနံရံသို့ မီတာအကွာအဝေး $\\ln(1 + \\min(d_{\\text{bldg}}, 300\\text{ m}))$
- **`green_frac_50m`, `major_rd_len_100m`:** 50 m အတွင်း ပန်းခြံ/မြက်ခင်းအချိုး နှင့် 100 m အတွင်း လမ်းမကြီးအချိုး
- **`s2_built_mean_35m`, `s2_built_mean_50m`:** Campus 10 m grid ($20,455$ cells) မှ ပတ်ဝန်းကျင် 35 m / 50 m built-up proxy""",
        id="s4-3-md",
    ),
    new_code_cell(
        """def disk_mean(mask: np.ndarray, r_m: float) -> np.ndarray:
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

# Campus 10m grid (20,455 cells) built-up proxy for 35m/50m neighborhood context
xy_campus = np.column_stack([campus_df["lon"].to_numpy(float) * LON_M, campus_df["lat"].to_numpy(float) * LAT_M])
tree_campus = cKDTree(xy_campus)
campus_ndbi = (campus_df["B11"] - campus_df["B8"]) / (campus_df["B11"] + campus_df["B8"] + 1e-6)
campus_built_proxy = ((campus_df["NDVI"] < 0.35) | (campus_ndbi > -0.05)).to_numpy(float)

def attach_osm_features(df: pd.DataFrame) -> pd.DataFrame:
    pts = gpd.GeoSeries(gpd.points_from_xy(df["lon"], df["lat"]), crs="EPSG:4326").to_crs(UTM)
    ix = np.clip(np.rint((pts.x.to_numpy(float) - xmin) / res).astype(int), 0, w - 1)
    iy = np.clip(np.rint((ymax - pts.y.to_numpy(float)) / res).astype(int), 0, h - 1)
    out = df.copy()
    for k, g in osm_grids.items():
        out[k] = g[iy, ix]
    xy = np.column_stack([out["lon"].to_numpy(float) * LON_M, out["lat"].to_numpy(float) * LAT_M])
    for radius in [35.0, 50.0]:
        neighbors = tree_campus.query_ball_point(xy, r=radius)
        out[f"s2_built_mean_{int(radius)}m"] = [
            campus_built_proxy[idx].mean() if len(idx) else 0.0 for idx in neighbors
        ]
    return out

train_df = attach_osm_features(train_df)
val_df = attach_osm_features(val_df)

OSM4_COLS = ["bldg_frac_25m", "imperv_frac_25m", "imperv_frac_50m", "log_dist_bldg"]
OSM7_COLS = ["bldg_frac_25m", "bldg_frac_50m", "imperv_frac_25m", "imperv_frac_50m", "log_dist_bldg", "green_frac_50m", "major_rd_len_100m"]

# Correlation table of new features with GSV GVI (n=1,610) and Field GVI (n=79)
corr_rows = []
for c in ["NDVI_b25", "NDBI_b25", "BSI_b25"] + OSM7_COLS + ["s2_built_mean_35m", "s2_built_mean_50m"]:
    corr_rows.append({
        "Feature": c,
        "Corr_with_Training_GSV_GVI (r, n=1610)": np.corrcoef(train_df[c], train_df["gvi_value"])[0, 1],
        "Corr_with_Field_GVI (r, n=79)": np.corrcoef(val_df[c], val_df["gvi_value"])[0, 1],
    })
display(pd.DataFrame(corr_rows).round(3))""",
        id="s4-3-code",
    ),
    # ==================== STEP 5 ====================
    new_markdown_cell(
        """---
## Step 5: ဒုတိယနည်းလမ်း — Sentinel-2 + OSM & Hybrid Ensemble ဖြင့် Train လုပ်ခြင်း (Method 2)

### Step 5.1 — `M2-A: Pure Linear Ridge (α=10.0)` (16 Features = 10 S2 + 2 BuiltIdx + 4 OSM) ဖြင့် Train လုပ်ခြင်း

ပထမဆုံးအနေနဲ့ Ensemble မသုံးသေးဘဲ **ရိုးရိုး Linear `Ridge (α=10.0)` တစ်ခုတည်း** ထဲသို့ Built-up Indices ၂ ခု (`BSI_b25, NDBI_b25`) နဲ့ OSM Features ၄ ခု (`bldg_frac_25m, imperv_frac_25m, imperv_frac_50m, log_dist_bldg`) စုစုပေါင်း **Feature ၁၆ ခု** ထည့်ပြီး Train ကြည့်ပါမည်။""",
        id="s5-1-md",
    ),
    new_code_cell(
        """FEAT_16_COLS = S2_25M_COLS + ["BSI_b25", "NDBI_b25"] + OSM4_COLS
print(f"Method 2 Feature Set (16 features): {FEAT_16_COLS}\\n")

m2_ridge_fn = lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0))
cv_m2_ridge, field_m2_ridge, pred_va_m2_ridge = evaluate_model(
    m2_ridge_fn, FEAT_16_COLS, train_df, val_df, model_name="M2-A: S2+BuiltIdx+4OSM — Ridge (α=10)"
)

display(Markdown("#### `M2-A: S2+BuiltIdx+4OSM Ridge (α=10)` — Cross-Validation Summary"))
display(clean_cv_df([cv_m1_ridge, cv_m2_ridge]).round(3))

display(Markdown("#### `M2-A: S2+BuiltIdx+4OSM Ridge (α=10)` — 2026 Field Validation Breakdown ($n=79$)"))
display(field_m2_ridge.round(3))""",
        id="s5-1-code",
    ),
    new_markdown_cell(
        """### Step 5.2 — `M2-B: Regularized Random Forest` နှင့် `M2-C: Hybrid Ensemble (0.65 Ridge + 0.35 RF)` တည်ဆောက်ခြင်း

ဘာကြောင့် **`0.65 × Ridge(α=10.0) + 0.35 × RandomForest`** ပေါင်းစပ်မော်ဒယ် (Hybrid Ensemble) ကို သုံးသလဲ?
1. **`Ridge (α=10.0)` (အလေးချိန် 65%):** ဂြိုဟ်တု ရောင်စဉ်များ၏ နှစ်အလိုက်/ရာသီအလိုက် အပြောင်းအလဲတွင် မျဉ်းဖြောင့်အတိုင်း တည်ငြိမ်စွာ ခန့်မှန်းပေးပါသည်။
2. **`RandomForestRegressor` (အလေးချိန် 35%, `n_estimators=400, max_depth=8, min_samples_leaf=5, max_features=0.5`):** အဆောက်အအုံ ဖုံးလွှမ်းမှု (`bldg_frac_25m`) နှင့် သစ်ပင် (`NDVI`) တို့ကြားက Non-linear Threshold Interaction များကို ဖမ်းယူပေးပါသည်။

အောက်ပါ Cell တွင် `Random Forest` သီးသန့် (`M2-B`) နှင့် `0.65 Ridge + 0.35 RF` Hybrid Ensemble (`M2-C`) တို့ကို Train လုပ်ပြီး စစ်ဆေးကြည့်ပါမည်။""",
        id="s5-2-md",
    ),
    new_code_cell(
        """class HybridRidgeRF:
    \"\"\"Hybrid Linear–Tree Ensemble: 0.65 * Ridge(alpha=10.0) + 0.35 * Regularized RandomForest.\"\"\"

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


m2_rf_fn = lambda: RandomForestRegressor(
    n_estimators=400, max_depth=8, min_samples_leaf=5, max_features=0.5, random_state=42, n_jobs=-1
)

cv_m2_rf, field_m2_rf, pred_va_m2_rf = evaluate_model(
    m2_rf_fn, FEAT_16_COLS, train_df, val_df, model_name="M2-B: S2+BuiltIdx+4OSM — Random Forest"
)
# Combine M2-A (Ridge) and M2-B (RF) predictions directly (0.65 * Ridge + 0.35 * RF) without fitting RF a second time!
cv_m2_hyb, field_m2_hyb, pred_va_m2_hyb = blend_evaluated_models(
    cv_m2_ridge, pred_va_m2_ridge, cv_m2_rf, pred_va_m2_rf,
    train_df, val_df, w1=0.65, model_name="M2-C: S2+BuiltIdx+4OSM — Hybrid (0.65 Ridge + 0.35 RF)"
)

display(Markdown("#### `M2-C: Hybrid (0.65 Ridge + 0.35 RF)` — 2026 Field Validation Breakdown ($n=79$)"))
display(field_m2_hyb.round(3))""",
        id="s5-2-code",
    ),
    new_markdown_cell(
        """### Step 5.3 — Extended 19-Feature Context Set (`S2 + 35m/50m Context + 7 OSM`) စမ်းသပ်ခြင်း

25 m Sentinel-2 band ၁၀ ခုထဲသို့ ပတ်ဝန်းကျင် 35 m / 50 m built-up context (`s2_built_mean_35m, s2_built_mean_50m`) နှင့် OSM Features ၇ ခု (`OSM7_COLS`) စုစုပေါင်း **Feature ၁၉ ခု** ထည့်သွင်းလိုက်သောအခါ—
- **Spatial 5-Fold GroupKFold CV $R^2$ သည် `0.537` (`RMSE = 8.47%`)** အထိ ရောက်ရှိပြီး၊
- **GSV-Free Gap ($> 50\\text{ m}$) Field Validation $R^2$ သည် `0.720` (`RMSE = 11.03%`)** အထိ တက်သွားပါသည်။""",
        id="s5-3-md",
    ),
    new_code_cell(
        """FEAT_19_COLS = S2_25M_COLS + ["s2_built_mean_35m", "s2_built_mean_50m"] + OSM7_COLS

cv_m2_ext_ridge, field_m2_ext_ridge, pred_va_m2_ext_ridge = evaluate_model(
    lambda: make_pipeline(StandardScaler(), Ridge(alpha=3.0)),
    FEAT_19_COLS, train_df, val_df, model_name="M2-D: S2+Context+7OSM — Ridge (α=3, 19 feats)"
)
cv_m2_ext_r10, _, pred_va_m2_ext_r10 = evaluate_model(
    lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
    FEAT_19_COLS, train_df, val_df, model_name="M2-D10: S2+Context+7OSM — Ridge (α=10, 19 feats)"
)
cv_m2_ext_rf, _, pred_va_m2_ext_rf = evaluate_model(
    m2_rf_fn, FEAT_19_COLS, train_df, val_df, model_name="M2-RF19"
)
cv_m2_ext_hyb, field_m2_ext_hyb, pred_va_m2_ext_hyb = blend_evaluated_models(
    cv_m2_ext_r10, pred_va_m2_ext_r10, cv_m2_ext_rf, pred_va_m2_ext_rf,
    train_df, val_df, w1=0.65, model_name="M2-E: S2+Context+7OSM — Hybrid (19 feats)"
)

m2_cv_summary_df = clean_cv_df([cv_m2_ridge, cv_m2_rf, cv_m2_hyb, cv_m2_ext_ridge, cv_m2_ext_hyb])
display(Markdown("#### Method 2 (Sentinel-2 + OSM) — All Configurations Summary"))
display(m2_cv_summary_df.round(3))""",
        id="s5-3-code",
    ),
    # ==================== STEP 6 ====================
    new_markdown_cell(
        """---
## Step 6: Method 1 (Sentinel-2 သီးသန့်) နှင့် Method 2 (Sentinel-2 + OSM) တိုက်ရိုက် နှိုင်းယှဉ်ချက် (Head-to-Head Evaluation)

### Step 6.1 — တိုးတက်မှုပမာဏ (`ΔR²`, `ΔRMSE`, `ΔMAE`) ဇယားဖြင့် နှိုင်းယှဉ်ခြင်း
Method 1 (`10-band S2 Ridge α=3.0`) နဲ့ Method 2 (`S2+BuiltIdx+4OSM Ridge α=10.0` နှင့် `Hybrid 0.65 Ridge + 0.35 RF`) တို့ကို Stratum တစ်ခုချင်းစီအလိုက် ဘေးချင်းယှဉ် နှိုင်းယှဉ်ကြည့်ပါမည်။""",
        id="s6-1-md",
    ),
    new_code_cell(
        """# 1. Head-to-Head Field Validation Table
comp_field_df = pd.concat([field_m1_ridge, field_m2_ridge, field_m2_hyb], ignore_index=True)
display(Markdown("#### (a) 2026 Field Validation ($n=79$) — Method 1 vs. Method 2 Detailed Comparison"))
display(comp_field_df.sort_values(["Stratum", "Model"]).reset_index(drop=True).round(3))

# 2. Exact Improvement Table (M2-C Hybrid minus M1 Baseline)
m1_s = field_m1_ridge.set_index("Stratum")
m2_s = field_m2_hyb.set_index("Stratum")
gain_table = pd.DataFrame({
    "M1_Baseline_R2": m1_s["R2"],
    "M2_S2_OSM_R2": m2_s["R2"],
    "Delta_R2 (Gain)": m2_s["R2"] - m1_s["R2"],
    "M1_Baseline_RMSE (%)": m1_s["RMSE"],
    "M2_S2_OSM_RMSE (%)": m2_s["RMSE"],
    "Delta_RMSE (%)": m2_s["RMSE"] - m1_s["RMSE"],
    "M1_Baseline_MAE (%)": m1_s["MAE"],
    "M2_S2_OSM_MAE (%)": m2_s["MAE"],
    "Delta_MAE (%)": m2_s["MAE"] - m1_s["MAE"],
})
display(Markdown("#### (b) Improvement Summary (`Method 2 S2+OSM Hybrid` minus `Method 1 S2-Only Baseline`)"))
display(gain_table.round(3))

# 3. Check how much the Top 6 Over-Predicted Building/Parking Sites improved in Method 2!
val_diag["bldg_frac_25m"] = val_df["bldg_frac_25m"]
val_diag["imperv_frac_25m"] = val_df["imperv_frac_25m"]
val_diag["predicted_m2_hyb"] = pred_va_m2_hyb
val_diag["residual_m2"] = val_diag["predicted_m2_hyb"] - val_diag["gvi_value"]
display(Markdown("#### (c) Step 3.4 တွင် အမှားအကြီးဆုံး ဖြစ်ခဲ့သော အဆောက်အအုံ/ပါကင်အနီး ၆ နေရာ၌ အမှား လျော့ကျသွားပုံ"))
display(val_diag.sort_values("residual_m1", ascending=False).head(6)[
    ["group_id", "stratum", "gvi_value", "bldg_frac_25m", "imperv_frac_25m", "predicted_m1_ridge", "predicted_m2_hyb", "residual_m1", "residual_m2"]
].round(2))""",
        id="s6-1-code",
    ),
    new_markdown_cell(
        """### Step 6.2 — Method 1 နှင့် Method 2 တို့၏ Scatter Plots နှင့် Residual Histograms (၄ ကွက်တွဲပုံ) ဘေးချင်းယှဉ် ဆွဲကြည့်ခြင်း""",
        id="s6-2-md",
    ),
    new_code_cell(
        """res_m2 = pred_va_m2_hyb - y_va

fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.6), dpi=135)

# (a) Method 1 Scatter
ax = axes[0, 0]
ax.plot([10, 100], [10, 100], "--", color="#444444", lw=1)
ax.scatter(y_va[~is_gap], pred_va_m1_ridge[~is_gap], s=36, facecolors="none", edgecolors="#0072B2", linewidths=1.4,
           label=f"Near GSV <=50m (R²={r2_score(y_va[~is_gap], pred_va_m1_ridge[~is_gap]):.2f})")
ax.scatter(y_va[is_gap], pred_va_m1_ridge[is_gap], s=40, c="#D55E00", alpha=0.88, edgecolors="white", linewidths=0.5,
           label=f"GSV Gap >50m (R²={r2_score(y_va[is_gap], pred_va_m1_ridge[is_gap]):.2f})")
ax.set_xlim(10, 100); ax.set_ylim(10, 100); ax.set_aspect("equal")
ax.set_xlabel("Observed Field GVI (%)"); ax.set_ylabel("Predicted GVI (%)")
ax.set_title(f"(a) Method 1: Sentinel-2 Only (Ridge α=3)\\nAll R² = {r2_score(y_va, pred_va_m1_ridge):.3f} | RMSE = {np.sqrt(mean_squared_error(y_va, pred_va_m1_ridge)):.2f}% | MAE = {mean_absolute_error(y_va, pred_va_m1_ridge):.2f}%", fontsize=9.8, fontweight="bold")
ax.legend(loc="lower right", fontsize=8.2)

# (b) Method 2 Scatter
ax = axes[0, 1]
ax.plot([10, 100], [10, 100], "--", color="#444444", lw=1)
ax.scatter(y_va[~is_gap], pred_va_m2_hyb[~is_gap], s=36, facecolors="none", edgecolors="#0072B2", linewidths=1.4,
           label=f"Near GSV <=50m (R²={r2_score(y_va[~is_gap], pred_va_m2_hyb[~is_gap]):.2f})")
ax.scatter(y_va[is_gap], pred_va_m2_hyb[is_gap], s=40, c="#D55E00", alpha=0.88, edgecolors="white", linewidths=0.5,
           label=f"GSV Gap >50m (R²={r2_score(y_va[is_gap], pred_va_m2_hyb[is_gap]):.2f})")
ax.set_xlim(10, 100); ax.set_ylim(10, 100); ax.set_aspect("equal")
ax.set_xlabel("Observed Field GVI (%)"); ax.set_ylabel("Predicted GVI (%)")
ax.set_title(f"(b) Method 2: Sentinel-2 + OSM (0.65 Ridge + 0.35 RF)\\nAll R² = {r2_score(y_va, pred_va_m2_hyb):.3f} | RMSE = {np.sqrt(mean_squared_error(y_va, pred_va_m2_hyb)):.2f}% | MAE = {mean_absolute_error(y_va, pred_va_m2_hyb):.2f}%", fontsize=9.8, fontweight="bold")
ax.legend(loc="lower right", fontsize=8.2)

# (c) Method 1 Residual Histogram
bins = np.linspace(-38, 30, 18)
ax = axes[1, 0]
ax.hist([res_m1[~is_gap], res_m1[is_gap]], bins=bins, stacked=True, color=["#0072B2", "#D55E00"], edgecolor="white", alpha=0.85, label=["Near GSV <=50m", "GSV Gap >50m"])
ax.axvline(0, color="#222", lw=1)
ax.axvline(res_m1.mean(), color="#b2182b", ls="--", lw=1.3, label=f"Mean {res_m1.mean():+.2f}% (SD {res_m1.std(ddof=1):.2f}%)")
ax.set_xlabel("Residual (Predicted − Field GVI, %)"); ax.set_ylabel("Field Sites")
ax.set_title("(c) Method 1 Residual Distribution (n = 79)", fontsize=9.8, fontweight="bold")
ax.legend(loc="upper left", fontsize=8.2)

# (d) Method 2 Residual Histogram
ax = axes[1, 1]
ax.hist([res_m2[~is_gap], res_m2[is_gap]], bins=bins, stacked=True, color=["#0072B2", "#D55E00"], edgecolor="white", alpha=0.85, label=["Near GSV <=50m", "GSV Gap >50m"])
ax.axvline(0, color="#222", lw=1)
ax.axvline(res_m2.mean(), color="#b2182b", ls="--", lw=1.3, label=f"Mean {res_m2.mean():+.2f}% (SD {res_m2.std(ddof=1):.2f}%)")
ax.set_xlabel("Residual (Predicted − Field GVI, %)"); ax.set_ylabel("Field Sites")
ax.set_title("(d) Method 2 (S2 + OSM) Residual Distribution (n = 79)", fontsize=9.8, fontweight="bold")
ax.legend(loc="upper left", fontsize=8.2)

plt.tight_layout()
plt.show()""",
        id="s6-2-code",
    ),
    # ==================== STEP 7 ====================
    new_markdown_cell(
        """---
## Step 7: Baseline စာတမ်း (၃) စောင်၏ နည်းလမ်းများနှင့် CMU Dataset ပေါ်တွင် တိုက်ရိုက် နှိုင်းယှဉ်ချက် (Literature Benchmark)

### Step 7.1 — Baseline စာတမ်း (၃) စောင် (`Falchetta 2025`, `Duan 2025`, `Sun 2026`) အတွက် လိုအပ်သော Auxiliary Features များကို `colab_data/` မှ ချိတ်ဆက်ခြင်း
စာတမ်း (၃) စောင်လုံးရဲ့ Feature Sets နဲ့ ML Algorithms တွေကို ကျွန်တော်တို့ရဲ့ **CMU Dataset ($n=1,610$ CV နှင့် $n=79$ Field Validation) တစ်ခုတည်းပေါ်မှာ တိုက်ရိုက် Run နိုင်ဖို့** `colab_data/` ထဲက—
- `cmu_ml_training_enriched.csv` နှင့် `validation_features_enriched.csv` (`canopy_h, canopy_sd, tree_frac`)
- `cmu_ml_training_data.csv` (Year-median `yr_B2, yr_B3, yr_B4, yr_B8`)
- `FVC` (Duan et al., 2025), `LAI_proxy / SVF / SAR` (Sun et al., 2026), နှင့် `Polar Coordinates + 10-NN` (Falchetta & Hammad, 2025)

တို့ကို တွက်ချက်ပေါင်းစပ်ပါမည်။""",
        id="s7-1-md",
    ),
    new_code_cell(
        """from sklearn.linear_model import LinearRegression, Lasso
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import GradientBoostingRegressor

enr_tr = pd.read_csv(DATA_DIR / "cmu_ml_training_enriched.csv")[["grid_id", "canopy_h", "canopy_sd", "tree_frac", "elev", "slope"]]
yr_tr = pd.read_csv(DATA_DIR / "cmu_ml_training_data.csv")[["grid_id", "NDVI_b25", "B2_b25", "B3_b25", "B4_b25", "B8_b25"]].rename(
    columns=lambda c: c if c == "grid_id" else f"yr_{c}"
)
tr_bench = train_df.merge(enr_tr, on="grid_id", how="left").merge(yr_tr, on="grid_id", how="left")
for c in ["canopy_h", "canopy_sd"]:
    tr_bench[c] = tr_bench[c].fillna(tr_bench[c].median())

va_enr = pd.read_csv(DATA_DIR / "validation_features_enriched.csv")[["group_id", "canopy_h", "canopy_sd", "tree_frac", "elev", "slope"]]
va_bench = val_df.merge(va_enr, on="group_id", how="left")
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

print("Prepared benchmark tables for all 3 baseline papers + our methods!")""",
        id="s7-1-code",
    ),
    new_markdown_cell(
        """### Step 7.2 — စာတမ်း (၃) စောင်လုံး၏ နည်းလမ်းများနှင့် ကျွန်တော်တို့၏ နည်းလမ်းများ (စုစုပေါင်း မော်ဒယ် ၁၇ ခု) ကို CMU Dataset ပေါ်တွင် တိုက်ရိုက် Run ၍ နှိုင်းယှဉ်ခြင်း""",
        id="s7-2-md",
    ),
    new_code_cell(
        """class OrdinaryKrigingBaseline:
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
]

y_tr_b = tr_bench["gvi_value"].to_numpy(float)
y_va_b = va_bench["gvi_value"].to_numpy(float)
groups_b = tr_bench["spatial_cluster"].to_numpy(int)
dist_va_b = va_bench["nearest_gsv_dist_m"].to_numpy(float)
mask_near_b = dist_va_b <= 50.0
mask_gap_b = dist_va_b > 50.0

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
    for tr_i, te_i in GroupKFold(n_splits=5).split(X_t, y_tr_b, groups_b):
        p = np.clip(model_factory().fit(X_t[tr_i], y_tr_b[tr_i]).predict(X_t[te_i]), 0, 100)
        s_r2.append(r2_score(y_tr_b[te_i], p))
        s_rmse.append(np.sqrt(mean_squared_error(y_tr_b[te_i], p)))
        s_mae.append(mean_absolute_error(y_tr_b[te_i], p))

    r_r2 = []
    for tr_i, te_i in KFold(n_splits=5, shuffle=True, random_state=42).split(X_t, y_tr_b):
        p = np.clip(model_factory().fit(X_t[tr_i], y_tr_b[tr_i]).predict(X_t[te_i]), 0, 100)
        r_r2.append(r2_score(y_tr_b[te_i], p))

    p_val = np.clip(model_factory().fit(X_t, y_tr_b).predict(X_v), 0, 100)
    bench_rows.append({
        "Paper_Framework": paper,
        "Method_Algorithm": alg_name,
        "Feats": len(cols),
        "Random_CV_R2": float(np.mean(r_r2)),
        "Spatial_CV_R2": float(np.mean(s_r2)),
        "Spatial_CV_RMSE": float(np.mean(s_rmse)),
        "Spatial_CV_MAE": float(np.mean(s_mae)),
        "Field_All_R2 (n=79)": float(r2_score(y_va_b, p_val)),
        "Field_All_RMSE": float(np.sqrt(mean_squared_error(y_va_b, p_val))),
        "Field_All_MAE": float(mean_absolute_error(y_va_b, p_val)),
        "Field_Near50m_R2 (n=47)": float(r2_score(y_va_b[mask_near_b], p_val[mask_near_b])),
        "Field_Gap50m_R2 (n=32)": float(r2_score(y_va_b[mask_gap_b], p_val[mask_gap_b])),
        "Field_Gap50m_RMSE": float(np.sqrt(mean_squared_error(y_va_b[mask_gap_b], p_val[mask_gap_b]))),
    })

# Append our already-evaluated Step 3 & Step 5 models (no need to re-fit them a second time!)
for paper_lbl, alg_lbl, cv_d, f_tab in [
    ("4. This Study (Method 1)", "Baseline Ridge (α=3.0, 10 Full S2 Bands)", cv_m1_ridge, field_m1_ridge),
    ("4. This Study (Method 2A)", "S2 (10 bands) + BuiltIdx + 4 OSM — Ridge (α=10.0)", cv_m2_ridge, field_m2_ridge),
    ("4. This Study (Method 2B)", "S2 (10 bands) + BuiltIdx + 4 OSM — Hybrid (0.65 Ridge + 0.35 RF)", cv_m2_hyb, field_m2_hyb),
    ("4. This Study (Method 2C)", "S2 (10 bands) + Context + 7 OSM — Hybrid (19 feats)", cv_m2_ext_hyb, field_m2_ext_hyb),
    ("4. This Study (Method 2D)", "S2 (10 bands) + Context + 7 OSM — Ridge (α=3.0, 19 feats)", cv_m2_ext_ridge, field_m2_ext_ridge),
]:
    bench_rows.append({
        "Paper_Framework": paper_lbl,
        "Method_Algorithm": alg_lbl,
        "Feats": cv_d["Features"],
        "Random_CV_R2": cv_d["Random_CV_R2"],
        "Spatial_CV_R2": cv_d["Spatial_CV_R2"],
        "Spatial_CV_RMSE": cv_d["Spatial_CV_RMSE"],
        "Spatial_CV_MAE": cv_d["Spatial_CV_MAE"],
        "Field_All_R2 (n=79)": f_tab.loc[0, "R2"],
        "Field_All_RMSE": f_tab.loc[0, "RMSE"],
        "Field_All_MAE": f_tab.loc[0, "MAE"],
        "Field_Near50m_R2 (n=47)": f_tab.loc[1, "R2"],
        "Field_Gap50m_R2 (n=32)": f_tab.loc[2, "R2"],
        "Field_Gap50m_RMSE": f_tab.loc[2, "RMSE"],
    })

cmu_direct_benchmark_df = pd.DataFrame(bench_rows)
display(Markdown("#### Direct Same-Dataset Benchmark Table ($n=1,610$ CV & $n=79$ Field Validation)"))
display(cmu_direct_benchmark_df.round(3))""",
        id="s7-2-code",
    ),
    new_markdown_cell(
        """### Step 7.3 — စာတမ်း (၃) စောင်၏ နည်းလမ်းများနှင့် ကျွန်တော်တို့၏ နည်းလမ်းများကို Bar Chart ဖြင့် နှိုင်းယှဉ်ကြည့်ခြင်း""",
        id="s7-3-md",
    ),
    new_code_cell(
        """plot_df = cmu_direct_benchmark_df[cmu_direct_benchmark_df["Method_Algorithm"] != "Ordinary Kriging (GSV Spatial Interpolation only)"].copy()
short_names = [
    f"{r.Paper_Framework.split('.')[1].strip().split('(')[0].strip()}: {r.Method_Algorithm.split('(')[0].strip()}"
    for r in plot_df.itertuples()
]

fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), dpi=135, sharey=True)
y_idx = np.arange(len(plot_df))
bar_h = 0.38

axes[0].barh(y_idx + bar_h/2, plot_df["Random_CV_R2"], height=bar_h, color="#fca5a5", edgecolor="#991b1b", lw=0.5, label="Random 5-Fold CV R² (with overlap leakage)")
axes[0].barh(y_idx - bar_h/2, plot_df["Spatial_CV_R2"], height=bar_h, color="#0284c7", edgecolor="#0f172a", lw=0.6, label="Spatial 5-Fold GroupKFold CV R² (leakage-free)")
axes[0].set_yticks(y_idx)
axes[0].set_yticklabels(short_names, fontsize=8.5)
axes[0].set_xlim(0, 0.80)
axes[0].set_xlabel("Cross-Validation R² on CMU GSV Dataset (n = 1,610)", fontsize=9.5, fontweight="bold")
axes[0].set_title("(a) Training Cross-Validation: Spatial CV vs. Random CV", fontsize=10, fontweight="bold")
axes[0].grid(axis="x", alpha=0.25)
axes[0].legend(loc="lower right", fontsize=8)

axes[1].barh(y_idx + bar_h/2, plot_df["Field_All_R2 (n=79)"], height=bar_h, color="#10b981", edgecolor="#0f172a", lw=0.6, label="All Field Sites R² (n = 79)")
axes[1].barh(y_idx - bar_h/2, plot_df["Field_Gap50m_R2 (n=32)"], height=bar_h, color="#f59e0b", edgecolor="#0f172a", lw=0.6, label="GSV-Free Gap >50 m R² (n = 32)")
axes[1].set_xlim(0, 0.80)
axes[1].set_xlabel("2026 Independent Smartphone Field Validation R² (n = 79)", fontsize=9.5, fontweight="bold")
axes[1].set_title("(b) Independent Field Validation: All Sites vs. >50 m Gaps", fontsize=10, fontweight="bold")
axes[1].grid(axis="x", alpha=0.25)
axes[1].legend(loc="lower right", fontsize=8)

plt.tight_layout()
plt.show()""",
        id="s7-3-code",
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
