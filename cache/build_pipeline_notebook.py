"""Rebuild cmu_gvi_pipeline.ipynb so each script is shown and not executed."""

import re
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path("/Users/ttw/development/GVI")


def script_markdown(name: str, note: str) -> str:
    text = (ROOT / name).read_text()
    text = re.sub(
        r'MAPBOX_TOKEN = \(\s*"[^"]+"\s*"[^"]+"\s*\)',
        'MAPBOX_TOKEN = "<loaded from create_cmu_gvi_map.py>"',
        text,
    )
    return (
        f"### `{name}`\n\n"
        f"{note}\n\n"
        "ဒီကုဒ်ကို ဒီ notebook မှာ မ run ပါ။ အောက်က ရလဒ်က ဒီကုဒ်က ထုတ်ပြီးသား ဖိုင်ပါ။\n\n"
        f"```python\n{text.rstrip()}\n```\n"
    )


INTRO = """# CMU Green View Index pipeline — Paper, Code & Data Master Guide

Chiang Mai University campus အတွက် street-view GVI နဲ့ Sentinel-2 + OpenStreetMap (`M2-C Hybrid`) ခန့်မှန်းချက် ပရောဂျက်တစ်ခုလုံးရဲ့ **ကုဒ်၊ ဒေတာ မှီခိုမှု (dependencies) နဲ့ စာမူ (Paper) တွဲဖက်လမ်းညွှန် (အဆင့် ၁ မှ ၁၄)** ဖြစ်ပါတယ်။

အဆင့်တစ်ခုစီမှာ အဖြေထွက်အောင် ရေးထားတဲ့ `.py` ကုဒ်အပြည့်အစုံကို အရင် ပြပါတယ်။ ဒီ notebook က အဲ့ဒီ upstream ကုဒ်အကြီးတွေကို ပြန် မ run ဘဲ၊ အဖြေကို ရှိပြီးသား locked CSV နဲ့ ပုံဖိုင်တွေကနေ ဆွဲထုတ်ပြပါတယ်။

Mapbox token နဲ့ API key ကို ဒီဖိုင်ထဲ မထည့်ပါ။ မြေပုံ script တွေက `create_cmu_gvi_map.py` နဲ့ `api_key.py` ကနေ ဖတ်ပါတယ်။
"""

PAPER_MAP = """## 1. စာမူ အခန်းလိုက် ကြည့်ရမည့် ကုဒ်၊ Data လိုအပ်ချက် နှင့် Revision လမ်းညွှန်

### 1.1 စာမူ (Paper Section / Table / Figure) ↔ Python Script ↔ CSV မြေပုံ

| စာမူ အခန်း / ဇယား / ပုံ | ကြည့်ရမည့် Script (ဤ Notebook အဆင့်) | အခြေခံ Input / Output CSV နှင့် ပုံဖိုင် |
|---|---|---|
| **3.1 Study Area & 10 m Grid** (`20,455` cells, EPSG:32647, `fig_study_area`) | `create_cmu_grid.py` (Sec 2), `cache/reviewer_replay.py` (Sec 14) | `cmu_master_grid_polygon_10m.csv`, `paper/figures/fig_study_area.png` |
| **3.3.1 GSV & SegFormer-B5** (`1,610` cells, `6,436` imgs, middle-60%, `fig_gsv_gvi`) | `compute_gvi_segformer.py` (Sec 3), `create_cmu_gvi_map.py` | `cmu_gvi_final_results.csv`, `paper/figures/fig_gsv_gvi.png` |
| **3.3.2 Field Validation Design** (`80` stops → `79` GPS sites, `316` imgs, Near `47` / Gap `32`, `fig_field_sites`, `fig_middle60_crop`) | `extract_validation_gps.py`, `compute_validation_gvi.py`, `create_field_validation_map.py` (Sec 9), `create_middle60_figure.py` (Sec 11) | `validation_gps_groups.csv`, `validation_gvi.csv`, `validation_vs_model_month_matched.csv` |
| **3.4 Satellite Spectral Features** (±2 mo, `<40%` cloud, 25 m buffer, `tab:s2_features`) | `extract_sentinel_month_matched.py` (Sec 4), `compare_month_matched_ml.py` (Sec 5) | `cmu_ml_training_month_matched.csv`, `validation_sentinel_month_matched.csv` |
| **3.5 OSM Morphometrics** (1 m raster, FFT 25m/50m, EDT `log_dist_bldg`, `tab:osm_features`, `tab:unified_training`) | `create_s2_osm_outputs.py` (Sec 12) | `colab_data/cmu_osm_all.json`, `cmu_ml_training_s2_osm.csv` |
| **3.6 Spatial GroupKFold & Hybrid** (12 KMeans clusters, 5-fold, `0.65 Ridge + 0.35 RF`, `fig_spatial_cv`) | `create_spatial_cv_figure.py` (Sec 11), `create_s2_osm_outputs.py` (Sec 12) | `paper/figures/fig_spatial_cv.png` |
| **3.7 & 5.3 Falchetta Open Analogue** (`tab:triangulated_benchmark`: `0.330 / 0.578 / 0.662`) | `cache/run_falchetta_headtohead.py` (Sec 13) | `cache/cmu_falchetta_headtohead.csv` |
| **4.1 Spatial CV Results** (`tab:cv_results`: `0.473 / 0.477 / 0.448 / 0.487`) | `cache/run_falchetta_headtohead.py` (Sec 13) | `cache/cmu_falchetta_headtohead.csv` |
| **4.2 Field Validation Results** (`tab:field_validation`: `0.633 / 0.546 / 0.696`) | `cache/reviewer_replay.py` (`check`, Sec 14), မူရင်းထုတ်သည့် script: `create_s2_osm_outputs.py` (Sec 12) | **`validation_vs_model_s2_osm.csv`** (`predicted_gvi` ကော်လံ) |
| **4.3 Feature Importance** (`fig_feature_importance`: Ridge `+13.53, -7.88` + RF permutation) | `cache/reviewer_replay.py` (`figures`, Sec 14), `cmu_ml_feature_importance.csv` | `paper/figures/fig_feature_importance.png` |
| **4.4 Feature Ablations** (SWIR drop `0.473→0.423`, OSM-only `0.15`, `imperv_frac` drop `0.624→0.595`) | `cache/run_falchetta_ablation.py` (Sec 13) | `cache/cmu_falchetta_ablation.csv` |
| **4.5 Campus-Wide Map** (`20,455` cells, Oct 2022–Feb 2023, `fig_gap_map_*`) | `predict_campus_gvi_2022q4.py` (Sec 7), `create_s2_osm_outputs.py` (Sec 12), `cache/reviewer_replay.py` (Sec 14) | **`campus_gvi_predicted_s2_osm.csv`**, `paper/figures/fig_gap_map_{sentinel,full,zoom}.png` |

---

### 1.2 ပြန် Run ရာတွင် လိုအပ်သည့် Data နှင့် ရှေ့နောက်အစဉ် (3 Safety Tiers)

1. **✅ အဆင့် (က) SAFE — အချိန်မရွေး ပြန် Run နိုင်သော အပိုင်း (~21 MB CSV များသာ လိုသည်၊ GEE/GSV/GPU မလိုပါ):**
   - `python3 cache/reviewer_replay.py check` (~5 sec) — စာမူကိန်းဂဏန်းများနှင့် CSV ကိုက်/မကိုက် စစ်ဆေးခြင်း။
   - `python3 cache/reviewer_replay.py tables` (~2 min) — `run_falchetta_headtohead.py` နှင့် `run_falchetta_ablation.py` ကို locked CSV များပေါ်တွင် ပြန် fit ခြင်း။
   - `python3 cache/reviewer_replay.py figures` (~30 sec) — `fig_feature_importance.png` နှင့် `fig_gap_map_{sentinel,full,zoom}.png` ပြန်ဆွဲခြင်း။
   - `cmu_gvi_step_by_step_tutorial.ipynb` — `colab_data/` ကနေ အဆင့် ၁ မှ ၁၀ အထိ တွက်ချက်ပြသခြင်း။
2. **⚠️ အဆင့် (ခ) MEDIUM — အပို Tile Cache သို့မဟုတ် ဓာတ်ပုံဖိုင် လိုအပ်သော ပုံထုတ် Scripts (ကိန်းဂဏန်း မပြောင်းပါ):**
   - `python3 cache/reviewer_replay.py maps` — `cache/map_tiles/` (သို့) Mapbox token + `cmu_campus_boundary.json` လိုအပ်သည်။
   - `python3 create_middle60_figure.py` — `validation/*.jpg` (839 MB) + `SegFormer-B5` model weights လိုအပ်သည်။
3. **🔒 အဆင့် (ဂ) DO NOT RE-RUN — Reviewer က အသစ်ဆွဲခိုင်းခြင်း မရှိပါက လုံးဝ ပြန်မRun ရမည့် Upstream Scripts:**
   - `create_cmu_grid.py` (Sec 2), `download_images.py` / `compute_gvi_segformer.py` (`images/` 672 MB လိုသည်, Sec 3), `extract_sentinel_*.py` / `predict_campus_gvi_2022q4.py` (Google Earth Engine လိုသည်, Sec 4 & 7), `extract_validation_gps.py` / `compute_validation_gvi.py` (`validation/` 839 MB + OCR လိုသည်, Sec 9), နှင့် `create_s2_osm_outputs.py` (live OSM / `validation_vs_model_s2_osm.csv` ကို ပြန်ရေးချနိုင်သည်, Sec 12)။

---

### 1.3 စာမူ ပြင်ဆင်ချက် နှင့် Reviewer Comment များ Track လုပ်နည်း
- **LaTeX Version သိမ်းရန်:** ဂျာနယ်ပို့သည့် ဗားရှင်းကို `paper/versions/v0_submitted_YYYYMMDD.tex`၊ ပြင်ဆင်ပြီးတိုင်း `v1_R1_YYYYMMDD.tex` အဖြစ် သိမ်းပြီး `latexdiff v0_submitted.tex v1_R1.tex > diff_R1.tex` ဖြင့် Tracked-Changes PDF ထုတ်ပါ။
- **Reviewer စမ်းသပ်ချက်အသစ်:** မူရင်း `colab_data/*.csv` ကို လုံးဝ မပြင်ဘဲ `cache/r1_c1_<topic>.py` နှင့် `.csv` အသစ်ခွဲရေးပါ။
- **မှတ်တမ်းဇယား:** အသေးစိတ် စစ်ဆေးနည်းနှင့် Revision ဇယားပုံစံကို `paper/AUDIT_AND_REVISION_GUIDE.md` တွင် ထားရှိပါသည်။
"""

SETUP = '''from pathlib import Path
import json
import os

import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd()
if not (ROOT / "compute_gvi_segformer.py").exists():
    ROOT = Path("/Users/ttw/development/GVI")
os.chdir(ROOT)


def show_fig(path, width=760):
    path = Path(path)
    if not path.exists():
        print(f"Missing {path.name}")
        return
    display(Markdown(f"`{path.relative_to(ROOT)}`"))
    display(Image(filename=str(path), width=width))


lock = json.loads((ROOT / "paper/locked_numbers.json").read_text())
print(f"Showing saved results (lock_date={lock['lock_date']}, champion={lock['champion']['name']}).")
print("Canonical counts:", lock["counts"])
'''

SECTIONS = [
    {
        "intro": """## 2. Campus 10 m grid

`create_cmu_grid.py` က Chiang Mai University နယ်နိမိတ်ကို 10 m cell 20,455 ခု ခွဲပါတယ်။ UTM 47N ပါ။

ဖတ်တဲ့ဖိုင်က OSM campus boundary cache ပါ။ ထွက်တာက `cmu_master_grid_polygon_10m.csv` နဲ့ `cmu_polygon_grid.html` ပါ။ ပြန် run ရင် မိနစ်အနည်းငယ် ကြာနိုင်ပါတယ်။
""",
        "scripts": [
            ("create_cmu_grid.py", "Campus boundary ကနေ 10 m polygon grid ဆွဲပါတယ်။"),
        ],
        "result": '''grid = pd.read_csv(ROOT / "cmu_master_grid_polygon_10m.csv")
print(f"{len(grid):,} cells")
display(grid.head())
''',
    },
    {
        "intro": """## 3. Street-view GVI

`compute_gvi_segformer.py` က GSV ဓာတ်ပုံကို SegFormer-B5 (Cityscapes) နဲ့ ခွဲပါတယ်။ ပုံအမြင့်ရဲ့ အပေါ် 20% နဲ့ အောက် 20% ကို ဖြတ်ပြီး အလယ် 60% ကိုပဲ ယူပါတယ်။ GVI က trainId 8 (vegetation) နဲ့ 9 (terrain) pixel ရာခိုင်နှုန်းပါ။ ဦးတည်ချက် လေးခုကို pixel ပေါင်းပြီး cell တစ်ခုစာ လုပ်ပါတယ်။

ထွက်တာက `cmu_gvi_final_results.csv` (1,610 cells) ပါ။ ဓာတ်ပုံထောင်ချီကို ခွဲရလို့ ပြန် run ရင် နာရီနဲ့ ကြာပါတယ်။
""",
        "scripts": [
            ("compute_gvi_segformer.py", "Middle 60% crop ပေါ်က vegetation နဲ့ terrain pixel ကို ရေတွက်ပါတယ်။"),
        ],
        "result": '''gsv = pd.read_csv(ROOT / "cmu_gvi_final_results.csv")
print(f"{len(gsv):,} GSV cells, mean GVI {gsv['gvi_value'].mean():.1f}%")
display(gsv.head())
''',
    },
    {
        "intro": """## 4. Sentinel-2 features

Band ဆယ်ခုက NDVI, B2, B3, B4, B5, B6, B7, B8, B11, B12 ပါ။ Buffer က 15 m နဲ့ 25 m ပါ။ Spatial reducer က mean၊ temporal reducer က median ပါ။

- `extract_sentinel_buffers.py` က ဓာတ်ပုံရိုက်တဲ့နှစ်တစ်ခုလုံးရဲ့ median ပါ။ Cloud filter က 20% အောက်ပါ။ ထွက်တာ `cmu_ml_training_data.csv` ပါ။
- `extract_sentinel_month_matched.py` က ဓာတ်ပုံလ ±2 လ ပါ။ Cloud filter က 40% အောက်ပါ။ ထွက်တာ `cmu_ml_training_month_matched.csv` ပါ။ ဒီဖိုင်က စာတမ်းမှာ သုံးတဲ့ training set ပါ။

Earth Engine job မို့ ပြန် run ရင် ဆယ်မိနစ်ကနေ နာရီဝက်လောက် ကြာနိုင်ပါတယ်။
""",
        "scripts": [
            ("extract_sentinel_buffers.py", "ဓာတ်ပုံရိုက်တဲ့နှစ်ရဲ့ median ကို ဆွဲပါတယ်။"),
            ("extract_sentinel_month_matched.py", "ဓာတ်ပုံလ ±2 လ median ကို ဆွဲပါတယ်။"),
        ],
        "result": '''month = pd.read_csv(ROOT / "cmu_ml_training_month_matched.csv")
print(f"Month-matched rows {len(month):,}")
display(month[["grid_id", "gvi_value", "capture_date", "NDVI_b25", "B8_b25"]].head())
''',
    },
    {
        "intro": """## 5. Model comparison (Stage 1: Spectral-only)

`compare_month_matched_ml.py` က Ridge၊ Random Forest၊ LightGBM ကို spatial GroupKFold 5 ခုနဲ့ ယှဉ်ပါတယ်။ Group က lat/lon ပေါ်က KMeans cluster 12 ခုပါ။ ကိုဩဒိနိတ်ကို feature အဖြစ် မသုံးပါ။

ရွေးထားတဲ့ baseline မော်ဒယ်က month-matched 25 m band ဆယ်ခု၊ Ridge α = 3 ပါ။ Spatial R² 0.473၊ RMSE 9.02၊ MAE 7.24 ပါ။ 15+25 m Ridge (α = 10) က R² အတူတူနီးပါးဖြစ်ပြီး RMSE က 0.03 လောက်ပဲ လျော့ပါတယ်။ ဒါကြောင့် 25 m တစ်ခုတည်းကို ထားခဲ့တာပါ။

`predict_gsv_gaps.py` က band ငါးခုသုံးတဲ့ အရင် gap-fill ပါ။ စာတမ်းရလဒ် မဟုတ်လို့ ဒီအဆင့်မှာ မပြပါ။ နှိုင်းယှဉ်ချက်ကို ပြန်တွက်ရင် မိနစ်အတော်ကြာပါတယ်။
""",
        "scripts": [
            ("compare_month_matched_ml.py", "Month-matched နဲ့ year-median feature ကို spatial CV နဲ့ ယှဉ်ပါတယ်။"),
        ],
        "result": '''metrics = pd.read_csv(ROOT / "cmu_ml_month_matched_comparison.csv").sort_values(
    ["r2_mean", "rmse_mean"], ascending=[False, True]
)
show = metrics[["dataset", "feature_set", "model", "params", "r2_mean", "rmse_mean", "mae_mean"]].head(8)
display(show.round(3))
''',
    },
    {
        "intro": """## 6. Ablation and Ridge coefficients (Stage 1)

`ablation_features.py` က 25 m band ဆယ်ခုပေါ်မှာ Ridge α = 3 ကို တူညီတဲ့ spatial fold တွေနဲ့ စမ်းပါတယ်။ Forward selection က NDVI၊ B12၊ B11၊ B7၊ B5 မှာ R² 0.485 ရပြီး ဆဋ္ဌမ band က မတိုးတော့လို့ ရပ်ပါတယ်။ Band ဆယ်ခုအပြည့်က 0.473 ပါ။ 0.485 ကို ဒီ fold တွေပေါ်မှာပဲ ရွေးထားလို့ selection bias ဖြစ်နိုင်ပါတယ်။ Nested CV မလုပ်ထားပါ။

`create_ablation_figures.py` က အဲ့ဒီလမ်းကြောင်းကို `paper/figures/fig_ablation_curve.png` အဖြစ် ဆွဲပြီး၊ band ဆယ်ခုကို StandardScaler ခံပြီး ပြန်တင်ထားတဲ့ coefficient ကို `fig_ridge_coefficients.png` မှာ ပြပါတယ်။ အပေါင်းဆုံးက NDVI၊ အနုတ်ဆုံးက B12 ပါ။ B7 က forward subset ထဲမှာ ပါပေမယ့် band ဆယ်ခုအတူရှိရင် coefficient က အနုတ်ဖြစ်ပါတယ်။

Ablation CSV ပြန်တွက်တာက မိနစ်အတော်ကြာပါတယ်။ ပုံပြန်ဆွဲတာက စက္ကန့်ပိုင်းပါ။
""",
        "scripts": [
            ("ablation_features.py", "Forward selection နဲ့ band အစုံလိုက် spatial R² ကို တွက်ပါတယ်။"),
            ("create_ablation_figures.py", "Forward path နဲ့ standardized coefficient ပုံကို ဆွဲပါတယ်။"),
        ],
        "result": '''display(pd.read_csv(ROOT / "cmu_ml_forward_path.csv").round(3))
display(pd.read_csv(ROOT / "cmu_ml_ridge_coefficients.csv").round(2))
show_fig(ROOT / "paper/figures/fig_ablation_curve.png", width=640)
show_fig(ROOT / "paper/figures/fig_ridge_coefficients.png", width=640)
''',
    },
    {
        "intro": """## 7. Campus-wide ten-band prediction

`predict_campus_gvi_2022q4.py` က Sentinel-2 median ကို 2022-10-01 ကနေ 2023-03-01 အထိ (အဆုံးရက် မပါ) ဆွဲပါတယ်။ GSV အများစုက 2022 ဒီဇင်ဘာမို့ ±2 လ ပြတင်းပေါက်နဲ့ တူအောင် ရွေးထားတာပါ။ Cell 20,455 လုံးကို 25 m mean နဲ့ ခန့်မှန်းပါတယ်။ Ridge α = 3 ကို label 1,610 ခုပေါ် ပြန်တင်ပါတယ်။

Earth Engine ဆွဲတာက ဆယ်မိနစ်ကနေ နာရီဝက်လောက် ကြာနိုင်ပါတယ်။ မြေပုံကို ရှိပြီးသား `campus_gvi_predicted_202210_202303.csv` ကနေ ပြန်ဆွဲထားပါတယ်။ GSV ရှိတဲ့ cell ကိုပါ ခန့်မှန်းတန်ဖိုးနဲ့ ခြယ်ထားတာမို့ gap-fill မြေပုံနဲ့ မတူပါ။
""",
        "scripts": [
            ("predict_campus_gvi_2022q4.py", "Campus cell အားလုံးအတွက် 10 band Ridge ခန့်မှန်းချက် ထုတ်ပါတယ်။"),
        ],
        "result": '''pred = pd.read_csv(ROOT / "campus_gvi_predicted_202210_202303.csv")
print(
    f"{len(pred):,} cells, mean {pred['predicted_gvi'].mean():.1f}%, "
    f"range {pred['predicted_gvi'].min():.1f}–{pred['predicted_gvi'].max():.1f}"
)
show_fig(ROOT / "paper/figures/fig_campus_predicted_gvi.png")
''',
    },
    {
        "intro": """## 8. Ten-band gap-fill

GSV ရှိတဲ့ cell 1,610 ခုမှာ တိုင်းထားတဲ့ GVI ကို ထားပါတယ်။ မရှိတဲ့ cell 18,845 ခုကို အပေါ်က 10 band ခန့်မှန်းချက်နဲ့ ဖြည့်ပါတယ်။

- `create_gapfill_10band_figure.py` က `paper/figures/fig_gap_prediction.png` ကို ဆွဲပါတယ်။ အရောင်က gap၊ မီးခိုးက GSV လမ်းကြောင်းပါ။
- `create_gapfill_compare_map.py` က `cmu_gapfill_compare_map.html` ကို ထုတ်ပါတယ်။ Sentinel-2 layer ကို ဖွင့်ပိတ်လို့ရပြီး၊ Gap-fill GVI ဖွင့်ထားရင် legend ပေါ်ပါတယ်။

ဒီနှစ်ခုလုံးက ရှိပြီးသား CSV ကနေ ဆွဲတာပါ။ ပြန်ဆွဲရင် စက္ကန့်အနည်းငယ်ကနေ တစ်မိနစ်လောက် ကြာပါတယ်။
""",
        "scripts": [
            ("create_gapfill_10band_figure.py", "Gap cell ကို ခန့်မှန်း GVI နဲ့၊ GSV cell ကို မီးခိုးနဲ့ ပြပါတယ်။"),
            ("create_gapfill_compare_map.py", "Gap-fill နဲ့ Sentinel-2 ကို တစ်မြေပုံတည်းမှာ ဖွင့်ပိတ်လို့ရအောင် ထုတ်ပါတယ်။"),
        ],
        "result": '''show_fig(ROOT / "paper/figures/fig_gap_prediction.png")
print(ROOT / "cmu_gapfill_compare_map.html")
''',
    },
    {
        "intro": """## 9. Field validation

ဓာတ်ပုံကို Timestamp Camera Free နဲ့ Redmi 14C နဲ့ ရိုက်ထားပါတယ်။ GPS က EXIF မဟုတ်ဘဲ ပုံပေါ်က စာကို OCR ဖတ်တာပါ (`extract_validation_gps.py`)။ Site တစ်ခုမှာ ပုံလေးပုံရှိပြီး၊ GVI က ပုံလေးပုံရဲ့ ပျမ်းမျှပါ (`compute_validation_gvi.py`)။ Crop နဲ့ SegFormer က street-view နဲ့ အတူတူပါ။

Field ခန့်မှန်းချက်က ဓာတ်ပုံတစ်ပုံချင်းစီရဲ့ လမဟုတ်ပါ။ 2026-07-01 ကနေ 2026-11-01 အထိ (အဆုံးရက် မပါ) Sentinel-2 median တစ်ခုတည်းကို site 79 ခုလုံးမှာ သုံးထားတာပါ။ ဒီဖိုင်က `validation_vs_model_month_matched.csv` ပါ။

`create_field_validation_map.py` က အဲ့ဒီ CSV ကနေ `cmu_field_validation_map.html` ကို ထုတ်ပါတယ်။ အဝိုင်းအနားသတ်အထူကို Circle outline slider နဲ့ ချိန်လို့ရပါတယ်။ `create_field_residual_figures.py` က field site 79 ခုအတွက် scatter (`fig_field_scatter.png`)၊ residual ဖြန့်ကျက်ပုံ (`fig_field_residuals.png`)၊ residual မြေပုံ (`fig_field_residual_map.png`) နဲ့ interactive HTML မြေပုံ (`cmu_field_residual_map.html`) ကို ထုတ်ပါတယ်။ OCR နဲ့ SegFormer ကို ပြန် run ရင် မိနစ်အတော်ကြာပါတယ်။ မြေပုံပြန်ဆွဲတာက စက္ကန့်ပိုင်းပါ။
""",
        "scripts": [
            ("extract_validation_gps.py", "ဓာတ်ပုံပေါ်က GPS စာကို OCR နဲ့ ဖတ်ပါတယ်။"),
            ("compute_validation_gvi.py", "Site တစ်ခုချင်းရဲ့ ပုံလေးပုံကို SegFormer နဲ့ ခွဲပြီး ပျမ်းမျှ GVI ယူပါတယ်။"),
            ("create_field_validation_map.py", "Field site 79 ခုကို campus မြေပုံပေါ် ပြပါတယ်။"),
            ("create_field_residual_figures.py", "Field site 79 ခုရဲ့ scatter၊ residual ဖြန့်ကျက်ပုံ၊ residual မြေပုံနဲ့ HTML မြေပုံကို ထုတ်ပါတယ်။"),
        ],
        "result": '''field = pd.read_csv(ROOT / "validation_vs_model_month_matched.csv")
print(
    f"{len(field)} GPS sites, mean field GVI {field['gvi_value'].mean():.1f}%, "
    f"residual mean {field['residual'].mean():+.2f} (sd {field['residual'].std():.2f})"
)
show_fig(ROOT / "paper/figures/fig_field_validation.png")
show_fig(ROOT / "paper/figures/fig_field_scatter.png", width=560)
show_fig(ROOT / "paper/figures/fig_field_residuals.png", width=760)
show_fig(ROOT / "paper/figures/fig_field_residual_map.png")
print(ROOT / "cmu_field_validation_map.html")
print(ROOT / "cmu_field_residual_map.html")
''',
    },
    {
        "intro": """## 10. Spatial-CV scatter and residuals

`create_cv_residual_figures.py` က 25 m Ridge α = 3 ရဲ့ out-of-fold ခန့်မှန်းချက်ကို cell 1,610 ခုအတွက် ထုတ်ပါတယ်။ Fold ငါးခုရဲ့ ပျမ်းမျှ R² က 0.473 ဖြစ်ပြီး ဇယားနဲ့ တူပါတယ်။ Scatter ပေါ်က pooled R² 0.506 က တူညီတဲ့ ခန့်မှန်းချက်ကို အချက်အားလုံးပေါင်းပြီး တွက်ထားတာပါ။ ဇယားကိန်းကို အစားမထိုးပါ။

Residual က ခန့်မှန်းတန်ဖိုးအနှုတ် တိုင်းထားတဲ့တန်ဖိုးပါ။ ပျမ်းမျှက +0.09 လောက်ပါ။ GVI နိမ့်တဲ့ cell ကို ပိုခန့်မှန်းပြီး၊ မြင့်တဲ့ cell ကို လျော့ခန့်မှန်းပါတယ်။

`create_cv_residual_map.py` က `cmu_cv_residual_map.html` ကို ထုတ်ပါတယ်။ Marker size slider က 2 ကနေ 16 px ပါ။ ပြန်တွက်ရင် စက္ကန့်အနည်းငယ်ပဲ ကြာပါတယ်။
""",
        "scripts": [
            ("create_cv_residual_figures.py", "Out-of-fold scatter၊ residual histogram နဲ့ residual မြေပုံကို ဆွဲပါတယ်။"),
            ("create_cv_residual_map.py", "Residual အမှတ်ကို အရွယ်အစားချိန်လို့ရတဲ့ HTML မြေပုံအဖြစ် ထုတ်ပါတယ်။"),
        ],
        "result": '''oof = pd.read_csv(ROOT / "cmu_ml_cv_oof_predictions.csv")
print(
    f"n={len(oof):,}  residual mean {oof['residual'].mean():+.2f}  "
    f"sd {oof['residual'].std():.2f}"
)
show_fig(ROOT / "paper/figures/fig_cv_scatter.png", width=560)
show_fig(ROOT / "paper/figures/fig_cv_residuals.png", width=760)
show_fig(ROOT / "paper/figures/fig_cv_residual_map.png")
print(ROOT / "cmu_cv_residual_map.html")
''',
    },
    {
        "intro": """## 11. Spatial folds, crop example, sampling plan

- `create_spatial_cv_figure.py` က cluster 12 ခုကို fold 5 ခု ခွဲထားတဲ့ မြေပုံပါ။ `paper/figures/fig_spatial_cv.png` ပါ။ ပြန်ဆွဲရင် စက္ကန့်ပိုင်းပါ။
- `create_cv_split_simulation_map.py` က Random 5-fold split နဲ့ Spatial 5-fold GroupKFold (12 KMeans clusters) ဘယ်လိုကွာသလဲ၊ 25 m Sentinel-2 buffer ထပ်နေမှု (leakage) ဘယ်လောက်ရှိသလဲဆိုတာကို နှိုင်းယှဉ်ပြတဲ့ `paper/figures/fig_random_vs_spatial_cv.png` ပုံနဲ့ interactive simulation မြေပုံ `cmu_cv_split_simulation_map.html` ကို ထုတ်ပါတယ်။
- `create_middle60_figure.py` က မူရင်းဓာတ်ပုံ၊ အလယ် 60%၊ နဲ့ အဲ့ဒီ 60% ပေါ်က SegFormer GVI ကို ပြပါတယ်။ SegFormer လိုတဲ့အတွက် ပြန် run ရင် တစ်မိနစ်လောက် ကြာပါတယ်။
- `create_field_sampling_map.py` က နောက်ထပ် ဓာတ်ပုံရိုက်မယ့် site 50 ခုပါ။ လူသွားလမ်း 12 m အတွင်း၊ GSV က 50 m အဝေး၊ ရှိပြီးသား site က 45 m အဝေး၊ ရေက 25 m အဝေး ပါ။ ပြန်ဆွဲရင် မိနစ်အနည်းငယ် ကြာနိုင်ပါတယ်။
""",
        "scripts": [
            ("create_spatial_cv_figure.py", "Spatial fold ငါးခုကို campus ပေါ် ပြပါတယ်။"),
            ("create_cv_split_simulation_map.py", "Random split နဲ့ Spatial GroupKFold split ရဲ့ 25 m buffer leakage ကွာခြားချက်ကို simulation မြေပုံနဲ့ ပုံအဖြစ် ထုတ်ပါတယ်။"),
            ("create_middle60_figure.py", "အလယ် 60% crop နဲ့ အဲ့ဒီ crop ရဲ့ GVI ကို ပြပါတယ်။"),
            ("create_field_sampling_map.py", "နောက်ထပ် field site 50 ခုကို ရွေးပါတယ်။"),
        ],
        "result": '''show_fig(ROOT / "paper/figures/fig_spatial_cv.png")
show_fig(ROOT / "paper/figures/fig_random_vs_spatial_cv.png", width=860)
print(ROOT / "cmu_cv_split_simulation_map.html")
show_fig(ROOT / "paper/figures/fig_middle60_crop.png", width=640)
show_fig(ROOT / "paper/figures/fig_sampling_plan.png")
''',
    },
    {
        "intro": """## 12. Sentinel-2 + OpenStreetMap (S2 + OSM) model

`create_s2_osm_outputs.py` က Sentinel-2 25 m band ၁၀ ခု၊ Built-up indices (`BSI_b25`, `NDBI_b25`) နဲ့ OpenStreetMap အဆောက်အအုံ/လမ်း/ပါကင် ဖုံးလွှမ်းမှုအချိုး (`bldg_frac_25m`, `imperv_frac_25m`, `imperv_frac_50m`, `log_dist_bldg`) တို့ကို ပေါင်းစပ်ပြီး (`0.65 Ridge(α=10) + 0.35 RandomForest`) ခန့်မှန်းချက်အသစ်ကို ထုတ်ပါတယ်။

မူလ CSV ဖိုင်တွေကို မပြင်ဘဲ `validation_vs_model_s2_osm.csv`၊ `campus_gvi_predicted_s2_osm.csv`၊ ပုံအသစ်လေးပုံနဲ့ interactive HTML မြေပုံနှစ်ခု (`cmu_field_residual_map_s2_osm.html`, `cmu_gapfill_s2_osm_map.html`) ကို သီးခြားထုတ်ပေးပါတယ်။ Field validation ($n=79$) $R^2$ က `0.473` ကနေ `0.633` (Near GSV $\\le 50\\text{ m}$ မှာ `0.546`၊ GSV gap $>50\\text{ m}$ မှာ `0.696`) အထိ တက်သွားပါတယ်။
""",
        "scripts": [
            ("create_s2_osm_outputs.py", "Sentinel-2 နဲ့ OpenStreetMap ပေါင်းစပ်မော်ဒယ်ရဲ့ CSV၊ ပုံနဲ့ HTML မြေပုံတွေကို ထုတ်ပါတယ်။"),
        ],
        "result": '''osm_search = pd.read_csv(ROOT / "cache/osm_feature_search.csv")
display(osm_search[["feature_set", "n_features", "model", "cv_r2_mean", "val_all_r2", "val_near50m_r2", "val_far50m_r2"]].round(3))
show_fig(ROOT / "paper/figures/fig_field_scatter_s2_osm.png", width=560)
show_fig(ROOT / "paper/figures/fig_field_residuals_s2_osm.png", width=760)
show_fig(ROOT / "paper/figures/fig_field_residual_map_s2_osm.png")
show_fig(ROOT / "paper/figures/fig_gap_prediction_s2_osm.png")
print(ROOT / "cmu_field_residual_map_s2_osm.html")
print(ROOT / "cmu_gapfill_s2_osm_map.html")
''',
    },
    {
        "intro": """## 13. Same-dataset Falchetta open analogue & Feature ablations

စာမူ Discussion 5.3 (`tab:triangulated_benchmark`) နှင့် Results 4.4 (`subsec:ablation`) အတွက် ရှိပြီးသား CSV များပေါ်တွင် တိုက်ရိုက် တွက်ထုတ်ပေးသည့် script နှစ်ခုဖြစ်ပါသည်—

- `cache/run_falchetta_headtohead.py` — CMU dataset ($n=1,610$ train နှင့် $n=79$ field) တစ်ခုတည်းပေါ်တွင် Falchetta open-data analogue (`4 S2 bands + land-cover fractions`, `lat/lon` မပါ, month-matched LightGBM: Spatial $R^2=0.330$, Field $0.578$, Gap $0.662$) နှင့် M1 (`0.473`) / M2-C (`0.487`) တို့ကို တိုက်ရိုက် ယှဉ်ပြီး `cache/cmu_falchetta_headtohead.csv` ထုတ်ပေးပါသည်။ Bootstrap $\\Delta R^2$ 95% CI လည်း တွက်ပေးပါသည်။
- `cache/run_falchetta_ablation.py` — Ridge ပေါ်တွင် SWIR (`B11, B12`) ဖြုတ်ခြင်း (`0.473 → 0.423` CV / `0.336` field)၊ OSM-only (`0.154`)၊ နှင့် `imperv_frac` ဖြုတ်ခြင်း (`0.624 → 0.595` field, `0.677 → 0.628` gap) တို့ကို စမ်းသပ်ပြီး `cache/cmu_falchetta_ablation.csv` ထုတ်ပေးပါသည်။
""",
        "scripts": [
            ("cache/run_falchetta_headtohead.py", "CMU split တစ်ခုတည်းပေါ်တွင် Falchetta open analogue နှင့် M1/M2-C ကို နှိုင်းယှဉ်ပါတယ်။"),
            ("cache/run_falchetta_ablation.py", "SWIR ရောင်စဉ်နှင့် OSM/Built-up feature အုပ်စုများ ဖြုတ်စမ်းသည့် Ridge ablation ဇယား ထုတ်ပါတယ်။"),
        ],
        "result": '''display(Markdown("#### `cache/cmu_falchetta_headtohead.csv` (`tab:cv_results` & `tab:triangulated_benchmark`)"))
display(pd.read_csv(ROOT / "cache/cmu_falchetta_headtohead.csv").round(3))

display(Markdown("#### `cache/cmu_falchetta_ablation.csv` (`subsec:ablation`)"))
display(pd.read_csv(ROOT / "cache/cmu_falchetta_ablation.csv").round(3))
''',
    },
    {
        "intro": """## 14. Reviewer replay CLI, Paper-locked figures & Reproducible package

Reviewer သို့မဟုတ် Professor က စာမူထဲက ကိန်းဂဏန်း သို့မဟုတ် ပုံတစ်ပုံကို ပြန်ထုတ်ခိုင်းလျှင် GSV/GEE/SegFormer/live OSM လုံးဝ မထိဘဲ `cache/reviewer_replay.py` command လေးခု (`check`, `tables`, `figures`, `maps`) ဖြင့် အလွယ်တကူ ပြန်ထုတ်နိုင်ပါသည်။

- `check` (~5 sec) — `paper/locked_numbers.json` နှင့် CSV အားလုံး ကိုက်/မကိုက် စစ်ဆေးပေးသည်။
- `figures` (~30 sec) — စာမူ Figure 6 (`fig_feature_importance.png`: Ridge coefficients + RF permutation importance) နှင့် Figure 7 (`fig_gap_map_{sentinel,full,zoom}.png`) တို့ကို CSV မှ တိုက်ရိုက် ပြန်ဆွဲပေးသည်။
- `maps` — Mapbox tile cache ဖြင့် `fig_study_area.png`, `fig_gsv_gvi.png`, `fig_spatial_cv.png`, `fig_field_sites.png` ပုံလေးပုံကို ပြန်ထုတ်ပေးသည်။
""",
        "scripts": [
            ("cache/reviewer_replay.py", "Locked ကိန်းဂဏန်း စစ်ဆေးခြင်း (`check`) နှင့် စာမူဇယား/ပုံများ ပြန်ထုတ်ခြင်း (`tables`, `figures`, `maps`) CLI ဖြစ်ပါတယ်။"),
        ],
        "result": '''import subprocess, sys
print("=== reviewer_replay.py check ===")
print(subprocess.check_output([sys.executable, str(ROOT / "cache/reviewer_replay.py"), "check"], text=True))

show_fig(ROOT / "paper/figures/fig_study_area.png", width=520)
show_fig(ROOT / "paper/figures/fig_gsv_gvi.png", width=520)
show_fig(ROOT / "paper/figures/fig_feature_importance.png", width=760)
show_fig(ROOT / "paper/figures/fig_gap_map_sentinel.png", width=480)
show_fig(ROOT / "paper/figures/fig_gap_map_full.png", width=480)
show_fig(ROOT / "paper/figures/fig_gap_map_zoom.png", width=560)
''',
    },
]


def main() -> None:
    cells = [
        new_markdown_cell(INTRO, id="title"),
        new_markdown_cell(PAPER_MAP, id="paper-map"),
        new_code_cell(SETUP, id="setup"),
    ]
    for index, section in enumerate(SECTIONS, start=2):
        cells.append(new_markdown_cell(section["intro"], id=f"md-{index}"))
        for name, note in section["scripts"]:
            stem = name.replace(".py", "").replace("_", "-").replace("/", "-")
            cells.append(new_markdown_cell(script_markdown(name, note), id=f"src-{stem}"))
        cells.append(new_markdown_cell("### ရလဒ်\n\nအောက်က cell က အပေါ်က ကုဒ်ကို မ run ပါ။ ရှိပြီးသား ဖိုင်ကို ဖတ်ပြပါတယ်။", id=f"out-{index}"))
        cells.append(new_code_cell(section["result"], id=f"result-{index}"))
    nb = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
    )
    path = ROOT / "cmu_gvi_pipeline.ipynb"
    nbformat.write(nb, path)
    text = path.read_text()
    if "pk.eyJ" in text or "AIza" in text:
        raise SystemExit("API token leaked into the notebook")
    print(f"Wrote {path} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
