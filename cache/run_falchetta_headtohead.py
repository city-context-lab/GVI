#!/usr/bin/env python3
"""Fairer Falchetta analogue vs This Study, plus a critique-oriented field bootstrap."""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.spatial import cKDTree

ROOT = Path("/Users/ttw/development/GVI")
OUT_CSV = ROOT / "cache" / "cmu_falchetta_headtohead.csv"

S2_10 = [
    "NDVI_b25", "B2_b25", "B3_b25", "B4_b25", "B5_b25",
    "B6_b25", "B7_b25", "B8_b25", "B11_b25", "B12_b25",
]
BUILT = ["NDBI_b25", "BSI_b25"]
OSM4 = ["bldg_frac_25m", "imperv_frac_25m", "imperv_frac_50m", "log_dist_bldg"]
FAL_YR_LC = ["yr_B2_b25", "yr_B3_b25", "yr_B4_b25", "yr_B8_b25",
             "tree_frac", "bldg_frac_25m", "green_frac_50m", "imperv_frac_25m"]
FAL_MM_LC = ["B2_b25", "B3_b25", "B4_b25", "B8_b25",
             "tree_frac", "bldg_frac_25m", "green_frac_50m", "imperv_frac_25m"]
FEAT_16 = S2_10 + BUILT + OSM4


class HybridRidgeRF:
    def __init__(self, ridge_alpha: float = 10.0, w_ridge: float = 0.65):
        self.w_ridge = w_ridge
        self.ridge = make_pipeline(StandardScaler(), Ridge(alpha=ridge_alpha))
        self.rf = RandomForestRegressor(
            n_estimators=400, max_depth=8, min_samples_leaf=5,
            max_features=0.5, random_state=42, n_jobs=-1,
        )

    def fit(self, X, y):
        self.ridge.fit(X, y)
        self.rf.fit(X, y)
        return self

    def predict(self, X):
        return self.w_ridge * np.clip(self.ridge.predict(X), 0, 100) + (
            1.0 - self.w_ridge
        ) * np.clip(self.rf.predict(X), 0, 100)


def add_built(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    eps = 1e-6
    out["NDBI_b25"] = (out["B11_b25"] - out["B8_b25"]) / (out["B11_b25"] + out["B8_b25"] + eps)
    out["BSI_b25"] = (
        (out["B11_b25"] + out["B4_b25"]) - (out["B8_b25"] + out["B2_b25"])
    ) / ((out["B11_b25"] + out["B4_b25"]) + (out["B8_b25"] + out["B2_b25"]) + eps)
    return out


def load_tables():
    tr = pd.read_csv(ROOT / "cmu_ml_training_month_matched.csv").dropna().reset_index(drop=True)
    osm = pd.read_csv(ROOT / "cmu_ml_training_s2_osm.csv")[
        ["grid_id", "bldg_frac_25m", "imperv_frac_25m", "imperv_frac_50m",
         "green_frac_50m", "log_dist_bldg"]
    ]
    yr = pd.read_csv(ROOT / "cmu_ml_training_data.csv")[
        ["grid_id", "B2_b25", "B3_b25", "B4_b25", "B8_b25"]
    ].rename(columns=lambda c: c if c == "grid_id" else f"yr_{c}")
    enr = pd.read_csv(ROOT / "cmu_ml_training_enriched.csv")[["grid_id", "tree_frac"]]
    tr = tr.merge(osm, on="grid_id", how="left").merge(yr, on="grid_id", how="left").merge(enr, on="grid_id", how="left")
    tr = add_built(tr)

    val_meta = pd.read_csv(ROOT / "validation_vs_model_month_matched.csv").dropna(
        subset=["lat", "lon", "gvi_value", "nearest_gsv_dist_m"]
    )
    val_s2 = pd.read_csv(ROOT / "validation_sentinel_month_matched.csv")
    val_osm = pd.read_csv(ROOT / "validation_vs_model_s2_osm.csv")[
        ["group_id", "bldg_frac_25m", "imperv_frac_25m", "imperv_frac_50m", "log_dist_bldg"]
    ]
    va_enr = pd.read_csv(ROOT / "validation_features_enriched.csv")[["group_id", "tree_frac"]]
    va = val_meta[["group_id", "lat", "lon", "gvi_value", "nearest_gsv_dist_m"]].merge(
        val_s2, on="group_id", how="inner"
    ).merge(val_osm, on="group_id", how="left").merge(va_enr, on="group_id", how="left")
    va = add_built(va)
    for b in ["B2", "B3", "B4", "B8"]:
        va[f"yr_{b}_b25"] = va[f"{b}_b25"]

    tr["spatial_cluster"] = KMeans(n_clusters=12, random_state=42, n_init=10).fit_predict(
        tr[["lat", "lon"]].to_numpy(float)
    )
    xy_tr = np.column_stack([tr["lon"] * 111320.0 * np.cos(np.radians(18.80)), tr["lat"] * 110680.0])
    xy_va = np.column_stack([va["lon"] * 111320.0 * np.cos(np.radians(18.80)), va["lat"] * 110680.0])
    va["green_frac_50m"] = tr["green_frac_50m"].to_numpy(float)[cKDTree(xy_tr).query(xy_va, k=1)[1]]
    med = float(tr["tree_frac"].median())
    tr["tree_frac"] = tr["tree_frac"].fillna(med)
    va["tree_frac"] = va["tree_frac"].fillna(med)
    return tr, va


def eval_model(tr, va, cols, make):
    Xt, Xv = tr[cols].to_numpy(float), va[cols].to_numpy(float)
    y_tr = tr["gvi_value"].to_numpy(float)
    y_va = va["gvi_value"].to_numpy(float)
    groups = tr["spatial_cluster"].to_numpy(int)
    dist = va["nearest_gsv_dist_m"].to_numpy(float)
    near, gap = dist <= 50.0, dist > 50.0

    s_r2, s_rmse = [], []
    for tr_i, te_i in GroupKFold(n_splits=5).split(Xt, y_tr, groups):
        p = np.clip(make().fit(Xt[tr_i], y_tr[tr_i]).predict(Xt[te_i]), 0, 100)
        s_r2.append(r2_score(y_tr[te_i], p))
        s_rmse.append(np.sqrt(mean_squared_error(y_tr[te_i], p)))

    r_r2 = []
    for tr_i, te_i in KFold(n_splits=5, shuffle=True, random_state=42).split(Xt, y_tr):
        p = np.clip(make().fit(Xt[tr_i], y_tr[tr_i]).predict(Xt[te_i]), 0, 100)
        r_r2.append(r2_score(y_tr[te_i], p))

    p_va = np.clip(make().fit(Xt, y_tr).predict(Xv), 0, 100)
    return {
        "p": len(cols),
        "Random_CV_R2": float(np.mean(r_r2)),
        "Spatial_CV_R2": float(np.mean(s_r2)),
        "Spatial_CV_RMSE": float(np.mean(s_rmse)),
        "Field_All_R2": float(r2_score(y_va, p_va)),
        "Field_All_RMSE": float(np.sqrt(mean_squared_error(y_va, p_va))),
        "Field_All_MAE": float(mean_absolute_error(y_va, p_va)),
        "Field_Near50m_R2": float(r2_score(y_va[near], p_va[near])),
        "Field_Gap50m_R2": float(r2_score(y_va[gap], p_va[gap])),
        "Field_Gap50m_RMSE": float(np.sqrt(mean_squared_error(y_va[gap], p_va[gap]))),
        "_pred_va": p_va,
        "_y_va": y_va,
        "_gap": gap,
        "_near": near,
    }


def bootstrap_r2_diff(y, p_a, p_b, rng, n_boot=2000):
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs.append(r2_score(y[idx], p_a[idx]) - r2_score(y[idx], p_b[idx]))
    diffs = np.asarray(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi)


def main():
    tr, va = load_tables()
    print(f"train n={len(tr):,}  val n={len(va):,}")

    experiments = [
        ("Falchetta", "Ridge (4-band year-median + LC)", FAL_YR_LC,
         lambda: make_pipeline(StandardScaler(), Ridge(alpha=3.0))),
        ("Falchetta", "Huber GBM (4-band year-median + LC, α=10)", FAL_YR_LC,
         lambda: lgb.LGBMRegressor(
             objective="huber", alpha=10.0, n_estimators=300, max_depth=6, num_leaves=31,
             learning_rate=0.05, random_state=42, n_jobs=1, verbosity=-1)),
        ("Falchetta", "LightGBM (4-band year-median + LC)", FAL_YR_LC,
         lambda: lgb.LGBMRegressor(
             n_estimators=300, max_depth=6, num_leaves=31, learning_rate=0.05,
             subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=1, verbosity=-1)),
        ("Falchetta", "MLP (4-band year-median + LC, 800 iter)", FAL_YR_LC,
         lambda: make_pipeline(StandardScaler(), MLPRegressor(
             hidden_layer_sizes=(64, 32), max_iter=800, early_stopping=True,
             learning_rate_init=0.001, random_state=42))),
        ("Falchetta", "LightGBM (4-band month-matched + LC)", FAL_MM_LC,
         lambda: lgb.LGBMRegressor(
             n_estimators=300, max_depth=6, num_leaves=31, learning_rate=0.05,
             subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=1, verbosity=-1)),
        ("This Study", "Stage 1 Ridge (10 month-matched S2)", S2_10,
         lambda: make_pipeline(StandardScaler(), Ridge(alpha=3.0))),
        ("This Study", "Stage 2A Ridge (16 S2+OSM)", FEAT_16,
         lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0))),
        ("This Study", "Stage 2B Hybrid (16 S2+OSM)", FEAT_16, HybridRidgeRF),
    ]

    rows, preds = [], {}
    for i, (fam, name, cols, make) in enumerate(experiments, 1):
        print(f"[{i:02d}/{len(experiments)}] {name}")
        rec = eval_model(tr, va, cols, make)
        preds[name] = rec.pop("_pred_va")
        y_va = rec.pop("_y_va")
        gap = rec.pop("_gap")
        near = rec.pop("_near")
        rows.append({"Family": fam, "Model": name, **rec})

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    pd.set_option("display.max_colwidth", 56)
    pd.set_option("display.width", 160)
    print("\n=== Head-to-head (same CMU train/test) ===")
    print(df.round(3).to_string(index=False))

    ours = "Stage 2B Hybrid (16 S2+OSM)"
    fal_best_name = df[df["Family"] == "Falchetta"].sort_values("Field_All_R2", ascending=False).iloc[0]["Model"]
    rng = np.random.default_rng(42)
    mean_d, lo, hi = bootstrap_r2_diff(y_va, preds[ours], preds[fal_best_name], rng)
    mean_g, lo_g, hi_g = bootstrap_r2_diff(y_va[gap], preds[ours][gap], preds[fal_best_name][gap], rng)

    print("\n=== Critique checks ===")
    print(f"Best Falchetta analogue by Field_All_R2: {fal_best_name}")
    print(f"Hybrid16 − that analogue, Field all R²: {mean_d:+.3f}  (95% boot CI {lo:+.3f} to {hi:+.3f})")
    print(f"Hybrid16 − that analogue, Gap R²:       {mean_g:+.3f}  (95% boot CI {lo_g:+.3f} to {hi_g:+.3f})")
    print(f"n_field={len(y_va)}  n_near={int(near.sum())}  n_gap={int(gap.sum())}")
    print(f"Wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
