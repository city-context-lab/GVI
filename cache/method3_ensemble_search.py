#!/usr/bin/env python3
"""Evaluate Method 3: Ensemble / Stacking of Ridge + RBF-SVR + RandomForest across Baseline and Method 2 feature sets."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_month_matched_ml as cmp

ROOT = cmp.ROOT
OUT_CSV = ROOT / "cache" / "method3_ensemble_search.csv"

LAT_M = 110680.0
LON_M = 111320.0 * np.cos(np.radians(18.80))


def main() -> None:
    train_df = pd.read_csv(cmp.MONTH_CSV).dropna().reset_index(drop=True)
    enr_df = pd.read_csv(ROOT / "cmu_ml_training_enriched.csv").reset_index(drop=True)
    campus_df = pd.read_csv(ROOT / "campus_gvi_predicted_202210_202303.csv")
    val_df = pd.read_csv(ROOT / "validation_vs_model_month_matched.csv")
    val_s2 = pd.read_csv(ROOT / "validation_sentinel_month_matched.csv")

    aux_cols = ["canopy_h", "canopy_sd", "tree_frac", "elev", "slope"]
    df = train_df.merge(enr_df[["grid_id"] + aux_cols], on="grid_id", how="left")
    for c in ["canopy_h", "canopy_sd"]:
        df[c] = df[c].fillna(df[c].median())

    xy_campus = np.column_stack(
        [campus_df["lon"].to_numpy(float) * LON_M, campus_df["lat"].to_numpy(float) * LAT_M]
    )
    tree_campus = cKDTree(xy_campus)
    xy_tr = np.column_stack(
        [df["lon"].to_numpy(float) * LON_M, df["lat"].to_numpy(float) * LAT_M]
    )
    tree_tr = cKDTree(xy_tr)

    campus_df["NDWI"] = (campus_df["B3"] - campus_df["B8"]) / (
        campus_df["B3"] + campus_df["B8"] + 1e-6
    )
    campus_df["NDBI"] = (campus_df["B11"] - campus_df["B8"]) / (
        campus_df["B11"] + campus_df["B8"] + 1e-6
    )
    campus_df["built_proxy"] = (
        (campus_df["NDVI"] < 0.35) | (campus_df["NDBI"] > -0.05)
    ).astype(float)

    static_cols = ["built_proxy", "NDVI", "NDBI"]
    static_mat = campus_df[static_cols].to_numpy(float)

    def add_features(d: pd.DataFrame, has_aux: bool) -> pd.DataFrame:
        d = d.copy()
        B2, B3, B4, B5, B6, B7, B8, B11, B12 = [
            d[f"{b}_b25"]
            for b in ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B11", "B12"]
        ]
        eps = 1e-6
        d["NDWI_b25"] = (B3 - B8) / (B3 + B8 + eps)
        d["NDBI_b25"] = (B11 - B8) / (B11 + B8 + eps)
        d["BSI_b25"] = ((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2) + eps)
        d["NDRE1_b25"] = (B8 - B5) / (B8 + B5 + eps)
        d["NBR_b25"] = (B8 - B12) / (B8 + B12 + eps)
        d["EVI_b25"] = 2.5 * (B8 - B4) / (B8 + 6.0 * B4 - 7.5 * B2 + 10000.0 + eps)
        d["SWIR_ratio_b25"] = B11 / (B12 + eps)
        d["built_score_b25"] = 1.0 / (1.0 + np.exp(-10.0 * (d["BSI_b25"] + 0.05)))

        xy = np.column_stack(
            [d["lon"].to_numpy(float) * LON_M, d["lat"].to_numpy(float) * LAT_M]
        )
        new_cols = {}
        for radius in [35.0, 50.0]:
            neighbors = tree_campus.query_ball_point(xy, r=radius)
            means = np.zeros((len(d), len(static_cols)))
            stds = np.zeros((len(d), len(static_cols)))
            for i, idx in enumerate(neighbors):
                if len(idx) == 0:
                    _, nearest_idx = tree_campus.query(xy[i], k=1)
                    idx = [nearest_idx]
                sub = static_mat[idx]
                means[i] = sub.mean(axis=0)
                stds[i] = sub.std(axis=0) if len(idx) > 1 else 0.0
            for j, b in enumerate(static_cols):
                new_cols[f"{b}_mean_{int(radius)}m"] = means[:, j]
                new_cols[f"{b}_std_{int(radius)}m"] = stds[:, j]
        if not has_aux:
            _, idx_tr = tree_tr.query(xy, k=3)
            for c in aux_cols:
                new_cols[c] = df[c].to_numpy(float)[idx_tr].mean(axis=1)
        return pd.concat([d, pd.DataFrame(new_cols, index=d.index)], axis=1)

    tr = add_features(df, has_aux=True)
    va = add_features(val_df.merge(val_s2, on="group_id", how="inner"), has_aux=False)
    groups = cmp.spatial_groups(tr)
    y_tr = tr["gvi_value"].to_numpy(float)
    y_va = va["gvi_value"].to_numpy(float)
    mask_far = va["nearest_gsv_dist_m"].to_numpy(float) > 50.0
    mask_near = ~mask_far

    base25 = [f"{b}_b25" for b in cmp.BANDS]
    fsets = {
        "1_baseline_25m": base25,
        "2_25m_plus_built_indices": base25 + ["BSI_b25", "NDBI_b25", "built_score_b25"],
        "3_25m_plus_8_spectral_indices": base25
        + [
            "NDWI_b25",
            "NDBI_b25",
            "BSI_b25",
            "NDRE1_b25",
            "NBR_b25",
            "EVI_b25",
            "SWIR_ratio_b25",
            "built_score_b25",
        ],
        "6_25m_plus_built_texture_combined": base25
        + [
            "BSI_b25",
            "NDBI_b25",
            "built_score_b25",
            "built_proxy_mean_35m",
            "built_proxy_mean_50m",
            "NDVI_std_50m",
        ],
        "7_25m_plus_built_elev_swir": base25
        + [
            "built_proxy_mean_35m",
            "built_proxy_mean_50m",
            "elev",
            "SWIR_ratio_b25",
        ],
    }

    def make_ridge(a: float = 10.0):
        return make_pipeline(StandardScaler(), Ridge(alpha=a))

    def make_svr_cv():
        return make_pipeline(StandardScaler(), SVR(kernel="rbf", C=30.0, epsilon=10.0, gamma=0.03))

    def make_svr_lowg():
        return make_pipeline(StandardScaler(), SVR(kernel="rbf", C=3.0, epsilon=5.0, gamma=0.003))

    def make_rf():
        return RandomForestRegressor(
            n_estimators=400,
            max_depth=8,
            min_samples_leaf=5,
            max_features=0.5,
            random_state=42,
            n_jobs=1,
        )

    gkf = GroupKFold(n_splits=5)
    rows = []

    for fname, cols in fsets.items():
        X_tr = tr[cols].to_numpy(float)
        X_va = va[cols].to_numpy(float)
        folds = list(gkf.split(X_tr, y_tr, groups))

        oof_r3 = np.zeros_like(y_tr)
        oof_r10 = np.zeros_like(y_tr)
        oof_svr_cv = np.zeros_like(y_tr)
        oof_svr_lg = np.zeros_like(y_tr)
        oof_rf = np.zeros_like(y_tr)

        for tr_i, te_i in folds:
            oof_r3[te_i] = np.clip(make_ridge(3.0).fit(X_tr[tr_i], y_tr[tr_i]).predict(X_tr[te_i]), 0, 100)
            oof_r10[te_i] = np.clip(make_ridge(10.0).fit(X_tr[tr_i], y_tr[tr_i]).predict(X_tr[te_i]), 0, 100)
            oof_svr_cv[te_i] = np.clip(make_svr_cv().fit(X_tr[tr_i], y_tr[tr_i]).predict(X_tr[te_i]), 0, 100)
            oof_svr_lg[te_i] = np.clip(make_svr_lg().fit(X_tr[tr_i], y_tr[tr_i]).predict(X_tr[te_i]), 0, 100) if False else np.clip(make_svr_lowg().fit(X_tr[tr_i], y_tr[tr_i]).predict(X_tr[te_i]), 0, 100)
            oof_rf[te_i] = np.clip(make_rf().fit(X_tr[tr_i], y_tr[tr_i]).predict(X_tr[te_i]), 0, 100)

        val_r3 = np.clip(make_ridge(3.0).fit(X_tr, y_tr).predict(X_va), 0, 100)
        val_r10 = np.clip(make_ridge(10.0).fit(X_tr, y_tr).predict(X_va), 0, 100)
        val_svr_cv = np.clip(make_svr_cv().fit(X_tr, y_tr).predict(X_va), 0, 100)
        val_svr_lg = np.clip(make_svr_lowg().fit(X_tr, y_tr).predict(X_va), 0, 100)
        val_rf = np.clip(make_rf().fit(X_tr, y_tr).predict(X_va), 0, 100)

        candidates = [
            ("Ridge(a=3)", oof_r3, val_r3),
            ("Ridge(a=10)", oof_r10, val_r10),
            ("RBF-SVR(C=30,e=10,g=0.03)", oof_svr_cv, val_svr_cv),
            ("RBF-SVR(C=3,e=5,g=0.003)", oof_svr_lg, val_svr_lg),
            ("RandomForest", oof_rf, val_rf),
            (
                "Ridge+SVR_cv+RF (0.5/0.25/0.25)",
                0.5 * oof_r10 + 0.25 * oof_svr_cv + 0.25 * oof_rf,
                0.5 * val_r10 + 0.25 * val_svr_cv + 0.25 * val_rf,
            ),
            (
                "Ridge+SVR_lowg+RF (0.5/0.25/0.25)",
                0.5 * oof_r10 + 0.25 * oof_svr_lg + 0.25 * oof_rf,
                0.5 * val_r10 + 0.25 * val_svr_lg + 0.25 * val_rf,
            ),
            (
                "Ridge+RF (0.65/0.35)",
                0.65 * oof_r10 + 0.35 * oof_rf,
                0.65 * val_r10 + 0.35 * val_rf,
            ),
        ]

        for mname, oof_p, val_p in candidates:
            fold_r2s = [r2_score(y_tr[te_i], oof_p[te_i]) for _, te_i in folds]
            fold_rmses = [np.sqrt(mean_squared_error(y_tr[te_i], oof_p[te_i])) for _, te_i in folds]
            rows.append(
                {
                    "feature_set": fname,
                    "n_features": len(cols),
                    "model": mname,
                    "cv_r2_mean": float(np.mean(fold_r2s)),
                    "cv_r2_std": float(np.std(fold_r2s)),
                    "cv_rmse_mean": float(np.mean(fold_rmses)),
                    "val_all_r2": float(r2_score(y_va, val_p)),
                    "val_all_rmse": float(np.sqrt(mean_squared_error(y_va, val_p))),
                    "val_near50m_r2": float(r2_score(y_va[mask_near], val_p[mask_near])),
                    "val_far50m_r2": float(r2_score(y_va[mask_far], val_p[mask_far])),
                }
            )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CSV, index=False)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
