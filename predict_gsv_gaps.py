#!/usr/bin/env python3
"""Predict GVI on campus grids without GSV; report gap-only field validation."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
GRID_SENT = ROOT / "data" / "campus_sentinel.csv"
GSV_GVI = ROOT / "cmu_gvi_final_results.csv"
VAL_GVI = ROOT / "validation_gvi.csv"
# preferred field predictions (month-matched full or ablation)
VAL_PRED_CANDIDATES = [
    ROOT / "validation_vs_model_month_matched.csv",
    ROOT / "validation_vs_model.csv",
    ROOT / "validation_vs_model_ablation.csv",
]

OUT_ALL = ROOT / "campus_gvi_gsv_gap_prediction.csv"
OUT_GAP = ROOT / "campus_gvi_gap_only.csv"
OUT_VAL = ROOT / "validation_gap_metrics.csv"
OUT_SUMMARY = ROOT / "gsv_gap_summary.csv"
OUT_MODEL = ROOT / "models" / "gapfill_ridge_campus_sentinel.joblib"

FEATS = ["NDVI", "B2", "B5", "B7", "B12"]  # available campus-wide; matches prior spectral set
RIDGE_ALPHA = 3.0
RANDOM_STATE = 42
GAP_THRESHOLDS_M = (30.0, 50.0, 100.0)


def spatial_groups(df: pd.DataFrame, n: int = 12) -> np.ndarray:
    return KMeans(n_clusters=n, random_state=RANDOM_STATE, n_init=10).fit_predict(
        df[["lat", "lon"]].to_numpy()
    )


def cv_report(df: pd.DataFrame) -> dict:
    x = df[FEATS].to_numpy(dtype=float)
    y = df["gvi_value"].to_numpy(dtype=float)
    groups = spatial_groups(df)
    gkf = GroupKFold(n_splits=5)
    r2s, rmses = [], []
    for tr, te in gkf.split(x, y, groups):
        m = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
        m.fit(x[tr], y[tr])
        p = m.predict(x[te])
        r2s.append(r2_score(y[te], p))
        rmses.append(np.sqrt(mean_squared_error(y[te], p)))
    return {
        "cv_r2_mean": float(np.mean(r2s)),
        "cv_r2_std": float(np.std(r2s)),
        "cv_rmse_mean": float(np.mean(rmses)),
    }


def haversine_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    R = 6371000.0
    la1, lo1 = np.radians(lat1), np.radians(lon1)
    la2, lo2 = np.radians(lat2), np.radians(lon2)
    dphi = la2 - la1
    dl = lo2 - lo1
    a = np.sin(dphi / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def nearest_gsv_dist_m(val: pd.DataFrame, gsv: pd.DataFrame) -> np.ndarray:
    glat = gsv["lat"].to_numpy(dtype=float)
    glon = gsv["lon"].to_numpy(dtype=float)
    out = []
    for la, lo in zip(val["lat"].to_numpy(), val["lon"].to_numpy()):
        d = haversine_m(la, lo, glat, glon)
        out.append(float(d.min()))
    return np.asarray(out)


def metrics(y_true, y_pred) -> dict:
    return {
        "n": int(len(y_true)),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 2 else np.nan,
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "pearson_r": float(np.corrcoef(y_true, y_pred)[0, 1])
        if len(y_true) > 2
        else np.nan,
        "bias": float(np.mean(y_pred - y_true)),
    }


def main() -> None:
    sent = pd.read_csv(GRID_SENT)
    gsv = pd.read_csv(GSV_GVI)
    missing = [c for c in FEATS if c not in sent.columns]
    if missing:
        raise ValueError(f"{GRID_SENT} missing {missing}")

    train = sent.merge(
        gsv[["grid_id", "gvi_value", "capture_date"]], on="grid_id", how="inner"
    )
    print(f"GSV-covered training grids: {len(train)}")
    print(f"Total campus grids: {len(sent)}")
    print(f"GSV gaps: {len(sent) - len(train)}")

    cv = cv_report(train)
    print(
        f"Spatial CV (campus_sentinel feats {FEATS}): "
        f"R²={cv['cv_r2_mean']:.3f}±{cv['cv_r2_std']:.3f}  RMSE={cv['cv_rmse_mean']:.2f}"
    )

    model = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    model.fit(train[FEATS].to_numpy(dtype=float), train["gvi_value"].to_numpy(dtype=float))

    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATS, "alpha": RIDGE_ALPHA}, OUT_MODEL)

    pred_all = sent.copy()
    pred_all["predicted_gvi"] = model.predict(pred_all[FEATS].to_numpy(dtype=float))
    covered_ids = set(train["grid_id"])
    pred_all["gsv_covered"] = pred_all["grid_id"].isin(covered_ids)
    pred_all = pred_all.merge(
        gsv[["grid_id", "gvi_value"]].rename(columns={"gvi_value": "observed_gvi"}),
        on="grid_id",
        how="left",
    )
    # for covered cells, keep observed; for gaps use prediction as fill
    pred_all["gvi_filled"] = np.where(
        pred_all["gsv_covered"],
        pred_all["observed_gvi"],
        pred_all["predicted_gvi"],
    )
    pred_all.to_csv(OUT_ALL, index=False)
    gap = pred_all.loc[~pred_all["gsv_covered"]].copy()
    gap.to_csv(OUT_GAP, index=False)
    print(f"Saved {OUT_ALL} ({len(pred_all)} rows)")
    print(f"Saved {OUT_GAP} ({len(gap)} gap predictions)")
    print(
        f"Gap predicted GVI: mean={gap['predicted_gvi'].mean():.1f} "
        f"range={gap['predicted_gvi'].min():.1f}–{gap['predicted_gvi'].max():.1f}"
    )

    # --- Field validation: gap vs near-GSV ---
    val = pd.read_csv(VAL_GVI).dropna(subset=["lat", "lon", "gvi_value"])
    pred_path = next((p for p in VAL_PRED_CANDIDATES if p.exists()), None)
    if pred_path is None:
        # predict field from nearest campus grid sentinel
        print("No validation_vs_model*.csv — predicting field from nearest grid features")
        dists = []
        preds = []
        for _, r in val.iterrows():
            d = haversine_m(r["lat"], r["lon"], sent["lat"].values, sent["lon"].values)
            j = int(np.argmin(d))
            dists.append(float(d[j]))
            preds.append(
                float(
                    model.predict(sent.iloc[[j]][FEATS].to_numpy(dtype=float))[0]
                )
            )
        vdf = val.copy()
        vdf["predicted_gvi"] = preds
        vdf["nearest_grid_dist_m"] = dists
    else:
        print(f"Using field predictions from {pred_path.name}")
        vpred = pd.read_csv(pred_path)
        vdf = val.merge(
            vpred[["group_id", "predicted_gvi"]], on="group_id", how="inner"
        )

    vdf["nearest_gsv_dist_m"] = nearest_gsv_dist_m(vdf, gsv)
    vdf["residual"] = vdf["predicted_gvi"] - vdf["gvi_value"]

    summary_rows = []
    # overall
    m_all = metrics(vdf["gvi_value"].to_numpy(), vdf["predicted_gvi"].to_numpy())
    summary_rows.append({"subset": "all_field", "threshold_m": None, **m_all})
    print(f"\nField ALL: n={m_all['n']} R²={m_all['r2']:.3f} r={m_all['pearson_r']:.3f} RMSE={m_all['rmse']:.2f}")

    for thr in GAP_THRESHOLDS_M:
        far = vdf[vdf["nearest_gsv_dist_m"] > thr]
        near = vdf[vdf["nearest_gsv_dist_m"] <= thr]
        if len(far) >= 3:
            mf = metrics(far["gvi_value"].to_numpy(), far["predicted_gvi"].to_numpy())
            summary_rows.append({"subset": "gap_field", "threshold_m": thr, **mf})
            print(
                f"Field GAP (>{thr:.0f}m from GSV): n={mf['n']} "
                f"R²={mf['r2']:.3f} r={mf['pearson_r']:.3f} RMSE={mf['rmse']:.2f}"
            )
        if len(near) >= 3:
            mn = metrics(near["gvi_value"].to_numpy(), near["predicted_gvi"].to_numpy())
            summary_rows.append({"subset": "near_gsv_field", "threshold_m": thr, **mn})
            print(
                f"Field NEAR (≤{thr:.0f}m): n={mn['n']} "
                f"R²={mn['r2']:.3f} r={mn['pearson_r']:.3f} RMSE={mn['rmse']:.2f}"
            )

    vdf.to_csv(OUT_VAL, index=False)
    summary = pd.DataFrame(summary_rows)
    # attach train cv
    summary.loc[len(summary)] = {
        "subset": "train_spatial_cv",
        "threshold_m": None,
        "n": len(train),
        "r2": cv["cv_r2_mean"],
        "rmse": cv["cv_rmse_mean"],
        "mae": np.nan,
        "pearson_r": np.nan,
        "bias": np.nan,
    }
    summary.to_csv(OUT_SUMMARY, index=False)
    print(f"\nSaved {OUT_VAL}")
    print(f"Saved {OUT_SUMMARY}")
    print(f"Saved model {OUT_MODEL}")


if __name__ == "__main__":
    main()
