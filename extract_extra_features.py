#!/usr/bin/env python3
"""Add spectral indices + canopy/DEM/WorldCover features; evaluate ML gain."""

from __future__ import annotations

import ast
import time
from pathlib import Path

import ee
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
MONTH_CSV = ROOT / "cmu_ml_training_month_matched.csv"
OUT_CSV = ROOT / "cmu_ml_training_enriched.csv"
OUT_METRICS = ROOT / "cmu_ml_enriched_comparison.csv"
VAL_GVI = ROOT / "validation_gvi.csv"
VAL_OUT = ROOT / "validation_vs_model_enriched.csv"
VAL_FEAT = ROOT / "validation_features_enriched.csv"

PROJECT = "shadow-494310"
BUFFER_M = 25
SCALE = 10
CHUNK = 200
N_SPLITS = 5
RANDOM_STATE = 42
BANDS = ["NDVI", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B11", "B12"]


def init_ee() -> None:
    try:
        ee.Initialize(project=PROJECT)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=PROJECT)


def add_indices(df: pd.DataFrame, suffix: str) -> pd.DataFrame:
    b3, b8, b11 = f"B3_{suffix}", f"B8_{suffix}", f"B11_{suffix}"
    if all(c in df.columns for c in (b3, b8, b11)):
        df[f"NDWI_{suffix}"] = (df[b3] - df[b8]) / (df[b3] + df[b8] + 1e-6)
        df[f"NDBI_{suffix}"] = (df[b11] - df[b8]) / (df[b11] + df[b8] + 1e-6)
    return df


def aux_image() -> ee.Image:
    canopy = ee.Image("users/nlang/ETH_GlobalCanopyHeight_2020_10m_v1").rename(
        "canopy_h"
    )
    canopy_sd = ee.Image("users/nlang/ETH_GlobalCanopyHeightSD_2020_10m_v1").rename(
        "canopy_sd"
    )
    tree = (
        ee.ImageCollection("ESA/WorldCover/v200")
        .first()
        .eq(10)
        .rename("tree_frac")
    )
    dem = ee.Image("NASA/NASADEM_HGT/001").select("elevation").rename("elev")
    slope = ee.Terrain.slope(dem).rename("slope")
    return canopy.addBands([canopy_sd, tree, dem, slope])


def sample_aux(df: pd.DataFrame, id_col: str = "grid_id") -> pd.DataFrame:
    img = aux_image()
    rows = df.dropna(subset=["lat", "lon"]).to_dict("records")
    out: list[dict] = []
    for i in range(0, len(rows), CHUNK):
        batch = rows[i : i + CHUNK]
        feats = []
        for r in batch:
            geom = ee.Geometry.Point([r["lon"], r["lat"]]).buffer(BUFFER_M)
            props = {id_col: r[id_col]}
            feats.append(ee.Feature(geom, props))
        info = img.reduceRegions(
            collection=ee.FeatureCollection(feats),
            reducer=ee.Reducer.mean(),
            scale=SCALE,
        ).getInfo()
        for f in info.get("features", []):
            out.append(f["properties"])
        print(f"  aux chunk {i // CHUNK + 1}: +{len(info.get('features', []))}")
        time.sleep(0.15)
    return pd.DataFrame(out)


def spatial_groups(df: pd.DataFrame) -> np.ndarray:
    return KMeans(n_clusters=12, random_state=RANDOM_STATE, n_init=10).fit_predict(
        df[["lat", "lon"]].to_numpy()
    )


def cv_score(x, y, groups, factory) -> dict[str, float]:
    gkf = GroupKFold(n_splits=N_SPLITS)
    r2s, rmses, maes = [], [], []
    for tr, te in gkf.split(x, y, groups):
        m = factory()
        m.fit(x[tr], y[tr])
        p = m.predict(x[te])
        r2s.append(r2_score(y[te], p))
        rmses.append(np.sqrt(mean_squared_error(y[te], p)))
        maes.append(mean_absolute_error(y[te], p))
    return {
        "r2_mean": float(np.mean(r2s)),
        "r2_std": float(np.std(r2s)),
        "rmse_mean": float(np.mean(rmses)),
        "mae_mean": float(np.mean(maes)),
    }


def main() -> None:
    init_ee()
    base = pd.read_csv(MONTH_CSV)
    print(f"Base month-matched: {len(base)}")
    for s in ("b15", "b25"):
        base = add_indices(base, s)

    print("Sampling canopy / WorldCover / DEM …")
    aux = sample_aux(base, "grid_id")
    aux_cols = ["canopy_h", "canopy_sd", "tree_frac", "elev", "slope"]
    enriched = base.merge(aux[["grid_id"] + aux_cols], on="grid_id", how="left")
    enriched.to_csv(OUT_CSV, index=False)
    print(f"Saved {OUT_CSV}  nulls:\n{enriched[aux_cols].isna().sum()}")

    groups = spatial_groups(enriched)
    y = enriched["gvi_value"].to_numpy(dtype=float)

    spectral_25 = [f"{b}_b25" for b in BANDS]
    indices_25 = ["NDWI_b25", "NDBI_b25"]
    feature_sets = {
        "spec25": spectral_25,
        "spec25+idx": spectral_25 + indices_25,
        "spec25+aux": spectral_25 + aux_cols,
        "spec25+idx+aux": spectral_25 + indices_25 + aux_cols,
        "aux_only": aux_cols,
        "canopy+tree": ["canopy_h", "tree_frac"],
    }

    rows = []
    best = None
    for name, cols in feature_sets.items():
        dfx = enriched.dropna(subset=cols)
        # align groups for dropped rows
        idx = dfx.index.to_numpy()
        # rebuild groups on full enriched positions
        g = spatial_groups(dfx)
        x = dfx[cols].to_numpy(dtype=float)
        yy = dfx["gvi_value"].to_numpy(dtype=float)

        for model_name, factory in [
            (
                "Ridge",
                lambda: make_pipeline(StandardScaler(), Ridge(alpha=3.0)),
            ),
            (
                "RandomForest",
                lambda: RandomForestRegressor(
                    n_estimators=300,
                    max_depth=12,
                    min_samples_leaf=3,
                    max_features=0.8,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
            (
                "LightGBM",
                lambda: lgb.LGBMRegressor(
                    n_estimators=400,
                    learning_rate=0.05,
                    num_leaves=31,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=RANDOM_STATE,
                    verbosity=-1,
                ),
            ),
        ]:
            m = cv_score(x, yy, g, factory)
            row = {"feature_set": name, "model": model_name, "n": len(dfx), **m}
            rows.append(row)
            print(
                f"{name:16s} {model_name:12s}  R²={m['r2_mean']:.3f}  RMSE={m['rmse_mean']:.2f}"
            )
            if best is None or m["r2_mean"] > best["r2_mean"]:
                best = row
                best_cols = cols
                best_factory = factory

    metrics = pd.DataFrame(rows).sort_values("r2_mean", ascending=False)
    metrics.to_csv(OUT_METRICS, index=False)
    print("\n=== Ranking ===")
    print(metrics.head(12).to_string(index=False))
    print(f"\nBest: {best}")
    print(f"Saved {OUT_METRICS}")

    # Field validation with best model
    print("\n=== Field validation ===")
    val = pd.read_csv(VAL_GVI).dropna(subset=["lat", "lon", "gvi_value"])
    # reuse month-matched sentinel b25 if available
    sent_path = ROOT / "validation_sentinel_month_matched.csv"
    if sent_path.exists():
        sent = pd.read_csv(sent_path)
    else:
        # minimal: need b25 bands — fall back to validation_sentinel_features + rename
        sent = pd.read_csv(ROOT / "validation_sentinel_features.csv")
        # that file has NDVI, B2... without _b25
        rename = {b: f"{b}_b25" for b in BANDS if b in sent.columns}
        sent = sent.rename(columns=rename)

    sent = add_indices(sent, "b25")
    # sample aux for validation (group_id)
    print("Sampling aux at validation points …")
    # sample_aux expects id col present in rows
    val_pts = val[["group_id", "lat", "lon"]].copy()
    aux_v = sample_aux(val_pts, "group_id")
    vfeat = val.merge(sent, on="group_id", how="inner").merge(
        aux_v[["group_id"] + aux_cols], on="group_id", how="left"
    )
    vfeat.to_csv(VAL_FEAT, index=False)

    cols = best_cols
    train = enriched.dropna(subset=cols)
    model = best_factory()
    model.fit(train[cols].to_numpy(dtype=float), train["gvi_value"].to_numpy(dtype=float))
    vuse = vfeat.dropna(subset=cols)
    pred = model.predict(vuse[cols].to_numpy(dtype=float))
    vuse = vuse.copy()
    vuse["predicted_gvi"] = pred
    vuse["residual"] = vuse["predicted_gvi"] - vuse["gvi_value"]
    vuse[
        [
            "group_id",
            "lat",
            "lon",
            "gvi_value",
            "predicted_gvi",
            "residual",
            "img_count",
            "capture_time_start",
        ]
    ].to_csv(VAL_OUT, index=False)
    yv = vuse["gvi_value"].to_numpy()
    print(
        f"Field n={len(vuse)}  features={best['feature_set']}  model={best['model']}\n"
        f"  R²={r2_score(yv, pred):.3f}  RMSE={np.sqrt(mean_squared_error(yv, pred)):.2f}  "
        f"MAE={mean_absolute_error(yv, pred):.2f}  r={np.corrcoef(yv, pred)[0,1]:.3f}"
    )
    print(f"Saved {VAL_OUT}")


if __name__ == "__main__":
    main()
