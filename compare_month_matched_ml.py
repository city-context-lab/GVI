#!/usr/bin/env python3
"""Compare year-median vs month-matched Sentinel features; light hyperparameter search."""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
YEAR_CSV = ROOT / "cmu_ml_training_data.csv"
MONTH_CSV = ROOT / "cmu_ml_training_month_matched.csv"
VAL_GVI = ROOT / "validation_gvi.csv"
VAL_SENT_OUT = ROOT / "validation_sentinel_month_matched.csv"
OUT_METRICS = ROOT / "cmu_ml_month_matched_comparison.csv"
OUT_VAL = ROOT / "validation_vs_model_month_matched.csv"

BANDS = ["NDVI", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B11", "B12"]
N_SPLITS = 5
RANDOM_STATE = 42
N_TUNE = 12  # random search trials per tree model


def feat_cols(suffix: str) -> list[str]:
    return [f"{b}_{suffix}" for b in BANDS]


def spatial_groups(df: pd.DataFrame, n_clusters: int = 12) -> np.ndarray:
    coords = df[["lat", "lon"]].to_numpy()
    return KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10).fit_predict(
        coords
    )


def eval_cv(x, y, groups, model_factory) -> dict[str, float]:
    gkf = GroupKFold(n_splits=N_SPLITS)
    rmses, maes, r2s = [], [], []
    for tr, te in gkf.split(x, y, groups):
        model = model_factory()
        model.fit(x[tr], y[tr])
        pred = model.predict(x[te])
        rmses.append(np.sqrt(mean_squared_error(y[te], pred)))
        maes.append(mean_absolute_error(y[te], pred))
        r2s.append(r2_score(y[te], pred))
    return {
        "rmse_mean": float(np.mean(rmses)),
        "rmse_std": float(np.std(rmses)),
        "mae_mean": float(np.mean(maes)),
        "r2_mean": float(np.mean(r2s)),
        "r2_std": float(np.std(r2s)),
    }


def tune_ridge(x, y, groups) -> tuple[float, dict]:
    best = None
    best_alpha = 1.0
    for alpha in [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]:
        m = eval_cv(
            x,
            y,
            groups,
            lambda a=alpha: make_pipeline(StandardScaler(), Ridge(alpha=a)),
        )
        if best is None or m["r2_mean"] > best["r2_mean"]:
            best, best_alpha = m, alpha
    return best_alpha, best


def tune_rf(x, y, groups) -> tuple[dict, dict]:
    space = {
        "n_estimators": [200, 400],
        "max_depth": [8, 12, 16, None],
        "min_samples_leaf": [2, 3, 5],
        "max_features": [0.5, 0.8, 1.0],
    }
    best_params, best = None, None
    for params in ParameterSampler(space, n_iter=N_TUNE, random_state=RANDOM_STATE):
        p = dict(params)
        m = eval_cv(
            x,
            y,
            groups,
            lambda p=p: RandomForestRegressor(
                random_state=RANDOM_STATE, n_jobs=-1, **p
            ),
        )
        if best is None or m["r2_mean"] > best["r2_mean"]:
            best, best_params = m, p
    return best_params, best


def tune_lgb(x, y, groups) -> tuple[dict, dict]:
    space = {
        "n_estimators": [200, 400, 600],
        "learning_rate": [0.03, 0.05, 0.1],
        "num_leaves": [15, 31, 63],
        "min_child_samples": [10, 20, 40],
        "subsample": [0.7, 0.9],
        "colsample_bytree": [0.7, 0.9],
    }
    best_params, best = None, None
    for params in ParameterSampler(space, n_iter=N_TUNE, random_state=RANDOM_STATE):
        p = dict(params)
        m = eval_cv(
            x,
            y,
            groups,
            lambda p=p: lgb.LGBMRegressor(
                random_state=RANDOM_STATE, verbosity=-1, **p
            ),
        )
        if best is None or m["r2_mean"] > best["r2_mean"]:
            best, best_params = m, p
    return best_params, best


def run_dataset(label: str, df: pd.DataFrame, rows: list[dict]) -> tuple[dict, object, list[str]]:
    """Return best overall config for this dataset."""
    groups = spatial_groups(df)
    y = df["gvi_value"].to_numpy(dtype=float)
    best_overall = None
    best_model_factory = None
    best_cols = None

    for set_name, cols in {
        "buffer_15m": feat_cols("b15"),
        "buffer_25m": feat_cols("b25"),
        "buffer_15m+25m": feat_cols("b15") + feat_cols("b25"),
        "NDVI_b25_only": ["NDVI_b25"],
    }.items():
        missing = [c for c in cols if c not in df.columns]
        if missing:
            print(f"  skip {set_name}: missing {missing}")
            continue
        x = df[cols].to_numpy(dtype=float)

        # Ridge tune
        alpha, m = tune_ridge(x, y, groups)
        row = {
            "dataset": label,
            "feature_set": set_name,
            "model": "Ridge",
            "params": f"alpha={alpha}",
            **m,
        }
        rows.append(row)
        print(
            f"  {label:14s} {set_name:16s} Ridge     "
            f"R²={m['r2_mean']:.3f} RMSE={m['rmse_mean']:.2f} ({row['params']})"
        )
        if best_overall is None or m["r2_mean"] > best_overall["r2_mean"]:
            best_overall = row
            a = alpha
            best_model_factory = lambda a=a: make_pipeline(
                StandardScaler(), Ridge(alpha=a)
            )
            best_cols = cols

        # Only full buffer sets get tree tuning (cost)
        if set_name not in {"buffer_25m", "buffer_15m+25m"}:
            continue

        rf_params, m = tune_rf(x, y, groups)
        row = {
            "dataset": label,
            "feature_set": set_name,
            "model": "RandomForest",
            "params": str(rf_params),
            **m,
        }
        rows.append(row)
        print(
            f"  {label:14s} {set_name:16s} RF        "
            f"R²={m['r2_mean']:.3f} RMSE={m['rmse_mean']:.2f}"
        )
        if m["r2_mean"] > best_overall["r2_mean"]:
            best_overall = row
            p = rf_params
            best_model_factory = lambda p=p: RandomForestRegressor(
                random_state=RANDOM_STATE, n_jobs=-1, **p
            )
            best_cols = cols

        lgb_params, m = tune_lgb(x, y, groups)
        row = {
            "dataset": label,
            "feature_set": set_name,
            "model": "LightGBM",
            "params": str(lgb_params),
            **m,
        }
        rows.append(row)
        print(
            f"  {label:14s} {set_name:16s} LightGBM  "
            f"R²={m['r2_mean']:.3f} RMSE={m['rmse_mean']:.2f}"
        )
        if m["r2_mean"] > best_overall["r2_mean"]:
            best_overall = row
            p = lgb_params
            best_model_factory = lambda p=p: lgb.LGBMRegressor(
                random_state=RANDOM_STATE, verbosity=-1, **p
            )
            best_cols = cols

    return best_overall, best_model_factory, best_cols


def extract_val_sentinel_month_matched(val: pd.DataFrame) -> pd.DataFrame:
    """Sept 2026 field photos → ±2 months around 2026-09."""
    import time

    import ee

    ee.Initialize(project="shadow-494310")
    bands = BANDS
    image = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterDate("2026-07-01", "2026-11-01")
        .filterBounds(ee.Geometry.Point([98.95, 18.80]))
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40))
        .median()
    )
    ndvi = image.normalizedDifference(["B8", "B4"]).rename("NDVI")
    image = image.addBands(ndvi).select(bands)

    rows = val.dropna(subset=["lat", "lon"]).to_dict("records")
    out = []
    for i in range(0, len(rows), 50):
        batch = rows[i : i + 50]
        feats = [
            ee.Feature(
                ee.Geometry.Point([r["lon"], r["lat"]]).buffer(25),
                {"group_id": int(r["group_id"])},
            )
            for r in batch
        ]
        info = image.reduceRegions(
            collection=ee.FeatureCollection(feats),
            reducer=ee.Reducer.mean(),
            scale=10,
        ).getInfo()
        for f in info.get("features", []):
            props = f["properties"]
            if any(props.get(b) is None for b in bands):
                continue
            renamed = {"group_id": props["group_id"]}
            for b in bands:
                renamed[f"{b}_b25"] = props[b]
            out.append(renamed)
        time.sleep(0.15)
    return pd.DataFrame(out)


def main() -> None:
    rows: list[dict] = []

    year_df = pd.read_csv(YEAR_CSV)
    print("=== Year-median dataset ===")
    best_year, _, _ = run_dataset("year_median", year_df, rows)

    if not MONTH_CSV.exists():
        raise FileNotFoundError(f"Missing {MONTH_CSV} — run extract_sentinel_month_matched.py")
    month_df = pd.read_csv(MONTH_CSV).dropna()
    print("\n=== Month-matched (±2 mo) dataset ===")
    best_month, month_factory, month_cols = run_dataset("month_matched", month_df, rows)

    metrics = pd.DataFrame(rows).sort_values(
        ["r2_mean", "rmse_mean"], ascending=[False, True]
    )
    metrics.to_csv(OUT_METRICS, index=False)

    print("\n=== Top 10 ===")
    print(
        metrics.head(10)[
            ["dataset", "feature_set", "model", "r2_mean", "rmse_mean", "params"]
        ].to_string(index=False)
    )
    print(f"\nBest year-median: {best_year}")
    print(f"Best month-matched: {best_month}")
    print(f"Saved {OUT_METRICS}")

    # Field validation with best month-matched model
    if VAL_GVI.exists() and month_factory is not None and month_cols is not None:
        print("\n=== Field validation (month-matched Sentinel around 2026-09) ===")
        val = pd.read_csv(VAL_GVI).dropna(subset=["lat", "lon", "gvi_value"])
        # train on month-matched with best cols
        use_cols = [c for c in month_cols if c.endswith("_b25") or c == "NDVI_b25"]
        # If best used 15+25, validation extract only has b25 — re-pick best b25-only from metrics
        b25_rows = metrics[
            (metrics["dataset"] == "month_matched")
            & (metrics["feature_set"] == "buffer_25m")
        ]
        if b25_rows.empty:
            print("No buffer_25m month_matched row; skip field re-validation")
            return
        best_b25 = b25_rows.iloc[0]
        cols = feat_cols("b25")
        x_tr = month_df[cols].to_numpy(dtype=float)
        y_tr = month_df["gvi_value"].to_numpy(dtype=float)

        # rebuild model from params string roughly
        if best_b25["model"] == "Ridge":
            alpha = float(str(best_b25["params"]).split("=")[1])
            model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        elif best_b25["model"] == "RandomForest":
            import ast

            model = RandomForestRegressor(
                random_state=RANDOM_STATE, n_jobs=-1, **ast.literal_eval(best_b25["params"])
            )
        else:
            import ast

            model = lgb.LGBMRegressor(
                random_state=RANDOM_STATE,
                verbosity=-1,
                **ast.literal_eval(best_b25["params"]),
            )
        model.fit(x_tr, y_tr)

        sent = extract_val_sentinel_month_matched(val)
        sent.to_csv(VAL_SENT_OUT, index=False)
        merged = val.merge(sent, on="group_id", how="inner")
        pred = model.predict(merged[cols].to_numpy(dtype=float))
        merged["predicted_gvi"] = pred
        merged["residual"] = merged["predicted_gvi"] - merged["gvi_value"]
        merged[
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
        ].to_csv(OUT_VAL, index=False)

        y = merged["gvi_value"].to_numpy()
        print(
            f"Field n={len(merged)}  model={best_b25['model']}  "
            f"R²={r2_score(y, pred):.3f}  RMSE={np.sqrt(mean_squared_error(y, pred)):.2f}  "
            f"MAE={mean_absolute_error(y, pred):.2f}  r={np.corrcoef(y, pred)[0,1]:.3f}"
        )
        print(f"Saved {OUT_VAL}")


if __name__ == "__main__":
    main()
