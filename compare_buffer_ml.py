#!/usr/bin/env python3
"""Compare 15 m vs 25 m Sentinel buffers for predicting SegFormer GVI."""

from __future__ import annotations

from pathlib import Path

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
CSV_PATH = ROOT / "cmu_ml_training_data.csv"
OUT_METRICS = ROOT / "cmu_ml_buffer_comparison.csv"
OUT_PRED = ROOT / "cmu_ml_buffer_cv_predictions.csv"
OUT_IMPORTANCE = ROOT / "cmu_ml_feature_importance.csv"

BANDS = ["NDVI", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B11", "B12"]
N_SPLITS = 5
RANDOM_STATE = 42


def feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    b15 = [f"{b}_b15" for b in BANDS]
    b25 = [f"{b}_b25" for b in BANDS]
    return {
        "buffer_15m": b15,
        "buffer_25m": b25,
        "buffer_15m+25m": b15 + b25,
    }


def spatial_groups(df: pd.DataFrame, n_clusters: int = 12) -> np.ndarray:
    """Cluster lat/lon so nearby points stay in the same CV fold."""
    coords = df[["lat", "lon"]].to_numpy()
    km = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10)
    return km.fit_predict(coords)


def make_models() -> dict[str, object]:
    return {
        "Ridge": make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0, random_state=RANDOM_STATE),
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "LightGBM": lgb.LGBMRegressor(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            verbosity=-1,
        ),
    }


def eval_fold(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    y = df["gvi_value"].to_numpy(dtype=float)
    groups = spatial_groups(df)
    gkf = GroupKFold(n_splits=N_SPLITS)
    sets = feature_sets(df)
    models = make_models()

    rows: list[dict] = []
    pred_rows: list[dict] = []
    importance_rows: list[dict] = []

    # Simple NDVI baselines (single feature)
    for label, col in [("NDVI_b15_only", "NDVI_b15"), ("NDVI_b25_only", "NDVI_b25")]:
        x = df[[col]].to_numpy(dtype=float)
        fold_metrics = []
        for fold, (tr, te) in enumerate(gkf.split(x, y, groups), start=1):
            model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            model.fit(x[tr], y[tr])
            pred = model.predict(x[te])
            m = eval_fold(y[te], pred)
            fold_metrics.append(m)
            for i, idx in enumerate(te):
                pred_rows.append(
                    {
                        "grid_id": df.iloc[idx]["grid_id"],
                        "feature_set": label,
                        "model": "Ridge_NDVI",
                        "fold": fold,
                        "y_true": y[idx],
                        "y_pred": float(pred[i]),
                    }
                )
        rows.append(
            {
                "feature_set": label,
                "model": "Ridge_NDVI",
                "rmse_mean": np.mean([m["rmse"] for m in fold_metrics]),
                "rmse_std": np.std([m["rmse"] for m in fold_metrics]),
                "mae_mean": np.mean([m["mae"] for m in fold_metrics]),
                "r2_mean": np.mean([m["r2"] for m in fold_metrics]),
                "r2_std": np.std([m["r2"] for m in fold_metrics]),
            }
        )

    for set_name, cols in sets.items():
        x = df[cols].to_numpy(dtype=float)
        for model_name, model in models.items():
            fold_metrics = []
            # collect LightGBM importances across folds
            fold_importances: list[np.ndarray] = []
            for fold, (tr, te) in enumerate(gkf.split(x, y, groups), start=1):
                # fresh clone via re-instantiate
                est = make_models()[model_name]
                est.fit(x[tr], y[tr])
                pred = est.predict(x[te])
                m = eval_fold(y[te], pred)
                fold_metrics.append(m)
                for i, idx in enumerate(te):
                    pred_rows.append(
                        {
                            "grid_id": df.iloc[idx]["grid_id"],
                            "feature_set": set_name,
                            "model": model_name,
                            "fold": fold,
                            "y_true": y[idx],
                            "y_pred": float(pred[i]),
                        }
                    )
                if model_name == "LightGBM":
                    fold_importances.append(est.feature_importances_.astype(float))
                elif model_name == "RandomForest":
                    fold_importances.append(est.feature_importances_.astype(float))

            rows.append(
                {
                    "feature_set": set_name,
                    "model": model_name,
                    "rmse_mean": np.mean([m["rmse"] for m in fold_metrics]),
                    "rmse_std": np.std([m["rmse"] for m in fold_metrics]),
                    "mae_mean": np.mean([m["mae"] for m in fold_metrics]),
                    "r2_mean": np.mean([m["r2"] for m in fold_metrics]),
                    "r2_std": np.std([m["r2"] for m in fold_metrics]),
                }
            )
            if fold_importances:
                mean_imp = np.mean(fold_importances, axis=0)
                for c, v in zip(cols, mean_imp):
                    importance_rows.append(
                        {
                            "feature_set": set_name,
                            "model": model_name,
                            "feature": c,
                            "importance_mean": float(v),
                        }
                    )

            print(
                f"{set_name:16s} | {model_name:12s} | "
                f"R²={rows[-1]['r2_mean']:.3f}±{rows[-1]['r2_std']:.3f} | "
                f"RMSE={rows[-1]['rmse_mean']:.2f}"
            )

    metrics = pd.DataFrame(rows).sort_values(
        ["r2_mean", "rmse_mean"], ascending=[False, True]
    )
    metrics.to_csv(OUT_METRICS, index=False)
    pd.DataFrame(pred_rows).to_csv(OUT_PRED, index=False)
    if importance_rows:
        pd.DataFrame(importance_rows).sort_values(
            ["feature_set", "model", "importance_mean"], ascending=[True, True, False]
        ).to_csv(OUT_IMPORTANCE, index=False)

    print("\n=== Ranking (by mean spatial-CV R²) ===")
    print(metrics.to_string(index=False))
    best = metrics.iloc[0]
    print(
        f"\nBest: {best['feature_set']} + {best['model']} "
        f"(R²={best['r2_mean']:.3f}, RMSE={best['rmse_mean']:.2f})"
    )
    print(f"Saved {OUT_METRICS}")
    print(f"Saved {OUT_PRED}")
    if importance_rows:
        print(f"Saved {OUT_IMPORTANCE}")


if __name__ == "__main__":
    main()
