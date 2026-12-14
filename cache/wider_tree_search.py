"""Wider tree search on the same spatial folds. Does not replace the Ridge model."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import lightgbm as lgb
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ParameterSampler

import compare_month_matched_ml as cmp

OUT = cmp.ROOT / "cache" / "wider_tree_search.csv"
N_ITER = 48

RF_SPACE = {
    "n_estimators": [200, 400, 800],
    "max_depth": [6, 10, 16, None],
    "min_samples_leaf": [1, 2, 5, 10],
    "min_samples_split": [2, 5, 10],
    "max_features": [0.3, 0.5, 0.8, 1.0],
}
LGB_SPACE = {
    "n_estimators": [200, 500, 1000],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "num_leaves": [7, 15, 31, 63],
    "min_child_samples": [5, 10, 20, 40],
    "subsample": [0.7, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [0.0, 1.0, 10.0],
}
PUBLISHED = {
    ("buffer_25m", "RandomForest"): {
        "n_estimators": 200,
        "min_samples_leaf": 5,
        "max_features": 0.8,
        "max_depth": 12,
    },
    ("buffer_15m+25m", "RandomForest"): {
        "n_estimators": 200,
        "min_samples_leaf": 2,
        "max_features": 0.5,
        "max_depth": None,
    },
    ("buffer_25m", "LightGBM"): {
        "subsample": 0.7,
        "num_leaves": 31,
        "n_estimators": 200,
        "min_child_samples": 10,
        "learning_rate": 0.03,
        "colsample_bytree": 0.9,
    },
    ("buffer_15m+25m", "LightGBM"): {
        "subsample": 0.7,
        "num_leaves": 15,
        "n_estimators": 200,
        "min_child_samples": 20,
        "learning_rate": 0.03,
        "colsample_bytree": 0.9,
    },
}


def plain(params: dict) -> dict:
    out = {}
    for key, value in params.items():
        if hasattr(value, "item"):
            value = value.item()
        out[key] = None if value is None else value
    return out


def rf_factory(params: dict):
    return lambda p=params: RandomForestRegressor(
        random_state=cmp.RANDOM_STATE, n_jobs=-1, **p
    )


def lgb_factory(params: dict):
    return lambda p=params: lgb.LGBMRegressor(
        random_state=cmp.RANDOM_STATE, verbosity=-1, n_jobs=-1, **p
    )


def main() -> None:
    df = pd.read_csv(cmp.MONTH_CSV).dropna()
    groups = cmp.spatial_groups(df)
    y = df["gvi_value"].to_numpy(dtype=float)
    sets = {
        "buffer_25m": cmp.feat_cols("b25"),
        "buffer_15m+25m": cmp.feat_cols("b15") + cmp.feat_cols("b25"),
    }
    rows: list[dict] = []
    for set_name, cols in sets.items():
        x = df[cols].to_numpy(dtype=float)
        jobs = [
            ("RandomForest", RF_SPACE, rf_factory),
            ("LightGBM", LGB_SPACE, lgb_factory),
        ]
        for model_name, space, factory in jobs:
            draws = [PUBLISHED[(set_name, model_name)]]
            draws.extend(plain(p) for p in ParameterSampler(space, n_iter=N_ITER, random_state=42))
            seen = set()
            for i, params in enumerate(draws, start=1):
                key = tuple(sorted(params.items(), key=lambda kv: kv[0]))
                if key in seen:
                    continue
                seen.add(key)
                started = time.time()
                metrics = cmp.eval_cv(x, y, groups, factory(params))
                row = {
                    "feature_set": set_name,
                    "model": model_name,
                    "trial": i,
                    "seconds": round(time.time() - started, 1),
                    **metrics,
                    "params": str(params),
                }
                rows.append(row)
                print(
                    f"{set_name:16s} {model_name:12s} {i:02d}  "
                    f"R²={metrics['r2_mean']:.3f}  RMSE={metrics['rmse_mean']:.2f}  "
                    f"{row['seconds']}s",
                    flush=True,
                )
                pd.DataFrame(rows).to_csv(OUT, index=False)
    ranked = pd.DataFrame(rows).sort_values(["r2_mean", "rmse_mean"], ascending=[False, True])
    print("\nBest of each model")
    print(
        ranked.groupby(["feature_set", "model"], as_index=False)
        .first()[["feature_set", "model", "r2_mean", "rmse_mean", "mae_mean", "params"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
