"""RBF SVR on the same spatial folds as the Ridge comparison."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

import compare_month_matched_ml as cmp

OUT = cmp.ROOT / "cache" / "svr_rbf_search.csv"
CS = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
EPSILONS = [0.5, 1.0, 2.0, 5.0, 10.0]
GAMMAS = ["scale", 0.01, 0.03, 0.1, 0.3, 1.0]


def main() -> None:
    df = pd.read_csv(cmp.MONTH_CSV).dropna()
    groups = cmp.spatial_groups(df)
    y = df["gvi_value"].to_numpy(dtype=float)
    sets = {
        "buffer_15m": cmp.feat_cols("b15"),
        "buffer_25m": cmp.feat_cols("b25"),
        "buffer_15m+25m": cmp.feat_cols("b15") + cmp.feat_cols("b25"),
    }
    rows: list[dict] = []
    for set_name, cols in sets.items():
        x = df[cols].to_numpy(dtype=float)
        for C in CS:
            for epsilon in EPSILONS:
                for gamma in GAMMAS:
                    started = time.time()
                    metrics = cmp.eval_cv(
                        x,
                        y,
                        groups,
                        lambda C=C, epsilon=epsilon, gamma=gamma: make_pipeline(
                            StandardScaler(),
                            SVR(kernel="rbf", C=C, epsilon=epsilon, gamma=gamma),
                        ),
                    )
                    row = {
                        "feature_set": set_name,
                        "C": C,
                        "epsilon": epsilon,
                        "gamma": gamma,
                        "seconds": round(time.time() - started, 2),
                        **metrics,
                    }
                    rows.append(row)
        best = max(rows, key=lambda r: (r["feature_set"] == set_name, r["r2_mean"]))
        # best among this set only
        here = [r for r in rows if r["feature_set"] == set_name]
        best = max(here, key=lambda r: r["r2_mean"])
        print(
            f"{set_name}: best R²={best['r2_mean']:.3f} RMSE={best['rmse_mean']:.2f} "
            f"C={best['C']} epsilon={best['epsilon']} gamma={best['gamma']}",
            flush=True,
        )
        pd.DataFrame(rows).to_csv(OUT, index=False)
    ranked = pd.DataFrame(rows).sort_values(["r2_mean", "rmse_mean"], ascending=[False, True])
    print(ranked.groupby("feature_set", as_index=False).first()[
        ["feature_set", "r2_mean", "rmse_mean", "mae_mean", "C", "epsilon", "gamma"]
    ].to_string(index=False))
    print(f"Saved {OUT} ({len(ranked)} rows)")


if __name__ == "__main__":
    main()
