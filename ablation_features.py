#!/usr/bin/env python3
"""Feature ablation / selection for month-matched Sentinel → GVI (spatial CV)."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
TRAIN_CSV = ROOT / "cmu_ml_training_month_matched.csv"
# optional enriched for aux ablation
ENRICHED_CSV = ROOT / "cmu_ml_training_enriched.csv"
OUT_CSV = ROOT / "cmu_ml_ablation_results.csv"
VAL_GVI = ROOT / "validation_gvi.csv"
VAL_SENT = ROOT / "validation_sentinel_month_matched.csv"
OUT_VAL = ROOT / "validation_vs_model_ablation.csv"

BANDS = ["NDVI", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B11", "B12"]
OLD_SPECTRAL = ["B12", "B2", "NDVI", "B5", "B7"]  # from prior spatial_lightgbm
N_SPLITS = 5
RANDOM_STATE = 42
RIDGE_ALPHA = 3.0


def cols_b25(names: list[str]) -> list[str]:
    return [f"{n}_b25" if not n.endswith("_b25") else n for n in names]


def spatial_groups(df: pd.DataFrame) -> np.ndarray:
    return KMeans(n_clusters=12, random_state=RANDOM_STATE, n_init=10).fit_predict(
        df[["lat", "lon"]].to_numpy()
    )


def cv_metrics(df: pd.DataFrame, feature_cols: list[str], groups: np.ndarray) -> dict:
    x = df[feature_cols].to_numpy(dtype=float)
    y = df["gvi_value"].to_numpy(dtype=float)
    gkf = GroupKFold(n_splits=N_SPLITS)
    r2s, rmses, maes = [], [], []
    for tr, te in gkf.split(x, y, groups):
        model = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
        model.fit(x[tr], y[tr])
        pred = model.predict(x[te])
        r2s.append(r2_score(y[te], pred))
        rmses.append(np.sqrt(mean_squared_error(y[te], pred)))
        maes.append(mean_absolute_error(y[te], pred))
    return {
        "n_features": len(feature_cols),
        "features": ",".join(feature_cols),
        "r2_mean": float(np.mean(r2s)),
        "r2_std": float(np.std(r2s)),
        "rmse_mean": float(np.mean(rmses)),
        "mae_mean": float(np.mean(maes)),
    }


def main() -> None:
    df = pd.read_csv(TRAIN_CSV).dropna()
    all_cols = cols_b25(BANDS)
    groups = spatial_groups(df)
    rows: list[dict] = []

    # 1) Full set baseline
    m = cv_metrics(df, all_cols, groups)
    rows.append({"step": "full", "dropped": "", **m})
    print(f"FULL ({m['n_features']}): R²={m['r2_mean']:.3f} RMSE={m['rmse_mean']:.2f}")

    # 2) Leave-one-out ablation
    print("\n=== Leave-one-out ===")
    for b in BANDS:
        cols = [c for c in all_cols if c != f"{b}_b25"]
        m = cv_metrics(df, cols, groups)
        rows.append({"step": "loo", "dropped": b, **m})
        print(f"  drop {b:5s}: R²={m['r2_mean']:.3f} RMSE={m['rmse_mean']:.2f}")

    # 3) Prior paper/model subset
    old_cols = cols_b25(OLD_SPECTRAL)
    m = cv_metrics(df, old_cols, groups)
    rows.append({"step": "prior_subset", "dropped": "others", **m})
    print(
        f"\nPRIOR subset {OLD_SPECTRAL}: R²={m['r2_mean']:.3f} RMSE={m['rmse_mean']:.2f}"
    )

    # 4) Single-feature baselines
    print("\n=== Single features ===")
    for b in BANDS:
        cols = [f"{b}_b25"]
        m = cv_metrics(df, cols, groups)
        rows.append({"step": "single", "dropped": f"all_but_{b}", **m})
        print(f"  only {b:5s}: R²={m['r2_mean']:.3f}")

    # 5) Greedy backward elimination
    print("\n=== Greedy backward elimination ===")
    current = list(all_cols)
    m = cv_metrics(df, current, groups)
    rows.append({"step": "backward", "dropped": "start_full", **m})
    improved = True
    while len(current) > 1 and improved:
        improved = False
        base_r2 = cv_metrics(df, current, groups)["r2_mean"]
        best_drop, best_m = None, None
        for c in current:
            trial = [x for x in current if x != c]
            mt = cv_metrics(df, trial, groups)
            if best_m is None or mt["r2_mean"] > best_m["r2_mean"]:
                best_m, best_drop = mt, c
        if best_m["r2_mean"] >= base_r2 - 1e-6:  # allow equal or better
            # only accept if strictly better, or equal with fewer features
            if best_m["r2_mean"] > base_r2 + 1e-4 or (
                abs(best_m["r2_mean"] - base_r2) <= 1e-4 and len(current) > 2
            ):
                if best_m["r2_mean"] > base_r2 + 1e-4:
                    current = [x for x in current if x != best_drop]
                    rows.append(
                        {
                            "step": "backward",
                            "dropped": best_drop.replace("_b25", ""),
                            **best_m,
                        }
                    )
                    print(
                        f"  drop {best_drop}: R²={best_m['r2_mean']:.3f} "
                        f"(was {base_r2:.3f}) keep={len(current)}"
                    )
                    improved = True
                elif abs(best_m["r2_mean"] - base_r2) <= 1e-4:
                    # tie → drop for parsimony
                    current = [x for x in current if x != best_drop]
                    rows.append(
                        {
                            "step": "backward",
                            "dropped": best_drop.replace("_b25", "") + "(tie)",
                            **best_m,
                        }
                    )
                    print(
                        f"  drop {best_drop} (tie): R²={best_m['r2_mean']:.3f} "
                        f"keep={len(current)}"
                    )
                    improved = True

    # 6) Greedy forward selection from empty
    print("\n=== Greedy forward selection ===")
    remaining = list(all_cols)
    selected: list[str] = []
    best_forward_r2 = -1e9
    while remaining:
        best_add, best_m = None, None
        for c in remaining:
            trial = selected + [c]
            mt = cv_metrics(df, trial, groups)
            if best_m is None or mt["r2_mean"] > best_m["r2_mean"]:
                best_m, best_add = mt, c
        if best_m["r2_mean"] > best_forward_r2 + 1e-4:
            selected.append(best_add)
            remaining.remove(best_add)
            best_forward_r2 = best_m["r2_mean"]
            rows.append(
                {
                    "step": "forward",
                    "dropped": "add_" + best_add.replace("_b25", ""),
                    **best_m,
                }
            )
            print(
                f"  add {best_add}: R²={best_m['r2_mean']:.3f} n={len(selected)}"
            )
        else:
            break

    # 7) Small exhaustive search among top-correlated bands (size 3–6)
    print("\n=== Exhaustive subsets (size 3–5) on top-corr bands ===")
    corrs = {
        b: abs(df[f"{b}_b25"].corr(df["gvi_value"]))
        for b in BANDS
    }
    top = [b for b, _ in sorted(corrs.items(), key=lambda x: -x[1])[:7]]
    print("  top-|corr| bands:", top, {b: round(corrs[b], 3) for b in top})
    for k in (3, 4, 5):
        best_combo, best_m = None, None
        for combo in combinations(top, k):
            cols = cols_b25(list(combo))
            mt = cv_metrics(df, cols, groups)
            if best_m is None or mt["r2_mean"] > best_m["r2_mean"]:
                best_m, best_combo = mt, combo
        rows.append(
            {
                "step": f"exhaustive_k{k}",
                "dropped": "keep_" + "+".join(best_combo),
                **best_m,
            }
        )
        print(
            f"  best k={k}: {best_combo}  R²={best_m['r2_mean']:.3f} "
            f"RMSE={best_m['rmse_mean']:.2f}"
        )

    # 8) If enriched exists: prior spectral + aux ablation
    if ENRICHED_CSV.exists():
        print("\n=== Enriched aux add-on ablation ===")
        en = pd.read_csv(ENRICHED_CSV)
        aux = ["canopy_h", "canopy_sd", "tree_frac", "elev", "slope"]
        # use prior or full spectral
        for spec_name, spec in [
            ("full", BANDS),
            ("prior", OLD_SPECTRAL),
            ("forward_best", None),
        ]:
            if spec is None:
                # take best forward from rows
                fwd = [r for r in rows if r["step"] == "forward"]
                if not fwd:
                    continue
                spec_cols = fwd[-1]["features"].split(",")
            else:
                spec_cols = cols_b25(spec)
            g_en = spatial_groups(en.dropna(subset=spec_cols + aux))
            en2 = en.dropna(subset=spec_cols + aux)
            g_en = spatial_groups(en2)
            m0 = cv_metrics(en2, spec_cols, g_en)
            rows.append(
                {
                    "step": "enriched_base",
                    "dropped": spec_name,
                    **m0,
                }
            )
            for a in aux:
                cols = spec_cols + [a]
                m = cv_metrics(en2, cols, g_en)
                rows.append(
                    {
                        "step": "enriched_add",
                        "dropped": f"{spec_name}+{a}",
                        **m,
                    }
                )
            mall = cv_metrics(en2, spec_cols + aux, g_en)
            rows.append(
                {
                    "step": "enriched_add",
                    "dropped": f"{spec_name}+all_aux",
                    **mall,
                }
            )
            print(
                f"  {spec_name}: base R²={m0['r2_mean']:.3f}  "
                f"+all_aux R²={mall['r2_mean']:.3f}"
            )

    results = pd.DataFrame(rows).sort_values(
        ["r2_mean", "n_features"], ascending=[False, True]
    )
    results.to_csv(OUT_CSV, index=False)
    best = results.iloc[0]
    print("\n=== BEST overall ===")
    print(
        f"step={best['step']}  R²={best['r2_mean']:.3f}  RMSE={best['rmse_mean']:.2f}\n"
        f"features ({best['n_features']}): {best['features']}"
    )
    print(f"Saved {OUT_CSV}")

    # Field validation with best feature set
    if VAL_GVI.exists() and VAL_SENT.exists():
        best_cols = best["features"].split(",")
        # only b25 spectral columns available in val sent
        usable = [c for c in best_cols if c in pd.read_csv(VAL_SENT, nrows=0).columns]
        if len(usable) < len(best_cols):
            # if best used aux, fall back to best spectral-only row
            spec_only = results[
                results["features"].apply(
                    lambda s: all(
                        x.startswith(tuple(f"{b}_b25" for b in BANDS))
                        or x.split("_")[0] in BANDS
                        for x in s.split(",")
                    )
                    and "canopy" not in s
                    and "elev" not in s
                    and "tree" not in s
                    and "slope" not in s
                )
            ]
            # simpler: filter features that are all in BANDS_b25
            def is_spec(s: str) -> bool:
                parts = s.split(",")
                return all(p in all_cols for p in parts)

            spec_only = results[results["features"].apply(is_spec)]
            best_cols = spec_only.iloc[0]["features"].split(",")
            print(
                f"\nField val uses best spectral-only: R²_cv="
                f"{spec_only.iloc[0]['r2_mean']:.3f}  {best_cols}"
            )

        model = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
        model.fit(df[best_cols].to_numpy(dtype=float), df["gvi_value"].to_numpy())
        val = pd.read_csv(VAL_GVI).dropna(subset=["lat", "lon", "gvi_value"])
        sent = pd.read_csv(VAL_SENT)
        merged = val.merge(sent, on="group_id", how="inner")
        pred = model.predict(merged[best_cols].to_numpy(dtype=float))
        merged = merged.copy()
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
            f"Field n={len(merged)}  R²={r2_score(y, pred):.3f}  "
            f"RMSE={np.sqrt(mean_squared_error(y, pred)):.2f}  "
            f"r={np.corrcoef(y, pred)[0,1]:.3f}"
        )
        print(f"Saved {OUT_VAL}")


if __name__ == "__main__":
    main()
