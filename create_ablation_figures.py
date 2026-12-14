#!/usr/bin/env python3
"""Forward-selection curve and standardized ten-band Ridge coefficients."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ablation_features import BANDS, RIDGE_ALPHA, cols_b25

ROOT = Path(__file__).resolve().parent
ABLATION_CSV = ROOT / "cmu_ml_ablation_results.csv"
TRAIN_CSV = ROOT / "cmu_ml_training_month_matched.csv"
OUT_CURVE = ROOT / "paper" / "figures" / "fig_ablation_curve.png"
OUT_COEF_FIG = ROOT / "paper" / "figures" / "fig_ridge_coefficients.png"
OUT_COEF_CSV = ROOT / "cmu_ml_ridge_coefficients.csv"
OUT_PATH_CSV = ROOT / "cmu_ml_forward_path.csv"


def forward_path() -> pd.DataFrame:
    raw = pd.read_csv(ABLATION_CSV)
    forward = raw[raw["step"] == "forward"].sort_values("n_features")
    full = raw[raw["step"] == "full"].iloc[0]
    rows = []
    for row in forward.itertuples(index=False):
        names = [name.replace("_b25", "") for name in str(row.features).split(",")]
        rows.append(
            {
                "n_features": int(row.n_features),
                "added": names[-1],
                "subset": ", ".join(names),
                "r2_mean": float(row.r2_mean),
                "r2_std": float(row.r2_std),
                "rmse_mean": float(row.rmse_mean),
                "mae_mean": float(row.mae_mean),
            }
        )
    rows.append(
        {
            "n_features": 10,
            "added": "full set",
            "subset": ", ".join(BANDS),
            "r2_mean": float(full.r2_mean),
            "r2_std": float(full.r2_std),
            "rmse_mean": float(full.rmse_mean),
            "mae_mean": float(full.mae_mean),
        }
    )
    return pd.DataFrame(rows)


def fit_coefficients() -> pd.DataFrame:
    df = pd.read_csv(TRAIN_CSV).dropna()
    cols = cols_b25(BANDS)
    model = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    model.fit(df[cols].to_numpy(dtype=float), df["gvi_value"].to_numpy(dtype=float))
    coef = model.named_steps["ridge"].coef_
    out = pd.DataFrame({"band": BANDS, "standardized_coefficient": coef})
    out["abs_coefficient"] = out["standardized_coefficient"].abs()
    return out.sort_values("standardized_coefficient", ascending=False)


def save_curve(path: pd.DataFrame) -> None:
    forward = path[path["n_features"] <= 5]
    full = path[path["n_features"] == 10].iloc[0]
    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=160)
    ax.errorbar(
        forward["n_features"],
        forward["r2_mean"],
        yerr=forward["r2_std"],
        fmt="-o",
        color="#0072B2",
        ecolor="#7f7f7f",
        elinewidth=1,
        capsize=3,
        lw=1.6,
        markersize=6,
        label="Forward selection",
    )
    ax.axhline(
        full.r2_mean,
        color="#D55E00",
        ls="--",
        lw=1.2,
        label=f"Ten-band Ridge ({full.r2_mean:.3f})",
    )
    for row in forward.itertuples(index=False):
        label = row.added if row.n_features == 1 else f"+{row.added}"
        ax.annotate(
            label,
            (row.n_features, row.r2_mean),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlabel("Features in the forward subset")
    ax.set_ylabel("Spatial CV R²")
    ax.set_ylim(0.28, 0.62)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_CURVE, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_CURVE}")


def save_coefficients(coef: pd.DataFrame) -> None:
    ordered = coef.sort_values("standardized_coefficient")
    colors = ["#D55E00" if value < 0 else "#0072B2" for value in ordered["standardized_coefficient"]]
    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=160)
    ax.barh(ordered["band"], ordered["standardized_coefficient"], color=colors, height=0.7)
    ax.axvline(0, color="#444444", lw=0.8)
    ax.set_xlabel("Standardized Ridge coefficient")
    fig.tight_layout()
    fig.savefig(OUT_COEF_FIG, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_COEF_FIG}")


def main() -> None:
    path = forward_path()
    path.to_csv(OUT_PATH_CSV, index=False)
    coef = fit_coefficients()
    coef.drop(columns="abs_coefficient").to_csv(OUT_COEF_CSV, index=False)
    print(path.to_string(index=False))
    print(coef.drop(columns="abs_coefficient").to_string(index=False))
    save_curve(path)
    save_coefficients(coef)
    print(f"Saved {OUT_PATH_CSV}")
    print(f"Saved {OUT_COEF_CSV}")


if __name__ == "__main__":
    main()
