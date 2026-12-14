#!/usr/bin/env python3
"""Out-of-fold scatter and residuals for the ten-band 25 m Ridge model.

Uses the same spatial groups as compare_month_matched_ml.py: 12 KMeans
clusters, GroupKFold with five folds, StandardScaler, Ridge alpha=3.
Residual is predicted minus observed.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compare_month_matched_ml import BANDS, feat_cols, spatial_groups
from create_spatial_cv_figure import add_scale_bar, campus_boundary, fetch_basemap

ROOT = Path(__file__).resolve().parent
TRAIN_CSV = ROOT / "cmu_ml_training_month_matched.csv"
OUT_CSV = ROOT / "cmu_ml_cv_oof_predictions.csv"
OUT_SCATTER = ROOT / "paper" / "figures" / "fig_cv_scatter.png"
OUT_DIAG = ROOT / "paper" / "figures" / "fig_cv_residuals.png"
OUT_MAP = ROOT / "paper" / "figures" / "fig_cv_residual_map.png"
RIDGE_ALPHA = 3.0
N_SPLITS = 5


def oof_predictions(df: pd.DataFrame) -> pd.DataFrame:
    cols = feat_cols("b25")
    x = df[cols].to_numpy(dtype=float)
    y = df["gvi_value"].to_numpy(dtype=float)
    groups = spatial_groups(df)
    pred = np.empty(len(df), dtype=float)
    fold = np.empty(len(df), dtype=int)
    for i, (tr, te) in enumerate(GroupKFold(n_splits=N_SPLITS).split(x, y, groups), start=1):
        model = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
        model.fit(x[tr], y[tr])
        pred[te] = model.predict(x[te])
        fold[te] = i
        print(
            f"fold {i} n={len(te)} "
            f"R²={r2_score(y[te], pred[te]):.3f} "
            f"RMSE={np.sqrt(mean_squared_error(y[te], pred[te])):.2f}"
        )
    out = df[["grid_id", "lat", "lon", "gvi_value"]].copy()
    out["predicted_gvi"] = pred
    out["residual"] = pred - y
    out["fold"] = fold
    return out


def save_scatter(df: pd.DataFrame) -> None:
    y = df["gvi_value"].to_numpy()
    pred = df["predicted_gvi"].to_numpy()
    lo = min(y.min(), pred.min()) - 2
    hi = max(y.max(), pred.max()) + 2
    fig, ax = plt.subplots(figsize=(5.4, 5.2), dpi=160)
    ax.scatter(y, pred, s=12, c="#2c7fb8", alpha=0.45, linewidths=0, rasterized=True)
    ax.plot([lo, hi], [lo, hi], color="#444444", lw=1, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Observed GVI (%)")
    ax.set_ylabel("Predicted GVI (%)")
    pooled_r2 = r2_score(y, pred)
    rmse = float(np.sqrt(mean_squared_error(y, pred)))
    mae = float(mean_absolute_error(y, pred))
    ax.text(
        0.04,
        0.96,
        f"n = {len(df):,}\npooled R² = {pooled_r2:.3f}\nRMSE = {rmse:.2f}\nMAE = {mae:.2f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#cccccc", "linewidth": 0.6},
    )
    fig.tight_layout()
    fig.savefig(OUT_SCATTER, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_SCATTER}")


def save_diagnostics(df: pd.DataFrame) -> None:
    resid = df["residual"].to_numpy()
    pred = df["predicted_gvi"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), dpi=160)

    axes[0].scatter(pred, resid, s=12, c="#2c7fb8", alpha=0.45, linewidths=0, rasterized=True)
    axes[0].axhline(0, color="#444444", lw=1)
    axes[0].set_xlabel("Predicted GVI (%)")
    axes[0].set_ylabel("Residual (predicted − observed)")

    axes[1].hist(resid, bins=30, color="#2c7fb8", edgecolor="white", linewidth=0.4)
    axes[1].axvline(0, color="#444444", lw=1)
    axes[1].axvline(float(np.mean(resid)), color="#D55E00", lw=1.2, label=f"mean {np.mean(resid):+.2f}")
    axes[1].set_xlabel("Residual (predicted − observed)")
    axes[1].set_ylabel("Cells")
    axes[1].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIAG, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIAG}")


def save_map(df: pd.DataFrame) -> None:
    campus = campus_boundary()
    minx, miny, maxx, maxy = campus.total_bounds
    pad_x, pad_y = 0.0016, 0.0012
    west, south, east, north = minx - pad_x, miny - pad_y, maxx + pad_x, maxy + pad_y
    image, (tw, te, ts, tn) = fetch_basemap(west, south, east, north, 16)
    limit = float(np.percentile(np.abs(df["residual"]), 98))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)

    fig, ax = plt.subplots(figsize=(7.2, 8.2), dpi=160)
    ax.imshow(image, extent=(tw, te, ts, tn), origin="upper", zorder=0)
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    campus.plot(ax=ax, facecolor="none", edgecolor="#6A0DAD", linewidth=1.4, zorder=2)
    points = ax.scatter(
        df["lon"],
        df["lat"],
        c=df["residual"],
        cmap="RdBu_r",
        norm=norm,
        s=8,
        linewidths=0,
        rasterized=True,
        zorder=3,
    )
    cbar = fig.colorbar(points, ax=ax, fraction=0.035, pad=0.02, shrink=0.55)
    cbar.set_label("Residual (predicted − observed)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    add_scale_bar(ax, 500)
    ax.text(
        0.035,
        0.955,
        "N\n▲",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=9,
        fontweight="bold",
        linespacing=0.9,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#333333", "linewidth": 0.6},
        zorder=6,
    )
    ax.set_axis_off()
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT_MAP, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_MAP}")


def summarize(df: pd.DataFrame) -> None:
    y = df["gvi_value"].to_numpy()
    pred = df["predicted_gvi"].to_numpy()
    resid = df["residual"].to_numpy()
    fold_r2, fold_rmse, fold_mae = [], [], []
    for fold, part in df.groupby("fold"):
        fold_r2.append(r2_score(part["gvi_value"], part["predicted_gvi"]))
        fold_rmse.append(np.sqrt(mean_squared_error(part["gvi_value"], part["predicted_gvi"])))
        fold_mae.append(mean_absolute_error(part["gvi_value"], part["predicted_gvi"]))
        print(
            f"fold {int(fold)} residual mean={part['residual'].mean():+.2f} "
            f"sd={part['residual'].std():.2f}"
        )
    order = np.argsort(y)
    low = resid[order[: len(df) // 5]]
    high = resid[order[-len(df) // 5 :]]
    print(f"n={len(df)}")
    print(f"fold-mean R²={np.mean(fold_r2):.6f} RMSE={np.mean(fold_rmse):.3f} MAE={np.mean(fold_mae):.3f}")
    print(
        f"pooled R²={r2_score(y, pred):.3f} "
        f"RMSE={np.sqrt(mean_squared_error(y, pred)):.2f} "
        f"MAE={mean_absolute_error(y, pred):.2f}"
    )
    print(
        f"residual mean={resid.mean():+.2f} sd={resid.std():.2f} "
        f"skew={pd.Series(resid).skew():.2f} "
        f"p05={np.percentile(resid, 5):+.1f} p95={np.percentile(resid, 95):+.1f}"
    )
    print(f"lowest observed fifth residual mean={low.mean():+.2f}")
    print(f"highest observed fifth residual mean={high.mean():+.2f}")
    print(f"|residual|<=10: {(np.abs(resid) <= 10).mean() * 100:.1f}%")
    print(f"corr(residual, predicted)={np.corrcoef(pred, resid)[0, 1]:+.3f}")
    print(f"corr(residual, observed)={np.corrcoef(y, resid)[0, 1]:+.3f}")


def main() -> None:
    df = pd.read_csv(TRAIN_CSV).dropna()
    out = oof_predictions(df)
    out.to_csv(OUT_CSV, index=False)
    print(f"Saved {OUT_CSV}")
    summarize(out)
    save_scatter(out)
    save_diagnostics(out)
    save_map(out)


if __name__ == "__main__":
    main()
