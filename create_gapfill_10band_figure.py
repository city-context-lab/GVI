#!/usr/bin/env python3
"""Gap-fill map from the ten-band 25 m Ridge predictions.

Covered cells keep the observed street-view GVI. Gap cells use the
already computed ten-band prediction (Ridge alpha=3). The figure colors
only the gaps and draws GSV-covered cells in gray.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

from create_spatial_cv_figure import add_scale_bar, campus_boundary, fetch_basemap

ROOT = Path(__file__).resolve().parent
PRED_CSV = ROOT / "campus_gvi_predicted_202210_202303.csv"
GSV_CSV = ROOT / "cmu_gvi_final_results.csv"
OUT_CSV = ROOT / "campus_gvi_gapfill_10band.csv"
OUT_PNG = ROOT / "paper" / "figures" / "fig_gap_prediction.png"
ZOOM = 16
STOPS = ["#ffffcc", "#a1dab4", "#41b6c4", "#2c7fb8", "#253494"]


def build_table() -> pd.DataFrame:
    pred = pd.read_csv(PRED_CSV)
    gsv = pd.read_csv(GSV_CSV)[["grid_id", "gvi_value"]].rename(
        columns={"gvi_value": "observed_gvi"}
    )
    df = pred.merge(gsv, on="grid_id", how="left")
    df["gsv_covered"] = df["observed_gvi"].notna()
    df["gvi_filled"] = np.where(df["gsv_covered"], df["observed_gvi"], df["predicted_gvi"])
    keep = [
        "grid_id",
        "lat",
        "lon",
        "gsv_covered",
        "observed_gvi",
        "predicted_gvi",
        "gvi_filled",
    ]
    return df[keep].sort_values("grid_id")


def main() -> None:
    df = build_table()
    df.to_csv(OUT_CSV, index=False)
    gaps = df[~df["gsv_covered"]]
    covered = df[df["gsv_covered"]]
    print(f"Saved {OUT_CSV}")
    print(f"Covered {len(covered)}  gaps {len(gaps)}")
    print(
        f"Gap predicted GVI mean={gaps['predicted_gvi'].mean():.2f} "
        f"range={gaps['predicted_gvi'].min():.2f}–{gaps['predicted_gvi'].max():.2f}"
    )

    campus = campus_boundary()
    minx, miny, maxx, maxy = campus.total_bounds
    pad_x, pad_y = 0.0016, 0.0012
    west, south, east, north = minx - pad_x, miny - pad_y, maxx + pad_x, maxy + pad_y
    image, (tw, te, ts, tn) = fetch_basemap(west, south, east, north, ZOOM)

    vmin = float(np.percentile(df["predicted_gvi"], 2))
    vmax = float(np.percentile(df["predicted_gvi"], 98))
    cmap = LinearSegmentedColormap.from_list("gvi", STOPS)
    norm = Normalize(vmin=vmin, vmax=vmax)

    fig, ax = plt.subplots(figsize=(7.2, 8.2), dpi=160)
    ax.imshow(image, extent=(tw, te, ts, tn), origin="upper", zorder=0)
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    campus.plot(ax=ax, facecolor="none", edgecolor="#6A0DAD", linewidth=1.4, zorder=2)

    ax.scatter(
        gaps["lon"],
        gaps["lat"],
        c=gaps["predicted_gvi"],
        cmap=cmap,
        norm=norm,
        s=3.2,
        linewidths=0,
        rasterized=True,
        zorder=3,
    )
    ax.scatter(
        covered["lon"],
        covered["lat"],
        c="#6b7280",
        s=7,
        linewidths=0,
        rasterized=True,
        zorder=4,
        label=f"GSV observed (n={len(covered)})",
    )

    cbar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        ax=ax,
        fraction=0.035,
        pad=0.02,
        shrink=0.55,
    )
    cbar.set_label("Predicted GVI in gaps (%)", fontsize=8)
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
    legend = ax.legend(
        loc="lower left",
        frameon=True,
        fontsize=8,
        title="Ten-band 25 m Ridge",
        title_fontsize=8,
        markerscale=1.6,
        borderpad=0.55,
    )
    legend.set_zorder(6)
    ax.set_axis_off()
    fig.tight_layout(pad=0.2)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
