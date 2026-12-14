#!/usr/bin/env python3
"""Redraw Figure S5 residual panels cleanly from locked validation_vs_model_s2_osm.csv.

Read-only with respect to all CSVs and models: overwrites ONLY
  - paper/figures/fig_field_residuals_s2_osm.png
  - paper/figures/fig_field_residual_map_s2_osm.png
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

from create_cmu_gvi_map import campus_boundary
from create_spatial_cv_figure import fetch_basemap

VAL_CSV = ROOT / "validation_vs_model_s2_osm.csv"
GSV_CSV = ROOT / "cmu_gvi_final_results.csv"
OUT_DIAG = ROOT / "paper" / "figures" / "fig_field_residuals_s2_osm.png"
OUT_MAP = ROOT / "paper" / "figures" / "fig_field_residual_map_s2_osm.png"

NEAR_COLOR = "#1f78b4"
GAP_COLOR = "#e66101"


def draw_diagnostics(df: pd.DataFrame) -> None:
    near = df[~df["gap"]]
    gap = df[df["gap"]]
    resid = df["residual"].to_numpy(float)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1), dpi=220)

    # Panel (a): Residual vs Predicted GVI
    ax = axes[0]
    ax.axhline(0, color="#444444", lw=1.0, zorder=1)
    ax.grid(True, linestyle=":", linewidth=0.5, color="#dddddd", zorder=0)
    ax.scatter(
        near["predicted_gvi"],
        near["residual"],
        s=42,
        facecolors="none",
        edgecolors=NEAR_COLOR,
        linewidths=1.4,
        zorder=3,
        label=f"Near GSV \u226450 m (n={len(near)}, bias {near['residual'].mean():+.2f} pp)",
    )
    ax.scatter(
        gap["predicted_gvi"],
        gap["residual"],
        s=44,
        c=GAP_COLOR,
        alpha=0.90,
        edgecolors="white",
        linewidths=0.6,
        zorder=4,
        label=f"GSV gap >50 m (n={len(gap)}, bias {gap['residual'].mean():+.2f} pp)",
    )
    ax.set_xlim(14, 79)
    ax.set_ylim(-36, 29)
    ax.set_xlabel("Predicted GVI (%)", fontsize=9.5)
    ax.set_ylabel("Residual: Predicted \u2212 Observed GVI (pp)", fontsize=9.5)
    ax.set_title("(a) Residual vs. Predicted GVI (n = 79)", fontsize=10, pad=6)
    ax.legend(
        loc="lower left",
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.95,
        fontsize=7.8,
    )

    # Panel (b): Stacked Residual Distribution
    ax = axes[1]
    bins = np.linspace(-35, 30, 18)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5, color="#dddddd", zorder=0)
    ax.hist(
        [near["residual"], gap["residual"]],
        bins=bins,
        stacked=True,
        color=[NEAR_COLOR, GAP_COLOR],
        edgecolor="white",
        linewidth=0.6,
        alpha=0.88,
        zorder=2,
        label=["Near GSV \u226450 m", "GSV gap >50 m"],
    )
    ax.axvline(0, color="#444444", lw=1.0, zorder=3)
    ax.axvline(
        float(np.mean(resid)),
        color="#b2182b",
        lw=1.4,
        ls="--",
        zorder=4,
        label=f"Mean {np.mean(resid):+.2f} pp (SD {np.std(resid, ddof=1):.2f} pp)",
    )
    ax.set_xlim(-37, 32)
    ax.set_ylim(0, 16.8)
    ax.set_xlabel("Residual: Predicted \u2212 Observed GVI (pp)", fontsize=9.5)
    ax.set_ylabel("Field sites", fontsize=9.5)
    ax.set_title("(b) Field Residual Distribution (n = 79)", fontsize=10, pad=6)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.95,
        fontsize=7.8,
    )

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIAG, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIAG}")


def add_clean_scale_bar(ax, length_m: float = 500.0) -> None:
    """Clean lower-left 500 m scale bar inside a compact white pill."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    lat = 0.5 * (y0 + y1)
    deg = length_m / (111_320.0 * math.cos(math.radians(lat)))

    x_start = x0 + 0.032 * (x1 - x0)
    x_end = x_start + deg
    y = y0 + 0.036 * (y1 - y0)

    pad_x = 0.015 * (x1 - x0)
    pad_y_lo = 0.014 * (y1 - y0)
    pad_y_hi = 0.034 * (y1 - y0)
    ax.add_patch(
        plt.Rectangle(
            (x_start - pad_x, y - pad_y_lo),
            deg + 2 * pad_x,
            pad_y_lo + pad_y_hi,
            facecolor="white",
            edgecolor="#888888",
            linewidth=0.6,
            alpha=0.92,
            zorder=5,
        )
    )
    tick = 0.0045 * (y1 - y0)
    ax.plot([x_start, x_end], [y, y], color="#111111", lw=2.2, solid_capstyle="butt", zorder=6)
    ax.plot([x_start, x_start], [y - tick, y + tick], color="#111111", lw=1.2, zorder=6)
    ax.plot([x_end, x_end], [y - tick, y + tick], color="#111111", lw=1.2, zorder=6)
    ax.text(
        0.5 * (x_start + x_end),
        y + 0.008 * (y1 - y0),
        f"{int(length_m)} m",
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color="#111111",
        zorder=6,
    )


def draw_residual_map(df: pd.DataFrame) -> None:
    campus = campus_boundary()
    minx, miny, maxx, maxy = campus.total_bounds
    pad_x, pad_y = 0.0016, 0.0012
    west, south, east, north = minx - pad_x, miny - pad_y, maxx + pad_x, maxy + pad_y
    image, (tw, te, ts, tn) = fetch_basemap(west, south, east, north, 16)

    limit = 25.0
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    cmap = plt.cm.RdBu_r
    gsv = pd.read_csv(GSV_CSV)

    fig, ax = plt.subplots(figsize=(7.2, 8.6), dpi=220)
    ax.imshow(image, extent=(tw, te, ts, tn), origin="upper", zorder=0)
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    campus.plot(ax=ax, facecolor="none", edgecolor="#6A0DAD", linewidth=1.4, zorder=2)
    ax.scatter(gsv["lon"], gsv["lat"], s=4.5, c="#8c9298", alpha=0.85, linewidths=0, zorder=3)

    # Separate strata cleanly by marker SHAPE (circle vs diamond); fill color = residual
    near = df[~df["gap"]]
    gap = df[df["gap"]]
    ax.scatter(
        near["lon"],
        near["lat"],
        s=58,
        marker="o",
        c=near["residual"],
        cmap=cmap,
        norm=norm,
        edgecolors="#1a1a1a",
        linewidths=0.95,
        zorder=4,
    )
    ax.scatter(
        gap["lon"],
        gap["lat"],
        s=54,
        marker="D",
        c=gap["residual"],
        cmap=cmap,
        norm=norm,
        edgecolors="#1a1a1a",
        linewidths=0.95,
        zorder=5,
    )

    # North arrow
    ax.text(
        0.035,
        0.962,
        "N\n\u25b2",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=9,
        fontweight="bold",
        linespacing=0.9,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#555555", "linewidth": 0.6, "alpha": 0.94},
        zorder=6,
    )

    # Legend cleanly positioned below North arrow
    handles = [
        Line2D(
            [0], [0], marker="o", color="none", markerfacecolor="#e0e0e0",
            markeredgecolor="#1a1a1a", markeredgewidth=0.95, markersize=7.5,
            label=f"Near GSV, \u226450 m (n={len(near)})",
        ),
        Line2D(
            [0], [0], marker="D", color="none", markerfacecolor="#e0e0e0",
            markeredgecolor="#1a1a1a", markeredgewidth=0.95, markersize=6.8,
            label=f"GSV gap, >50 m (n={len(gap)})",
        ),
        Line2D(
            [0], [0], marker="o", color="none", markerfacecolor="#8c9298",
            markeredgecolor="none", markersize=4.5, label="GSV training sample",
        ),
    ]
    legend = ax.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        frameon=True,
        facecolor="white",
        edgecolor="#888888",
        framealpha=0.94,
        fontsize=8.2,
        title="M2-C Field Residuals",
        title_fontsize=8.4,
        borderpad=0.5,
        handletextpad=0.45,
    )
    legend.set_zorder(6)

    # Clean lower-left scale bar (completely separated from external colorbar)
    add_clean_scale_bar(ax, 500.0)

    # Thin border frame around map
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#444444")
        spine.set_linewidth(0.7)
    ax.set_xticks([])
    ax.set_yticks([])

    # External horizontal colorbar neatly below the map frame
    shade = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    shade.set_array([])
    bar = fig.colorbar(
        shade,
        ax=ax,
        orientation="horizontal",
        fraction=0.032,
        pad=0.022,
        aspect=32,
        extend="both",
    )
    bar.set_ticks([-20, -10, 0, 10, 20])
    bar.set_label(
        "Residual: Predicted \u2212 Observed Field GVI (pp)    [Blue: underpredicted | Red: overpredicted]",
        fontsize=8.5,
        labelpad=4,
    )
    bar.ax.tick_params(labelsize=8)

    fig.savefig(OUT_MAP, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_MAP}")


def main() -> None:
    df = pd.read_csv(VAL_CSV)
    draw_diagnostics(df)
    draw_residual_map(df)


if __name__ == "__main__":
    main()
