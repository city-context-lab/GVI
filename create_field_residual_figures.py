#!/usr/bin/env python3
"""Field-validation scatter, residual diagnostics, and residual maps (n=79 GPS sites out of 80 photo groups).

Reads validation_vs_model_month_matched.csv (10-band 25 m Ridge, alpha=3) and produces:
  - paper/figures/fig_field_scatter.png       (Observed vs Predicted GVI scatter, n=79)
  - paper/figures/fig_field_residuals.png     (Predicted vs Residual + Residual histogram, n=79)
  - paper/figures/fig_field_residual_map.png  (Campus map colored by Field Residual, n=79)
  - cmu_field_residual_map.html               (Interactive Mapbox/Folium residual map)
"""

from __future__ import annotations

import math
from pathlib import Path

import folium
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from branca.colormap import LinearColormap
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from create_cmu_gvi_map import (
    MAPBOX_TOKEN,
    LegendBesideScale,
    NorthArrow,
    campus_boundary,
)
from create_cv_residual_map import MarkerSizeControl, residual_hex
from create_field_validation_map import (
    GAP_COLOR,
    NEAR_COLOR,
    NEAR_M,
    CircleWeightControl,
    DistanceLegend,
    _scale_lower_left,
    load_field,
)
from create_spatial_cv_figure import fetch_basemap
from map_display import polish_map

ROOT = Path(__file__).resolve().parent
GSV_CSV = ROOT / "cmu_gvi_final_results.csv"
OUT_SCATTER = ROOT / "paper" / "figures" / "fig_field_scatter.png"
OUT_DIAG = ROOT / "paper" / "figures" / "fig_field_residuals.png"
OUT_MAP_PNG = ROOT / "paper" / "figures" / "fig_field_residual_map.png"
OUT_MAP_HTML = ROOT / "cmu_field_residual_map.html"

TILES_URL = (
    "https://api.mapbox.com/styles/v1/mapbox/streets-v12/tiles/256/{z}/{x}/{y}@2x"
    f"?access_token={MAPBOX_TOKEN}"
)


def _metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    resid = pred - y
    return {
        "n": int(len(y)),
        "r2": float(r2_score(y, pred)),
        "r": float(np.corrcoef(y, pred)[0, 1]),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "mae": float(mean_absolute_error(y, pred)),
        "bias": float(np.mean(resid)),
        "sd_resid": float(np.std(resid, ddof=1)),
    }


def save_scatter(df: pd.DataFrame) -> None:
    """Observed Field GVI vs Predicted GVI scatter plot for all 79 GPS sites."""
    near = df[~df["gap"]]
    gap = df[df["gap"]]

    m_all = _metrics(df["gvi_value"].to_numpy(), df["predicted_gvi"].to_numpy())
    m_near = _metrics(near["gvi_value"].to_numpy(), near["predicted_gvi"].to_numpy())
    m_gap = _metrics(gap["gvi_value"].to_numpy(), gap["predicted_gvi"].to_numpy())

    lo = 10.0
    hi = 100.0
    fig, ax = plt.subplots(figsize=(5.6, 5.4), dpi=160)
    ax.plot([lo, hi], [lo, hi], color="#444444", lw=1.0, ls="--", zorder=2, label="1:1 line")

    ax.scatter(
        near["gvi_value"],
        near["predicted_gvi"],
        s=38,
        facecolors="none",
        edgecolors=NEAR_COLOR,
        linewidths=1.4,
        zorder=3,
        label=f"Near GSV ≤50 m (n={m_near['n']}): R²={m_near['r2']:.2f}, r={m_near['r']:.2f}",
    )
    ax.scatter(
        gap["gvi_value"],
        gap["predicted_gvi"],
        s=42,
        c=GAP_COLOR,
        alpha=0.88,
        edgecolors="white",
        linewidths=0.5,
        zorder=4,
        label=f"GSV gap >50 m (n={m_gap['n']}): R²={m_gap['r2']:.2f}, r={m_gap['r']:.2f}",
    )

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Observed Field GVI (%)")
    ax.set_ylabel("Predicted GVI (%)")
    ax.set_title("Field Validation: Month-Matched 25 m Ridge (n = 79)", fontsize=10)

    ax.text(
        0.04,
        0.96,
        (
            f"All GPS sites (n = {m_all['n']})\n"
            f"R² = {m_all['r2']:.3f}   (r = {m_all['r']:.3f})\n"
            f"RMSE = {m_all['rmse']:.2f}   MAE = {m_all['mae']:.2f}\n"
            f"Bias = {m_all['bias']:+.2f}"
        ),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": "#cccccc", "linewidth": 0.6},
    )
    ax.legend(loc="lower right", frameon=True, fontsize=8)
    fig.tight_layout()
    OUT_SCATTER.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_SCATTER, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_SCATTER}")


def save_diagnostics(df: pd.DataFrame) -> None:
    """Two-panel residual diagnostic plot (Predicted vs Residual + Histogram) for the 79 GPS sites."""
    near = df[~df["gap"]]
    gap = df[df["gap"]]
    resid = df["residual"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.0), dpi=160)

    # Panel A: Predicted GVI vs Residual
    axes[0].axhline(0, color="#444444", lw=1.0, zorder=1)
    axes[0].scatter(
        near["predicted_gvi"],
        near["residual"],
        s=36,
        facecolors="none",
        edgecolors=NEAR_COLOR,
        linewidths=1.3,
        zorder=3,
        label=f"Near GSV ≤50 m (n={len(near)}, bias {near['residual'].mean():+.2f})",
    )
    axes[0].scatter(
        gap["predicted_gvi"],
        gap["residual"],
        s=40,
        c=GAP_COLOR,
        alpha=0.88,
        edgecolors="white",
        linewidths=0.5,
        zorder=4,
        label=f"GSV gap >50 m (n={len(gap)}, bias {gap['residual'].mean():+.2f})",
    )
    axes[0].set_xlabel("Predicted GVI (%)")
    axes[0].set_ylabel("Residual (predicted − field GVI, %)")
    axes[0].set_title("(a) Residual vs. Predicted GVI", fontsize=9.5)
    axes[0].legend(loc="lower left", frameon=True, fontsize=7.5)

    # Panel B: Residual Histogram
    bins = np.linspace(-38, 30, 18)
    axes[1].hist(
        [near["residual"], gap["residual"]],
        bins=bins,
        stacked=True,
        color=[NEAR_COLOR, GAP_COLOR],
        edgecolor="white",
        linewidth=0.5,
        alpha=0.85,
        label=["Near GSV ≤50 m", "GSV gap >50 m"],
    )
    axes[1].axvline(0, color="#444444", lw=1.0)
    axes[1].axvline(
        float(np.mean(resid)),
        color="#b2182b",
        lw=1.3,
        ls="--",
        label=f"Mean {np.mean(resid):+.2f} (SD {np.std(resid, ddof=1):.2f})",
    )
    axes[1].set_xlabel("Residual (predicted − field GVI, %)")
    axes[1].set_ylabel("Field sites")
    axes[1].set_title("(b) Field Residual Distribution (n = 79)", fontsize=9.5)
    axes[1].legend(loc="upper left", frameon=True, fontsize=7.5)

    fig.tight_layout()
    OUT_DIAG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIAG, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIAG}")


def save_map_png(df: pd.DataFrame) -> None:
    """Campus map of the 79 field validation sites colored by Residual (predicted - observed)."""
    campus = campus_boundary()
    minx, miny, maxx, maxy = campus.total_bounds
    pad_x, pad_y = 0.0016, 0.0012
    west, south, east, north = minx - pad_x, miny - pad_y, maxx + pad_x, maxy + pad_y
    image, (tw, te, ts, tn) = fetch_basemap(west, south, east, north, 16)

    limit = float(np.percentile(np.abs(df["residual"]), 98))
    limit = max(limit, 25.0)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    cmap = plt.cm.RdBu_r
    gsv = pd.read_csv(GSV_CSV)

    fig, ax = plt.subplots(figsize=(7.4, 8.4), dpi=160)
    ax.imshow(image, extent=(tw, te, ts, tn), origin="upper", zorder=0)
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    campus.plot(ax=ax, facecolor="none", edgecolor="#6A0DAD", linewidth=1.4, zorder=2)
    ax.scatter(gsv["lon"], gsv["lat"], s=4, c="#9aa0a6", linewidths=0, zorder=3)

    for gap, edge in ((False, NEAR_COLOR), (True, GAP_COLOR)):
        part = df[df["gap"] == gap]
        ax.scatter(
            part["lon"],
            part["lat"],
            s=46,
            c=cmap(norm(part["residual"])),
            edgecolors=edge,
            linewidths=1.1,
            zorder=4,
        )

    _scale_lower_left(ax, 500)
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
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#f0f0f0",
            markeredgecolor=NEAR_COLOR,
            markeredgewidth=1.2,
            markersize=8,
            label=f"Near GSV, ≤50 m (n={(~df['gap']).sum()})",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#f0f0f0",
            markeredgecolor=GAP_COLOR,
            markeredgewidth=1.2,
            markersize=8,
            label=f"GSV gap, >50 m (n={df['gap'].sum()})",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#9aa0a6",
            markeredgecolor="none",
            markersize=5,
            label="GSV sample",
        ),
    ]
    legend = ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.012, 0.905),
        frameon=True,
        fontsize=8,
        title="Field sites (fill = residual)",
        title_fontsize=8,
        borderpad=0.5,
        handletextpad=0.4,
    )
    legend.set_zorder(6)

    ax.add_patch(
        plt.Rectangle(
            (0.22, 0.025),
            0.38,
            0.085,
            transform=ax.transAxes,
            facecolor="white",
            edgecolor="#dddddd",
            linewidth=0.6,
            zorder=5,
            clip_on=False,
        )
    )
    cax = ax.inset_axes([0.235, 0.042, 0.35, 0.016])
    cax.set_zorder(6)
    shade = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    shade.set_array([])
    bar = fig.colorbar(shade, cax=cax, orientation="horizontal")
    bar.set_label("Residual: Predicted − Field GVI (%)", fontsize=8)
    bar.ax.tick_params(labelsize=7)

    ax.set_axis_off()
    fig.tight_layout(pad=0.2)
    OUT_MAP_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_MAP_PNG, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_MAP_PNG}")


def save_map_html(df: pd.DataFrame) -> None:
    """Interactive Mapbox/Folium map of the 79 field sites colored by Residual."""
    limit = float(np.percentile(np.abs(df["residual"]), 98))
    limit = max(limit, 25.0)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    cmap = LinearColormap(
        colors=[residual_hex(v, norm) for v in (-limit, -limit / 2, 0.0, limit / 2, limit)],
        vmin=-limit,
        vmax=limit,
        caption="Field Residual: Predicted − Observed GVI (%)",
    )
    center = [float(df["lat"].mean()), float(df["lon"].mean())]
    m = folium.Map(
        location=center,
        zoom_start=16,
        tiles=TILES_URL,
        attr="Mapbox | (C) OpenStreetMap contributors",
        zoom_control=False,
    )
    NorthArrow().add_to(m)
    folium.GeoJson(
        campus_boundary(),
        style_function=lambda _f: {"color": "#6A0DAD", "weight": 3, "fillOpacity": 0},
    ).add_to(m)

    gsv = pd.read_csv(GSV_CSV)
    for row in gsv.itertuples(index=False):
        folium.CircleMarker(
            location=[float(row.lat), float(row.lon)],
            radius=2,
            color="#9aa0a6",
            weight=0,
            fill=True,
            fill_color="#9aa0a6",
            fill_opacity=0.55,
        ).add_to(m)

    sites = folium.FeatureGroup(name="Field residuals")
    for row in df.itertuples(index=False):
        field_gvi = float(row.gvi_value)
        pred_gvi = float(row.predicted_gvi)
        resid = float(row.residual)
        dist = float(row.nearest_gsv_dist_m)
        gap = dist > NEAR_M
        folium.CircleMarker(
            location=[float(row.lat), float(row.lon)],
            radius=7,
            color=GAP_COLOR if gap else NEAR_COLOR,
            weight=1,
            fill=True,
            fill_color=residual_hex(resid, norm),
            fill_opacity=0.95,
            tooltip=(
                f"Site {int(row.group_id)}<br>"
                f"Residual (Pred − Field): {resid:+.1f}%<br>"
                f"Field GVI: {field_gvi:.1f}%<br>"
                f"Predicted GVI: {pred_gvi:.1f}%<br>"
                f"Nearest GSV: {dist:.0f} m<br>"
                f"{'GSV gap (&gt;50 m)' if gap else 'Near GSV (≤50 m)'}"
            ),
        ).add_to(sites)
    sites.add_to(m)

    cmap.add_to(m)
    polish_map(m)
    LegendBesideScale().add_to(m)
    DistanceLegend(int((~df["gap"]).sum()), int(df["gap"].sum())).add_to(m)
    CircleWeightControl(sites.get_name()).add_to(m)
    MarkerSizeControl(sites.get_name(), 7).add_to(m)
    m.save(str(OUT_MAP_HTML))
    print(f"Saved {OUT_MAP_HTML} ({len(df)} sites, color ±{limit:.1f})")


def main() -> None:
    df = load_field()
    print(
        f"Loaded {len(df)} GPS field sites (out of 80 photo groups; group 55 has no GPS). "
        f"Residual mean={df['residual'].mean():+.2f}, sd={df['residual'].std():.2f}, "
        f"min={df['residual'].min():+.2f}, max={df['residual'].max():+.2f}"
    )
    save_scatter(df)
    save_diagnostics(df)
    save_map_png(df)
    save_map_html(df)


if __name__ == "__main__":
    main()
