#!/usr/bin/env python3
"""Generate Sentinel-2 + OpenStreetMap (S2+OSM) predictions, figures, and interactive HTML maps.

Does NOT overwrite the baseline ten-band CSVs or figures. Writes:
  - validation_vs_model_s2_osm.csv
  - campus_gvi_predicted_s2_osm.csv
  - paper/figures/fig_field_scatter_s2_osm.png
  - paper/figures/fig_field_residuals_s2_osm.png
  - paper/figures/fig_field_residual_map_s2_osm.png
  - paper/figures/fig_gap_prediction_s2_osm.png
  - cmu_field_residual_map_s2_osm.html
  - cmu_gapfill_s2_osm_map.html
"""

from __future__ import annotations

import json
from pathlib import Path

import folium
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from branca.colormap import LinearColormap
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from scipy.signal import fftconvolve
from shapely.geometry import LineString, Polygon
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import compare_month_matched_ml as cmp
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
)
from create_gapfill_compare_map import GapCompareLayer, grid_cells
from create_spatial_cv_figure import add_scale_bar, fetch_basemap
from map_display import polish_map

ROOT = Path(__file__).resolve().parent
OSM_JSON = ROOT / "cache" / "cmu_osm_all.json"
CAMPUS_BASE_CSV = ROOT / "campus_gvi_predicted_202210_202303.csv"
GSV_CSV = ROOT / "cmu_gvi_final_results.csv"
VAL_BASE_CSV = ROOT / "validation_vs_model_month_matched.csv"
VAL_S2_CSV = ROOT / "validation_sentinel_month_matched.csv"

OUT_VAL_CSV = ROOT / "validation_vs_model_s2_osm.csv"
OUT_CAMPUS_CSV = ROOT / "campus_gvi_predicted_s2_osm.csv"

OUT_SCATTER = ROOT / "paper" / "figures" / "fig_field_scatter_s2_osm.png"
OUT_DIAG = ROOT / "paper" / "figures" / "fig_field_residuals_s2_osm.png"
OUT_RESID_MAP_PNG = ROOT / "paper" / "figures" / "fig_field_residual_map_s2_osm.png"
OUT_GAP_PNG = ROOT / "paper" / "figures" / "fig_gap_prediction_s2_osm.png"

OUT_RESID_HTML = ROOT / "cmu_field_residual_map_s2_osm.html"
OUT_GAP_HTML = ROOT / "cmu_gapfill_s2_osm_map.html"

UTM = "EPSG:32647"
STOPS = ["#ffffcc", "#a1dab4", "#41b6c4", "#2c7fb8", "#253494"]
TILES_URL = (
    "https://api.mapbox.com/styles/v1/mapbox/streets-v12/tiles/256/{z}/{x}/{y}@2x"
    f"?access_token={MAPBOX_TOKEN}"
)


def build_osm_grids(xmin: float, xmax: float, ymin: float, ymax: float, res: float = 1.0):
    data = json.loads(OSM_JSON.read_text())
    elems = data["elements"]
    nodes = {
        e["id"]: (e["lon"], e["lat"])
        for e in elems
        if e["type"] == "node" and "lon" in e
    }
    ways = {}
    for e in elems:
        if e["type"] == "way":
            coords = [nodes[nid] for nid in e.get("nodes", []) if nid in nodes]
            if len(coords) >= 2:
                ways[e["id"]] = (coords, e.get("tags", {}))

    bldg_polys, green_polys, parking_polys, pitch_polys = [], [], [], []
    major_roads, service_roads = [], []

    for e in elems:
        if e["type"] == "way" and e["id"] in ways:
            coords, tags = ways[e["id"]]
            is_closed = len(coords) >= 4 and coords[0] == coords[-1]
            if "building" in tags and is_closed:
                p = Polygon(coords)
                if p.is_valid and p.area > 0:
                    bldg_polys.append(p)
            if (
                tags.get("landuse") in {"grass", "forest", "meadow", "farmland", "orchard"}
                or tags.get("natural") in {"wood", "scrub", "grassland", "forest"}
                or tags.get("leisure") in {"park", "garden", "nature_reserve"}
            ) and is_closed:
                p = Polygon(coords)
                if p.is_valid and p.area > 0:
                    green_polys.append(p)
            if (
                tags.get("amenity")
                in {"parking", "parking_space", "motorcycle_parking", "bicycle_parking"}
                and is_closed
            ):
                p = Polygon(coords)
                if p.is_valid and p.area > 0:
                    parking_polys.append(p)
            if (
                tags.get("leisure")
                in {"pitch", "stadium", "track", "swimming_pool", "sports_centre"}
                and is_closed
            ):
                p = Polygon(coords)
                if p.is_valid and p.area > 0:
                    pitch_polys.append(p)
            hw = tags.get("highway")
            if hw in {"primary", "secondary", "tertiary", "unclassified", "residential", "busway"}:
                major_roads.append(LineString(coords))
            elif hw in {"service"}:
                service_roads.append(LineString(coords))

    w = int(np.ceil((xmax - xmin) / res))
    h = int(np.ceil((ymax - ymin) / res))

    def draw_layer(geoms_wgs84, line_width_m: int = 0) -> np.ndarray:
        img = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(img)
        s = gpd.GeoSeries(geoms_wgs84, crs="EPSG:4326").to_crs(UTM)
        for g in s:
            if g.geom_type == "Polygon":
                xy = [((x - xmin) / res, (ymax - y) / res) for x, y in g.exterior.coords]
                draw.polygon(xy, fill=1)
            elif g.geom_type == "LineString":
                xy = [((x - xmin) / res, (ymax - y) / res) for x, y in g.coords]
                draw.line(xy, fill=1, width=max(1, int(round(line_width_m / res))))
        return np.asarray(img, dtype=np.float32)

    bldg_mask = draw_layer(bldg_polys)
    green_mask = draw_layer(green_polys)
    park_mask = draw_layer(parking_polys)
    pitch_mask = draw_layer(pitch_polys)
    major_mask = draw_layer(major_roads, line_width_m=10)
    serv_mask = draw_layer(service_roads, line_width_m=6)
    imperv_mask = np.clip(bldg_mask + park_mask + pitch_mask + major_mask + serv_mask, 0, 1)

    dist_bldg_grid = distance_transform_edt(1 - bldg_mask) * res

    def disk_mean(mask: np.ndarray, r_m: float) -> np.ndarray:
        r_px = int(round(r_m / res))
        yy, xx = np.ogrid[-r_px : r_px + 1, -r_px : r_px + 1]
        disk = ((xx ** 2 + yy ** 2) <= (r_px ** 2)).astype(np.float32)
        disk /= disk.sum()
        return np.clip(fftconvolve(mask, disk, mode="same"), 0.0, 1.0)

    grids = {
        "bldg_frac_25m": disk_mean(bldg_mask, 25.0),
        "bldg_frac_50m": disk_mean(bldg_mask, 50.0),
        "imperv_frac_25m": disk_mean(imperv_mask, 25.0),
        "imperv_frac_50m": disk_mean(imperv_mask, 50.0),
        "green_frac_50m": disk_mean(green_mask, 50.0),
        "log_dist_bldg": np.log1p(np.minimum(dist_bldg_grid, 300.0)),
    }
    return grids, w, h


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


def save_field_scatter(df: pd.DataFrame) -> None:
    near = df[~df["gap"]]
    gap = df[df["gap"]]

    m_all = _metrics(df["gvi_value"].to_numpy(), df["predicted_gvi"].to_numpy())
    m_near = _metrics(near["gvi_value"].to_numpy(), near["predicted_gvi"].to_numpy())
    m_gap = _metrics(gap["gvi_value"].to_numpy(), gap["predicted_gvi"].to_numpy())

    lo, hi = 10.0, 100.0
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
    ax.set_title("Field Validation: Sentinel-2 + OSM Model (n = 79)", fontsize=10)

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


def save_field_diagnostics(df: pd.DataFrame) -> None:
    near = df[~df["gap"]]
    gap = df[df["gap"]]
    resid = df["residual"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.0), dpi=160)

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
    axes[0].set_title("(a) S2 + OSM Residual vs. Predicted GVI", fontsize=9.5)
    axes[0].legend(loc="lower left", frameon=True, fontsize=7.5)

    bins = np.linspace(-35, 30, 18)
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
    axes[1].set_title("(b) S2 + OSM Field Residual Distribution (n = 79)", fontsize=9.5)
    axes[1].legend(loc="upper left", frameon=True, fontsize=7.5)

    fig.tight_layout()
    fig.savefig(OUT_DIAG, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIAG}")


def save_field_residual_map_png(df: pd.DataFrame) -> None:
    campus = campus_boundary()
    minx, miny, maxx, maxy = campus.total_bounds
    pad_x, pad_y = 0.0016, 0.0012
    west, south, east, north = minx - pad_x, miny - pad_y, maxx + pad_x, maxy + pad_y
    image, (tw, te, ts, tn) = fetch_basemap(west, south, east, north, 16)

    limit = max(float(np.percentile(np.abs(df["residual"]), 98)), 25.0)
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
            [0], [0], marker="o", color="none", markerfacecolor="#f0f0f0",
            markeredgecolor=NEAR_COLOR, markeredgewidth=1.2, markersize=8,
            label=f"Near GSV, ≤50 m (n={(~df['gap']).sum()})",
        ),
        Line2D(
            [0], [0], marker="o", color="none", markerfacecolor="#f0f0f0",
            markeredgecolor=GAP_COLOR, markeredgewidth=1.2, markersize=8,
            label=f"GSV gap, >50 m (n={df['gap'].sum()})",
        ),
        Line2D(
            [0], [0], marker="o", color="none", markerfacecolor="#9aa0a6",
            markeredgecolor="none", markersize=5, label="GSV sample",
        ),
    ]
    legend = ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.012, 0.905),
        frameon=True,
        fontsize=8,
        title="S2 + OSM Field Residuals",
        title_fontsize=8,
        borderpad=0.5,
        handletextpad=0.4,
    )
    legend.set_zorder(6)

    ax.add_patch(
        plt.Rectangle(
            (0.22, 0.025), 0.38, 0.085,
            transform=ax.transAxes, facecolor="white", edgecolor="#dddddd",
            linewidth=0.6, zorder=5, clip_on=False,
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
    fig.savefig(OUT_RESID_MAP_PNG, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_RESID_MAP_PNG}")


def save_field_residual_map_html(df: pd.DataFrame) -> None:
    limit = max(float(np.percentile(np.abs(df["residual"]), 98)), 25.0)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    cmap = LinearColormap(
        colors=[residual_hex(v, norm) for v in (-limit, -limit / 2, 0.0, limit / 2, limit)],
        vmin=-limit,
        vmax=limit,
        caption="S2 + OSM Field Residual: Predicted − Observed GVI (%)",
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

    sites = folium.FeatureGroup(name="S2+OSM Field residuals")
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
                f"Site {int(row.group_id)} (S2+OSM)<br>"
                f"Residual (Pred − Field): {resid:+.1f}%<br>"
                f"Field GVI: {field_gvi:.1f}%<br>"
                f"Predicted GVI (S2+OSM): {pred_gvi:.1f}%<br>"
                f"Building frac 25m: {float(row.bldg_frac_25m)*100:.0f}%<br>"
                f"Impervious frac 25m: {float(row.imperv_frac_25m)*100:.0f}%<br>"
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
    m.save(str(OUT_RESID_HTML))
    print(f"Saved {OUT_RESID_HTML} ({len(df)} sites)")


def save_campus_gap_png(df: pd.DataFrame) -> None:
    gaps = df[~df["gsv_covered"]]
    covered = df[df["gsv_covered"]]

    campus = campus_boundary()
    minx, miny, maxx, maxy = campus.total_bounds
    pad_x, pad_y = 0.0016, 0.0012
    west, south, east, north = minx - pad_x, miny - pad_y, maxx + pad_x, maxy + pad_y
    image, (tw, te, ts, tn) = fetch_basemap(west, south, east, north, 16)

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
    cbar.set_label("S2 + OSM Predicted GVI in gaps (%)", fontsize=8)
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
        title="Sentinel-2 + OSM Model",
        title_fontsize=8,
        markerscale=1.6,
        borderpad=0.55,
    )
    legend.set_zorder(6)
    ax.set_axis_off()
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT_GAP_PNG, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_GAP_PNG}")


def save_campus_gap_html(df: pd.DataFrame) -> None:
    vmin = float(np.percentile(df["predicted_gvi"], 2))
    vmax = float(np.percentile(df["predicted_gvi"], 98))
    cmap = LinearColormap(
        colors=STOPS,
        vmin=vmin,
        vmax=vmax,
        caption="S2 + OSM Predicted GVI in gaps (%)",
    )
    center = [float(df["lat"].mean()), float(df["lon"].mean())]
    m = folium.Map(
        location=center,
        zoom_start=16,
        tiles=None,
        zoom_control=False,
        prefer_canvas=True,
    )
    folium.TileLayer(
        tiles=TILES_URL,
        attr="Mapbox | (C) OpenStreetMap contributors",
        name="Streets",
        control=False,
    ).add_to(m)
    NorthArrow().add_to(m)
    folium.GeoJson(
        campus_boundary(),
        name="CMU Campus Boundary",
        style_function=lambda _f: {"color": "#6A0DAD", "weight": 3, "fillOpacity": 0},
    ).add_to(m)

    control = folium.LayerControl(collapsed=False, position="topright")
    control.add_to(m)
    cmap.add_to(m)
    polish_map(m)
    LegendBesideScale().add_to(m)

    df = df.copy()
    df["display_gvi"] = df["gvi_filled"]
    GapCompareLayer(grid_cells(df), vmin, vmax, control.get_name()).add_to(m)
    m.save(str(OUT_GAP_HTML))
    print(f"Saved {OUT_GAP_HTML} ({len(df):,} cells)")


def main() -> None:
    campus_df = pd.read_csv(CAMPUS_BASE_CSV)
    train_df = pd.read_csv(cmp.MONTH_CSV).dropna().reset_index(drop=True)
    val_df = pd.read_csv(VAL_BASE_CSV).dropna(subset=["lat", "lon", "gvi_value", "nearest_gsv_dist_m"])
    val_s2 = pd.read_csv(VAL_S2_CSV)
    va_df = val_df.merge(val_s2, on="group_id", how="inner")

    pts_all = gpd.GeoSeries(
        gpd.points_from_xy(
            np.concatenate([campus_df["lon"], train_df["lon"], va_df["lon"]]),
            np.concatenate([campus_df["lat"], train_df["lat"], va_df["lat"]]),
        ),
        crs="EPSG:4326",
    ).to_crs(UTM)

    res = 1.0
    xmin, xmax = float(pts_all.x.min() - 150.0), float(pts_all.x.max() + 150.0)
    ymin, ymax = float(pts_all.y.min() - 150.0), float(pts_all.y.max() + 150.0)
    grids, w, h = build_osm_grids(xmin, xmax, ymin, ymax, res=res)

    def attach_features(df: pd.DataFrame, sfx: str) -> pd.DataFrame:
        pts = gpd.GeoSeries(gpd.points_from_xy(df["lon"], df["lat"]), crs="EPSG:4326").to_crs(UTM)
        ix = np.clip(np.rint((pts.x.to_numpy(float) - xmin) / res).astype(int), 0, w - 1)
        iy = np.clip(np.rint((ymax - pts.y.to_numpy(float)) / res).astype(int), 0, h - 1)
        out = df.copy()
        for k, g in grids.items():
            out[k] = g[iy, ix]
        B2 = out[f"B2{sfx}"]
        B4 = out[f"B4{sfx}"]
        B8 = out[f"B8{sfx}"]
        B11 = out[f"B11{sfx}"]
        eps = 1e-6
        out["NDBI_b25"] = (B11 - B8) / (B11 + B8 + eps)
        out["BSI_b25"] = ((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2) + eps)
        return out

    tr = attach_features(train_df, "_b25")
    va = attach_features(va_df, "_b25")
    ca = attach_features(campus_df, "")
    for b in cmp.BANDS:
        ca[f"{b}_b25"] = ca[b]

    base25 = [f"{b}_b25" for b in cmp.BANDS]
    osm_cols = ["bldg_frac_25m", "imperv_frac_25m", "imperv_frac_50m", "log_dist_bldg"]
    feat_cols = base25 + ["BSI_b25", "NDBI_b25"] + osm_cols

    X_tr = tr[feat_cols].to_numpy(float)
    y_tr = tr["gvi_value"].to_numpy(float)
    X_va = va[feat_cols].to_numpy(float)
    y_va = va["gvi_value"].to_numpy(float)
    X_ca = ca[feat_cols].to_numpy(float)

    ridge_model = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X_tr, y_tr)
    rf_model = RandomForestRegressor(
        n_estimators=400,
        max_depth=8,
        min_samples_leaf=5,
        max_features=0.5,
        random_state=42,
        n_jobs=1,
    ).fit(X_tr, y_tr)

    pred_va_ridge = np.clip(ridge_model.predict(X_va), 0.0, 100.0)
    pred_va_rf = np.clip(rf_model.predict(X_va), 0.0, 100.0)
    pred_va_ens = 0.65 * pred_va_ridge + 0.35 * pred_va_rf

    va_out = va[
        [
            "group_id",
            "lat",
            "lon",
            "gvi_value",
            "img_count",
            "capture_time_start",
            "batch",
            "seg_model",
            "nearest_gsv_dist_m",
            *osm_cols,
        ]
    ].copy()
    va_out["predicted_gvi_ridge"] = pred_va_ridge
    va_out["predicted_gvi"] = pred_va_ens
    va_out["residual"] = va_out["predicted_gvi"] - va_out["gvi_value"]
    va_out["gap"] = va_out["nearest_gsv_dist_m"] > NEAR_M
    va_out.to_csv(OUT_VAL_CSV, index=False)
    print(f"Saved {OUT_VAL_CSV} ({len(va_out)} rows)")

    m_all = _metrics(y_va, pred_va_ens)
    m_near = _metrics(y_va[~va_out["gap"]], pred_va_ens[~va_out["gap"]])
    m_gap = _metrics(y_va[va_out["gap"]], pred_va_ens[va_out["gap"]])
    print(
        f"S2+OSM Field Validation (n={m_all['n']}): "
        f"All R²={m_all['r2']:.3f} (r={m_all['r']:.3f}, RMSE={m_all['rmse']:.2f}, Bias={m_all['bias']:+.2f}) | "
        f"<=50m R²={m_near['r2']:.3f} | >50m R²={m_gap['r2']:.3f}"
    )

    pred_ca_ridge = np.clip(ridge_model.predict(X_ca), 0.0, 100.0)
    pred_ca_rf = np.clip(rf_model.predict(X_ca), 0.0, 100.0)
    pred_ca_ens = 0.65 * pred_ca_ridge + 0.35 * pred_ca_rf

    gsv = pd.read_csv(GSV_CSV)[["grid_id", "gvi_value"]].rename(
        columns={"gvi_value": "observed_gvi"}
    )
    ca_out = campus_df.merge(gsv, on="grid_id", how="left")
    ca_out["predicted_gvi_baseline"] = ca_out["predicted_gvi"]
    ca_out["predicted_gvi_ridge_s2_osm"] = pred_ca_ridge
    ca_out["predicted_gvi"] = pred_ca_ens
    for c in osm_cols:
        ca_out[c] = ca[c]
    ca_out["gsv_covered"] = ca_out["observed_gvi"].notna()
    ca_out["gvi_filled"] = np.where(
        ca_out["gsv_covered"], ca_out["observed_gvi"], ca_out["predicted_gvi"]
    )
    ca_out.to_csv(OUT_CAMPUS_CSV, index=False)
    print(
        f"Saved {OUT_CAMPUS_CSV} ({len(ca_out):,} cells, "
        f"mean={ca_out['predicted_gvi'].mean():.1f}%, "
        f"range={ca_out['predicted_gvi'].min():.1f}–{ca_out['predicted_gvi'].max():.1f}%)"
    )

    save_field_scatter(va_out)
    save_field_diagnostics(va_out)
    save_field_residual_map_png(va_out)
    save_field_residual_map_html(va_out)
    save_campus_gap_png(ca_out)
    save_campus_gap_html(ca_out)


if __name__ == "__main__":
    main()
