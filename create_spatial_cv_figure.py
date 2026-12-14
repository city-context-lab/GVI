#!/usr/bin/env python3
"""Campus map of the five spatial GroupKFold test folds."""

from __future__ import annotations

import json
import math
import urllib.request
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from shapely.geometry import shape
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold

from create_cmu_gvi_map import MAPBOX_TOKEN

ROOT = Path(__file__).resolve().parent
TRAIN_CSV = ROOT / "cmu_ml_training_month_matched.csv"
BOUNDARY_CACHE = ROOT / "cache" / "d40c3a239b4924df8b7be00778be073a1189bb4e.json"
OUT_PNG = ROOT / "paper" / "figures" / "fig_spatial_cv.png"
TILE_CACHE = ROOT / "cache" / "map_tiles"
ZOOM = 16

# Colorblind-friendly, distinct on a street basemap.
FOLD_COLORS = {
    1: "#0072B2",
    2: "#E69F00",
    3: "#009E73",
    4: "#CC79A7",
    5: "#D55E00",
}


def campus_boundary() -> gpd.GeoDataFrame:
    payload = json.loads(BOUNDARY_CACHE.read_text(encoding="utf-8"))
    return gpd.GeoDataFrame(
        geometry=[shape(payload[0]["geojson"])],
        crs="EPSG:4326",
    )


def assign_folds(df: pd.DataFrame) -> pd.DataFrame:
    """Same groups as compare_month_matched_ml.py: 12 KMeans clusters, 5 folds."""
    coords = df[["lat", "lon"]].to_numpy()
    groups = KMeans(n_clusters=12, random_state=42, n_init=10).fit_predict(coords)
    fold = np.zeros(len(df), dtype=int)
    for i, (_tr, te) in enumerate(
        GroupKFold(n_splits=5).split(coords, df["gvi_value"], groups), start=1
    ):
        fold[te] = i
    out = df.copy()
    out["cluster"] = groups
    out["fold"] = fold
    return out


def lonlat_to_tile(lon: float, lat: float, z: int) -> tuple[int, int]:
    n = 2**z
    x = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return x, y


def tile_bounds_wgs84(x: int, y: int, z: int) -> tuple[float, float, float, float]:
    """Return west, south, east, north in degrees."""
    n = 2**z

    def lon(tx: int) -> float:
        return tx / n * 360.0 - 180.0

    def lat(ty: int) -> float:
        return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * ty / n))))

    return lon(x), lat(y + 1), lon(x + 1), lat(y)


def fetch_basemap(west: float, south: float, east: float, north: float, z: int):
    x0, y_north = lonlat_to_tile(west, north, z)
    x1, y_south = lonlat_to_tile(east, south, z)
    TILE_CACHE.mkdir(parents=True, exist_ok=True)
    cols = x1 - x0 + 1
    rows = y_south - y_north + 1
    tile_px = 512  # @2x
    canvas = Image.new("RGB", (cols * tile_px, rows * tile_px))
    url = (
        "https://api.mapbox.com/styles/v1/mapbox/streets-v12/tiles/256/"
        "{z}/{x}/{y}@2x?access_token=" + MAPBOX_TOKEN
    )
    for ix, x in enumerate(range(x0, x1 + 1)):
        for iy, y in enumerate(range(y_north, y_south + 1)):
            path = TILE_CACHE / f"z{z}_{x}_{y}.png"
            if not path.exists():
                req = urllib.request.Request(url.format(z=z, x=x, y=y), headers={"User-Agent": "gvi-figure"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    path.write_bytes(resp.read())
            canvas.paste(Image.open(path).convert("RGB"), (ix * tile_px, iy * tile_px))
    west_b, south_b, _east_b, north_b = tile_bounds_wgs84(x0, y_north, z)
    _west_b, south_e, east_e, _north_e = tile_bounds_wgs84(x1, y_south, z)
    return canvas, (west_b, east_e, south_e, north_b)


def add_scale_bar(ax, length_m: float = 500) -> None:
    """500 m bar at the lower right, clear of the fold legend."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    lat = (y0 + y1) / 2
    deg = length_m / (111_320 * math.cos(math.radians(lat)))
    x_end = x1 - 0.04 * (x1 - x0)
    x_start = x_end - deg
    y = y0 + 0.035 * (y1 - y0)
    ax.plot(
        [x_start, x_end],
        [y, y],
        color="black",
        lw=2.4,
        solid_capstyle="butt",
        zorder=6,
    )
    tick = 0.00018
    ax.plot([x_start, x_start], [y - tick, y + tick], color="black", lw=1.2, zorder=6)
    ax.plot([x_end, x_end], [y - tick, y + tick], color="black", lw=1.2, zorder=6)
    ax.text(
        (x_start + x_end) / 2,
        y + 0.00028,
        f"{int(length_m)} m",
        ha="center",
        va="bottom",
        fontsize=8,
        zorder=6,
        bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
    )


def main() -> None:
    df = assign_folds(pd.read_csv(TRAIN_CSV))
    campus = campus_boundary()
    minx, miny, maxx, maxy = campus.total_bounds
    pad_x, pad_y = 0.0016, 0.0012
    west, south, east, north = minx - pad_x, miny - pad_y, maxx + pad_x, maxy + pad_y

    image, (tw, te, ts, tn) = fetch_basemap(west, south, east, north, ZOOM)

    fig, ax = plt.subplots(figsize=(7.2, 8.2), dpi=160)
    ax.imshow(image, extent=(tw, te, ts, tn), origin="upper", zorder=0)
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)

    campus.plot(ax=ax, facecolor="none", edgecolor="#6A0DAD", linewidth=1.6, zorder=2)

    for fold, color in FOLD_COLORS.items():
        part = df[df["fold"] == fold]
        ax.scatter(
            part["lon"],
            part["lat"],
            s=7,
            c=color,
            linewidths=0,
            zorder=3,
            label=f"Fold {fold} (n={len(part)})",
        )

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
        title="Spatial test fold",
        title_fontsize=8,
        markerscale=1.8,
        borderpad=0.6,
        handletextpad=0.4,
    )
    legend.set_zorder(6)
    ax.set_axis_off()
    fig.tight_layout(pad=0.2)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    counts = df["fold"].value_counts().sort_index()
    print(f"Saved {OUT_PNG}")
    print(counts.to_string())


if __name__ == "__main__":
    main()
