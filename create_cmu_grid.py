#!/usr/bin/env python3
"""Build a 10m polygon grid for Chiang Mai University and export CSV + Folium HTML."""

from __future__ import annotations

from pathlib import Path

import folium

from map_display import polish_map
import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
from shapely.geometry import Point

# Project root (this file's directory)
ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "cmu_master_grid_polygon_10m.csv"
HTML_PATH = ROOT / "cmu_polygon_grid.html"

MAPBOX_TOKEN = (
    __import__("os").environ.get("MAPBOX_TOKEN")
    or ((ROOT / "mapbox_token.txt").read_text().strip() if (ROOT / "mapbox_token.txt").exists() else "")
)
TILES_URL = (
    "https://api.mapbox.com/styles/v1/mapbox/streets-v12/tiles/256/{z}/{x}/{y}@2x"
    f"?access_token={MAPBOX_TOKEN}"
)


def build_campus_grid(step_m: float = 10.0, half_m: float = 5.0) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, pd.DataFrame]:
    print("CMU Campus Boundary ကို ရှာဖွေနေပါသည်...")
    campus_gdf = ox.geocode_to_gdf("Chiang Mai University, Thailand")

    # UTM Zone 47N so we can work in meters
    campus_utm = campus_gdf.to_crs(epsg=32647)
    polygon = campus_utm.geometry.iloc[0]

    bounds = polygon.bounds  # minx, miny, maxx, maxy
    x_coords = np.arange(bounds[0], bounds[2], step_m)
    y_coords = np.arange(bounds[1], bounds[3], step_m)

    grid_polygons = []
    for x in x_coords:
        for y in y_coords:
            p = Point(x, y)
            if polygon.contains(p):
                # 10m square centered on the point (cap_style=3 => square)
                square = p.buffer(half_m, cap_style=3)
                grid_polygons.append(square)

    gdf_grid = gpd.GeoDataFrame(geometry=grid_polygons, crs=campus_utm.crs)
    gdf_grid_gps = gdf_grid.to_crs(epsg=4326)

    # Centroids in projected CRS (avoids geographic-CRS centroid warning)
    centroids_gps = gpd.GeoDataFrame(
        geometry=gdf_grid.geometry.centroid, crs=gdf_grid.crs
    ).to_crs(epsg=4326)

    df_master = pd.DataFrame(
        {
            "grid_id": [f"cmu_grid_{i + 1:05d}" for i in range(len(centroids_gps))],
            "lat": centroids_gps.geometry.y,
            "lon": centroids_gps.geometry.x,
        }
    )
    return campus_gdf, gdf_grid_gps, df_master


def make_map(campus_gdf: gpd.GeoDataFrame, df_master: pd.DataFrame) -> folium.Map:
    """Lightweight map: boundary + grid centroids as one GeoJSON layer.

    Embedding ~20k full polygons in one HTML often freezes browsers / IDEs.
    Point centroids keep the map openable; CSV still has the full grid.
    """
    print("Mapbox ဖြင့် High-Resolution မြေပုံဖန်တီးနေပါသည်...")
    map_center = [float(df_master["lat"].mean()), float(df_master["lon"].mean())]

    m = folium.Map(
        location=map_center,
        zoom_start=15,
        tiles=TILES_URL,
        attr="Mapbox | (C) OpenStreetMap contributors",
        prefer_canvas=True,
    )

    folium.GeoJson(
        campus_gdf,
        name="CMU Campus Boundary",
        style_function=lambda x: {
            "color": "#0056b3",
            "weight": 3,
            "fillColor": "none",
        },
    ).add_to(m)

    points_gdf = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(df_master["lon"], df_master["lat"]),
        crs="EPSG:4326",
    )
    folium.GeoJson(
        points_gdf,
        name="10m Grid Centroids",
        marker=folium.CircleMarker(
            radius=1.5,
            weight=0,
            fill=True,
            color="#3498db",
            fill_color="#3498db",
            fill_opacity=0.55,
        ),
    ).add_to(m)
    folium.LayerControl().add_to(m)
    return m


def rebuild_html_from_csv() -> None:
    """Fast path: rebuild HTML from existing CSV without regenerating the grid."""
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing {CSV_PATH}; run full main() first.")
    print("CMU Campus Boundary ကို ရှာဖွေနေပါသည်...")
    campus_gdf = ox.geocode_to_gdf("Chiang Mai University, Thailand")
    df_master = pd.read_csv(CSV_PATH)
    m = make_map(campus_gdf, df_master)
    polish_map(m)
    m.save(str(HTML_PATH))
    print(f"HTML saved: {HTML_PATH} ({HTML_PATH.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    campus_gdf, _gdf_grid_gps, df_master = build_campus_grid()

    df_master.to_csv(CSV_PATH, index=False)
    print(f"CSV saved: {CSV_PATH} ({len(df_master)} grids)")

    m = make_map(campus_gdf, df_master)
    polish_map(m)
    m.save(str(HTML_PATH))
    print(f"HTML saved: {HTML_PATH} ({HTML_PATH.stat().st_size / 1e6:.1f} MB)")
    print("Done. Open the HTML file in a browser to view the grid.")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--html-only":
        rebuild_html_from_csv()
    else:
        main()
