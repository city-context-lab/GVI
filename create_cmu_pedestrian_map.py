#!/usr/bin/env python3
"""CMU pedestrian paths + verified GSV points map (Mapbox basemap)."""

from __future__ import annotations

from pathlib import Path

import folium

from map_display import polish_map
import osmnx as ox
import pandas as pd
from folium.plugins import Fullscreen

ROOT = Path(__file__).resolve().parent
HTML_PATH = ROOT / "cmu_pedestrian_map.html"

# Prefer verified list; fall back to existing GSV GVI table
CANDIDATE_CSVS = [
    ROOT / "cmu_verified_gsv_list_v2.csv",
    ROOT / "data" / "cmu_verified_gsv_list_v2.csv",
    ROOT / "data" / "gsv_gvi.csv",
]

MAPBOX_TOKEN = (
    __import__("os").environ.get("MAPBOX_TOKEN")
    or ((ROOT / "mapbox_token.txt").read_text().strip() if (ROOT / "mapbox_token.txt").exists() else "")
)
TILES_URL = (
    "https://api.mapbox.com/styles/v1/mapbox/streets-v12/tiles/256/{z}/{x}/{y}@2x"
    f"?access_token={MAPBOX_TOKEN}"
)


def load_verified_csv() -> pd.DataFrame:
    path = next((p for p in CANDIDATE_CSVS if p.exists()), None)
    if path is None:
        raise FileNotFoundError(
            "Missing verified GSV CSV. Place cmu_verified_gsv_list_v2.csv in the "
            "project root (or data/), or keep data/gsv_gvi.csv as a fallback."
        )

    df = pd.read_csv(path)
    # Normalize column names used by the notebook
    if "actual_lat" not in df.columns and "lat" in df.columns:
        df = df.rename(columns={"lat": "actual_lat", "lon": "actual_lon"})
    required = {"grid_id", "actual_lat", "actual_lon"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
    if "capture_date" not in df.columns:
        df["capture_date"] = ""

    print(f"Loaded {len(df)} points from {path}")
    return df


def main() -> None:
    df_verified = load_verified_csv()

    print("CMU Campus Boundary ကို ရှာဖွေနေပါသည်...")
    campus_gdf = ox.geocode_to_gdf("Chiang Mai University, Thailand")
    campus_poly = campus_gdf.geometry.values[0]

    print("လူသွားလမ်း (Pedestrian paths) များကို OSM မှ ဆွဲထုတ်နေပါသည်...")
    tags = {"highway": ["footway", "pedestrian", "path", "sidewalk", "living_street"]}
    footways_gdf = ox.features_from_polygon(campus_poly, tags=tags)
    footways_gdf = footways_gdf[
        footways_gdf.geometry.type.isin(["LineString", "MultiLineString"])
    ]
    print(f"Pedestrian features: {len(footways_gdf)}")

    map_center = [
        float(df_verified["actual_lat"].mean()),
        float(df_verified["actual_lon"].mean()),
    ]
    m = folium.Map(
        location=map_center,
        zoom_start=16,
        tiles=TILES_URL,
        attr="Mapbox | (C) OpenStreetMap contributors",
        prefer_canvas=True,
    )

    folium.GeoJson(
        campus_gdf,
        name="CMU Campus Boundary",
        style_function=lambda x: {
            "color": "#6A0DAD",
            "weight": 4,
            "fillColor": "#E6E6FA",
            "fillOpacity": 0.1,
        },
    ).add_to(m)

    folium.GeoJson(
        footways_gdf,
        name="Pedestrian Paths (လူသွားလမ်းများ)",
        style_function=lambda x: {
            "color": "#00BFFF",
            "weight": 2,
            "opacity": 0.7,
        },
    ).add_to(m)

    print(f"Verified Points {len(df_verified)} ခုကို မြေပုံပေါ် တင်နေပါပြီ...")
    points = folium.FeatureGroup(name="Verified GSV Points", show=True)
    for _, row in df_verified.iterrows():
        popup_text = f"Grid ID: {row['grid_id']}<br>Date: {row['capture_date']}"
        folium.CircleMarker(
            location=[float(row["actual_lat"]), float(row["actual_lon"])],
            radius=3,
            color="red",
            fill=True,
            fill_color="red",
            fill_opacity=0.9,
            popup=folium.Popup(popup_text, max_width=200),
        ).add_to(points)
    points.add_to(m)

    Fullscreen().add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    polish_map(m)
    m.save(str(HTML_PATH))
    print(f"Saved: {HTML_PATH} ({HTML_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
