#!/usr/bin/env python3
"""Map validation field GVI (4-photo average) on Mapbox + Folium."""

from __future__ import annotations

from pathlib import Path

import folium

from map_display import polish_map
import pandas as pd
from branca.colormap import LinearColormap
from folium.plugins import Fullscreen

ROOT = Path(__file__).resolve().parent
GVI_CSV = ROOT / "validation_gvi.csv"
IMAGES_CSV = ROOT / "validation_gps.csv"
GSV_CSV = ROOT / "cmu_gvi_final_results.csv"
HTML_PATH = ROOT / "cmu_validation_map.html"

MAPBOX_TOKEN = (
    __import__("os").environ.get("MAPBOX_TOKEN")
    or ((ROOT / "mapbox_token.txt").read_text().strip() if (ROOT / "mapbox_token.txt").exists() else "")
)
TILES_URL = (
    "https://api.mapbox.com/styles/v1/mapbox/streets-v12/tiles/256/{z}/{x}/{y}@2x"
    f"?access_token={MAPBOX_TOKEN}"
)


def main() -> None:
    if not GVI_CSV.exists():
        raise FileNotFoundError(
            f"Missing {GVI_CSV.name}. Run compute_validation_gvi.py first."
        )

    df = pd.read_csv(GVI_CSV).dropna(subset=["lat", "lon", "gvi_value"])
    if df.empty:
        raise RuntimeError("No validation points with lat/lon + GVI.")

    vmin = float(df["gvi_value"].min())
    vmax = float(df["gvi_value"].max())
    colormap = LinearColormap(
        colors=["#ffffcc", "#a1dab4", "#41b6c4", "#2c7fb8", "#253494", "#00441b"],
        vmin=vmin,
        vmax=vmax,
        caption="Validation GVI (%) — 4-photo average",
    )

    center = [float(df["lat"].mean()), float(df["lon"].mean())]
    m = folium.Map(
        location=center,
        zoom_start=16,
        tiles=TILES_URL,
        attr="Mapbox | (C) OpenStreetMap contributors",
    )
    Fullscreen().add_to(m)

    if GSV_CSV.exists():
        gsv = pd.read_csv(GSV_CSV)
        layer = folium.FeatureGroup(name="GSV GVI samples", show=False)
        for _, row in gsv.iterrows():
            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=2,
                color="#94a3b8",
                fill=True,
                fill_opacity=0.35,
                weight=0,
            ).add_to(layer)
        layer.add_to(m)

    val_layer = folium.FeatureGroup(name="Validation GVI (4-photo avg)", show=True)
    for _, row in df.iterrows():
        gvi = float(row["gvi_value"])
        color = colormap(gvi)
        popup = (
            f"<b>Group {int(row['group_id'])}</b><br>"
            f"<b>GVI:</b> {gvi:.2f}% "
            f"(std {float(row.get('gvi_std', 0)):.2f})<br>"
            f"Lat: {row['lat']:.6f}<br>"
            f"Lon: {row['lon']:.6f}<br>"
            f"Images: {int(row['img_count'])}<br>"
            f"{row['capture_time_start']} → {row['capture_time_end']}"
        )
        folium.CircleMarker(
            location=[float(row["lat"]), float(row["lon"])],
            radius=8,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.9,
            weight=1,
            popup=folium.Popup(popup, max_width=280),
            tooltip=f"G{int(row['group_id'])}: {gvi:.1f}%",
        ).add_to(val_layer)
    val_layer.add_to(m)

    if IMAGES_CSV.exists():
        idf = pd.read_csv(IMAGES_CSV)
        idf = idf[idf["ocr_ok"] == True]  # noqa: E712
        img_layer = folium.FeatureGroup(name="Validation photo GPS (OCR)", show=False)
        for _, row in idf.iterrows():
            popup = (
                f"<b>{row['filename']}</b><br>"
                f"Group {int(row['group_id'])}<br>"
                f"Lat: {row['lat']:.6f}, Lon: {row['lon']:.6f}"
            )
            folium.CircleMarker(
                location=[float(row["lat"]), float(row["lon"])],
                radius=3,
                color="#b91c1c",
                fill=True,
                fill_color="#f97316",
                fill_opacity=0.7,
                popup=folium.Popup(popup, max_width=240),
            ).add_to(img_layer)
        img_layer.add_to(m)

    colormap.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    polish_map(m)
    m.save(str(HTML_PATH))
    print(f"Saved {HTML_PATH} ({len(df)} validation GVI points, {vmin:.1f}–{vmax:.1f}%)")


if __name__ == "__main__":
    main()
