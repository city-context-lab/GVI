#!/usr/bin/env python3
"""Map GSV-covered GVI vs predicted GVI in GSV gaps (Mapbox)."""

from __future__ import annotations

from pathlib import Path

import folium

from map_display import polish_map
import numpy as np
import pandas as pd
from branca.colormap import LinearColormap
from folium.plugins import Fullscreen, HeatMap

ROOT = Path(__file__).resolve().parent
PRED_CSV = ROOT / "campus_gvi_gsv_gap_prediction.csv"
VAL_CSV = ROOT / "validation_gap_metrics.csv"
HTML_PATH = ROOT / "cmu_gsv_gap_map.html"

MAPBOX_TOKEN = (
    __import__("os").environ.get("MAPBOX_TOKEN")
    or ((ROOT / "mapbox_token.txt").read_text().strip() if (ROOT / "mapbox_token.txt").exists() else "")
)
TILES_URL = (
    "https://api.mapbox.com/styles/v1/mapbox/streets-v12/tiles/256/{z}/{x}/{y}@2x"
    f"?access_token={MAPBOX_TOKEN}"
)

# subsample gap points for browser performance
GAP_PLOT_MAX = 4000
GAP_THRESH_M = 50.0
RNG = np.random.default_rng(42)


def main() -> None:
    if not PRED_CSV.exists():
        raise FileNotFoundError(f"Missing {PRED_CSV} — run predict_gsv_gaps.py first")

    df = pd.read_csv(PRED_CSV)
    covered = df[df["gsv_covered"]].copy()
    gaps = df[~df["gsv_covered"]].copy()

    vmin = float(df["gvi_filled"].min())
    vmax = float(df["gvi_filled"].max())
    cmap = LinearColormap(
        colors=["#ffffcc", "#a1dab4", "#41b6c4", "#2c7fb8", "#253494", "#00441b"],
        vmin=vmin,
        vmax=vmax,
        caption="GVI (%) — observed (GSV) or predicted (gap)",
    )

    center = [float(df["lat"].mean()), float(df["lon"].mean())]
    m = folium.Map(
        location=center,
        zoom_start=15,
        tiles=TILES_URL,
        attr="Mapbox | (C) OpenStreetMap contributors",
    )
    Fullscreen().add_to(m)

    gsv_layer = folium.FeatureGroup(name=f"GSV observed ({len(covered)})", show=True)
    for _, row in covered.iterrows():
        gvi = float(row["observed_gvi"])
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=4,
            color=cmap(gvi),
            fill=True,
            fill_color=cmap(gvi),
            fill_opacity=0.9,
            weight=0.5,
            popup=folium.Popup(
                f"<b>{row['grid_id']}</b><br>Observed GVI: {gvi:.1f}%",
                max_width=220,
            ),
        ).add_to(gsv_layer)
    gsv_layer.add_to(m)

    # Heatmap of all gap predictions (lightweight overview)
    heat_data = [
        [float(r.lat), float(r.lon), float(r.predicted_gvi) / 100.0]
        for r in gaps.itertuples()
    ]
    HeatMap(
        heat_data,
        name="Gap predictions (heatmap)",
        min_opacity=0.25,
        radius=10,
        blur=12,
        max_zoom=18,
        show=True,
    ).add_to(m)

    # Subsampled gap points for clickable detail
    if len(gaps) > GAP_PLOT_MAX:
        gaps_plot = gaps.sample(n=GAP_PLOT_MAX, random_state=42)
    else:
        gaps_plot = gaps
    gap_layer = folium.FeatureGroup(
        name=f"Gap predicted points (sample {len(gaps_plot)})", show=False
    )
    for _, row in gaps_plot.iterrows():
        gvi = float(row["predicted_gvi"])
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=3,
            color=cmap(gvi),
            fill=True,
            fill_color=cmap(gvi),
            fill_opacity=0.75,
            weight=0,
            popup=folium.Popup(
                f"<b>{row['grid_id']}</b> (GSV gap)<br>Predicted GVI: {gvi:.1f}%",
                max_width=220,
            ),
        ).add_to(gap_layer)
    gap_layer.add_to(m)

    if VAL_CSV.exists():
        val = pd.read_csv(VAL_CSV).dropna(subset=["lat", "lon"])
        val_layer = folium.FeatureGroup(name="Field validation", show=True)
        for _, row in val.iterrows():
            dist = float(row.get("nearest_gsv_dist_m", np.nan))
            is_gap = dist > GAP_THRESH_M if np.isfinite(dist) else False
            edge = "#dc2626" if is_gap else "#2563eb"
            popup = (
                f"<b>Group {int(row['group_id'])}</b><br>"
                f"Field GVI: {row['gvi_value']:.1f}%<br>"
                f"Predicted: {row['predicted_gvi']:.1f}%<br>"
                f"Residual: {row['residual']:+.1f}<br>"
                f"Dist to GSV: {dist:.1f} m<br>"
                f"{'GAP (>' + str(int(GAP_THRESH_M)) + 'm)' if is_gap else 'NEAR GSV'}"
            )
            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=8,
                color=edge,
                fill=True,
                fill_color="#f8fafc",
                fill_opacity=0.95,
                weight=3,
                popup=folium.Popup(popup, max_width=260),
                tooltip=f"G{int(row['group_id'])} {'GAP' if is_gap else 'NEAR'}",
            ).add_to(val_layer)
        val_layer.add_to(m)

    cmap.add_to(m)
    note = """
    <div style="position:fixed;bottom:78px;left:12px;z-index:9999;background:white;
         padding:8px 10px;border:1px solid #ccc;font-size:12px;border-radius:4px;">
      <b>GSV gap-filling</b><br>
      Colored dots = GSV observed GVI<br>
      Heatmap = predicted GVI where GSV missing<br>
      Validation: <span style="color:#dc2626">red ring = &gt;50 m from GSV</span>,
      <span style="color:#2563eb">blue = near GSV</span>
    </div>
    """
    m.get_root().html.add_child(folium.Element(note))
    folium.LayerControl(collapsed=False).add_to(m)
    polish_map(m)
    m.save(str(HTML_PATH))
    print(f"Saved {HTML_PATH}")
    print(f"  GSV covered: {len(covered)}  gaps: {len(gaps)}  gap sample plotted: {len(gaps_plot)}")


if __name__ == "__main__":
    main()
