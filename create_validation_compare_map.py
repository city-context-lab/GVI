#!/usr/bin/env python3
"""Map field validation GVI vs ML predicted GVI side-by-side (Mapbox)."""

from __future__ import annotations

from pathlib import Path

import folium

from map_display import polish_map
import pandas as pd
from branca.colormap import LinearColormap
from folium.plugins import Fullscreen

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "validation_vs_model.csv"
HTML_PATH = ROOT / "cmu_validation_compare_map.html"

MAPBOX_TOKEN = (
    __import__("os").environ.get("MAPBOX_TOKEN")
    or ((ROOT / "mapbox_token.txt").read_text().strip() if (ROOT / "mapbox_token.txt").exists() else "")
)
TILES_URL = (
    "https://api.mapbox.com/styles/v1/mapbox/streets-v12/tiles/256/{z}/{x}/{y}@2x"
    f"?access_token={MAPBOX_TOKEN}"
)

# ~6–7 m east/west offset so field vs predicted markers don't sit on top of each other
LON_OFFSET = 0.00006


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Missing {CSV_PATH.name}. Run compare_validation_ml.py first."
        )

    df = pd.read_csv(CSV_PATH).dropna(subset=["lat", "lon", "gvi_value", "predicted_gvi"])
    if df.empty:
        raise RuntimeError("No comparable validation rows.")

    gvi_min = float(min(df["gvi_value"].min(), df["predicted_gvi"].min()))
    gvi_max = float(max(df["gvi_value"].max(), df["predicted_gvi"].max()))
    gvi_cmap = LinearColormap(
        colors=["#ffffcc", "#a1dab4", "#41b6c4", "#2c7fb8", "#253494", "#00441b"],
        vmin=gvi_min,
        vmax=gvi_max,
        caption="GVI (%) — same scale for Field & Predicted",
    )

    resid_abs = float(df["residual"].abs().max())
    resid_cmap = LinearColormap(
        colors=["#2166ac", "#f7f7f7", "#b2182b"],
        vmin=-resid_abs,
        vmax=resid_abs,
        caption="Residual (Predicted − Field) GVI points",
    )

    center = [float(df["lat"].mean()), float(df["lon"].mean())]
    m = folium.Map(
        location=center,
        zoom_start=16,
        tiles=TILES_URL,
        attr="Mapbox | (C) OpenStreetMap contributors",
    )
    Fullscreen().add_to(m)

    field_layer = folium.FeatureGroup(name="Field GVI (west / left)", show=True)
    pred_layer = folium.FeatureGroup(name="Predicted GVI (east / right)", show=True)
    resid_layer = folium.FeatureGroup(name="Residual (Pred − Field)", show=False)
    pair_layer = folium.FeatureGroup(name="Pair lines", show=True)

    for _, row in df.iterrows():
        lat = float(row["lat"])
        lon = float(row["lon"])
        field = float(row["gvi_value"])
        pred = float(row["predicted_gvi"])
        resid = float(row["residual"])
        gid = int(row["group_id"])

        lon_field = lon - LON_OFFSET
        lon_pred = lon + LON_OFFSET

        popup = (
            f"<b>Group {gid}</b><br>"
            f"<b>Field GVI:</b> {field:.2f}%<br>"
            f"<b>Predicted GVI:</b> {pred:.2f}%<br>"
            f"<b>Residual (Pred−Field):</b> {resid:+.2f}<br>"
            f"Lat: {lat:.6f}, Lon: {lon:.6f}"
        )

        folium.PolyLine(
            locations=[[lat, lon_field], [lat, lon_pred]],
            color="#64748b",
            weight=1.5,
            opacity=0.7,
        ).add_to(pair_layer)

        c_field = gvi_cmap(field)
        folium.CircleMarker(
            location=[lat, lon_field],
            radius=8,
            color="#0f172a",
            weight=1,
            fill=True,
            fill_color=c_field,
            fill_opacity=0.95,
            popup=folium.Popup(popup, max_width=280),
            tooltip=f"G{gid} Field {field:.1f}%",
        ).add_to(field_layer)

        c_pred = gvi_cmap(pred)
        folium.CircleMarker(
            location=[lat, lon_pred],
            radius=8,
            color="#0f172a",
            weight=1,
            fill=True,
            fill_color=c_pred,
            fill_opacity=0.95,
            popup=folium.Popup(popup, max_width=280),
            tooltip=f"G{gid} Pred {pred:.1f}%",
        ).add_to(pred_layer)

        folium.CircleMarker(
            location=[lat, lon],
            radius=7,
            color=resid_cmap(resid),
            fill=True,
            fill_color=resid_cmap(resid),
            fill_opacity=0.9,
            weight=1,
            popup=folium.Popup(popup, max_width=280),
            tooltip=f"G{gid} residual {resid:+.1f}",
        ).add_to(resid_layer)

    field_layer.add_to(m)
    pred_layer.add_to(m)
    pair_layer.add_to(m)
    resid_layer.add_to(m)

    gvi_cmap.add_to(m)
    resid_cmap.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)

    # small legend note
    legend_html = """
    <div style="position:fixed;bottom:78px;left:12px;z-index:9999;
         background:white;padding:8px 10px;border:1px solid #ccc;font-size:12px;
         border-radius:4px;line-height:1.4;">
      <b>How to read</b><br>
      Left circle = Field (photo) GVI<br>
      Right circle = ML Predicted GVI<br>
      Same color scale for both
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    polish_map(m)
    m.save(str(HTML_PATH))
    print(f"Saved {HTML_PATH} ({len(df)} pairs)")


if __name__ == "__main__":
    main()
