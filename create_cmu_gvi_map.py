#!/usr/bin/env python3
"""CMU SegFormer GVI point map (Mapbox basemap + Folium)."""

from __future__ import annotations

import json
from pathlib import Path

import folium
import geopandas as gpd
import pandas as pd
from branca.colormap import LinearColormap
from branca.element import MacroElement
from folium.plugins import Fullscreen
from jinja2 import Template
from shapely.geometry import shape

from map_display import polish_map

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "cmu_gvi_final_results.csv"
HTML_PATH = ROOT / "cmu_gvi_heatmap.html"
BOUNDARY_CACHE = ROOT / "cache" / "d40c3a239b4924df8b7be00778be073a1189bb4e.json"

MAPBOX_TOKEN = (
    __import__("os").environ.get("MAPBOX_TOKEN")
    or ((ROOT / "mapbox_token.txt").read_text().strip() if (ROOT / "mapbox_token.txt").exists() else "")
)
TILES_URL = (
    "https://api.mapbox.com/styles/v1/mapbox/streets-v12/tiles/256/{z}/{x}/{y}@2x"
    f"?access_token={MAPBOX_TOKEN}"
)


def grid_num(grid_id: str) -> str:
    return str(grid_id).split("_")[-1]


def campus_boundary() -> gpd.GeoDataFrame:
    """OSM campus polygon already cached by the earlier grid build."""
    payload = json.loads(BOUNDARY_CACHE.read_text(encoding="utf-8"))
    return gpd.GeoDataFrame(
        geometry=[shape(payload[0]["geojson"])],
        crs="EPSG:4326",
    )


class NorthArrow(MacroElement):
    """Plain N-and-triangle marker in the top-left, where zoom buttons sat."""

    _template = Template(
        """
        {% macro header(this, kwargs) %}
        <style>
            .north-sign {
                background: #fff;
                border: 2px solid rgba(0,0,0,0.25);
                border-radius: 4px;
                width: 30px;
                padding: 4px 0 5px;
                text-align: center;
                color: #111;
                line-height: 1;
            }
            .north-letter { font: 700 13px/1 Arial, sans-serif; }
            .north-pointer { font-size: 15px; margin-top: 2px; }
            .leaflet-bottom.leaflet-left {
                display: flex;
                flex-direction: row;
                align-items: flex-end;
                gap: 12px;
            }
            .leaflet-bottom.leaflet-left .legend {
                background: rgba(255,255,255,0.94);
                padding: 2px 8px 4px;
                border-radius: 4px;
                margin: 0 0 10px 0 !important;
            }
        </style>
        {% endmacro %}
        {% macro script(this, kwargs) %}
            var northSign = L.control({position: "topleft"});
            northSign.onAdd = function () {
                var div = L.DomUtil.create("div", "north-sign");
                div.innerHTML = '<div class="north-letter">N</div><div class="north-pointer">&#9650;</div>';
                return div;
            };
            northSign.addTo({{ this._parent.get_name() }});
        {% endmacro %}
        """
    )


class LegendBesideScale(MacroElement):
    """Move the GVI color bar from the top-right to sit beside the scale."""

    _template = Template(
        """
        {% macro script(this, kwargs) %}
            (function () {
                var legend = document.querySelector(".legend.leaflet-control");
                var corner = document.querySelector(".leaflet-bottom.leaflet-left");
                if (legend && corner) {
                    corner.appendChild(legend);
                }
            })();
        {% endmacro %}
        """
    )


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing {CSV_PATH.name}")

    df = pd.read_csv(CSV_PATH)
    required = {"grid_id", "lat", "lon", "gvi_value", "capture_date"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{CSV_PATH.name} missing columns: {sorted(missing)}")

    vmin = float(df["gvi_value"].min())
    vmax = float(df["gvi_value"].max())
    colormap = LinearColormap(
        colors=["#ffffcc", "#a1dab4", "#41b6c4", "#2c7fb8", "#253494", "#00441b"],
        vmin=vmin,
        vmax=vmax,
        caption="Green View Index (%)",
    )

    map_center = [float(df["lat"].mean()), float(df["lon"].mean())]
    m = folium.Map(
        location=map_center,
        zoom_start=16,
        tiles=TILES_URL,
        attr="Mapbox | (C) OpenStreetMap contributors",
        zoom_control=False,
    )
    NorthArrow().add_to(m)
    Fullscreen().add_to(m)

    folium.GeoJson(
        campus_boundary(),
        name="CMU Campus Boundary",
        style_function=lambda _feature: {
            "color": "#6A0DAD",
            "weight": 3,
            "fillColor": "#E6E6FA",
            "fillOpacity": 0.08,
        },
    ).add_to(m)

    for _, row in df.iterrows():
        gvi = float(row["gvi_value"])
        color = colormap(gvi)
        popup_info = (
            f"<b>Grid ID:</b> {grid_num(row['grid_id'])}<br>"
            f"<b>GVI Value:</b> {gvi:.2f}%<br>"
            f"<b>Date:</b> {row['capture_date']}"
        )
        folium.CircleMarker(
            location=[float(row["lat"]), float(row["lon"])],
            radius=5,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.8,
            popup=folium.Popup(popup_info, max_width=200),
        ).add_to(m)

    colormap.add_to(m)
    polish_map(m)
    LegendBesideScale().add_to(m)
    m.save(str(HTML_PATH))
    print(f"Saved {HTML_PATH} ({len(df)} points, GVI {vmin:.1f}–{vmax:.1f}%)")


if __name__ == "__main__":
    main()
