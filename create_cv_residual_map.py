#!/usr/bin/env python3
"""HTML residual map for the 1,610 spatial-CV cells, with a marker-size slider."""

from __future__ import annotations

from pathlib import Path

import folium
import matplotlib.pyplot as plt
import pandas as pd
from branca.colormap import LinearColormap
from branca.element import MacroElement
from jinja2 import Template
from matplotlib.colors import TwoSlopeNorm

from create_cmu_gvi_map import (
    MAPBOX_TOKEN,
    LegendBesideScale,
    NorthArrow,
    campus_boundary,
)
from map_display import polish_map

ROOT = Path(__file__).resolve().parent
PRED_CSV = ROOT / "cmu_ml_cv_oof_predictions.csv"
OUT_HTML = ROOT / "cmu_cv_residual_map.html"
TILES_URL = (
    "https://api.mapbox.com/styles/v1/mapbox/streets-v12/tiles/256/{z}/{x}/{y}@2x"
    f"?access_token={MAPBOX_TOKEN}"
)
DEFAULT_RADIUS = 6


class MarkerSizeControl(MacroElement):
    """Slider that changes the radius of the residual markers."""

    _template = Template(
        """
        {% macro header(this, kwargs) %}
        <style>
            .marker-size {
                background: #fff;
                border: 2px solid rgba(0,0,0,0.2);
                border-radius: 4px;
                padding: 6px 8px 8px;
                width: 176px;
                color: #222;
                font: 12px/1.3 Arial, sans-serif;
            }
            .marker-size label { display: block; margin-bottom: 4px; }
            .marker-size input { width: 100%; margin: 0; }
        </style>
        {% endmacro %}
        {% macro script(this, kwargs) %}
            var sizeControl = L.control({position: "topright"});
            sizeControl.onAdd = function () {
                var div = L.DomUtil.create("div", "marker-size");
                div.innerHTML = '<label>Marker size <span class="marker-size-value">{{ this.radius }} px</span></label>'
                    + '<input type="range" min="2" max="16" step="1" value="{{ this.radius }}" aria-label="Marker size">';
                L.DomEvent.disableClickPropagation(div);
                L.DomEvent.disableScrollPropagation(div);
                var slider = div.querySelector("input");
                var label = div.querySelector(".marker-size-value");
                slider.addEventListener("input", function () {
                    var radius = Number(slider.value);
                    label.textContent = radius + " px";
                    {{ this.group_name }}.eachLayer(function (layer) {
                        if (layer.setRadius) layer.setRadius(radius);
                    });
                });
                return div;
            };
            sizeControl.addTo({{ this._parent.get_name() }});
        {% endmacro %}
        """
    )

    def __init__(self, group_name: str, radius: int):
        super().__init__()
        self._name = "MarkerSizeControl"
        self.group_name = group_name
        self.radius = radius


def residual_hex(value: float, norm: TwoSlopeNorm) -> str:
    red, green, blue, _alpha = plt.cm.RdBu_r(norm(value))
    return f"#{int(red * 255):02x}{int(green * 255):02x}{int(blue * 255):02x}"


def main() -> None:
    df = pd.read_csv(PRED_CSV)
    limit = float(df["residual"].abs().quantile(0.98))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    cmap = LinearColormap(
        colors=[residual_hex(value, norm) for value in (-limit, -limit / 2, 0, limit / 2, limit)],
        vmin=-limit,
        vmax=limit,
        caption="Residual (predicted − observed)",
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

    sites = folium.FeatureGroup(name="CV residuals")
    for row in df.itertuples(index=False):
        residual = float(row.residual)
        folium.CircleMarker(
            location=[float(row.lat), float(row.lon)],
            radius=DEFAULT_RADIUS,
            color=residual_hex(residual, norm),
            weight=0,
            fill=True,
            fill_color=residual_hex(residual, norm),
            fill_opacity=0.9,
            tooltip=(
                f"{row.grid_id}<br>"
                f"Residual: {residual:+.1f}<br>"
                f"Observed: {float(row.gvi_value):.1f}%<br>"
                f"Predicted: {float(row.predicted_gvi):.1f}%"
            ),
        ).add_to(sites)
    sites.add_to(m)

    cmap.add_to(m)
    polish_map(m)
    LegendBesideScale().add_to(m)
    MarkerSizeControl(sites.get_name(), DEFAULT_RADIUS).add_to(m)
    m.save(str(OUT_HTML))
    print(f"Saved {OUT_HTML} ({len(df)} cells, color ±{limit:.1f})")


if __name__ == "__main__":
    main()
