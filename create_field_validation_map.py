#!/usr/bin/env python3
"""Field-photo sites on the campus map.

Fill color is the SegFormer GVI of the phone photographs. The ring marks
distance to the nearest GSV sample: blue ≤50 m, orange >50 m.
"""

from __future__ import annotations

import math
from pathlib import Path

import folium
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from branca.colormap import LinearColormap
from branca.element import MacroElement
from jinja2 import Template
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

from create_cmu_gvi_map import (
    MAPBOX_TOKEN,
    LegendBesideScale,
    NorthArrow,
    campus_boundary,
)
from create_spatial_cv_figure import fetch_basemap
from map_display import polish_map

ROOT = Path(__file__).resolve().parent
FIELD_CSV = ROOT / "validation_vs_model_month_matched.csv"
GSV_CSV = ROOT / "cmu_gvi_final_results.csv"
OUT_HTML = ROOT / "cmu_field_validation_map.html"
OUT_PNG = ROOT / "paper" / "figures" / "fig_field_validation.png"

NEAR_M = 50
NEAR_COLOR = "#0072B2"
GAP_COLOR = "#D55E00"
GVI_COLORS = ["#ffffcc", "#a1dab4", "#41b6c4", "#2c7fb8", "#253494"]
TILES_URL = (
    "https://api.mapbox.com/styles/v1/mapbox/streets-v12/tiles/256/{z}/{x}/{y}@2x"
    f"?access_token={MAPBOX_TOKEN}"
)


class DistanceLegend(MacroElement):
    """Near / gap / GSV key, tucked under the north sign."""

    _template = Template(
        """
        {% macro header(this, kwargs) %}
        <style>
            .leaflet-top.leaflet-left .north-sign.leaflet-control {
                margin: 10px 10px 2px 10px;
            }
            .field-legend {
                background: rgba(255,255,255,0.94);
                border-radius: 4px;
                padding: 6px 8px;
                margin: 0 10px 10px 10px;
                font: 12px/1.45 Arial, sans-serif;
                color: #222;
            }
            .field-legend .swatch {
                display: inline-block;
                width: 11px;
                height: 11px;
                border-radius: 50%;
                margin-right: 6px;
                vertical-align: -1px;
            }
            .field-legend .near { border: 1px solid #0072B2; background: #d9d9d9; }
            .field-legend .gap { border: 1px solid #D55E00; background: #d9d9d9; }
            .circle-weight {
                background: #fff;
                border: 2px solid rgba(0,0,0,0.2);
                border-radius: 4px;
                padding: 6px 8px 8px;
                width: 168px;
                color: #222;
                font: 12px/1.3 Arial, sans-serif;
            }
            .circle-weight label { display: block; margin-bottom: 4px; }
            .circle-weight input { width: 100%; margin: 0; }
            .field-legend .gsv { background: #9aa0a6; }
        </style>
        {% endmacro %}
        {% macro script(this, kwargs) %}
            var fieldLegend = L.control({position: "topleft"});
            fieldLegend.onAdd = function () {
                var div = L.DomUtil.create("div", "field-legend");
                div.innerHTML = ''
                    + '<div><span class="swatch near"></span>Near GSV, ≤50 m (n={{ this.n_near }})</div>'
                    + '<div><span class="swatch gap"></span>GSV gap, >50 m (n={{ this.n_gap }})</div>'
                    + '<div><span class="swatch gsv"></span>GSV sample</div>';
                return div;
            };
            fieldLegend.addTo({{ this._parent.get_name() }});
        {% endmacro %}
        """
    )

    def __init__(self, n_near: int, n_gap: int):
        super().__init__()
        self._name = "DistanceLegend"
        self.n_near = n_near
        self.n_gap = n_gap


class CircleWeightControl(MacroElement):
    """Slider for the field-site ring thickness. GSV dots stay unchanged."""

    _template = Template(
        """
        {% macro script(this, kwargs) %}
            var weightControl = L.control({position: "topright"});
            weightControl.onAdd = function () {
                var div = L.DomUtil.create("div", "circle-weight");
                div.innerHTML = '<label>Circle outline <span class="circle-weight-value">1 px</span></label>'
                    + '<input type="range" min="0" max="6" step="0.5" value="1" aria-label="Circle outline">';
                L.DomEvent.disableClickPropagation(div);
                L.DomEvent.disableScrollPropagation(div);
                var slider = div.querySelector("input");
                var label = div.querySelector(".circle-weight-value");
                var apply = function (weight) {
                    {{ this.group_name }}.eachLayer(function (layer) {
                        if (layer.setStyle) layer.setStyle({weight: weight});
                    });
                    var swatches = document.querySelectorAll(".field-legend .near, .field-legend .gap");
                    for (var i = 0; i < swatches.length; i++) swatches[i].style.borderWidth = weight + "px";
                };
                slider.addEventListener("input", function () {
                    var weight = Number(slider.value);
                    label.textContent = weight + " px";
                    apply(weight);
                });
                return div;
            };
            weightControl.addTo({{ this._parent.get_name() }});
        {% endmacro %}
        """
    )

    def __init__(self, group_name: str):
        super().__init__()
        self._name = "CircleWeightControl"
        self.group_name = group_name


def _scale_lower_left(ax, length_m: float = 500) -> None:
    """Metric bar at the lower left, leaving room for the GVI color bar."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    lat = (y0 + y1) / 2
    deg = length_m / (111_320 * math.cos(math.radians(lat)))
    x_start = x0 + 0.035 * (x1 - x0)
    x_end = x_start + deg
    y = y0 + 0.04 * (y1 - y0)
    ax.plot([x_start, x_end], [y, y], color="black", lw=2.2, solid_capstyle="butt", zorder=6)
    tick = 0.00016
    ax.plot([x_start, x_start], [y - tick, y + tick], color="black", lw=1.1, zorder=6)
    ax.plot([x_end, x_end], [y - tick, y + tick], color="black", lw=1.1, zorder=6)
    ax.text(
        (x_start + x_end) / 2,
        y + 0.00022,
        f"{int(length_m)} m",
        ha="center",
        va="bottom",
        fontsize=8,
        zorder=6,
        bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
    )


def load_field() -> pd.DataFrame:
    df = pd.read_csv(FIELD_CSV).dropna(subset=["lat", "lon", "gvi_value", "nearest_gsv_dist_m"])
    df["gap"] = df["nearest_gsv_dist_m"] > NEAR_M
    return df


def save_html(df: pd.DataFrame) -> None:
    vmin = float(df["gvi_value"].min())
    vmax = float(df["gvi_value"].max())
    cmap = LinearColormap(colors=GVI_COLORS, vmin=vmin, vmax=vmax, caption="Field GVI (%)")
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

    sites = folium.FeatureGroup(name="Field sites")
    for row in df.itertuples(index=False):
        gvi = float(row.gvi_value)
        dist = float(row.nearest_gsv_dist_m)
        gap = dist > NEAR_M
        folium.CircleMarker(
            location=[float(row.lat), float(row.lon)],
            radius=7,
            color=GAP_COLOR if gap else NEAR_COLOR,
            weight=1,
            fill=True,
            fill_color=cmap(gvi),
            fill_opacity=0.95,
            tooltip=(
                f"Site {int(row.group_id)}<br>"
                f"Field GVI: {gvi:.1f}%<br>"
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
    m.save(str(OUT_HTML))
    print(f"Saved {OUT_HTML} ({len(df)} sites)")


def save_png(df: pd.DataFrame) -> None:
    campus = campus_boundary()
    minx, miny, maxx, maxy = campus.total_bounds
    pad_x, pad_y = 0.0016, 0.0012
    west, south, east, north = minx - pad_x, miny - pad_y, maxx + pad_x, maxy + pad_y
    image, (tw, te, ts, tn) = fetch_basemap(west, south, east, north, 16)

    vmin = float(df["gvi_value"].min())
    vmax = float(df["gvi_value"].max())
    cmap = LinearSegmentedColormap.from_list("gvi", GVI_COLORS)
    norm = Normalize(vmin=vmin, vmax=vmax)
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
            s=36,
            c=cmap(norm(part["gvi_value"])),
            edgecolors=edge,
            linewidths=0.45,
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
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#d9d9d9",
               markeredgecolor=NEAR_COLOR, markeredgewidth=0.7, markersize=8,
               label=f"Near GSV, ≤50 m (n={(~df['gap']).sum()})"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#d9d9d9",
               markeredgecolor=GAP_COLOR, markeredgewidth=0.7, markersize=8,
               label=f"GSV gap, >50 m (n={df['gap'].sum()})"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#9aa0a6",
               markeredgecolor="none", markersize=5, label="GSV sample"),
    ]
    legend = ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.012, 0.905),
        frameon=True,
        fontsize=8,
        title="Field photographs",
        title_fontsize=8,
        borderpad=0.5,
        handletextpad=0.4,
    )
    legend.set_zorder(6)
    ax.add_patch(
        plt.Rectangle(
            (0.22, 0.025),
            0.34,
            0.085,
            transform=ax.transAxes,
            facecolor="white",
            edgecolor="#dddddd",
            linewidth=0.6,
            zorder=5,
            clip_on=False,
        )
    )
    cax = ax.inset_axes([0.235, 0.042, 0.31, 0.016])
    cax.set_zorder(6)
    shade = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    shade.set_array([])
    bar = fig.colorbar(shade, cax=cax, orientation="horizontal")
    bar.set_label("Field GVI (%)", fontsize=8)
    bar.ax.tick_params(labelsize=7)
    ax.set_axis_off()
    fig.tight_layout(pad=0.2)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


def main() -> None:
    df = load_field()
    save_html(df)
    save_png(df)


if __name__ == "__main__":
    main()
