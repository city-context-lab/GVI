#!/usr/bin/env python3
"""Gap-fill GVI map with a toggleable Sentinel-2 layer.

Gap cells use the ten-band 25 m Ridge prediction. GSV-covered cells stay
gray and keep the observed GVI in the tooltip. Sentinel-2 is the same
2022-10-01 to 2023-03-01 composite, drawn from B4, B3, and B2.
"""

from __future__ import annotations

import json
from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
from branca.colormap import LinearColormap
from branca.element import MacroElement
from jinja2 import Template

from create_cmu_gvi_map import (
    MAPBOX_TOKEN,
    LegendBesideScale,
    NorthArrow,
    campus_boundary,
)
from map_display import polish_map
from predict_campus_gvi_2022q4 import sentinel_true_color

ROOT = Path(__file__).resolve().parent
PRED_CSV = ROOT / "campus_gvi_predicted_202210_202303.csv"
FILL_CSV = ROOT / "campus_gvi_gapfill_10band.csv"
OUT_HTML = ROOT / "cmu_gapfill_compare_map.html"
TILES_URL = (
    "https://api.mapbox.com/styles/v1/mapbox/streets-v12/tiles/256/{z}/{x}/{y}@2x"
    f"?access_token={MAPBOX_TOKEN}"
)


class GapCompareLayer(MacroElement):
    """Gap-fill squares plus a Sentinel-2 overlay on one shared cell list."""

    _template = Template(
        """
        {% macro header(this, kwargs) %}
        <style>
            .leaflet-top.leaflet-right .leaflet-control-layers {
                transform: none;
            }
            .gvi-opacity {
                background: #fff;
                border: 2px solid rgba(0,0,0,0.2);
                border-radius: 4px;
                padding: 6px 8px 8px;
                width: 190px;
                color: #222;
                font: 12px/1.3 Arial, sans-serif;
            }
            .gvi-opacity label { display: block; margin-bottom: 4px; }
            .gvi-opacity input { width: 100%; margin: 0; }
            .gvi-route-key {
                display: flex;
                align-items: center;
                gap: 6px;
                margin-top: 4px;
                color: #222;
                font: 12px/1.3 Arial, sans-serif;
                white-space: nowrap;
            }
            .gvi-route-key span {
                width: 16px;
                height: 10px;
                background: #6b7280;
                border-radius: 1px;
                display: inline-block;
            }
            .gvi-tip {
                position: absolute;
                z-index: 800;
                pointer-events: none;
                background: rgba(255,255,255,0.94);
                border: 1px solid rgba(0,0,0,0.2);
                border-radius: 3px;
                padding: 2px 6px;
                font: 12px/1.3 Arial, sans-serif;
                display: none;
            }
            .leaflet-bottom.leaflet-left .legend svg rect { opacity: 0.8; }
        </style>
        {% endmacro %}
        {% macro script(this, kwargs) %}
            var gviCells = {{ this.cells_json }};
            var gviMin = {{ this.vmin }};
            var gviMax = {{ this.vmax }};
            var gviStops = [[255,255,204],[161,218,180],[65,182,196],[44,127,184],[37,52,148]];
            function gviRgb(value) {
                var t = (value - gviMin) / (gviMax - gviMin);
                if (t < 0) t = 0;
                if (t > 1) t = 1;
                var x = t * (gviStops.length - 1);
                var i = Math.floor(x);
                if (i >= gviStops.length - 1) i = gviStops.length - 2;
                var f = x - i;
                var a = gviStops[i], b = gviStops[i + 1];
                return [
                    Math.round(a[0] + (b[0] - a[0]) * f),
                    Math.round(a[1] + (b[1] - a[1]) * f),
                    Math.round(a[2] + (b[2] - a[2]) * f)
                ];
            }
            var GviGrid = L.Layer.extend({
                initialize: function () { this._opacity = 0.8; },
                onAdd: function (map) {
                    this._map = map;
                    if (!map.getPane("gviPane")) {
                        map.createPane("gviPane");
                        map.getPane("gviPane").style.zIndex = 350;
                        map.getPane("gviPane").style.pointerEvents = "none";
                    }
                    this._canvas = L.DomUtil.create("canvas", "leaflet-zoom-animated");
                    map.getPane("gviPane").appendChild(this._canvas);
                    this._tip = L.DomUtil.create("div", "gvi-tip", map.getContainer());
                    map.on("moveend zoom resize", this._reset, this);
                    map.on("mousemove", this._hover, this);
                    this._reset();
                    this._legend(true);
                    this._legendOpacity(this._opacity);
                },
                onRemove: function (map) {
                    map.off("moveend zoom resize", this._reset, this);
                    map.off("mousemove", this._hover, this);
                    L.DomUtil.remove(this._canvas);
                    L.DomUtil.remove(this._tip);
                    this._legend(false);
                },
                setOpacity: function (opacity) {
                    this._opacity = opacity;
                    if (this._map) this._draw();
                    this._legendOpacity(opacity);
                },
                _legend: function (show) {
                    var legend = document.querySelector(".leaflet-bottom.leaflet-left .legend");
                    if (!legend) return;
                    legend.style.display = show ? "" : "none";
                    if (show && !legend.querySelector(".gvi-route-key")) {
                        var row = document.createElement("div");
                        row.className = "gvi-route-key";
                        row.innerHTML = "<span></span> GSV observed routes";
                        legend.appendChild(row);
                    }
                },
                _legendOpacity: function (opacity) {
                    var rects = document.querySelectorAll(".leaflet-bottom.leaflet-left .legend svg rect");
                    for (var i = 0; i < rects.length; i++) rects[i].style.opacity = opacity;
                    var swatch = document.querySelector(".gvi-route-key span");
                    if (swatch) swatch.style.opacity = opacity;
                },
                _reset: function () {
                    var map = this._map;
                    var size = map.getSize();
                    L.DomUtil.setPosition(this._canvas, map.containerPointToLayerPoint([0, 0]));
                    this._canvas.width = size.x;
                    this._canvas.height = size.y;
                    this._draw();
                },
                _draw: function () {
                    var map = this._map;
                    var ctx = this._canvas.getContext("2d");
                    var w = this._canvas.width;
                    var h = this._canvas.height;
                    ctx.clearRect(0, 0, w, h);
                    var opacity = this._opacity;
                    for (var i = 0; i < gviCells.length; i++) {
                        var c = gviCells[i];
                        var nw = map.latLngToContainerPoint([c[3], c[0]]);
                        var se = map.latLngToContainerPoint([c[1], c[2]]);
                        var rw = se.x - nw.x;
                        var rh = se.y - nw.y;
                        if (nw.x > w || nw.y > h || se.x < 0 || se.y < 0) continue;
                        var rgb = c[10] ? [107, 114, 128] : gviRgb(c[4]);
                        ctx.fillStyle = "rgba(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + "," + opacity + ")";
                        ctx.fillRect(nw.x, nw.y, rw, rh);
                        if (rw >= 6) {
                            ctx.strokeStyle = "rgba(255,255,255,0.10)";
                            ctx.lineWidth = 0.5;
                            ctx.strokeRect(nw.x + 0.5, nw.y + 0.5, rw - 1, rh - 1);
                        }
                    }
                },
                _hover: function (e) {
                    var found = hitCell(e.latlng);
                    if (!found) {
                        this._tip.style.display = "none";
                        return;
                    }
                    var id = String(found[5]).padStart(5, "0");
                    var kind = found[10] ? "observed" : "predicted";
                    this._tip.textContent = "cmu_grid_" + id + ": " + kind + " " + found[4].toFixed(1) + "%";
                    this._tip.style.display = "block";
                    this._tip.style.left = (e.containerPoint.x + 12) + "px";
                    this._tip.style.top = (e.containerPoint.y + 12) + "px";
                }
            });
            function hitCell(latlng) {
                var lon = latlng.lng;
                var lat = latlng.lat;
                for (var i = 0; i < gviCells.length; i++) {
                    var c = gviCells[i];
                    if (lon >= c[0] && lon <= c[2] && lat >= c[1] && lat <= c[3]) return c;
                }
                return null;
            }
            var S2Grid = L.Layer.extend({
                onAdd: function (map) {
                    this._map = map;
                    if (!map.getPane("s2Pane")) {
                        map.createPane("s2Pane");
                        map.getPane("s2Pane").style.zIndex = 340;
                        map.getPane("s2Pane").style.pointerEvents = "none";
                    }
                    this._canvas = L.DomUtil.create("canvas", "leaflet-zoom-animated");
                    map.getPane("s2Pane").appendChild(this._canvas);
                    this._tip = L.DomUtil.create("div", "gvi-tip", map.getContainer());
                    map.on("moveend zoom resize", this._reset, this);
                    map.on("mousemove", this._hover, this);
                    this._reset();
                },
                onRemove: function (map) {
                    map.off("moveend zoom resize", this._reset, this);
                    map.off("mousemove", this._hover, this);
                    L.DomUtil.remove(this._canvas);
                    L.DomUtil.remove(this._tip);
                },
                _reset: function () {
                    var map = this._map;
                    var size = map.getSize();
                    L.DomUtil.setPosition(this._canvas, map.containerPointToLayerPoint([0, 0]));
                    this._canvas.width = size.x;
                    this._canvas.height = size.y;
                    this._draw();
                },
                _draw: function () {
                    var map = this._map;
                    var ctx = this._canvas.getContext("2d");
                    var w = this._canvas.width;
                    var h = this._canvas.height;
                    ctx.clearRect(0, 0, w, h);
                    for (var i = 0; i < gviCells.length; i++) {
                        var c = gviCells[i];
                        var nw = map.latLngToContainerPoint([c[3], c[0]]);
                        var se = map.latLngToContainerPoint([c[1], c[2]]);
                        var rw = se.x - nw.x;
                        var rh = se.y - nw.y;
                        if (nw.x > w || nw.y > h || se.x < 0 || se.y < 0) continue;
                        ctx.fillStyle = "rgb(" + c[6] + "," + c[7] + "," + c[8] + ")";
                        ctx.fillRect(nw.x, nw.y, rw, rh);
                        if (rw >= 6) {
                            ctx.strokeStyle = "rgba(255,255,255,0.10)";
                            ctx.lineWidth = 0.5;
                            ctx.strokeRect(nw.x + 0.5, nw.y + 0.5, rw - 1, rh - 1);
                        }
                    }
                },
                _hover: function (e) {
                    if (this._map.hasLayer(gviLayer)) {
                        this._tip.style.display = "none";
                        return;
                    }
                    var found = hitCell(e.latlng);
                    if (!found) {
                        this._tip.style.display = "none";
                        return;
                    }
                    this._tip.textContent = "NDVI " + found[9].toFixed(2);
                    this._tip.style.display = "block";
                    this._tip.style.left = (e.containerPoint.x + 12) + "px";
                    this._tip.style.top = (e.containerPoint.y + 12) + "px";
                }
            });
            var gviLayer = new GviGrid();
            var s2Layer = new S2Grid();
            gviLayer.addTo({{ this._parent.get_name() }});
            {{ this.control_name }}.addOverlay(gviLayer, "Gap-fill GVI");
            {{ this.control_name }}.addOverlay(s2Layer, "Sentinel-2");
            var opacityControl = L.control({position: "topright"});
            opacityControl.onAdd = function () {
                var div = L.DomUtil.create("div", "gvi-opacity");
                div.innerHTML = '<label>GVI opacity <span class="gvi-opacity-value">80%</span></label>'
                    + '<input type="range" min="0" max="100" value="80" aria-label="GVI opacity">';
                L.DomEvent.disableClickPropagation(div);
                L.DomEvent.disableScrollPropagation(div);
                var slider = div.querySelector("input");
                var label = div.querySelector(".gvi-opacity-value");
                slider.addEventListener("input", function () {
                    label.textContent = slider.value + "%";
                    gviLayer.setOpacity(Number(slider.value) / 100);
                });
                return div;
            };
            opacityControl.addTo({{ this._parent.get_name() }});
        {% endmacro %}
        """
    )

    def __init__(self, cells: list, vmin: float, vmax: float, control_name: str):
        super().__init__()
        self._name = "GapCompareLayer"
        self.cells_json = json.dumps(cells, separators=(",", ":"))
        self.vmin = f"{vmin:.4f}"
        self.vmax = f"{vmax:.4f}"
        self.control_name = control_name


def load_table() -> pd.DataFrame:
    pred = pd.read_csv(PRED_CSV)
    fill = pd.read_csv(FILL_CSV)[["grid_id", "gsv_covered", "observed_gvi"]]
    df = pred.merge(fill, on="grid_id", how="left")
    df["gsv_covered"] = df["gsv_covered"].fillna(False).astype(bool)
    df["display_gvi"] = np.where(df["gsv_covered"], df["observed_gvi"], df["predicted_gvi"])
    return df


def grid_cells(df: pd.DataFrame) -> list:
    """10 m squares: west, south, east, north, gvi, id, r, g, b, ndvi, covered."""
    gdf = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326",
    ).to_crs(32647)
    bounds = gpd.GeoSeries(gdf.geometry.buffer(5, cap_style=3), crs=32647).to_crs(4326).bounds
    ids = df["grid_id"].str.extract(r"(\d+)$", expand=False).astype(int).to_numpy()
    rgb = sentinel_true_color(df)
    packed = []
    for west, south, east, north, gvi, grid_id, color, ndvi, covered in zip(
        bounds.minx,
        bounds.miny,
        bounds.maxx,
        bounds.maxy,
        df["display_gvi"],
        ids,
        rgb,
        df["NDVI"],
        df["gsv_covered"].astype(int),
    ):
        packed.append([
            round(float(west), 6),
            round(float(south), 6),
            round(float(east), 6),
            round(float(north), 6),
            round(float(gvi), 1),
            int(grid_id),
            int(color[0]),
            int(color[1]),
            int(color[2]),
            round(float(ndvi), 2),
            int(covered),
        ])
    return packed


def main() -> None:
    df = load_table()
    gaps = df.loc[~df["gsv_covered"], "predicted_gvi"]
    vmin = float(np.percentile(df["predicted_gvi"], 2))
    vmax = float(np.percentile(df["predicted_gvi"], 98))
    cmap = LinearColormap(
        colors=["#ffffcc", "#a1dab4", "#41b6c4", "#2c7fb8", "#253494"],
        vmin=vmin,
        vmax=vmax,
        caption="Predicted GVI in gaps (%)",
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
        style_function=lambda _f: {
            "color": "#6A0DAD",
            "weight": 3,
            "fillOpacity": 0,
        },
    ).add_to(m)
    control = folium.LayerControl(collapsed=False, position="topright")
    control.add_to(m)
    cmap.add_to(m)
    polish_map(m)
    LegendBesideScale().add_to(m)
    GapCompareLayer(grid_cells(df), vmin, vmax, control.get_name()).add_to(m)
    m.save(str(OUT_HTML))
    print(f"Saved {OUT_HTML}")
    print(f"Gaps {len(gaps)}  GSV {int(df['gsv_covered'].sum())}  color {vmin:.1f}–{vmax:.1f}")


if __name__ == "__main__":
    main()
