#!/usr/bin/env python3
"""Campus-wide predicted GVI from one Sentinel-2 window.

Window matches the dominant GSV month (2022-12) ± 2 months:
2022-10-01 inclusive through 2023-03-01 exclusive.
Each 10 m cell gets the 25 m mean of that median composite, then the
month-matched Ridge (alpha=3) refit on all 1,610 GSV labels.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import ee
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from branca.colormap import LinearColormap
from shapely.geometry import shape
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import folium
from branca.element import MacroElement
from create_cmu_gvi_map import MAPBOX_TOKEN, NorthArrow, campus_boundary
from jinja2 import Template
from map_display import polish_map


class GviGridLayer(MacroElement):
    """10 m squares drawn on one canvas, with a GVI opacity slider.

    One canvas stays light enough for all 20,455 cells. The fill is
    translucent so the street map shows through, and the slider changes
    that fill without rebuilding the map.
    """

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
                width: 168px;
                color: #222;
                font: 12px/1.3 Arial, sans-serif;
            }
            .gvi-opacity label { display: block; margin-bottom: 4px; }
            .gvi-opacity input { width: 100%; margin: 0; }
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
            .leaflet-bottom.leaflet-left .legend svg rect {
                opacity: 0.4;
            }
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
                initialize: function () { this._opacity = 0.4; },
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
                    if (legend) legend.style.display = show ? "" : "none";
                },
                _legendOpacity: function (opacity) {
                    var rects = document.querySelectorAll(".leaflet-bottom.leaflet-left .legend svg rect");
                    for (var i = 0; i < rects.length; i++) rects[i].style.opacity = opacity;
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
                        var rgb = gviRgb(c[4]);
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
                    var lon = e.latlng.lng;
                    var lat = e.latlng.lat;
                    var found = null;
                    for (var i = 0; i < gviCells.length; i++) {
                        var c = gviCells[i];
                        if (lon >= c[0] && lon <= c[2] && lat >= c[1] && lat <= c[3]) {
                            found = c;
                            break;
                        }
                    }
                    if (!found) {
                        this._tip.style.display = "none";
                        return;
                    }
                    var id = String(found[5]).padStart(5, "0");
                    this._tip.textContent = "cmu_grid_" + id + ": " + found[4].toFixed(1) + "%";
                    this._tip.style.display = "block";
                    this._tip.style.left = (e.containerPoint.x + 12) + "px";
                    this._tip.style.top = (e.containerPoint.y + 12) + "px";
                }
            });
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
                    var lon = e.latlng.lng;
                    var lat = e.latlng.lat;
                    var found = null;
                    for (var i = 0; i < gviCells.length; i++) {
                        var c = gviCells[i];
                        if (lon >= c[0] && lon <= c[2] && lat >= c[1] && lat <= c[3]) {
                            found = c;
                            break;
                        }
                    }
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
            {{ this.control_name }}.addOverlay(s2Layer, "Sentinel-2");
            {{ this.control_name }}.addOverlay(gviLayer, "Predicted GVI");
            var opacityControl = L.control({position: "topright"});
            opacityControl.onAdd = function () {
                var div = L.DomUtil.create("div", "gvi-opacity");
                div.innerHTML = '<label>GVI opacity <span class="gvi-opacity-value">40%</span></label>'
                    + '<input type="range" min="0" max="100" value="40" aria-label="GVI opacity">';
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
        self._name = "GviGridLayer"
        self.cells_json = json.dumps(cells, separators=(",", ":"))
        self.vmin = f"{vmin:.4f}"
        self.vmax = f"{vmax:.4f}"
        self.control_name = control_name

ROOT = Path(__file__).resolve().parent
GRID_CSV = ROOT / "cmu_master_grid_polygon_10m.csv"
TRAIN_CSV = ROOT / "cmu_ml_training_month_matched.csv"
OUT_CSV = ROOT / "campus_gvi_predicted_202210_202303.csv"
OUT_HTML = ROOT / "cmu_predicted_gvi_map.html"
OUT_PNG = ROOT / "paper" / "figures" / "fig_campus_predicted_gvi.png"
PARTIAL = ROOT / "cache" / "campus_s2_202210_202303_partial.csv"

PROJECT = "shadow-494310"
BANDS = ["NDVI", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B11", "B12"]
BUFFER_M = 25
SCALE = 10
CLOUD_PCT = 40
START, END = "2022-10-01", "2023-03-01"
CHUNK = 250
RIDGE_ALPHA = 3.0

TILES_URL = (
    "https://api.mapbox.com/styles/v1/mapbox/streets-v12/tiles/256/{z}/{x}/{y}@2x"
    f"?access_token={MAPBOX_TOKEN}"
)


def init_ee() -> None:
    ee.Initialize(project=PROJECT)


def composite() -> ee.Image:
    campus = campus_boundary().geometry.iloc[0]
    # filterBounds wants a geometry that covers the campus
    bounds = ee.Geometry.Rectangle(
        [float(campus.bounds[0]), float(campus.bounds[1]), float(campus.bounds[2]), float(campus.bounds[3])]
    )
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterDate(START, END)
        .filterBounds(bounds)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", CLOUD_PCT))
    )
    n_img = s2.size().getInfo()
    print(f"S2 scenes {START} → {END} cloud<{CLOUD_PCT}: {n_img}")
    image = s2.median()
    ndvi = image.normalizedDifference(["B8", "B4"]).rename("NDVI")
    return image.addBands(ndvi).select(BANDS)


def extract(image: ee.Image, df: pd.DataFrame) -> pd.DataFrame:
    done = pd.DataFrame()
    if PARTIAL.exists():
        done = pd.read_csv(PARTIAL)
        print(f"Resuming, already have {len(done)} cells")
    have = set(done["grid_id"]) if len(done) else set()
    todo = df[~df["grid_id"].isin(have)]
    rows = todo[["grid_id", "lat", "lon"]].to_dict("records")
    parts = [done] if len(done) else []
    for i in range(0, len(rows), CHUNK):
        batch = rows[i : i + CHUNK]
        features = [
            ee.Feature(
                ee.Geometry.Point([r["lon"], r["lat"]]).buffer(BUFFER_M),
                {"grid_id": r["grid_id"], "lat": float(r["lat"]), "lon": float(r["lon"])},
            )
            for r in batch
        ]
        for attempt in range(4):
            try:
                sampled = image.reduceRegions(
                    collection=ee.FeatureCollection(features),
                    reducer=ee.Reducer.mean(),
                    scale=SCALE,
                ).getInfo()
                break
            except Exception as exc:
                wait = 5 * (attempt + 1)
                print(f"  chunk {i} attempt {attempt + 1} failed: {exc}; sleep {wait}s")
                time.sleep(wait)
        else:
            raise RuntimeError(f"Chunk starting at {i} failed")
        recs = []
        for f in sampled.get("features", []):
            props = f.get("properties", {})
            if all(props.get(b) is None for b in BANDS):
                continue
            recs.append(props)
        part = pd.DataFrame(recs)
        parts.append(part)
        merged = pd.concat(parts, ignore_index=True)
        PARTIAL.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(PARTIAL, index=False)
        print(f"  {min(i + CHUNK, len(rows))}/{len(rows)}  kept {len(merged)}")
        time.sleep(0.1)
    return pd.read_csv(PARTIAL)


def predict(features: pd.DataFrame) -> pd.DataFrame:
    train = pd.read_csv(TRAIN_CSV).dropna(subset=[f"{b}_b25" for b in BANDS] + ["gvi_value"])
    x_train = train[[f"{b}_b25" for b in BANDS]].to_numpy(dtype=float)
    y_train = train["gvi_value"].to_numpy(dtype=float)
    model = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    model.fit(x_train, y_train)
    pred = features.dropna(subset=BANDS).copy()
    pred["predicted_gvi"] = model.predict(pred[BANDS].to_numpy(dtype=float))
    print(
        f"Predicted {len(pred)} cells  "
        f"mean={pred['predicted_gvi'].mean():.1f}  "
        f"range={pred['predicted_gvi'].min():.1f}–{pred['predicted_gvi'].max():.1f}"
    )
    return pred


def sentinel_true_color(df: pd.DataFrame) -> np.ndarray:
    """B4, B3, B2 stretched to 0–255 so the same composite reads as a photo."""
    bands = df[["B4", "B3", "B2"]].to_numpy(dtype=float)
    lo = float(np.percentile(bands, 2))
    hi = float(np.percentile(bands, 98))
    scaled = np.clip((bands - lo) / (hi - lo), 0, 1) ** 0.65
    return np.rint(scaled * 255).astype(int)


def grid_cells(df: pd.DataFrame) -> list:
    """10 m squares as [west, south, east, north, gvi, id, r, g, b, ndvi]."""
    gdf = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326",
    ).to_crs(32647)
    bounds = gpd.GeoSeries(gdf.geometry.buffer(5, cap_style=3), crs=32647).to_crs(4326).bounds
    ids = df["grid_id"].str.extract(r"(\d+)$", expand=False).astype(int).to_numpy()
    rgb = sentinel_true_color(df)
    packed = []
    for west, south, east, north, gvi, grid_id, color, ndvi in zip(
        bounds.minx,
        bounds.miny,
        bounds.maxx,
        bounds.maxy,
        df["predicted_gvi"],
        ids,
        rgb,
        df["NDVI"],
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
        ])
    return packed


def save_map(df: pd.DataFrame) -> None:
    vmin = float(np.percentile(df["predicted_gvi"], 2))
    vmax = float(np.percentile(df["predicted_gvi"], 98))
    cmap = LinearColormap(
        colors=["#ffffcc", "#a1dab4", "#41b6c4", "#2c7fb8", "#253494"],
        vmin=vmin,
        vmax=vmax,
        caption="Predicted GVI (%)",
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
    from create_cmu_gvi_map import LegendBesideScale

    LegendBesideScale().add_to(m)
    GviGridLayer(grid_cells(df), vmin, vmax, control.get_name()).add_to(m)
    m.save(str(OUT_HTML))
    print(f"Saved {OUT_HTML}")


def save_png(df: pd.DataFrame) -> None:
    """10 m squares colored by predicted GVI, on the campus outline."""
    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326",
    ).to_crs(32647)
    cells = gdf.copy()
    cells["geometry"] = gdf.geometry.buffer(5, cap_style=3)
    campus = campus_boundary().to_crs(32647)
    vmin = float(np.percentile(df["predicted_gvi"], 2))
    vmax = float(np.percentile(df["predicted_gvi"], 98))
    fig, ax = plt.subplots(figsize=(7.2, 8.2), dpi=160)
    campus.plot(ax=ax, facecolor="none", edgecolor="#6A0DAD", linewidth=1.2)
    cells.plot(
        ax=ax,
        column="predicted_gvi",
        cmap="YlGnBu",
        vmin=vmin,
        vmax=vmax,
        linewidth=0,
        legend=True,
        legend_kwds={"label": "Predicted GVI (%)", "shrink": 0.6},
    )
    ax.set_axis_off()
    ax.set_title("Campus predicted GVI, 10 m cells\nSentinel-2 median 2022-10-01 to 2023-03-01", fontsize=11)
    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


def main() -> None:
    init_ee()
    grid = pd.read_csv(GRID_CSV)
    image = composite()
    features = extract(image, grid)
    pred = predict(features)
    keep = ["grid_id", "lat", "lon", "predicted_gvi", *BANDS]
    pred = pred[keep].sort_values("grid_id")
    pred.to_csv(OUT_CSV, index=False)
    print(f"Saved {OUT_CSV} ({len(pred)} rows)")
    save_png(pred)
    save_map(pred)


if __name__ == "__main__":
    main()
