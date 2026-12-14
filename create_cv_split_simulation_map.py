#!/usr/bin/env python3
"""Interactive dual-map HTML simulation and publication figure comparing Random 5-Fold vs Spatial GroupKFold (12 KMeans).

Generates:
  - cmu_cv_split_simulation_map.html          (Synchronized side-by-side interactive Mapbox/Leaflet HTML)
  - paper/figures/fig_random_vs_spatial_cv.png (3-panel publication comparison figure)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import compare_month_matched_ml as cmp
from create_cmu_gvi_map import MAPBOX_TOKEN, campus_boundary
from create_spatial_cv_figure import FOLD_COLORS, add_scale_bar, fetch_basemap

ROOT = Path(__file__).resolve().parent
TRAIN_CSV = ROOT / "cmu_ml_training_month_matched.csv"
OUT_HTML = ROOT / "cmu_cv_split_simulation_map.html"
OUT_PNG = ROOT / "paper" / "figures" / "fig_random_vs_spatial_cv.png"

LAT_M = 110680.0
LON_M = 111320.0 * np.cos(np.radians(18.80))

TILES_URL = (
    "https://api.mapbox.com/styles/v1/mapbox/streets-v12/tiles/256/{z}/{x}/{y}@2x"
    f"?access_token={MAPBOX_TOKEN}"
)


def compute_simulation_data(df: pd.DataFrame):
    coords = df[["lat", "lon"]].to_numpy(dtype=float)
    xy = np.column_stack([df["lon"].to_numpy(float) * LON_M, df["lat"].to_numpy(float) * LAT_M])
    base25 = [f"{b}_b25" for b in cmp.BANDS]
    X = df[base25].to_numpy(float)
    y = df["gvi_value"].to_numpy(float)

    km = KMeans(n_clusters=12, random_state=42, n_init=10).fit(coords)
    groups = km.labels_

    rkf = KFold(n_splits=5, shuffle=True, random_state=42)
    gkf = GroupKFold(n_splits=5)

    r_fold = np.zeros(len(df), dtype=int)
    r_dist = np.zeros(len(df), dtype=float)
    r_nlat = np.zeros(len(df), dtype=float)
    r_nlon = np.zeros(len(df), dtype=float)
    r_pred_ridge = np.zeros(len(df), dtype=float)
    r_pred_rf = np.zeros(len(df), dtype=float)

    s_fold = np.zeros(len(df), dtype=int)
    s_dist = np.zeros(len(df), dtype=float)
    s_nlat = np.zeros(len(df), dtype=float)
    s_nlon = np.zeros(len(df), dtype=float)
    s_pred_ridge = np.zeros(len(df), dtype=float)
    s_pred_rf = np.zeros(len(df), dtype=float)

    stats: dict[str, dict] = {}

    for mode_name, splitter, f_arr, d_arr, nlat_arr, nlon_arr, pr_arr, prf_arr in [
        ("random", rkf.split(X, y), r_fold, r_dist, r_nlat, r_nlon, r_pred_ridge, r_pred_rf),
        ("spatial", gkf.split(X, y, groups), s_fold, s_dist, s_nlat, s_nlon, s_pred_ridge, s_pred_rf),
    ]:
        med_list, ov25_list, ov50_list, rr_list, rf_list, r_rmse_list, rf_rmse_list = [], [], [], [], [], [], []
        for idx, (tr, te) in enumerate(splitter, start=1):
            f_arr[te] = idx
            tree = cKDTree(xy[tr])
            dists, nn_idx = tree.query(xy[te], k=1)
            d_arr[te] = dists
            nearest_orig = tr[nn_idx]
            nlat_arr[te] = df["lat"].to_numpy(float)[nearest_orig]
            nlon_arr[te] = df["lon"].to_numpy(float)[nearest_orig]

            m_ridge = make_pipeline(StandardScaler(), Ridge(alpha=3.0)).fit(X[tr], y[tr])
            m_rf = RandomForestRegressor(
                n_estimators=200, max_depth=12, min_samples_leaf=5, max_features=0.8, random_state=42, n_jobs=1
            ).fit(X[tr], y[tr])
            p_r = m_ridge.predict(X[te])
            p_rf = m_rf.predict(X[te])
            pr_arr[te] = p_r
            prf_arr[te] = p_rf

            sr = float(r2_score(y[te], p_r))
            srf = float(r2_score(y[te], p_rf))
            rmse_r = float(np.sqrt(mean_squared_error(y[te], p_r)))
            rmse_rf = float(np.sqrt(mean_squared_error(y[te], p_rf)))

            med_d = float(np.median(dists))
            ov25 = float(np.mean(dists <= 25.0) * 100.0)
            ov50 = float(np.mean(dists <= 50.0) * 100.0)
            stats[f"{mode_name}_{idx}"] = {
                "n_test": int(len(te)),
                "n_train": int(len(tr)),
                "med_dist": round(med_d, 1),
                "ov25_pct": round(ov25, 1),
                "ov50_pct": round(ov50, 1),
                "clean_pct": round(100.0 - ov50, 1),
                "r2_ridge": round(sr, 3),
                "rmse_ridge": round(rmse_r, 2),
                "r2_rf": round(srf, 3),
                "rmse_rf": round(rmse_rf, 2),
            }
            med_list.append(med_d)
            ov25_list.append(ov25)
            ov50_list.append(ov50)
            rr_list.append(sr)
            rf_list.append(srf)
            r_rmse_list.append(rmse_r)
            rf_rmse_list.append(rmse_rf)

        stats[f"{mode_name}_0"] = {
            "n_test": int(len(df)),
            "n_train": int(len(df) * 4 // 5),
            "med_dist": round(float(np.mean(med_list)), 1),
            "ov25_pct": round(float(np.mean(ov25_list)), 1),
            "ov50_pct": round(float(np.mean(ov50_list)), 1),
            "clean_pct": round(100.0 - float(np.mean(ov50_list)), 1),
            "r2_ridge": round(float(np.mean(rr_list)), 3),
            "rmse_ridge": round(float(np.mean(r_rmse_list)), 2),
            "r2_rf": round(float(np.mean(rf_list)), 3),
            "rmse_rf": round(float(np.mean(rf_rmse_list)), 2),
        }

    out = df.copy()
    out["cluster"] = groups
    out["r_fold"] = r_fold
    out["r_dist"] = r_dist
    out["r_nlat"] = r_nlat
    out["r_nlon"] = r_nlon
    out["s_fold"] = s_fold
    out["s_dist"] = s_dist
    out["s_nlat"] = s_nlat
    out["s_nlon"] = s_nlon

    clusters = []
    for c_id in range(12):
        sub = out[out["cluster"] == c_id]
        clusters.append(
            {
                "cluster": int(c_id),
                "lat": round(float(sub["lat"].mean()), 6),
                "lon": round(float(sub["lon"].mean()), 6),
                "fold": int(sub["s_fold"].iloc[0]),
                "n": int(len(sub)),
            }
        )

    points = []
    for row in out.itertuples(index=False):
        points.append(
            {
                "id": str(row.grid_id),
                "lat": round(float(row.lat), 6),
                "lon": round(float(row.lon), 6),
                "gvi": round(float(row.gvi_value), 1),
                "cluster": int(row.cluster),
                "r_fold": int(row.r_fold),
                "r_dist": round(float(row.r_dist), 1),
                "r_nlat": round(float(row.r_nlat), 6),
                "r_nlon": round(float(row.r_nlon), 6),
                "s_fold": int(row.s_fold),
                "s_dist": round(float(row.s_dist), 1),
                "s_nlat": round(float(row.s_nlat), 6),
                "s_nlon": round(float(row.s_nlon), 6),
            }
        )

    return out, points, clusters, stats


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Random 5-Fold vs. Spatial GroupKFold (12 KMeans) — Interactive Leakage Simulator</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    height: 100%;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
    background: #0f172a;
    color: #1e293b;
    overflow: hidden;
  }
  .app-shell {
    display: flex;
    flex-direction: column;
    height: 100vh;
    width: 100vw;
  }
  /* Top Control & Explanation Header */
  .top-bar {
    background: #ffffff;
    border-bottom: 2px solid #cbd5e1;
    padding: 8px 14px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    z-index: 1000;
  }
  .brand-block h1 {
    margin: 0;
    font-size: 15px;
    font-weight: 800;
    color: #0f172a;
  }
  .brand-block p {
    margin: 2px 0 0 0;
    font-size: 11.5px;
    color: #475569;
  }
  .controls-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 6px 10px;
  }
  .ctrl-item {
    display: flex;
    align-items: center;
    gap: 5px;
    font-size: 12px;
    font-weight: 600;
    color: #1e293b;
  }
  .ctrl-item select {
    padding: 4px 8px;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid #94a3b8;
    border-radius: 4px;
    background: #ffffff;
    color: #0f172a;
    cursor: pointer;
  }
  .ctrl-item input[type="range"] {
    width: 85px;
  }
  /* Dual Map Grid */
  .maps-grid {
    flex: 1;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 3px;
    background: #334155;
    position: relative;
    min-height: 0;
  }
  .map-column {
    display: flex;
    flex-direction: column;
    background: #ffffff;
    position: relative;
    min-height: 0;
  }
  .map-header {
    padding: 8px 12px;
    border-bottom: 1px solid #e2e8f0;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .map-header.random-hdr {
    background: #fef2f2;
    border-top: 4px solid #dc2626;
  }
  .map-header.spatial-hdr {
    background: #eff6ff;
    border-top: 4px solid #0072B2;
  }
  .hdr-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .hdr-title {
    font-size: 13.5px;
    font-weight: 800;
    color: #0f172a;
  }
  .status-pill {
    font-size: 11px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
  }
  .pill-danger {
    background: #fee2e2;
    color: #991b1b;
    border: 1px solid #f87171;
  }
  .pill-safe {
    background: #d1fae5;
    color: #065f46;
    border: 1px solid #34d399;
  }
  .hdr-desc {
    font-size: 11.5px;
    color: #334155;
    line-height: 1.35;
  }
  .metrics-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 6px;
    margin-top: 3px;
  }
  .metric-card {
    background: rgba(255, 255, 255, 0.9);
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 4px 7px;
  }
  .metric-label {
    font-size: 10px;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.02em;
  }
  .metric-val {
    font-size: 13px;
    font-weight: 800;
    color: #0f172a;
  }
  .metric-val.bad { color: #dc2626; }
  .metric-val.good { color: #047857; }
  .metric-val.blue { color: #0072B2; }
  .map-canvas-wrap {
    flex: 1;
    position: relative;
    min-height: 0;
  }
  .leaflet-map {
    width: 100%;
    height: 100%;
  }
  /* Shared Bottom Legend */
  .bottom-legend {
    background: #ffffff;
    border-top: 1px solid #cbd5e1;
    padding: 6px 14px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    font-size: 11.5px;
    color: #334155;
    z-index: 1000;
  }
  .swatch {
    display: inline-block;
    width: 11px;
    height: 11px;
    border-radius: 50%;
    margin-right: 5px;
    vertical-align: -1px;
  }
  .cv-tip {
    position: absolute;
    z-index: 950;
    pointer-events: none;
    background: rgba(15, 23, 42, 0.94);
    color: #ffffff;
    border-radius: 5px;
    padding: 6px 9px;
    font: 11.5px/1.4 Arial, sans-serif;
    display: none;
    white-space: nowrap;
    box-shadow: 0 2px 8px rgba(0,0,0,0.25);
  }
  .north-badge {
    position: absolute;
    top: 10px;
    left: 10px;
    z-index: 800;
    background: rgba(255, 255, 255, 0.92);
    border: 1px solid #64748b;
    border-radius: 4px;
    padding: 3px 6px;
    font: bold 11px/1.05 Arial, sans-serif;
    text-align: center;
    color: #0f172a;
    pointer-events: none;
  }
</style>
</head>
<body>
<div class="app-shell">
  <!-- Top Bar -->
  <div class="top-bar">
    <div class="brand-block">
      <h1>Random 5-Fold Split vs. Spatial GroupKFold (12 KMeans Clusters) — Data Leakage Simulation</h1>
      <p>ဘယ်ဘက်မြေပုံ (Random Split) နှင့် ညာဘက်မြေပုံ (Spatial GroupKFold) တို့သည် တစ်ပြိုင်နက် အတူတူ ရွေ့လျားပြီး (Synchronized Pan/Zoom) 25 m Sentinel-2 Buffer ထပ်နေမှု (Data Leakage) ကို နှိုင်းယှဉ်ပြသပေးပါသည်။</p>
    </div>
    <div class="controls-bar">
      <div class="ctrl-item">
        <label for="sel-fold">View Mode:</label>
        <select id="sel-fold">
          <option value="0" selected>1. All 5 Folds Overview (Fold 1–5 Colors)</option>
          <option value="1">2. Inspect Fold 1 as Test Set (See 25 m Buffer Leakage)</option>
          <option value="2">3. Inspect Fold 2 as Test Set (See 25 m Buffer Leakage)</option>
          <option value="3">4. Inspect Fold 3 as Test Set (See 25 m Buffer Leakage)</option>
          <option value="4">5. Inspect Fold 4 as Test Set (See 25 m Buffer Leakage)</option>
          <option value="5">6. Inspect Fold 5 as Test Set (See 25 m Buffer Leakage)</option>
        </select>
      </div>
      <label class="ctrl-item" style="cursor:pointer;">
        <input type="checkbox" id="chk-buf" checked/> 25 m Buffer Rings (on Test)
      </label>
      <label class="ctrl-item" style="cursor:pointer;">
        <input type="checkbox" id="chk-link" checked/> Overlap Links (&le;50 m)
      </label>
      <label class="ctrl-item" style="cursor:pointer;">
        <input type="checkbox" id="chk-clust" checked/> 12 KMeans Centroids (C0–C11)
      </label>
      <div class="ctrl-item">
        <span>Dot size: <b id="lbl-rad">5 px</b></span>
        <input type="range" id="rng-rad" min="2" max="12" step="1" value="5"/>
      </div>
    </div>
  </div>

  <!-- Side-by-Side Maps -->
  <div class="maps-grid">
    <!-- LEFT: RANDOM 5-FOLD -->
    <div class="map-column">
      <div class="map-header random-hdr">
        <div class="hdr-top">
          <span class="hdr-title">(a) Random 5-Fold Split (Standard KFold)</span>
          <span class="status-pill pill-danger">&#9888; SEVERE SPATIAL DATA LEAKAGE (100% Buffer Overlap)</span>
        </div>
        <div class="hdr-desc">
          လမ်းတစ်လျှောက် ကပ်လျက် 10 m အမှတ်များက Train နှင့် Test အဖြစ် ရောထွေးနေသဖြင့် 25 m Sentinel-2 buffer ချင်း <b>100% ထပ်နေပါသည်</b>။ Tree မော်ဒယ်များက ကပ်လျက်အမှတ်ကို အလွတ်ကျက်သဖြင့် R&sup2; အတုအယောင် မြင့်တက်နေခြင်း ဖြစ်ပါသည်။
        </div>
        <div class="metrics-strip" id="metrics-random"></div>
      </div>
      <div class="map-canvas-wrap">
        <div class="north-badge">N<br>&#9650;</div>
        <div id="map-random" class="leaflet-map"></div>
      </div>
    </div>

    <!-- RIGHT: SPATIAL GROUPKFOLD -->
    <div class="map-column">
      <div class="map-header spatial-hdr">
        <div class="hdr-top">
          <span class="hdr-title">(b) Spatial 5-Fold GroupKFold (12 KMeans Clusters)</span>
          <span class="status-pill pill-safe">&#10003; LEAKAGE-FREE EVALUATION (86.1% Isolated)</span>
        </div>
        <div class="hdr-desc">
          KMeans cluster ၁၂ ခုဖြင့် ကျောင်းဝင်းဇုန်အလိုက် ပိုင်းခြားထားသဖြင့် Test ဇုန်သည် Train မှ သီးခြားကွာဝေးပါသည် (အလယ်ကိန်း <b>143.0 m</b>)။ CV R&sup2; အနည်းငယ် လျော့ကျသော်လည်း Data Leakage မရှိဘဲ GSV မရှိသော နေရာသစ်များတွင် အမှန်တကယ် တိကျပါသည်။
        </div>
        <div class="metrics-strip" id="metrics-spatial"></div>
      </div>
      <div class="map-canvas-wrap">
        <div class="north-badge">N<br>&#9650;</div>
        <div id="map-spatial" class="leaflet-map"></div>
      </div>
    </div>
  </div>

  <!-- Bottom Legend -->
  <div class="bottom-legend">
    <div id="legend-content"></div>
    <div style="font-weight:600;color:#0f172a;">
      2026 Independent Field Validation (n = 79): Baseline Ridge R&sup2; = 0.473 (Gap &gt;50 m: 0.574) &nbsp;|&nbsp; <span style="color:#0072B2;">S2 + OSM Model R&sup2; = 0.633 (Gap &gt;50 m: 0.696)</span>
    </div>
  </div>
</div>

<script>
const simPoints = __POINTS_JSON__;
const simClusters = __CLUSTERS_JSON__;
const simStats = __STATS_JSON__;
const boundaryGeoJson = __BOUNDARY_JSON__;
const tilesUrl = __TILES_URL__;

const foldColors = {
  1: "#0072B2",
  2: "#E69F00",
  3: "#009E73",
  4: "#CC79A7",
  5: "#D55E00"
};

const state = {
  viewFold: 0,
  showBuffers: true,
  showLinks: true,
  showClusters: true,
  radius: 5
};

function createBaseMap(divId) {
  const m = L.map(divId, {
    center: [18.8008, 98.9535],
    zoom: 15.6,
    zoomSnap: 0,
    zoomDelta: 0.25,
    wheelPxPerZoomLevel: 900,
    zoomAnimation: false,
    attributionControl: false
  });
  L.tileLayer(tilesUrl, {
    maxZoom: 20,
    attribution: "Mapbox | © OpenStreetMap"
  }).addTo(m);
  L.control.scale({ position: "bottomleft", metric: true, imperial: false, maxWidth: 140 }).addTo(m);
  L.geoJSON(boundaryGeoJson, {
    style: { color: "#6A0DAD", weight: 2.6, fillOpacity: 0 }
  }).addTo(m);
  return m;
}

const mapRandom = createBaseMap("map-random");
const mapSpatial = createBaseMap("map-spatial");

// Synchronize Pan & Zoom between Left and Right maps
let syncing = false;
function syncMaps(source, target) {
  source.on("move zoom", function () {
    if (syncing) return;
    syncing = true;
    target.setView(source.getCenter(), source.getZoom(), { animate: false });
    syncing = false;
  });
}
syncMaps(mapRandom, mapSpatial);
syncMaps(mapSpatial, mapRandom);

function attachCanvasLayer(map, mode) {
  const CanvasLayer = L.Layer.extend({
    onAdd: function (m) {
      this._map = m;
      if (!m.getPane("simPane")) {
        m.createPane("simPane");
        m.getPane("simPane").style.zIndex = 450;
        m.getPane("simPane").style.pointerEvents = "none";
      }
      this._canvas = L.DomUtil.create("canvas", "leaflet-zoom-animated");
      m.getPane("simPane").appendChild(this._canvas);
      this._tip = L.DomUtil.create("div", "cv-tip", m.getContainer());
      m.on("move zoom resize", this._reset, this);
      m.on("mousemove", this._hover, this);
      m.on("mouseout", () => { this._tip.style.display = "none"; });
      this._reset();
    },
    onRemove: function (m) {
      m.off("move zoom resize", this._reset, this);
      L.DomUtil.remove(this._canvas);
      L.DomUtil.remove(this._tip);
    },
    _reset: function () {
      const size = this._map.getSize();
      L.DomUtil.setPosition(this._canvas, this._map.containerPointToLayerPoint([0, 0]));
      this._canvas.width = size.x;
      this._canvas.height = size.y;
      this.draw();
    },
    _metersToPixels: function (meters, lat) {
      const zoom = this._map.getZoom();
      const mpp = 156543.03392 * Math.cos(lat * Math.PI / 180) / Math.pow(2, zoom);
      return meters / mpp;
    },
    draw: function () {
      const m = this._map;
      const ctx = this._canvas.getContext("2d");
      const w = this._canvas.width;
      const h = this._canvas.height;
      ctx.clearRect(0, 0, w, h);

      const isRandom = (mode === "random");
      const vf = state.viewFold;
      const rPx = state.radius;
      const bufPx = this._metersToPixels(25.0, 18.80);

      if (vf === 0) {
        for (let i = 0; i < simPoints.length; i++) {
          const p = simPoints[i];
          const pt = m.latLngToContainerPoint([p.lat, p.lon]);
          if (pt.x < -20 || pt.y < -20 || pt.x > w + 20 || pt.y > h + 20) continue;
          const fold = isRandom ? p.r_fold : p.s_fold;
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, rPx, 0, 2 * Math.PI);
          ctx.fillStyle = foldColors[fold];
          ctx.fill();
          ctx.lineWidth = 0.7;
          ctx.strokeStyle = "rgba(255,255,255,0.85)";
          ctx.stroke();
        }
      } else {
        // 1) 25 m Sentinel-2 buffers around Test points
        if (state.showBuffers) {
          for (let i = 0; i < simPoints.length; i++) {
            const p = simPoints[i];
            const fold = isRandom ? p.r_fold : p.s_fold;
            if (fold !== vf) continue;
            const pt = m.latLngToContainerPoint([p.lat, p.lon]);
            if (pt.x < -bufPx || pt.y < -bufPx || pt.x > w + bufPx || pt.y > h + bufPx) continue;
            const dist = isRandom ? p.r_dist : p.s_dist;
            const leaked = (dist <= 50.0);
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, bufPx, 0, 2 * Math.PI);
            ctx.fillStyle = leaked ? "rgba(239, 68, 68, 0.16)" : "rgba(16, 185, 129, 0.14)";
            ctx.fill();
            ctx.lineWidth = 1.05;
            ctx.strokeStyle = leaked ? "rgba(220, 38, 38, 0.62)" : "rgba(5, 150, 105, 0.62)";
            ctx.stroke();
          }
        }

        // 2) Training points (Blue)
        for (let i = 0; i < simPoints.length; i++) {
          const p = simPoints[i];
          const fold = isRandom ? p.r_fold : p.s_fold;
          if (fold === vf) continue;
          const pt = m.latLngToContainerPoint([p.lat, p.lon]);
          if (pt.x < -20 || pt.y < -20 || pt.x > w + 20 || pt.y > h + 20) continue;
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, Math.max(2.5, rPx - 0.8), 0, 2 * Math.PI);
          ctx.fillStyle = "#3b82f6";
          ctx.fill();
        }

        // 3) Leakage links (<=50 m)
        if (state.showLinks) {
          ctx.lineWidth = 1.6;
          ctx.strokeStyle = "#f59e0b";
          for (let i = 0; i < simPoints.length; i++) {
            const p = simPoints[i];
            const fold = isRandom ? p.r_fold : p.s_fold;
            if (fold !== vf) continue;
            const dist = isRandom ? p.r_dist : p.s_dist;
            if (dist > 50.0) continue;
            const nlat = isRandom ? p.r_nlat : p.s_nlat;
            const nlon = isRandom ? p.r_nlon : p.s_nlon;
            const pt1 = m.latLngToContainerPoint([p.lat, p.lon]);
            const pt2 = m.latLngToContainerPoint([nlat, nlon]);
            ctx.beginPath();
            ctx.moveTo(pt1.x, pt1.y);
            ctx.lineTo(pt2.x, pt2.y);
            ctx.stroke();
          }
        }

        // 4) Test points (Red if leaked <=50m, Green if isolated >50m)
        for (let i = 0; i < simPoints.length; i++) {
          const p = simPoints[i];
          const fold = isRandom ? p.r_fold : p.s_fold;
          if (fold !== vf) continue;
          const pt = m.latLngToContainerPoint([p.lat, p.lon]);
          if (pt.x < -20 || pt.y < -20 || pt.x > w + 20 || pt.y > h + 20) continue;
          const dist = isRandom ? p.r_dist : p.s_dist;
          const leaked = (dist <= 50.0);
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, rPx + 0.8, 0, 2 * Math.PI);
          ctx.fillStyle = leaked ? "#dc2626" : "#059669";
          ctx.fill();
          ctx.lineWidth = 1.1;
          ctx.strokeStyle = "#ffffff";
          ctx.stroke();
        }
      }

      // 5) 12 KMeans cluster centroids on Spatial map
      if (state.showClusters && !isRandom) {
        for (let c = 0; c < simClusters.length; c++) {
          const cl = simClusters[c];
          const cpt = m.latLngToContainerPoint([cl.lat, cl.lon]);
          ctx.beginPath();
          ctx.arc(cpt.x, cpt.y, 11, 0, 2 * Math.PI);
          ctx.fillStyle = "rgba(15, 23, 42, 0.90)";
          ctx.fill();
          ctx.lineWidth = 2.0;
          ctx.strokeStyle = foldColors[cl.fold];
          ctx.stroke();
          ctx.fillStyle = "#ffffff";
          ctx.font = "bold 9.5px Arial";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText("C" + cl.cluster, cpt.x, cpt.y);
        }
      }
    },
    _hover: function (e) {
      const ptMouse = e.containerPoint;
      let best = null;
      let bestD2 = 144;
      for (let i = 0; i < simPoints.length; i++) {
        const p = simPoints[i];
        const pt = this._map.latLngToContainerPoint([p.lat, p.lon]);
        const dx = pt.x - ptMouse.x;
        const dy = pt.y - ptMouse.y;
        const d2 = dx * dx + dy * dy;
        if (d2 < bestD2) {
          bestD2 = d2;
          best = p;
        }
      }
      if (!best) {
        this._tip.style.display = "none";
        return;
      }
      const isRandom = (mode === "random");
      const fold = isRandom ? best.r_fold : best.s_fold;
      const dist = isRandom ? best.r_dist : best.s_dist;
      const role = (state.viewFold === 0)
        ? ("Fold " + fold)
        : (fold === state.viewFold ? "TEST (Fold " + fold + ")" : "TRAIN (Fold " + fold + ")");
      const leakTxt = (dist <= 50.0)
        ? '<span style="color:#fca5a5;">25m Buffer Overlaps Train (' + dist.toFixed(1) + ' m)</span>'
        : '<span style="color:#6ee7b7;">Isolated from Train (' + dist.toFixed(1) + ' m)</span>';
      this._tip.innerHTML =
        "<b>" + best.id + "</b> | GVI: " + best.gvi.toFixed(1) + "%<br>" +
        "Split: <b>" + (isRandom ? "Random 5-Fold" : "Spatial GroupKFold (C" + best.cluster + ")") + "</b><br>" +
        "Role: <b>" + role + "</b><br>" +
        "Nearest Train cell: " + leakTxt;
      this._tip.style.display = "block";
      this._tip.style.left = (ptMouse.x + 14) + "px";
      this._tip.style.top = (ptMouse.y + 14) + "px";
    }
  });
  const layer = new CanvasLayer();
  layer.addTo(map);
  return layer;
}

const layerRandom = attachCanvasLayer(mapRandom, "random");
const layerSpatial = attachCanvasLayer(mapSpatial, "spatial");

function renderMetricsStrip(mode, vf) {
  const st = simStats[mode + "_" + vf];
  const isRandom = (mode === "random");
  return (
    '<div class="metric-card">' +
      '<div class="metric-label">Median Test&rarr;Train Dist</div>' +
      '<div class="metric-val ' + (isRandom ? 'bad' : 'good') + '">' + st.med_dist.toFixed(1) + ' m</div>' +
    '</div>' +
    '<div class="metric-card">' +
      '<div class="metric-label">25m Buffer Leakage (&le;50m)</div>' +
      '<div class="metric-val ' + (isRandom ? 'bad' : 'good') + '">' + st.ov50_pct.toFixed(1) + '%</div>' +
    '</div>' +
    '<div class="metric-card">' +
      '<div class="metric-label">Random Forest CV R&sup2;</div>' +
      '<div class="metric-val ' + (isRandom ? 'bad' : 'blue') + '">' + st.r2_rf.toFixed(3) + (isRandom ? ' (Leak!)' : '') + '</div>' +
    '</div>' +
    '<div class="metric-card">' +
      '<div class="metric-label">Ridge (25m) CV R&sup2;</div>' +
      '<div class="metric-val blue">' + st.r2_ridge.toFixed(3) + ' (RMSE ' + st.rmse_ridge.toFixed(1) + ')</div>' +
    '</div>'
  );
}

function updateAll() {
  const vf = state.viewFold;
  document.getElementById("metrics-random").innerHTML = renderMetricsStrip("random", vf);
  document.getElementById("metrics-spatial").innerHTML = renderMetricsStrip("spatial", vf);

  if (vf === 0) {
    document.getElementById("legend-content").innerHTML =
      '<b>All 5 Folds Color Key (n = 1,610 cells):</b> &nbsp;&nbsp;' +
      '<span class="swatch" style="background:#0072B2"></span>Fold 1 &nbsp;&nbsp;' +
      '<span class="swatch" style="background:#E69F00"></span>Fold 2 &nbsp;&nbsp;' +
      '<span class="swatch" style="background:#009E73"></span>Fold 3 &nbsp;&nbsp;' +
      '<span class="swatch" style="background:#CC79A7"></span>Fold 4 &nbsp;&nbsp;' +
      '<span class="swatch" style="background:#D55E00"></span>Fold 5 &nbsp;&nbsp;' +
      '<span style="color:#64748b;">(Tip: Switch "View Mode" above to Fold 1–5 to see the 25 m buffer overlap rings!)</span>';
  } else {
    document.getElementById("legend-content").innerHTML =
      '<b>Fold ' + vf + ' Train vs. Test Key:</b> &nbsp;&nbsp;' +
      '<span class="swatch" style="background:#3b82f6"></span><b>Training cell</b> (other 4 folds) &nbsp;&nbsp;' +
      '<span class="swatch" style="background:#dc2626"></span><b>Leaked Test cell</b> (25 m buffer overlaps Train, &le;50 m) &nbsp;&nbsp;' +
      '<span class="swatch" style="background:#059669"></span><b>Clean Test cell</b> (isolated from Train, &gt;50 m) &nbsp;&nbsp;' +
      '<span style="display:inline-block;width:14px;height:2.5px;background:#f59e0b;margin-right:4px;vertical-align:3px;"></span>Overlap link (&le;50 m)';
  }

  layerRandom.draw();
  layerSpatial.draw();
}

document.getElementById("sel-fold").addEventListener("change", function (e) {
  state.viewFold = Number(e.target.value);
  updateAll();
});
document.getElementById("chk-buf").addEventListener("change", function (e) {
  state.showBuffers = e.target.checked;
  updateAll();
});
document.getElementById("chk-link").addEventListener("change", function (e) {
  state.showLinks = e.target.checked;
  updateAll();
});
document.getElementById("chk-clust").addEventListener("change", function (e) {
  state.showClusters = e.target.checked;
  updateAll();
});
document.getElementById("rng-rad").addEventListener("input", function (e) {
  state.radius = Number(e.target.value);
  document.getElementById("lbl-rad").textContent = state.radius + " px";
  updateAll();
});

updateAll();
</script>
</body>
</html>
"""


def save_html(points: list[dict], clusters: list[dict], stats: dict) -> None:
    boundary_geojson = json.loads(campus_boundary().to_json())
    html = (
        HTML_TEMPLATE.replace("__POINTS_JSON__", json.dumps(points, separators=(",", ":")))
        .replace("__CLUSTERS_JSON__", json.dumps(clusters, separators=(",", ":")))
        .replace("__STATS_JSON__", json.dumps(stats, separators=(",", ":")))
        .replace("__BOUNDARY_JSON__", json.dumps(boundary_geojson, separators=(",", ":")))
        .replace("__TILES_URL__", json.dumps(TILES_URL))
    )
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Saved synchronized dual-map HTML: {OUT_HTML} ({len(points):,} cells)")


def save_figure(df: pd.DataFrame, clusters: list[dict], stats: dict) -> None:
    campus = campus_boundary()
    minx, miny, maxx, maxy = campus.total_bounds
    pad_x, pad_y = 0.0016, 0.0012
    west, south, east, north = minx - pad_x, miny - pad_y, maxx + pad_x, maxy + pad_y
    image, (tw, te, ts, tn) = fetch_basemap(west, south, east, north, 16)

    fig = plt.figure(figsize=(14.2, 6.2), dpi=160)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.0], wspace=0.16)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(image, extent=(tw, te, ts, tn), origin="upper", zorder=0)
    ax0.set_xlim(west, east)
    ax0.set_ylim(south, north)
    campus.plot(ax=ax0, facecolor="none", edgecolor="#6A0DAD", linewidth=1.3, zorder=2)
    for fold, color in FOLD_COLORS.items():
        part = df[df["r_fold"] == fold]
        ax0.scatter(part["lon"], part["lat"], s=7, c=color, linewidths=0, zorder=3, label=f"Fold {fold} (n={len(part)})")
    add_scale_bar(ax0, 500)
    ax0.set_title(
        "(a) Random 5-Fold Split\n"
        f"Median Train–Test dist = {stats['random_0']['med_dist']:.1f} m | "
        f"Buffer overlap = {stats['random_0']['ov50_pct']:.0f}%",
        fontsize=9.5,
        fontweight="bold",
    )
    ax0.set_axis_off()

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(image, extent=(tw, te, ts, tn), origin="upper", zorder=0)
    ax1.set_xlim(west, east)
    ax1.set_ylim(south, north)
    campus.plot(ax=ax1, facecolor="none", edgecolor="#6A0DAD", linewidth=1.3, zorder=2)
    for fold, color in FOLD_COLORS.items():
        part = df[df["s_fold"] == fold]
        ax1.scatter(part["lon"], part["lat"], s=7, c=color, linewidths=0, zorder=3, label=f"Fold {fold} (n={len(part)})")
    for cl in clusters:
        ax1.scatter(
            [cl["lon"]],
            [cl["lat"]],
            s=95,
            c="#0f172a",
            edgecolors=FOLD_COLORS[cl["fold"]],
            linewidths=1.4,
            zorder=5,
        )
        ax1.text(
            cl["lon"],
            cl["lat"],
            f"C{cl['cluster']}",
            color="white",
            fontsize=6.2,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=6,
        )
    add_scale_bar(ax1, 500)
    leg = ax1.legend(loc="lower left", frameon=True, fontsize=7.5, title="Test Fold (12 KMeans)", title_fontsize=7.5, markerscale=1.6)
    leg.set_zorder(6)
    ax1.set_title(
        "(b) Spatial GroupKFold (12 KMeans Clusters)\n"
        f"Median Train–Test dist = {stats['spatial_0']['med_dist']:.1f} m | "
        f"Buffer overlap = {stats['spatial_0']['ov50_pct']:.1f}%",
        fontsize=9.5,
        fontweight="bold",
    )
    ax1.set_axis_off()

    ax2 = fig.add_subplot(gs[0, 2])
    r_d = np.sort(df["r_dist"].to_numpy(float))
    s_d = np.sort(df["s_dist"].to_numpy(float))
    y_cdf = np.arange(1, len(df) + 1) / len(df) * 100.0

    ax2.axvspan(0, 50, color="#fee2e2", alpha=0.65, label="25 m buffer overlap zone (≤50 m)")
    ax2.axvline(25, color="#ef4444", lw=1.0, ls=":", label="Single 25 m buffer radius (25 m)")
    ax2.axvline(50, color="#b91c1c", lw=1.2, ls="--")

    ax2.plot(r_d, y_cdf, color="#dc2626", lw=2.2, label=f"Random 5-Fold (median {stats['random_0']['med_dist']:.1f} m)")
    ax2.plot(s_d, y_cdf, color="#0072B2", lw=2.2, label=f"Spatial GroupKFold (median {stats['spatial_0']['med_dist']:.1f} m)")

    ax2.set_xlim(0, 350)
    ax2.set_ylim(0, 102)
    ax2.set_xlabel("Distance from Test cell to nearest Training cell (m)", fontsize=9)
    ax2.set_ylabel("Cumulative % of Test cells", fontsize=9)
    ax2.set_title(
        "(c) Buffer Overlap & Leakage Comparison\n"
        "Why Random CV inflates Tree R² (0.60 vs 0.42)",
        fontsize=9.5,
        fontweight="bold",
    )
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower right", frameon=True, fontsize=7.8)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


def main() -> None:
    df = pd.read_csv(TRAIN_CSV).dropna().reset_index(drop=True)
    out, points, clusters, stats = compute_simulation_data(df)
    save_html(points, clusters, stats)
    save_figure(out, clusters, stats)


if __name__ == "__main__":
    main()
