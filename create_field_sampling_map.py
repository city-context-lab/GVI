#!/usr/bin/env python3
"""Propose field-photo sites: pedestrian paths in GSV gaps (Mapbox + Folium)."""

from __future__ import annotations

from pathlib import Path

import folium

from map_display import polish_map
import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
from folium.plugins import Fullscreen
from shapely.geometry import Point
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parent
PRED_CSV = ROOT / "campus_gvi_gsv_gap_prediction.csv"
VAL_CSV = ROOT / "validation_gap_metrics.csv"
OUT_CSV = ROOT / "field_sampling_candidates.csv"
HTML_PATH = ROOT / "cmu_field_sampling_map.html"

MAPBOX_TOKEN = (
    __import__("os").environ.get("MAPBOX_TOKEN")
    or ((ROOT / "mapbox_token.txt").read_text().strip() if (ROOT / "mapbox_token.txt").exists() else "")
)
TILES_URL = (
    "https://api.mapbox.com/styles/v1/mapbox/streets-v12/tiles/256/{z}/{x}/{y}@2x"
    f"?access_token={MAPBOX_TOKEN}"
)

UTM = "EPSG:32647"  # Chiang Mai ~ UTM 47N
PED_TAGS = {"highway": ["footway", "pedestrian", "path", "sidewalk", "living_street"]}
WATER_TAGS = {"natural": ["water"], "waterway": ["river", "stream", "canal"]}

# Selection rules
MAX_DIST_TO_PATH_M = 12.0
MIN_DIST_TO_GSV_M = 50.0
MIN_DIST_TO_VAL_M = 45.0
MIN_DIST_TO_WATER_M = 25.0
N_CANDIDATES = 50
MIN_PAIRWISE_M = 40.0
RANDOM_STATE = 42
GSV_LAYER_MAX = 1610


def haversine_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    R = 6371000.0
    la1, lo1 = np.radians(lat1), np.radians(lon1)
    la2, lo2 = np.radians(lat2), np.radians(lon2)
    dphi = la2 - la1
    dl = lo2 - lo1
    a = np.sin(dphi / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def nearest_dist_m(lat: np.ndarray, lon: np.ndarray, ref: pd.DataFrame) -> np.ndarray:
    rlat = ref["lat"].to_numpy(dtype=float)
    rlon = ref["lon"].to_numpy(dtype=float)
    out = np.empty(len(lat), dtype=float)
    for i, (la, lo) in enumerate(zip(lat, lon)):
        out[i] = float(haversine_m(la, lo, rlat, rlon).min())
    return out


def load_osm_layers(campus_poly):
    print("OSM pedestrian paths ဆွဲထုတ်နေပါသည်...")
    foot = ox.features_from_polygon(campus_poly, tags=PED_TAGS)
    foot = foot[foot.geometry.type.isin(["LineString", "MultiLineString"])].copy()
    print(f"  Pedestrian features: {len(foot)}")

    print("OSM water features ဆွဲထုတ်နေပါသည်...")
    try:
        water = ox.features_from_polygon(campus_poly, tags=WATER_TAGS)
        water = water[
            water.geometry.type.isin(["Polygon", "MultiPolygon", "LineString", "MultiLineString"])
        ].copy()
        print(f"  Water features: {len(water)}")
    except Exception as exc:  # noqa: BLE001
        print(f"  Water fetch skipped: {exc}")
        water = gpd.GeoDataFrame(geometry=[], crs=foot.crs)

    return foot, water


def points_near_paths(gap: pd.DataFrame, foot_utm: gpd.GeoDataFrame) -> pd.DataFrame:
    """Keep gap grids within MAX_DIST_TO_PATH_M of a pedestrian path."""
    geom = [Point(xy) for xy in zip(gap["lon"], gap["lat"])]
    gdf = gpd.GeoDataFrame(gap.copy(), geometry=geom, crs="EPSG:4326").to_crs(UTM)
    union = foot_utm.geometry.union_all()
    gdf["dist_to_path_m"] = gdf.geometry.distance(union)
    near = gdf[gdf["dist_to_path_m"] <= MAX_DIST_TO_PATH_M].copy()
    return near.to_crs("EPSG:4326").drop(columns="geometry")


def away_from_water(cand: pd.DataFrame, water_utm: gpd.GeoDataFrame) -> pd.DataFrame:
    if water_utm.empty:
        cand = cand.copy()
        cand["dist_to_water_m"] = np.nan
        return cand
    geom = [Point(xy) for xy in zip(cand["lon"], cand["lat"])]
    gdf = gpd.GeoDataFrame(cand.copy(), geometry=geom, crs="EPSG:4326").to_crs(UTM)
    union = water_utm.geometry.union_all()
    gdf["dist_to_water_m"] = gdf.geometry.distance(union)
    keep = gdf[gdf["dist_to_water_m"] >= MIN_DIST_TO_WATER_M].copy()
    return keep.to_crs("EPSG:4326").drop(columns="geometry")


def _min_dist_to_selected(la: float, lo: float, prev: pd.DataFrame) -> float:
    return float(
        haversine_m(la, lo, prev["lat"].to_numpy(), prev["lon"].to_numpy()).min()
    )


def diversify_sample(pool: pd.DataFrame, n: int) -> pd.DataFrame:
    """Spatial clusters × GVI terciles, then greedy min-distance prune."""
    work = pool.copy()
    work["gvi_bin"] = pd.qcut(
        work["predicted_gvi"], q=3, labels=["low", "mid", "high"], duplicates="drop"
    )
    if len(work) <= n:
        out = work.sort_values("predicted_gvi").reset_index(drop=True)
        out["spatial_cluster"] = 0
        out["sample_id"] = np.arange(1, len(out) + 1)
        return out

    n_clusters = min(12, max(3, len(work) // 8))
    work["spatial_cluster"] = KMeans(
        n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10
    ).fit_predict(work[["lat", "lon"]].to_numpy())

    rng = np.random.default_rng(RANDOM_STATE)
    groups = list(work.groupby(["spatial_cluster", "gvi_bin"], observed=True))
    order = np.arange(len(groups))
    rng.shuffle(order)
    group_lists: list[list] = []
    for _, g in groups:
        idx = g.index.to_numpy().copy()
        rng.shuffle(idx)
        group_lists.append(idx.tolist())
    ptr = [0] * len(groups)

    selected_idx: list = []
    while len(selected_idx) < n:
        progressed = False
        for gi in order:
            if len(selected_idx) >= n:
                break
            gl = group_lists[gi]
            while ptr[gi] < len(gl):
                cand_i = gl[ptr[gi]]
                ptr[gi] += 1
                la = float(work.loc[cand_i, "lat"])
                lo = float(work.loc[cand_i, "lon"])
                if not selected_idx or _min_dist_to_selected(
                    la, lo, work.loc[selected_idx]
                ) >= MIN_PAIRWISE_M:
                    selected_idx.append(cand_i)
                    progressed = True
                    break
        if progressed:
            continue
        # relax pairwise constraint: farthest-from-selected fill
        remain = work.drop(index=selected_idx)
        if remain.empty or not selected_idx:
            break
        while len(selected_idx) < n and not remain.empty:
            prev = work.loc[selected_idx]
            best_i, best_d = None, -1.0
            for i, row in remain.iterrows():
                d = _min_dist_to_selected(float(row.lat), float(row.lon), prev)
                if d > best_d:
                    best_d, best_i = d, i
            selected_idx.append(best_i)
            remain = remain.drop(index=best_i)
        break

    out = work.loc[selected_idx].copy()
    out = out.sort_values(["spatial_cluster", "predicted_gvi"]).reset_index(drop=True)
    out["sample_id"] = np.arange(1, len(out) + 1)
    return out

def build_map(
    campus_gdf,
    footways_gdf,
    gsv: pd.DataFrame,
    val: pd.DataFrame,
    candidates: pd.DataFrame,
) -> folium.Map:
    center = [
        float(candidates["lat"].mean()) if len(candidates) else float(gsv["lat"].mean()),
        float(candidates["lon"].mean()) if len(candidates) else float(gsv["lon"].mean()),
    ]
    m = folium.Map(
        location=center,
        zoom_start=15,
        tiles=TILES_URL,
        attr="Mapbox | (C) OpenStreetMap contributors",
        prefer_canvas=True,
    )
    Fullscreen().add_to(m)

    folium.GeoJson(
        campus_gdf,
        name="CMU Campus Boundary",
        style_function=lambda _x: {
            "color": "#6A0DAD",
            "weight": 3,
            "fillColor": "#E6E6FA",
            "fillOpacity": 0.08,
        },
    ).add_to(m)

    # Pedestrian paths — keep columns light for GeoJson
    foot_plot = footways_gdf[["geometry"]].copy()
    folium.GeoJson(
        foot_plot,
        name=f"Pedestrian paths ({len(foot_plot)})",
        style_function=lambda _x: {"color": "#00BFFF", "weight": 2, "opacity": 0.75},
    ).add_to(m)

    gsv_layer = folium.FeatureGroup(name=f"GSV covered ({len(gsv)})", show=True)
    gsv_plot = gsv if len(gsv) <= GSV_LAYER_MAX else gsv.sample(GSV_LAYER_MAX, random_state=42)
    for _, row in gsv_plot.iterrows():
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=2,
            color="#94a3b8",
            fill=True,
            fill_color="#94a3b8",
            fill_opacity=0.55,
            weight=0,
        ).add_to(gsv_layer)
    gsv_layer.add_to(m)

    if len(val):
        val_layer = folium.FeatureGroup(name=f"Already photographed ({len(val)})", show=True)
        for _, row in val.iterrows():
            dist = float(row.get("nearest_gsv_dist_m", np.nan))
            is_gap = np.isfinite(dist) and dist > MIN_DIST_TO_GSV_M
            edge = "#dc2626" if is_gap else "#2563eb"
            popup = (
                f"<b>Done — Group {int(row['group_id'])}</b><br>"
                f"Field GVI: {row.get('gvi_value', float('nan')):.1f}%<br>"
                f"Dist to GSV: {dist:.1f} m"
            )
            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=7,
                color=edge,
                fill=True,
                fill_color="#f8fafc",
                fill_opacity=0.95,
                weight=2.5,
                popup=folium.Popup(popup, max_width=240),
                tooltip=f"Done G{int(row['group_id'])}",
            ).add_to(val_layer)
        val_layer.add_to(m)

    cand_layer = folium.FeatureGroup(
        name=f"Suggested photo sites ({len(candidates)})", show=True
    )
    for _, row in candidates.iterrows():
        popup = (
            f"<b>Sample #{int(row['sample_id'])}</b><br>"
            f"{row['grid_id']}<br>"
            f"Predicted GVI: {row['predicted_gvi']:.1f}% ({row['gvi_bin']})<br>"
            f"Dist to path: {row['dist_to_path_m']:.1f} m<br>"
            f"Dist to GSV: {row['nearest_gsv_dist_m']:.1f} m<br>"
            f"Dist to prior val: {row['nearest_val_dist_m']:.1f} m<br>"
            f"Lat: {row['lat']:.6f}<br>"
            f"Lon: {row['lon']:.6f}"
        )
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=8,
            color="#b45309",
            fill=True,
            fill_color="#f59e0b",
            fill_opacity=0.95,
            weight=2,
            popup=folium.Popup(popup, max_width=280),
            tooltip=f"#{int(row['sample_id'])} pred {row['predicted_gvi']:.0f}%",
        ).add_to(cand_layer)
        folium.map.Marker(
            [row["lat"], row["lon"]],
            icon=folium.DivIcon(
                html=(
                    f'<div style="font-size:10px;font-weight:700;color:#7c2d12;'
                    f'text-shadow:0 0 2px #fff;">{int(row["sample_id"])}</div>'
                )
            ),
        ).add_to(cand_layer)
    cand_layer.add_to(m)

    note = """
    <div style="position:fixed;bottom:78px;left:12px;z-index:9999;background:white;
         padding:8px 10px;border:1px solid #ccc;font-size:12px;border-radius:4px;
         max-width:320px;">
      <b>Field sampling — GSV gap + pedestrian</b><br>
      <span style="color:#00BFFF">■</span> OSM pedestrian paths<br>
      <span style="color:#94a3b8">●</span> GSV covered<br>
      <span style="color:#2563eb">○</span> Already shot (near GSV) /
      <span style="color:#dc2626">○</span> already shot (gap)<br>
      <span style="color:#f59e0b">●</span> <b>Suggested new photo sites</b><br>
      Rules: ≤12 m of path, ≥50 m from GSV, ≥45 m from prior shots, ≥25 m from water
    </div>
    """
    m.get_root().html.add_child(folium.Element(note))
    folium.LayerControl(collapsed=False).add_to(m)
    return m


def main() -> None:
    if not PRED_CSV.exists():
        raise FileNotFoundError(f"Missing {PRED_CSV} — run predict_gsv_gaps.py first")

    df = pd.read_csv(PRED_CSV)
    gsv = df[df["gsv_covered"]].copy()
    gap = df[~df["gsv_covered"]].dropna(subset=["lat", "lon", "predicted_gvi"]).copy()
    print(f"GSV covered: {len(gsv)}  gap grids: {len(gap)}")

    val = pd.DataFrame()
    if VAL_CSV.exists():
        val = pd.read_csv(VAL_CSV).dropna(subset=["lat", "lon"])
        print(f"Prior validation points: {len(val)}")

    print("CMU Campus Boundary ရှာနေပါသည်...")
    campus_gdf = ox.geocode_to_gdf("Chiang Mai University, Thailand")
    campus_poly = campus_gdf.geometry.values[0]

    footways_gdf, water_gdf = load_osm_layers(campus_poly)
    foot_utm = footways_gdf.to_crs(UTM)
    water_utm = water_gdf.to_crs(UTM) if len(water_gdf) else water_gdf

    print("Gap grids ကို လူသွားလမ်းနား စစ်နေပါသည်...")
    near_path = points_near_paths(gap, foot_utm)
    print(f"  Near path (≤{MAX_DIST_TO_PATH_M} m): {len(near_path)}")

    near_path = away_from_water(near_path, water_utm)
    print(f"  After water buffer (≥{MIN_DIST_TO_WATER_M} m): {len(near_path)}")

    print("GSV / prior validation အကွာအဝေး တွက်နေပါသည်...")
    lat = near_path["lat"].to_numpy(dtype=float)
    lon = near_path["lon"].to_numpy(dtype=float)
    near_path["nearest_gsv_dist_m"] = nearest_dist_m(lat, lon, gsv)
    if len(val):
        near_path["nearest_val_dist_m"] = nearest_dist_m(lat, lon, val)
    else:
        near_path["nearest_val_dist_m"] = np.inf

    pool = near_path[
        (near_path["nearest_gsv_dist_m"] >= MIN_DIST_TO_GSV_M)
        & (near_path["nearest_val_dist_m"] >= MIN_DIST_TO_VAL_M)
    ].copy()
    print(
        f"  Pool after GSV≥{MIN_DIST_TO_GSV_M} m & val≥{MIN_DIST_TO_VAL_M} m: {len(pool)}"
    )

    if pool.empty:
        raise RuntimeError("No candidate sites passed filters. Relax thresholds.")

    candidates = diversify_sample(pool, N_CANDIDATES)
    cols = [
        "sample_id",
        "grid_id",
        "lat",
        "lon",
        "predicted_gvi",
        "gvi_bin",
        "dist_to_path_m",
        "nearest_gsv_dist_m",
        "nearest_val_dist_m",
        "dist_to_water_m",
        "spatial_cluster",
    ]
    candidates[cols].to_csv(OUT_CSV, index=False)
    print(f"Saved {OUT_CSV} ({len(candidates)} sites)")

    m = build_map(campus_gdf, footways_gdf, gsv, val, candidates)
    polish_map(m)
    m.save(str(HTML_PATH))
    print(f"Saved {HTML_PATH} ({HTML_PATH.stat().st_size / 1e6:.1f} MB)")
    print(
        "GVI bins:",
        candidates["gvi_bin"].value_counts().to_dict(),
        "| mean dist GSV:",
        f"{candidates['nearest_gsv_dist_m'].mean():.1f} m",
    )


if __name__ == "__main__":
    main()
