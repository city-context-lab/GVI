#!/usr/bin/env python3
"""Extract OpenStreetMap morphological features for CMU and evaluate GVI prediction gains."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import cKDTree
from shapely.geometry import Point, LineString, Polygon
from shapely.ops import unary_union
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_month_matched_ml as cmp

ROOT = cmp.ROOT
OSM_JSON = ROOT / "cache" / "cmu_osm_all.json"
OUT_CSV = ROOT / "cache" / "osm_feature_search.csv"
UTM = "EPSG:32647"

LAT_M = 110680.0
LON_M = 111320.0 * np.cos(np.radians(18.80))


def build_osm_unions() -> dict[str, object]:
    data = json.loads(OSM_JSON.read_text())
    elems = data["elements"]
    nodes = {
        e["id"]: (e["lon"], e["lat"])
        for e in elems
        if e["type"] == "node" and "lon" in e
    }
    ways = {}
    for e in elems:
        if e["type"] == "way":
            coords = [nodes[nid] for nid in e.get("nodes", []) if nid in nodes]
            if len(coords) >= 2:
                ways[e["id"]] = (coords, e.get("tags", {}))

    bldg_polys, green_polys, water_geoms, parking_polys, pitch_polys = [], [], [], [], []
    major_roads, service_roads, ped_paths = [], [], []

    for e in elems:
        if e["type"] == "way" and e["id"] in ways:
            coords, tags = ways[e["id"]]
            is_closed = len(coords) >= 4 and coords[0] == coords[-1]
            if "building" in tags and is_closed:
                p = Polygon(coords)
                if p.is_valid and p.area > 0:
                    bldg_polys.append(p)
            if (
                tags.get("landuse") in {"grass", "forest", "meadow", "farmland", "orchard"}
                or tags.get("natural") in {"wood", "scrub", "grassland", "forest"}
                or tags.get("leisure") in {"park", "garden", "nature_reserve"}
            ):
                if is_closed:
                    p = Polygon(coords)
                    if p.is_valid:
                        green_polys.append(p)
            if tags.get("natural") == "water" and is_closed:
                p = Polygon(coords)
                if p.is_valid:
                    water_geoms.append(p)
            elif "waterway" in tags:
                water_geoms.append(LineString(coords))
            if (
                tags.get("amenity")
                in {"parking", "parking_space", "motorcycle_parking", "bicycle_parking"}
                and is_closed
            ):
                p = Polygon(coords)
                if p.is_valid:
                    parking_polys.append(p)
            if (
                tags.get("leisure")
                in {"pitch", "stadium", "track", "swimming_pool", "sports_centre"}
                and is_closed
            ):
                p = Polygon(coords)
                if p.is_valid:
                    pitch_polys.append(p)
            hw = tags.get("highway")
            if hw in {"primary", "secondary", "tertiary", "unclassified", "residential", "busway"}:
                major_roads.append(LineString(coords))
            elif hw in {"service"}:
                service_roads.append(LineString(coords))
            elif hw in {"footway", "path", "pedestrian", "steps", "cycleway", "sidewalk", "living_street"}:
                ped_paths.append(LineString(coords))

    def to_utm_union(geoms):
        return gpd.GeoSeries(geoms, crs="EPSG:4326").to_crs(UTM).union_all()

    u_bldg = to_utm_union(bldg_polys)
    u_green = to_utm_union(green_polys)
    u_water = to_utm_union(water_geoms)
    u_park = to_utm_union(parking_polys)
    u_pitch = to_utm_union(pitch_polys)
    u_major = to_utm_union(major_roads)
    u_serv = to_utm_union(service_roads)
    u_ped = to_utm_union(ped_paths)
    u_imperv = unary_union([u_bldg, u_major.buffer(5.0), u_serv.buffer(3.0), u_park, u_pitch])

    return {
        "bldg": u_bldg,
        "green": u_green,
        "water": u_water,
        "park": u_park,
        "pitch": u_pitch,
        "major_rd": u_major,
        "serv_rd": u_serv,
        "ped": u_ped,
        "imperv": u_imperv,
    }


def extract_osm_features(df: pd.DataFrame, unions: dict[str, object]) -> pd.DataFrame:
    pts = gpd.GeoSeries(
        [Point(xy) for xy in zip(df["lon"], df["lat"])], crs="EPSG:4326"
    ).to_crs(UTM)
    out = pd.DataFrame(index=df.index)

    for name in ["bldg", "green", "water", "park", "major_rd", "serv_rd", "ped"]:
        d = pts.distance(unions[name]).to_numpy(float)
        out[f"dist_{name}_m"] = np.minimum(d, 300.0)
        out[f"log_dist_{name}"] = np.log1p(np.minimum(d, 300.0))

    for r in [25.0, 50.0, 100.0]:
        bufs = pts.buffer(r)
        area = np.pi * (r ** 2)
        out[f"bldg_frac_{int(r)}m"] = bufs.intersection(unions["bldg"]).area.to_numpy(float) / area
        out[f"imperv_frac_{int(r)}m"] = bufs.intersection(unions["imperv"]).area.to_numpy(float) / area
        out[f"green_frac_{int(r)}m"] = bufs.intersection(unions["green"]).area.to_numpy(float) / area
        out[f"park_frac_{int(r)}m"] = bufs.intersection(unions["park"]).area.to_numpy(float) / area
        out[f"major_rd_len_{int(r)}m"] = bufs.intersection(unions["major_rd"]).length.to_numpy(float) / (2 * r)
        out[f"serv_rd_len_{int(r)}m"] = bufs.intersection(unions["serv_rd"]).length.to_numpy(float) / (2 * r)
        out[f"ped_len_{int(r)}m"] = bufs.intersection(unions["ped"]).length.to_numpy(float) / (2 * r)
    return out


def main() -> None:
    unions = build_osm_unions()
    train_df = pd.read_csv(cmp.MONTH_CSV).dropna().reset_index(drop=True)
    campus_df = pd.read_csv(ROOT / "campus_gvi_predicted_202210_202303.csv")
    val_df = pd.read_csv(ROOT / "validation_vs_model_month_matched.csv")
    val_s2 = pd.read_csv(ROOT / "validation_sentinel_month_matched.csv")
    va_base = val_df.merge(val_s2, on="group_id", how="inner")

    xy_campus = np.column_stack(
        [campus_df["lon"].to_numpy(float) * LON_M, campus_df["lat"].to_numpy(float) * LAT_M]
    )
    tree_campus = cKDTree(xy_campus)
    campus_df["NDBI"] = (campus_df["B11"] - campus_df["B8"]) / (
        campus_df["B11"] + campus_df["B8"] + 1e-6
    )
    campus_df["built_proxy"] = (
        (campus_df["NDVI"] < 0.35) | (campus_df["NDBI"] > -0.05)
    ).astype(float)
    static_mat = campus_df[["built_proxy", "NDVI"]].to_numpy(float)

    def enrich_all(d: pd.DataFrame) -> pd.DataFrame:
        osm_d = extract_osm_features(d, unions)
        d = pd.concat([d.copy(), osm_d], axis=1)
        B2, B4, B8, B11 = d["B2_b25"], d["B4_b25"], d["B8_b25"], d["B11_b25"]
        eps = 1e-6
        d["NDBI_b25"] = (B11 - B8) / (B11 + B8 + eps)
        d["BSI_b25"] = ((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2) + eps)

        xy = np.column_stack(
            [d["lon"].to_numpy(float) * LON_M, d["lat"].to_numpy(float) * LAT_M]
        )
        for radius in [35.0, 50.0]:
            neighbors = tree_campus.query_ball_point(xy, r=radius)
            d[f"s2_built_mean_{int(radius)}m"] = [
                static_mat[idx, 0].mean() if len(idx) else 0.0 for idx in neighbors
            ]
        return d

    tr = enrich_all(train_df)
    va = enrich_all(va_base)

    groups = cmp.spatial_groups(tr)
    y_tr = tr["gvi_value"].to_numpy(float)
    y_va = va["gvi_value"].to_numpy(float)
    mask_far = va["nearest_gsv_dist_m"].to_numpy(float) > 50.0
    mask_near = ~mask_far

    base25 = [f"{b}_b25" for b in cmp.BANDS]
    osm_compact = ["bldg_frac_25m", "imperv_frac_25m", "imperv_frac_50m", "log_dist_bldg"]
    osm_core = [
        "bldg_frac_25m",
        "bldg_frac_50m",
        "imperv_frac_25m",
        "imperv_frac_50m",
        "log_dist_bldg",
        "green_frac_50m",
        "major_rd_len_100m",
    ]

    fsets = {
        "1_baseline_25m_s2": base25,
        "2_osm_only_7feats": osm_core,
        "3_25m_s2_plus_4_osm": base25 + osm_compact,
        "4_25m_s2_plus_7_osm": base25 + osm_core,
        "5_25m_s2_plus_builtidx_plus_4_osm": base25 + ["BSI_b25", "NDBI_b25"] + osm_compact,
        "6_25m_s2_plus_s2context_plus_7_osm": base25
        + ["s2_built_mean_35m", "s2_built_mean_50m"]
        + osm_core,
    }

    gkf = GroupKFold(n_splits=5)
    rows = []

    for fname, cols in fsets.items():
        X_tr = tr[cols].to_numpy(float)
        X_va = va[cols].to_numpy(float)
        folds = list(gkf.split(X_tr, y_tr, groups))

        oof_r3 = np.zeros_like(y_tr)
        oof_r10 = np.zeros_like(y_tr)
        oof_rf = np.zeros_like(y_tr)

        for tr_i, te_i in folds:
            oof_r3[te_i] = np.clip(
                make_pipeline(StandardScaler(), Ridge(alpha=3.0))
                .fit(X_tr[tr_i], y_tr[tr_i])
                .predict(X_tr[te_i]),
                0,
                100,
            )
            oof_r10[te_i] = np.clip(
                make_pipeline(StandardScaler(), Ridge(alpha=10.0))
                .fit(X_tr[tr_i], y_tr[tr_i])
                .predict(X_tr[te_i]),
                0,
                100,
            )
            oof_rf[te_i] = np.clip(
                RandomForestRegressor(
                    n_estimators=400,
                    max_depth=8,
                    min_samples_leaf=5,
                    max_features=0.5,
                    random_state=42,
                    n_jobs=1,
                )
                .fit(X_tr[tr_i], y_tr[tr_i])
                .predict(X_tr[te_i]),
                0,
                100,
            )

        val_r3 = np.clip(
            make_pipeline(StandardScaler(), Ridge(alpha=3.0)).fit(X_tr, y_tr).predict(X_va),
            0,
            100,
        )
        val_r10 = np.clip(
            make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X_tr, y_tr).predict(X_va),
            0,
            100,
        )
        val_rf = np.clip(
            RandomForestRegressor(
                n_estimators=400,
                max_depth=8,
                min_samples_leaf=5,
                max_features=0.5,
                random_state=42,
                n_jobs=1,
            )
            .fit(X_tr, y_tr)
            .predict(X_va),
            0,
            100,
        )

        for mname, oof_p, val_p in [
            ("Ridge(a=3)", oof_r3, val_r3),
            ("Ridge(a=10)", oof_r10, val_r10),
            ("RandomForest", oof_rf, val_rf),
            ("Ridge(a=10)+RF (0.65/0.35)", 0.65 * oof_r10 + 0.35 * oof_rf, 0.65 * val_r10 + 0.35 * val_rf),
        ]:
            fold_r2s = [r2_score(y_tr[te_i], oof_p[te_i]) for _, te_i in folds]
            fold_rmses = [np.sqrt(mean_squared_error(y_tr[te_i], oof_p[te_i])) for _, te_i in folds]
            rows.append(
                {
                    "feature_set": fname,
                    "n_features": len(cols),
                    "model": mname,
                    "cv_r2_mean": float(np.mean(fold_r2s)),
                    "cv_r2_std": float(np.std(fold_r2s)),
                    "cv_rmse_mean": float(np.mean(fold_rmses)),
                    "val_all_r2": float(r2_score(y_va, val_p)),
                    "val_all_rmse": float(np.sqrt(mean_squared_error(y_va, val_p))),
                    "val_near50m_r2": float(r2_score(y_va[mask_near], val_p[mask_near])),
                    "val_far50m_r2": float(r2_score(y_va[mask_far], val_p[mask_far])),
                }
            )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CSV, index=False)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
