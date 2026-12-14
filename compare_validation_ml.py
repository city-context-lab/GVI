#!/usr/bin/env python3
"""Compare field SegFormer GVI vs ML (Sentinel) predictions at validation sites."""

from __future__ import annotations

import time
from pathlib import Path

import ee
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
VAL_GVI = ROOT / "validation_gvi.csv"
TRAIN_CSV = ROOT / "cmu_ml_training_data.csv"
GSV_CSV = ROOT / "cmu_gvi_final_results.csv"
OUT_CSV = ROOT / "validation_vs_model.csv"
OUT_SENTINEL = ROOT / "validation_sentinel_features.csv"

PROJECT = "shadow-494310"
BANDS = ["NDVI", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B11", "B12"]
BUFFER_M = 25
SCALE = 10
CLOUD_PCT = 20
# Field photos: Sep 2026 — use 2026 YTD median composite
S2_START, S2_END = "2026-01-01", "2026-10-01"
CAMPUS_POINT = (98.95, 18.80)


def init_ee() -> None:
    try:
        ee.Initialize(project=PROJECT)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=PROJECT)


def s2_median() -> ee.Image:
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterDate(S2_START, S2_END)
        .filterBounds(ee.Geometry.Point(list(CAMPUS_POINT)))
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", CLOUD_PCT))
        .median()
    )
    ndvi = s2.normalizedDifference(["B8", "B4"]).rename("NDVI")
    return s2.addBands(ndvi).select(BANDS)


def extract_buffer_features(df: pd.DataFrame, buffer_m: int = BUFFER_M) -> pd.DataFrame:
    image = s2_median()
    rows = df.dropna(subset=["lat", "lon"]).to_dict("records")
    out: list[dict] = []
    chunk = 50
    for i in range(0, len(rows), chunk):
        batch = rows[i : i + chunk]
        feats = []
        for row in batch:
            geom = ee.Geometry.Point([row["lon"], row["lat"]]).buffer(buffer_m)
            feats.append(
                ee.Feature(
                    geom,
                    {
                        "group_id": int(row["group_id"]),
                        "lat": float(row["lat"]),
                        "lon": float(row["lon"]),
                    },
                )
            )
        sampled = image.reduceRegions(
            collection=ee.FeatureCollection(feats),
            reducer=ee.Reducer.mean(),
            scale=SCALE,
        ).getInfo()
        for f in sampled.get("features", []):
            props = f.get("properties", {})
            if all(props.get(b) is None for b in BANDS):
                continue
            out.append(props)
        print(f"  Sentinel chunk {i // chunk + 1}: +{len(sampled.get('features', []))}")
        time.sleep(0.2)
    return pd.DataFrame(out)


def nearest_gsv_gvi(val: pd.DataFrame, gsv: pd.DataFrame) -> pd.Series:
    """Haversine nearest GSV SegFormer GVI for each validation point."""
    R = 6371000.0
    vlat = np.radians(val["lat"].to_numpy())
    vlon = np.radians(val["lon"].to_numpy())
    glat = np.radians(gsv["lat"].to_numpy())
    glon = np.radians(gsv["lon"].to_numpy())
    gvi = gsv["gvi_value"].to_numpy()
    nearest_gvi = []
    nearest_m = []
    for la, lo in zip(vlat, vlon):
        dphi = glat - la
        dl = glon - lo
        a = np.sin(dphi / 2) ** 2 + np.cos(la) * np.cos(glat) * np.sin(dl / 2) ** 2
        d = 2 * R * np.arcsin(np.sqrt(a))
        j = int(np.argmin(d))
        nearest_gvi.append(float(gvi[j]))
        nearest_m.append(float(d[j]))
    return pd.Series(nearest_gvi, index=val.index), pd.Series(nearest_m, index=val.index)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "n": int(len(y_true)),
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "bias": float(np.mean(y_pred - y_true)),
        "pearson_r": float(np.corrcoef(y_true, y_pred)[0, 1]),
    }


def main() -> None:
    init_ee()
    val = pd.read_csv(VAL_GVI).dropna(subset=["lat", "lon", "gvi_value"]).copy()
    train = pd.read_csv(TRAIN_CSV)
    feat_cols = [f"{b}_b{BUFFER_M}" for b in BANDS]
    missing = [c for c in feat_cols if c not in train.columns]
    if missing:
        raise ValueError(f"Training CSV missing {missing}")

    print(f"Extracting Sentinel-2 ({S2_START}→{S2_END}) {BUFFER_M} m mean…")
    sent = extract_buffer_features(val, BUFFER_M)
    rename = {b: f"{b}_b{BUFFER_M}" for b in BANDS}
    sent = sent.rename(columns=rename)
    sent.to_csv(OUT_SENTINEL, index=False)
    print(f"Saved {OUT_SENTINEL} ({len(sent)} rows)")

    df = val.merge(
        sent[["group_id"] + list(rename.values())],
        on="group_id",
        how="inner",
    )
    if df.empty:
        raise RuntimeError("No overlapping validation points with Sentinel features")

    # Train Ridge on GSV training set (best spectral model from earlier CV)
    x_train = train[feat_cols].to_numpy(dtype=float)
    y_train = train["gvi_value"].to_numpy(dtype=float)
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(x_train, y_train)

    x_val = df[feat_cols].to_numpy(dtype=float)
    df["predicted_gvi"] = model.predict(x_val)
    df["residual"] = df["predicted_gvi"] - df["gvi_value"]

    # Nearest GSV SegFormer GVI (same vision model, different view)
    if GSV_CSV.exists():
        gsv = pd.read_csv(GSV_CSV)
        nn_gvi, nn_m = nearest_gsv_gvi(df, gsv)
        df["nearest_gsv_gvi"] = nn_gvi
        df["nearest_gsv_dist_m"] = nn_m

    out_cols = [
        "group_id",
        "lat",
        "lon",
        "gvi_value",
        "predicted_gvi",
        "residual",
        "gvi_std",
        "img_count",
        "capture_time_start",
    ]
    if "nearest_gsv_gvi" in df.columns:
        out_cols += ["nearest_gsv_gvi", "nearest_gsv_dist_m"]
    df[out_cols].to_csv(OUT_CSV, index=False)

    y = df["gvi_value"].to_numpy()
    pred = df["predicted_gvi"].to_numpy()
    m_ml = metrics(y, pred)

    print("\n=== Field SegFormer GVI vs ML (Ridge + Sentinel 25 m) ===")
    for k, v in m_ml.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    if "nearest_gsv_gvi" in df.columns:
        # only points with a reasonably nearby GSV
        near = df[df["nearest_gsv_dist_m"] <= 50]
        if len(near) >= 5:
            m_nn = metrics(
                near["gvi_value"].to_numpy(),
                near["nearest_gsv_gvi"].to_numpy(),
            )
            print(
                f"\n=== Field SegFormer vs nearest GSV SegFormer (≤50 m, n={len(near)}) ==="
            )
            for k, v in m_nn.items():
                print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
        print(
            f"\nNearest GSV distance: median={df['nearest_gsv_dist_m'].median():.1f} m, "
            f"max={df['nearest_gsv_dist_m'].max():.1f} m"
        )

    print(f"\nSaved {OUT_CSV}")
    print(df[["group_id", "gvi_value", "predicted_gvi", "residual"]].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
