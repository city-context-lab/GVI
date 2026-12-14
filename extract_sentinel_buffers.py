#!/usr/bin/env python3
"""Extract Sentinel-2 band means in 15 m and 25 m buffers around GVI points (GEE)."""

from __future__ import annotations

import time
from pathlib import Path

import ee
import pandas as pd

ROOT = Path(__file__).resolve().parent
GVI_CSV = ROOT / "cmu_gvi_final_results.csv"
OUT_CSV = ROOT / "cmu_ml_training_data.csv"

PROJECT = "shadow-494310"
BUFFERS_M = (15, 25)
BANDS = ["NDVI", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B11", "B12"]
CHUNK_SIZE = 200
SCALE = 10
CLOUD_PCT = 20
CAMPUS_POINT = (98.95, 18.80)


def init_ee() -> None:
    try:
        ee.Initialize(project=PROJECT)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=PROJECT)


def year_median_s2(year: int) -> ee.Image:
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterDate(f"{year}-01-01", f"{year}-12-31")
        .filterBounds(ee.Geometry.Point(list(CAMPUS_POINT)))
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", CLOUD_PCT))
        .median()
    )
    ndvi = s2.normalizedDifference(["B8", "B4"]).rename("NDVI")
    return s2.addBands(ndvi).select(BANDS)


def chunked(rows: list[dict], size: int):
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def reduce_buffer_means(
    image: ee.Image,
    rows: list[dict],
    buffer_m: int,
) -> list[dict]:
    """Return list of property dicts with band means for one buffer size."""
    out: list[dict] = []
    for batch_i, batch in enumerate(chunked(rows, CHUNK_SIZE), start=1):
        features = []
        for row in batch:
            geom = ee.Geometry.Point([row["lon"], row["lat"]]).buffer(buffer_m)
            feat = ee.Feature(
                geom,
                {
                    "grid_id": row["grid_id"],
                    "gvi_value": float(row["gvi_value"]),
                    "year": int(row["year"]),
                    "lat": float(row["lat"]),
                    "lon": float(row["lon"]),
                },
            )
            features.append(feat)
        fc = ee.FeatureCollection(features)
        sampled = image.reduceRegions(
            collection=fc,
            reducer=ee.Reducer.mean(),
            scale=SCALE,
        )
        info = sampled.getInfo()
        for f in info.get("features", []):
            props = f.get("properties", {})
            # skip if all bands missing (fully masked)
            if all(props.get(b) is None for b in BANDS):
                continue
            out.append(props)
        print(
            f"    buffer {buffer_m} m  chunk {batch_i}  "
            f"+{len(info.get('features', []))} features"
        )
        time.sleep(0.2)  # be gentle with getInfo
    return out


def main() -> None:
    if not GVI_CSV.exists():
        raise FileNotFoundError(GVI_CSV)

    init_ee()
    print(f"GEE project={PROJECT}")

    df = pd.read_csv(GVI_CSV)
    df["year"] = pd.to_datetime(df["capture_date"]).dt.year.astype(int)
    required = {"grid_id", "lat", "lon", "gvi_value", "year"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    per_buffer: dict[int, list[dict]] = {b: [] for b in BUFFERS_M}

    for year in sorted(df["year"].unique()):
        year_df = df[df["year"] == year]
        rows = year_df[["grid_id", "lat", "lon", "gvi_value", "year"]].to_dict(
            "records"
        )
        print(f"Year {year}: {len(rows)} points — building S2 median…")
        image = year_median_s2(int(year))
        for buffer_m in BUFFERS_M:
            print(f"  Sampling {buffer_m} m mean…")
            per_buffer[buffer_m].extend(reduce_buffer_means(image, rows, buffer_m))

    frames = []
    for buffer_m in BUFFERS_M:
        part = pd.DataFrame(per_buffer[buffer_m])
        if part.empty:
            raise RuntimeError(f"No samples returned for {buffer_m} m buffer")
        rename = {b: f"{b}_b{buffer_m}" for b in BANDS}
        part = part.rename(columns=rename)
        keep = ["grid_id", "gvi_value", "year", "lat", "lon"] + list(rename.values())
        part = part[keep]
        frames.append(part)
        print(f"buffer {buffer_m} m rows: {len(part)}")

    keys = ["grid_id", "gvi_value", "year", "lat", "lon"]
    merged = frames[0]
    for part in frames[1:]:
        extra = [c for c in part.columns if c not in keys]
        merged = merged.merge(part[keys + extra], on=keys, how="outer")

    # stable column order
    meta = ["grid_id", "gvi_value", "year", "lat", "lon"]
    band_cols = []
    for buffer_m in BUFFERS_M:
        band_cols.extend([f"{b}_b{buffer_m}" for b in BANDS])
    merged = merged[meta + band_cols].sort_values("grid_id").reset_index(drop=True)
    merged.to_csv(OUT_CSV, index=False)

    n_full = merged.dropna(subset=band_cols).shape[0]
    print(f"\nSaved {OUT_CSV}")
    print(f"rows={len(merged)}  complete_both_buffers={n_full}")
    print(merged.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
