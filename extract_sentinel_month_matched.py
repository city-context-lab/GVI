#!/usr/bin/env python3
"""Extract Sentinel-2 means matched to GSV capture month (±2 months)."""

from __future__ import annotations

import calendar
import time
from datetime import date
from pathlib import Path

import ee
import pandas as pd

ROOT = Path(__file__).resolve().parent
GVI_CSV = ROOT / "cmu_gvi_final_results.csv"
OUT_CSV = ROOT / "cmu_ml_training_month_matched.csv"

PROJECT = "shadow-494310"
BUFFERS_M = (15, 25)
BANDS = ["NDVI", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B11", "B12"]
CHUNK_SIZE = 200
SCALE = 10
CLOUD_PCT = 40  # wider than year-median; tropical wet season needs more images
WINDOW_MONTHS = 2
CAMPUS_POINT = (98.95, 18.80)


def init_ee() -> None:
    try:
        ee.Initialize(project=PROJECT)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=PROJECT)


def add_months(y: int, m: int, delta: int) -> tuple[int, int]:
    idx = y * 12 + (m - 1) + delta
    return idx // 12, idx % 12 + 1


def window_for_capture(capture_date: str) -> tuple[str, str]:
    """capture_date like 2022-12 → [month-2, month+2] inclusive."""
    y, m = map(int, str(capture_date).split("-")[:2])
    y0, m0 = add_months(y, m, -WINDOW_MONTHS)
    y1, m1 = add_months(y, m, WINDOW_MONTHS)
    start = date(y0, m0, 1)
    last = calendar.monthrange(y1, m1)[1]
    end = date(y1, m1, last)
    # ee filterDate end is exclusive → +1 day
    end_excl = date.fromordinal(end.toordinal() + 1)
    return start.isoformat(), end_excl.isoformat()


def period_median_s2(start: str, end: str) -> ee.Image:
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterDate(start, end)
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
    image: ee.Image, rows: list[dict], buffer_m: int
) -> list[dict]:
    out: list[dict] = []
    for batch_i, batch in enumerate(chunked(rows, CHUNK_SIZE), start=1):
        features = []
        for row in batch:
            geom = ee.Geometry.Point([row["lon"], row["lat"]]).buffer(buffer_m)
            features.append(
                ee.Feature(
                    geom,
                    {
                        "grid_id": row["grid_id"],
                        "gvi_value": float(row["gvi_value"]),
                        "year": int(row["year"]),
                        "capture_date": row["capture_date"],
                        "lat": float(row["lat"]),
                        "lon": float(row["lon"]),
                    },
                )
            )
        sampled = image.reduceRegions(
            collection=ee.FeatureCollection(features),
            reducer=ee.Reducer.mean(),
            scale=SCALE,
        ).getInfo()
        for f in sampled.get("features", []):
            props = f.get("properties", {})
            if all(props.get(b) is None for b in BANDS):
                continue
            out.append(props)
        print(f"    buffer {buffer_m}m chunk {batch_i}: +{len(sampled.get('features', []))}")
        time.sleep(0.15)
    return out


def main() -> None:
    init_ee()
    df = pd.read_csv(GVI_CSV)
    df["year"] = pd.to_datetime(df["capture_date"]).dt.year.astype(int)
    df["capture_date"] = df["capture_date"].astype(str)

    per_buffer: dict[int, list[dict]] = {b: [] for b in BUFFERS_M}

    for cap in sorted(df["capture_date"].unique()):
        start, end = window_for_capture(cap)
        sub = df[df["capture_date"] == cap]
        rows = sub[
            ["grid_id", "lat", "lon", "gvi_value", "year", "capture_date"]
        ].to_dict("records")
        print(f"\n{cap}: n={len(rows)}  window {start} → {end}")
        # count images
        n_img = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterDate(start, end)
            .filterBounds(ee.Geometry.Point(list(CAMPUS_POINT)))
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", CLOUD_PCT))
            .size()
            .getInfo()
        )
        print(f"  S2 scenes (cloud<{CLOUD_PCT}%): {n_img}")
        image = period_median_s2(start, end)
        for buffer_m in BUFFERS_M:
            per_buffer[buffer_m].extend(reduce_buffer_means(image, rows, buffer_m))

    keys = ["grid_id", "gvi_value", "year", "capture_date", "lat", "lon"]
    frames = []
    for buffer_m in BUFFERS_M:
        part = pd.DataFrame(per_buffer[buffer_m])
        if part.empty:
            raise RuntimeError(f"No samples for {buffer_m} m")
        rename = {b: f"{b}_b{buffer_m}" for b in BANDS}
        part = part.rename(columns=rename)
        frames.append(part[keys + list(rename.values())])
        print(f"buffer {buffer_m}m rows: {len(part)}")

    merged = frames[0]
    for part in frames[1:]:
        extra = [c for c in part.columns if c not in keys]
        merged = merged.merge(part[keys + extra], on=keys, how="outer")

    band_cols = [f"{b}_b{bm}" for bm in BUFFERS_M for b in BANDS]
    merged = merged[keys + band_cols].sort_values("grid_id").reset_index(drop=True)
    merged.to_csv(OUT_CSV, index=False)
    n_full = merged.dropna(subset=band_cols).shape[0]
    print(f"\nSaved {OUT_CSV}  rows={len(merged)} complete={n_full}")


if __name__ == "__main__":
    main()
