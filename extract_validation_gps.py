#!/usr/bin/env python3
"""OCR GPS overlays from validation TimePhoto images → CSV."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from rapidocr_onnxruntime import RapidOCR

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "validation"
OUT_CSV = ROOT / "validation_gps.csv"
OUT_GROUPS = ROOT / "validation_gps_groups.csv"

VALID_EXT = {".jpg", ".jpeg", ".png"}
GPS_RE = re.compile(
    r"(1[89]\.\d+)\s*[Nn]?\s*(9[89]\.\d+)\s*[Ee]?",
    re.IGNORECASE,
)
TIME_RE = re.compile(r"(\d{8}_\d{6})")


def load_bgr(path: Path) -> np.ndarray:
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def crop_overlay(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return img[int(h * 7 / 8) : h, w // 2 : w]


def preprocess(crop: np.ndarray) -> list[np.ndarray]:
    """Return candidate images for OCR (color + thresholded)."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    outs = [crop]
    for thr in (180, 200, 220):
        _, binary = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY_INV)
        binary = cv2.resize(binary, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        outs.append(cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR))
    return outs


def ocr_text(engine: RapidOCR, img: np.ndarray) -> str:
    result, _ = engine(img)
    if not result:
        return ""
    return " ".join(line[1] for line in result)


def extract_gps(engine: RapidOCR, path: Path) -> tuple[float | None, float | None, str]:
    img = load_bgr(path)
    crop = crop_overlay(img)
    best_text = ""
    for cand in preprocess(crop):
        text = ocr_text(engine, cand)
        if len(text) > len(best_text):
            best_text = text
        # normalize common OCR glue: N98 → N 98
        norm = text.replace(",", " ")
        norm = re.sub(r"([Nn])(?=9)", r"\1 ", norm)
        m = GPS_RE.search(norm)
        if m:
            return float(m.group(1)), float(m.group(2)), text
    return None, None, best_text


def parse_time(name: str) -> datetime:
    m = TIME_RE.search(name)
    if not m:
        return datetime.max
    return datetime.strptime(m.group(1), "%Y%m%d_%H%M%S")


def main() -> None:
    files = sorted(
        [p for p in FOLDER.iterdir() if p.suffix.lower() in VALID_EXT],
        key=lambda p: parse_time(p.name),
    )
    if not files:
        raise FileNotFoundError(f"No images in {FOLDER}")

    engine = RapidOCR()
    rows: list[dict] = []
    ok = 0
    print(f"OCR on {len(files)} images in {FOLDER} …")

    for i, path in enumerate(files, start=1):
        lat, lon, text = extract_gps(engine, path)
        success = lat is not None and lon is not None
        if success:
            ok += 1
            lat = round(lat, 7)
            lon = round(lon, 7)
        group_id = (i - 1) // 4 + 1
        rows.append(
            {
                "group_id": group_id,
                "image_index": i,
                "filename": path.name,
                "capture_time": parse_time(path.name).strftime("%Y-%m-%d %H:%M:%S")
                if parse_time(path.name) != datetime.max
                else "",
                "lat": lat,
                "lon": lon,
                "ocr_ok": success,
                "ocr_text": text[:300],
            }
        )
        mark = "OK" if success else "FAIL"
        print(f"[{i:3d}/{len(files)}] {mark}  {path.name}" + (f"  {lat},{lon}" if success else ""))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    # one row per 4-image group (mean lat/lon of successful OCR)
    grows = []
    for gid, g in df.groupby("group_id"):
        good = g[g["ocr_ok"]]
        grows.append(
            {
                "group_id": int(gid),
                "n_images": len(g),
                "n_gps_ok": int(good["ocr_ok"].sum()),
                "lat": round(float(good["lat"].mean()), 7) if len(good) else None,
                "lon": round(float(good["lon"].mean()), 7) if len(good) else None,
                "capture_time_start": g["capture_time"].iloc[0],
                "capture_time_end": g["capture_time"].iloc[-1],
                "filenames": ";".join(g["filename"].tolist()),
            }
        )
    gdf = pd.DataFrame(grows)
    gdf.to_csv(OUT_GROUPS, index=False)

    print("\n=== Summary ===")
    print(f"images: {len(df)}  GPS OK: {ok} ({100 * ok / len(df):.1f}%)  FAIL: {len(df) - ok}")
    print(f"groups: {len(gdf)}  with GPS: {(gdf['n_gps_ok'] > 0).sum()}")
    print(f"Saved {OUT_CSV}")
    print(f"Saved {OUT_GROUPS}")


if __name__ == "__main__":
    main()
