#!/usr/bin/env python3
"""Web map of the locked M2-C campus prediction (no Earth Engine, no refit).

Reads `predicted_gvi` from campus_gvi_predicted_s2_osm.csv and reuses the
folium layout of predict_campus_gvi_2022q4.py. OpenStreetMap tiles keep the
Mapbox token out of the published HTML.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import predict_campus_gvi_2022q4 as campus  # noqa: E402

OUT_HTML = ROOT / "data" / "predicted_gvi_map_m2c.html"


def main() -> None:
    df = pd.read_csv(ROOT / "campus_gvi_predicted_s2_osm.csv")
    assert len(df) == 20455 and df["predicted_gvi"].notna().all()
    campus.OUT_HTML = OUT_HTML
    campus.TILES_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
    campus.save_map(df)
    text = OUT_HTML.read_text()
    assert "pk.eyJ" not in text and "AIza" not in text
    text = text.replace("Mapbox | (C) OpenStreetMap contributors", "(C) OpenStreetMap contributors")
    OUT_HTML.write_text(text)
    print(f"cells={len(df)} mean_gvi={df['predicted_gvi'].mean():.2f}")


if __name__ == "__main__":
    main()
