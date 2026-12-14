#!/usr/bin/env python3
"""Replay paper tables and figures from locked CSVs.

Safe default: no GSV download, no SegFormer, no Earth Engine, no live OSM.

  python3 cache/reviewer_replay.py check      # compare CSVs to locked numbers
  python3 cache/reviewer_replay.py tables     # re-fit models on locked CSVs
  python3 cache/reviewer_replay.py figures    # CSV-only paper PNGs (no Mapbox)
  python3 cache/reviewer_replay.py maps       # Mapbox campus maps (uses tile cache)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("/Users/ttw/development/GVI")
FIG = ROOT / "paper" / "figures"
LOCK = json.loads((ROOT / "paper" / "locked_numbers.json").read_text())
S2_10 = [
    "NDVI_b25", "B2_b25", "B3_b25", "B4_b25", "B5_b25",
    "B6_b25", "B7_b25", "B8_b25", "B11_b25", "B12_b25",
]
FEAT_16 = S2_10 + [
    "NDBI_b25", "BSI_b25",
    "bldg_frac_25m", "imperv_frac_25m", "imperv_frac_50m", "log_dist_bldg",
]
LABEL = {
    "NDVI_b25": "NDVI",
    "B2_b25": "B2",
    "B3_b25": "B3",
    "B4_b25": "B4",
    "B5_b25": "B5",
    "B6_b25": "B6",
    "B7_b25": "B7",
    "B8_b25": "B8",
    "B11_b25": "B11",
    "B12_b25": "B12",
    "NDBI_b25": "NDBI",
    "BSI_b25": "BSI",
    "bldg_frac_25m": "bldg_frac_25m",
    "imperv_frac_25m": "imperv_frac_25m",
    "imperv_frac_50m": "imperv_frac_50m",
    "log_dist_bldg": "log_dist_bldg",
}


def _rf() -> RandomForestRegressor:
    p = LOCK["champion"]["rf"]
    return RandomForestRegressor(
        n_estimators=p["n_estimators"],
        max_depth=p["max_depth"],
        min_samples_leaf=p["min_samples_leaf"],
        max_features=p["max_features"],
        random_state=p["random_state"],
        n_jobs=1,
    )


def load_train() -> pd.DataFrame:
    tr = pd.read_csv(ROOT / "cmu_ml_training_month_matched.csv").dropna().reset_index(drop=True)
    osm_keep = ["grid_id", "bldg_frac_25m", "imperv_frac_25m", "imperv_frac_50m", "log_dist_bldg"]
    osm = pd.read_csv(ROOT / "cmu_ml_training_s2_osm.csv")[osm_keep]
    tr = tr.merge(osm, on="grid_id", how="left")
    eps = 1e-6
    tr["NDBI_b25"] = (tr["B11_b25"] - tr["B8_b25"]) / (tr["B11_b25"] + tr["B8_b25"] + eps)
    tr["BSI_b25"] = (
        (tr["B11_b25"] + tr["B4_b25"]) - (tr["B8_b25"] + tr["B2_b25"])
    ) / ((tr["B11_b25"] + tr["B4_b25"]) + (tr["B8_b25"] + tr["B2_b25"]) + eps)
    return tr


def cmd_check() -> int:
    va = pd.read_csv(ROOT / "validation_vs_model_s2_osm.csv")
    y = va["gvi_value"].to_numpy(float)
    p = va["predicted_gvi"].to_numpy(float)
    dist = va["nearest_gsv_dist_m"].to_numpy(float)
    near, gap = dist <= 50.0, dist > 50.0
    hh = pd.read_csv(ROOT / "cache" / "cmu_falchetta_headtohead.csv")
    hyb = hh[hh["Model"].str.contains("Hybrid")].iloc[0]
    fal = hh[hh["Model"].str.contains("month-matched")].iloc[0]

    rows = [
        ("counts.train", len(pd.read_csv(ROOT / "cmu_ml_training_month_matched.csv").dropna()), 1610),
        ("counts.field", len(va), 79),
        ("counts.near", int(near.sum()), 47),
        ("counts.gap", int(gap.sum()), 32),
        ("field.all.r2", r2_score(y, p), LOCK["field_from_saved_csv"]["all"]["r2"]),
        ("field.near.r2", r2_score(y[near], p[near]), LOCK["field_from_saved_csv"]["near"]["r2"]),
        ("field.gap.r2", r2_score(y[gap], p[gap]), LOCK["field_from_saved_csv"]["gap"]["r2"]),
        ("field.all.mape", mean_absolute_percentage_error(y, p) * 100, LOCK["field_from_saved_csv"]["all"]["mape"]),
        ("hybrid.spatial_r2", float(hyb["Spatial_CV_R2"]), LOCK["spatial_cv"]["M2C_Hybrid"]["r2"]),
        ("analogue.spatial_r2", float(fal["Spatial_CV_R2"]), LOCK["analogue_lightgbm_month_matched"]["spatial_r2"]),
        ("analogue.field_r2", float(fal["Field_All_R2"]), LOCK["analogue_lightgbm_month_matched"]["field_r2"]),
    ]
    ok = True
    print("Locked number check (CSV vs paper/locked_numbers.json)")
    for name, got, want in rows:
        delta = abs(got - want)
        flag = "OK" if delta < 5e-4 else "DRIFT"
        if flag != "OK":
            ok = False
        print(f"  {flag:5}  {name:24}  got={got:.6f}  lock={want:.6f}")
    print("Paper rounding: Spatial 0.487 | Field 0.633 / 0.546 / 0.696 | Analogue 0.330 / 0.578 / 0.662")
    return 0 if ok else 1


def cmd_tables() -> int:
    print("Re-fitting on locked CSVs (no GEE / GSV / OSM download)…")
    for script in ("cache/run_falchetta_headtohead.py", "cache/run_falchetta_ablation.py"):
        print(f"\n>>> {script}")
        subprocess.run([sys.executable, str(ROOT / script)], check=True)
    return cmd_check()


def cmd_figures() -> int:
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    FIG.mkdir(parents=True, exist_ok=True)
    tr = load_train()
    X = tr[FEAT_16].to_numpy(float)
    y = tr["gvi_value"].to_numpy(float)

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X, y)
    coef = pd.Series(ridge.named_steps["ridge"].coef_, index=FEAT_16)
    rf = _rf().fit(X, y)
    perm = permutation_importance(rf, X, y, n_repeats=10, random_state=42, n_jobs=1)
    imp = pd.Series(perm.importances_mean, index=FEAT_16)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.8), dpi=160)
    top_c = coef.reindex(coef.abs().sort_values().index)
    colors = ["#D55E00" if v < 0 else "#0072B2" for v in top_c]
    axes[0].barh([LABEL[i] for i in top_c.index], top_c.values, color=colors, height=0.72)
    axes[0].axvline(0, color="#444444", lw=0.8)
    axes[0].set_title("(a) M2 Ridge standardized coefficients", fontsize=10)
    axes[0].set_xlabel("Coefficient")

    top_i = imp.sort_values().tail(10)
    axes[1].barh([LABEL[i] for i in top_i.index], top_i.values, color="#0072B2", height=0.72)
    axes[1].set_title("(b) M2 RF permutation importance (top 10)", fontsize=10)
    axes[1].set_xlabel("Mean |ΔR²|")
    fig.tight_layout()
    out_imp = FIG / "fig_feature_importance.png"
    fig.savefig(out_imp, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_imp}")
    print("  Ridge NDVI={:.2f}  B12={:.2f}  imperv_25={:.2f}  log_dist={:.2f}".format(
        coef["NDVI_b25"], coef["B12_b25"], coef["imperv_frac_25m"], coef["log_dist_bldg"]
    ))

    campus = pd.read_csv(ROOT / "campus_gvi_predicted_s2_osm.csv")
    rgb = np.column_stack([campus["B4"], campus["B3"], campus["B2"]]).astype(float)
    lo, hi = np.nanpercentile(rgb, [2, 98], axis=0)
    rgb = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)

    def scatter_campus(ax, color, s=2.4, **kwargs):
        ax.scatter(campus["lon"], campus["lat"], c=color, s=s, linewidths=0, rasterized=True, **kwargs)
        ax.set_aspect("equal")
        ax.set_axis_off()

    fig, ax = plt.subplots(figsize=(5.6, 6.2), dpi=160)
    scatter_campus(ax, rgb)
    ax.set_title("(a) Sentinel-2 median composite", fontsize=10)
    fig.tight_layout(pad=0.2)
    p_s = FIG / "fig_gap_map_sentinel.png"
    fig.savefig(p_s, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {p_s}")

    vmin, vmax = np.percentile(campus["predicted_gvi"], [2, 98])
    fig, ax = plt.subplots(figsize=(5.6, 6.2), dpi=160)
    sc = ax.scatter(
        campus["lon"], campus["lat"], c=campus["predicted_gvi"],
        cmap="YlGn", vmin=vmin, vmax=vmax, s=2.4, linewidths=0, rasterized=True,
    )
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title("(b) Predicted GVI (campus-wide)", fontsize=10)
    fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02, label="Predicted GVI (%)")
    fig.tight_layout(pad=0.2)
    p_f = FIG / "fig_gap_map_full.png"
    fig.savefig(p_f, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {p_f}")

    z = campus[
        (campus["lon"].between(98.948, 98.956)) & (campus["lat"].between(18.794, 18.802))
    ]
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=160)
    sc = ax.scatter(
        z["lon"], z["lat"], c=z["predicted_gvi"],
        cmap="YlGn", vmin=vmin, vmax=vmax, s=8, linewidths=0, rasterized=True,
    )
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title("(c) Predicted GVI (zoomed pedestrian core)", fontsize=10)
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02, label="Predicted GVI (%)")
    fig.tight_layout(pad=0.2)
    p_z = FIG / "fig_gap_map_zoom.png"
    fig.savefig(p_z, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {p_z}")
    _ = (Normalize, ScalarMappable)
    return 0


def cmd_maps() -> int:
    """Mapbox basemap figures. Uses cache/map_tiles when present."""
    sys.path.insert(0, str(ROOT))
    from create_field_validation_map import load_field, save_png as save_field_png
    from create_spatial_cv_figure import add_scale_bar, campus_boundary, fetch_basemap
    from create_cmu_gvi_map import MAPBOX_TOKEN  # noqa: F401  (token used inside fetch_basemap)
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    FIG.mkdir(parents=True, exist_ok=True)
    campus = campus_boundary()
    minx, miny, maxx, maxy = campus.total_bounds
    west, south, east, north = minx - 0.0016, miny - 0.0012, maxx + 0.0016, maxy + 0.0012
    image, extent = fetch_basemap(west, south, east, north, 16)

    grid_path = ROOT / "cmu_master_grid_polygon_10m.csv"
    if not grid_path.exists():
        grid_path = ROOT / "cmu_gvi_reproducible_package" / "data" / "cmu_master_grid_polygon_10m.csv"
    grid = pd.read_csv(grid_path)
    step = max(1, len(grid) // 4000)
    fig, ax = plt.subplots(figsize=(7.0, 8.0), dpi=160)
    ax.imshow(image, extent=extent, origin="upper", zorder=0)
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    campus.plot(ax=ax, facecolor="none", edgecolor="#6A0DAD", linewidth=1.4, zorder=2)
    ax.scatter(grid["lon"].iloc[::step], grid["lat"].iloc[::step], s=1.6, c="#1d4ed8", linewidths=0, zorder=3, alpha=0.55)
    add_scale_bar(ax, 500)
    ax.set_axis_off()
    fig.tight_layout(pad=0.2)
    out = FIG / "fig_study_area.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")

    gsv = pd.read_csv(ROOT / "cmu_gvi_final_results.csv") if (ROOT / "cmu_gvi_final_results.csv").exists() else pd.read_csv(ROOT / "cmu_ml_training_month_matched.csv")
    gvi_col = "gvi_value" if "gvi_value" in gsv.columns else "GVI"
    cmap = LinearSegmentedColormap.from_list("gvi", ["#ffffcc", "#a1dab4", "#41b6c4", "#2c7fb8", "#253494"])
    fig, ax = plt.subplots(figsize=(7.0, 8.0), dpi=160)
    ax.imshow(image, extent=extent, origin="upper", zorder=0)
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    campus.plot(ax=ax, facecolor="none", edgecolor="#6A0DAD", linewidth=1.4, zorder=2)
    sc = ax.scatter(gsv["lon"], gsv["lat"], c=gsv[gvi_col], cmap=cmap, s=8, linewidths=0, zorder=3)
    add_scale_bar(ax, 500)
    fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02, label="GSV GVI (%)")
    ax.set_axis_off()
    fig.tight_layout(pad=0.2)
    out = FIG / "fig_gsv_gvi.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")

    print("Spatial CV map…")
    subprocess.run([sys.executable, str(ROOT / "create_spatial_cv_figure.py")], check=True)
    print("Field sites map…")
    save_field_png(load_field())
    src = FIG / "fig_field_validation.png"
    dst = FIG / "fig_field_sites.png"
    if src.exists():
        shutil.copy2(src, dst)
        print(f"Copied {src.name} → {dst.name}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "command",
        nargs="?",
        default="help",
        choices=["help", "check", "tables", "figures", "maps"],
    )
    args = p.parse_args()
    if args.command == "help":
        print(__doc__)
        print("Do NOT run: GEE extract, GSV download, SegFormer, create_s2_osm_outputs.py (live OSM).")
        print("Heavy (only if reviewer insists on the crop figure): python3 create_middle60_figure.py")
        return 0
    return {"check": cmd_check, "tables": cmd_tables, "figures": cmd_figures, "maps": cmd_maps}[args.command]()


if __name__ == "__main__":
    raise SystemExit(main())
