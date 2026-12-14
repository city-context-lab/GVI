#!/usr/bin/env python3
"""Ablation A (Sentinel-2 bands) and B (OSM/BuiltIdx blocks) vs Falchetta on CMU data."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("/Users/ttw/development/GVI")
OUT_CSV = ROOT / "cache" / "cmu_falchetta_ablation.csv"
OUT_FIG = ROOT / "cache" / "cmu_falchetta_ablation.png"

S2_10 = [
    "NDVI_b25", "B2_b25", "B3_b25", "B4_b25", "B5_b25",
    "B6_b25", "B7_b25", "B8_b25", "B11_b25", "B12_b25",
]
S2_5 = ["NDVI_b25", "B12_b25", "B11_b25", "B7_b25", "B5_b25"]
FAL_YR = ["yr_B2_b25", "yr_B3_b25", "yr_B4_b25", "yr_B8_b25"]
FAL_MM = ["B2_b25", "B3_b25", "B4_b25", "B8_b25"]
SWIR = ["B11_b25", "B12_b25"]
REDGE = ["B5_b25", "B6_b25", "B7_b25"]
BUILT = ["NDBI_b25", "BSI_b25"]
OSM4 = ["bldg_frac_25m", "imperv_frac_25m", "imperv_frac_50m", "log_dist_bldg"]
FAL_LC = FAL_YR + ["tree_frac", "bldg_frac_25m", "green_frac_50m", "imperv_frac_25m"]


class HybridRidgeRF:
    def __init__(self, ridge_alpha: float = 10.0, w_ridge: float = 0.65):
        self.w_ridge = w_ridge
        self.ridge = make_pipeline(StandardScaler(), Ridge(alpha=ridge_alpha))
        self.rf = RandomForestRegressor(
            n_estimators=400, max_depth=8, min_samples_leaf=5,
            max_features=0.5, random_state=42, n_jobs=-1,
        )

    def fit(self, X, y):
        self.ridge.fit(X, y)
        self.rf.fit(X, y)
        return self

    def predict(self, X):
        return self.w_ridge * np.clip(self.ridge.predict(X), 0, 100) + (
            1.0 - self.w_ridge
        ) * np.clip(self.rf.predict(X), 0, 100)


def add_built(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    eps = 1e-6
    out["NDBI_b25"] = (out["B11_b25"] - out["B8_b25"]) / (out["B11_b25"] + out["B8_b25"] + eps)
    out["BSI_b25"] = (
        (out["B11_b25"] + out["B4_b25"]) - (out["B8_b25"] + out["B2_b25"])
    ) / ((out["B11_b25"] + out["B4_b25"]) + (out["B8_b25"] + out["B2_b25"]) + eps)
    return out


def load_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = pd.read_csv(ROOT / "cmu_ml_training_month_matched.csv").dropna().reset_index(drop=True)
    osm = pd.read_csv(ROOT / "cmu_ml_training_s2_osm.csv")[
        ["grid_id", "bldg_frac_25m", "bldg_frac_50m", "imperv_frac_25m", "imperv_frac_50m",
         "green_frac_50m", "log_dist_bldg", "NDBI_b25", "BSI_b25"]
    ]
    yr = pd.read_csv(ROOT / "cmu_ml_training_data.csv")[
        ["grid_id", "B2_b25", "B3_b25", "B4_b25", "B8_b25"]
    ].rename(columns=lambda c: c if c == "grid_id" else f"yr_{c}")
    enr = pd.read_csv(ROOT / "cmu_ml_training_enriched.csv")[["grid_id", "tree_frac"]]
    tr = tr.merge(osm, on="grid_id", how="left").merge(yr, on="grid_id", how="left").merge(enr, on="grid_id", how="left")
    tr = add_built(tr)

    val_meta = pd.read_csv(ROOT / "validation_vs_model_month_matched.csv").dropna(
        subset=["lat", "lon", "gvi_value", "nearest_gsv_dist_m"]
    )
    val_s2 = pd.read_csv(ROOT / "validation_sentinel_month_matched.csv")
    val_osm = pd.read_csv(ROOT / "validation_vs_model_s2_osm.csv")[
        ["group_id", "bldg_frac_25m", "imperv_frac_25m", "imperv_frac_50m", "log_dist_bldg"]
    ]
    va_enr = pd.read_csv(ROOT / "validation_features_enriched.csv")[["group_id", "tree_frac"]]
    va = val_meta[["group_id", "lat", "lon", "gvi_value", "nearest_gsv_dist_m"]].merge(
        val_s2, on="group_id", how="inner"
    ).merge(val_osm, on="group_id", how="left").merge(va_enr, on="group_id", how="left")
    va = add_built(va)
    for b in ["B2", "B3", "B4", "B8"]:
        va[f"yr_{b}_b25"] = va[f"{b}_b25"]

    tr["spatial_cluster"] = KMeans(n_clusters=12, random_state=42, n_init=10).fit_predict(
        tr[["lat", "lon"]].to_numpy(float)
    )
    # val green_frac_50m: nearest training cell (OSM 50 m not stored on field table)
    xy_tr = np.column_stack([tr["lon"] * 111320.0 * np.cos(np.radians(18.80)), tr["lat"] * 110680.0])
    xy_va = np.column_stack([va["lon"] * 111320.0 * np.cos(np.radians(18.80)), va["lat"] * 110680.0])
    from scipy.spatial import cKDTree
    nn = cKDTree(xy_tr).query(xy_va, k=1)[1]
    va["green_frac_50m"] = tr["green_frac_50m"].to_numpy(float)[nn]
    med = float(tr["tree_frac"].median())
    tr["tree_frac"] = tr["tree_frac"].fillna(med)
    va["tree_frac"] = va["tree_frac"].fillna(med)
    return tr, va


def eval_cols(tr, va, cols, make) -> dict:
    Xt, Xv = tr[cols].to_numpy(float), va[cols].to_numpy(float)
    y_tr = tr["gvi_value"].to_numpy(float)
    y_va = va["gvi_value"].to_numpy(float)
    groups = tr["spatial_cluster"].to_numpy(int)
    dist = va["nearest_gsv_dist_m"].to_numpy(float)
    near, gap = dist <= 50.0, dist > 50.0
    s_r2, s_rmse = [], []
    for tr_i, te_i in GroupKFold(n_splits=5).split(Xt, y_tr, groups):
        p = np.clip(make().fit(Xt[tr_i], y_tr[tr_i]).predict(Xt[te_i]), 0, 100)
        s_r2.append(r2_score(y_tr[te_i], p))
        s_rmse.append(np.sqrt(mean_squared_error(y_tr[te_i], p)))
    p_va = np.clip(make().fit(Xt, y_tr).predict(Xv), 0, 100)
    return {
        "p": len(cols),
        "Spatial_CV_R2": float(np.mean(s_r2)),
        "Spatial_CV_RMSE": float(np.mean(s_rmse)),
        "Field_All_R2": float(r2_score(y_va, p_va)),
        "Field_All_RMSE": float(np.sqrt(mean_squared_error(y_va, p_va))),
        "Field_All_MAE": float(mean_absolute_error(y_va, p_va)),
        "Field_Near50m_R2": float(r2_score(y_va[near], p_va[near])),
        "Field_Gap50m_R2": float(r2_score(y_va[gap], p_va[gap])),
        "Field_Gap50m_RMSE": float(np.sqrt(mean_squared_error(y_va[gap], p_va[gap]))),
    }


def main() -> None:
    tr, va = load_tables()
    print(f"train n={len(tr):,}  val n={len(va):,}")

    ridge3 = lambda: make_pipeline(StandardScaler(), Ridge(alpha=3.0))
    ridge10 = lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    fal_mlp = lambda: make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=42),
    )

    experiments = [
        ("ref", "Falchetta MLP (4 S2 year-median + LC)", FAL_LC, fal_mlp),
        ("A", "Falchetta 4-band year-median (B2,B3,B4,B8)", FAL_YR, ridge3),
        ("A", "Falchetta 4-band, month-matched", FAL_MM, ridge3),
        ("A", "10-band minus SWIR (no B11,B12)", [c for c in S2_10 if c not in SWIR], ridge3),
        ("A", "10-band minus red-edge (no B5,B6,B7)", [c for c in S2_10 if c not in REDGE], ridge3),
        ("A", "Forward 5-band (NDVI,B12,B11,B7,B5)", S2_5, ridge3),
        ("A", "Stage 1: 10-band month-matched S2", S2_10, ridge3),
        ("B", "OSM 4 only (no satellite)", OSM4, ridge10),
        ("B", "S2 + BuiltIdx (NDBI,BSI)", S2_10 + BUILT, ridge10),
        ("B", "S2 + 4 OSM (no BuiltIdx)", S2_10 + OSM4, ridge10),
        ("B", "Full 16 Ridge (S2+BuiltIdx+OSM)", S2_10 + BUILT + OSM4, ridge10),
        ("B", "Full 16 minus buildings", S2_10 + BUILT + ["imperv_frac_25m", "imperv_frac_50m", "log_dist_bldg"], ridge10),
        ("B", "Full 16 minus impervious", S2_10 + BUILT + ["bldg_frac_25m", "log_dist_bldg"], ridge10),
        ("B", "Full 16 minus dist-to-building", S2_10 + BUILT + ["bldg_frac_25m", "imperv_frac_25m", "imperv_frac_50m"], ridge10),
        ("B", "Stage 2B: Hybrid 16 (S2+BuiltIdx+OSM)", S2_10 + BUILT + OSM4, HybridRidgeRF),
    ]

    rows = []
    for i, (grp, name, cols, make) in enumerate(experiments, 1):
        print(f"[{i:02d}/{len(experiments)}] {name}")
        row = eval_cols(tr, va, cols, make)
        rows.append({"Group": grp, "Ablation": name, **row})

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {OUT_CSV}")
    pd.set_option("display.max_colwidth", 52)
    pd.set_option("display.width", 140)
    print("\n=== A. Spectral bands ===")
    print(df[df["Group"].isin(["ref", "A"])].round(3).to_string(index=False))
    print("\n=== B. Feature blocks ===")
    print(df[df["Group"] == "B"].round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.8), dpi=140)
    for ax, groups, title in [
        (axes[0], ["ref", "A"], "(a) Spectral bands vs Falchetta"),
        (axes[1], ["B"], "(b) OSM / BuiltIdx blocks"),
    ]:
        sub = df[df["Group"].isin(groups)].copy()
        y = np.arange(len(sub))
        h = 0.36
        ax.barh(y + h / 2, sub["Spatial_CV_R2"], height=h, color="#0284c7",
                edgecolor="#0f172a", lw=0.5, label="Spatial CV R²")
        ax.barh(y - h / 2, sub["Field_Gap50m_R2"], height=h, color="#f59e0b",
                edgecolor="#0f172a", lw=0.5, label="Gap >50 m R²")
        ax.set_yticks(y)
        ax.set_yticklabels(sub["Ablation"].tolist(), fontsize=8)
        ax.set_xlim(0, 0.80)
        ax.grid(axis="x", alpha=0.25)
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    fig.savefig(OUT_FIG, bbox_inches="tight")
    print(f"Wrote {OUT_FIG}")


if __name__ == "__main__":
    main()
