#!/usr/bin/env python3
"""Average SegFormer GVI over 4 validation photos per location group."""

from __future__ import annotations

import datetime
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from tqdm import tqdm
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

ROOT = Path(__file__).resolve().parent
IMG_DIR = ROOT / "validation"
GROUPS_CSV = ROOT / "validation_gps_groups.csv"
OUT_CSV = ROOT / "validation_gvi.csv"
OUT_DETAIL = ROOT / "validation_gvi_per_image.csv"

VEGETATION_IDS = {8, 9}
MODEL_ID = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
GPU_INFER_SIZE = {"height": 1024, "width": 1024}
CPU_INFER_SIZE = {"height": 512, "width": 512}


def load_cropped(path: Path) -> Image.Image:
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    width, height = img.size
    top, bottom = int(height * 0.2), int(height * 0.8)
    return img.crop((0, top, width, bottom))


def gvi_from_masks(labels: np.ndarray) -> float:
    green = np.isin(labels, list(VEGETATION_IDS))
    return float(np.sum(green) / labels.size * 100.0)


def main() -> None:
    print("=" * 45)
    print(f"Start: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    start = time.time()

    if not GROUPS_CSV.exists():
        raise FileNotFoundError(f"Missing {GROUPS_CSV} — run extract_validation_gps.py first")

    groups = pd.read_csv(GROUPS_CSV)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    infer_size = GPU_INFER_SIZE if device.type == "cuda" else CPU_INFER_SIZE
    print(f"Device: {device}  infer={infer_size}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        torch.set_num_threads(max(1, os.cpu_count() or 4))

    processor = SegformerImageProcessor.from_pretrained(MODEL_ID)
    processor.size = infer_size
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID).to(device)
    model.eval()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    detail_rows: list[dict] = []
    group_rows: list[dict] = []

    for _, grow in tqdm(groups.iterrows(), total=len(groups), desc="Validation GVI"):
        names = [n for n in str(grow["filenames"]).split(";") if n]
        paths = [IMG_DIR / n for n in names if (IMG_DIR / n).exists()]
        if not paths:
            continue

        try:
            cropped = [load_cropped(p) for p in paths]
            inputs = processor(images=cropped, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
                labels = (
                    torch.nn.functional.interpolate(
                        outputs.logits,
                        size=cropped[0].size[::-1],
                        mode="bilinear",
                        align_corners=False,
                    )
                    .argmax(dim=1)
                    .cpu()
                    .numpy()
                )

            per_img = []
            for i, path in enumerate(paths):
                gvi_i = round(gvi_from_masks(labels[i]), 4)
                per_img.append(gvi_i)
                detail_rows.append(
                    {
                        "group_id": int(grow["group_id"]),
                        "filename": path.name,
                        "gvi_value": gvi_i,
                        "lat": grow["lat"],
                        "lon": grow["lon"],
                    }
                )

            # pooled GVI (same as GSV script) + simple mean
            pooled = round(gvi_from_masks(labels), 4)
            mean_gvi = round(float(np.mean(per_img)), 4)

            group_rows.append(
                {
                    "group_id": int(grow["group_id"]),
                    "lat": grow["lat"],
                    "lon": grow["lon"],
                    "gvi_value": mean_gvi,
                    "gvi_pooled": pooled,
                    "gvi_std": round(float(np.std(per_img)), 4),
                    "img_count": len(paths),
                    "n_gps_ok": int(grow["n_gps_ok"]),
                    "capture_time_start": grow["capture_time_start"],
                    "capture_time_end": grow["capture_time_end"],
                    "filenames": grow["filenames"],
                }
            )
        except Exception as exc:  # noqa: BLE001
            print(f"\nSkip group {grow['group_id']}: {exc}")
            continue

    df_g = pd.DataFrame(group_rows)
    df_d = pd.DataFrame(detail_rows)
    df_g.to_csv(OUT_CSV, index=False)
    df_d.to_csv(OUT_DETAIL, index=False)

    elapsed = time.time() - start
    print("\n" + "=" * 45)
    print(f"Groups: {len(df_g)}  images: {len(df_d)}")
    if len(df_g):
        print(f"Mean GVI (avg of 4): {df_g['gvi_value'].mean():.2f}%")
        print(f"GVI range: {df_g['gvi_value'].min():.1f} – {df_g['gvi_value'].max():.1f}")
    print(f"Saved {OUT_CSV}")
    print(f"Saved {OUT_DETAIL}")
    print(f"Elapsed: {elapsed / 60:.1f} min")
    print("=" * 45)


if __name__ == "__main__":
    main()
