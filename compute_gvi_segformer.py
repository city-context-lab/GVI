#!/usr/bin/env python3
"""Compute per-grid GVI from GSV images using SegFormer (Cityscapes)."""

from __future__ import annotations

import datetime
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

ROOT = Path(__file__).resolve().parent
SAVE_DIR = ROOT / "images"
VERIFIED_CSV = ROOT / "cmu_verified_gsv_list_v2.csv"
OUTPUT_CSV = ROOT / "cmu_gvi_final_results.csv"

# Cityscapes trainIds: 8=vegetation (trees/bushes), 9=terrain (grass)
VEGETATION_IDS = {8, 9}

# B5 as requested; full 1024 on GPU, lighter 512 on CPU
MODEL_ID = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
GPU_INFER_SIZE = {"height": 1024, "width": 1024}
CPU_INFER_SIZE = {"height": 512, "width": 512}


def main() -> None:
    print("=" * 45)
    print(f"Start: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    start_time = time.time()
    print("=" * 45)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    infer_size = GPU_INFER_SIZE if device.type == "cuda" else CPU_INFER_SIZE
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM free: {torch.cuda.mem_get_info()[0] / 1e9:.1f} GB")
    else:
        torch.set_num_threads(max(1, os.cpu_count() or 4))
        print(f"CPU threads: {torch.get_num_threads()}")
    print(f"Infer size: {infer_size}")

    processor = SegformerImageProcessor.from_pretrained(MODEL_ID)
    processor.size = infer_size
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID).to(device)
    model.eval()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    df_verified = pd.read_csv(VERIFIED_CSV).set_index("grid_id", drop=False)
    unique_grids = df_verified["grid_id"].unique()
    print(f"Grids to process: {len(unique_grids)}")
    print(f"Image folder: {SAVE_DIR}")

    gvi_results: list[dict] = []
    headings = [0, 90, 180, 270]

    for grid_id in tqdm(unique_grids, desc="GVI"):
        valid_paths = []
        for heading in headings:
            img_path = SAVE_DIR / f"{grid_id}_h{heading}.jpg"
            if img_path.exists():
                valid_paths.append(img_path)

        if not valid_paths:
            continue

        try:
            cropped_imgs = []
            for path in valid_paths:
                img = Image.open(path).convert("RGB")
                width, height = img.size
                top, bottom = int(height * 0.2), int(height * 0.8)
                cropped_imgs.append(img.crop((0, top, width, bottom)))

            inputs = processor(images=cropped_imgs, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)
                labels = (
                    torch.nn.functional.interpolate(
                        outputs.logits,
                        size=cropped_imgs[0].size[::-1],
                        mode="bilinear",
                        align_corners=False,
                    )
                    .argmax(dim=1)
                    .cpu()
                    .numpy()
                )

            green_mask = np.isin(labels, list(VEGETATION_IDS))
            total_green_pix = int(np.sum(green_mask))
            total_pix = int(labels.size)
            gvi_value = (total_green_pix / total_pix) * 100.0

            info = df_verified.loc[grid_id]
            if isinstance(info, pd.DataFrame):
                info = info.iloc[0]

            gvi_results.append(
                {
                    "grid_id": grid_id,
                    "lat": float(info["actual_lat"]),
                    "lon": float(info["actual_lon"]),
                    "gvi_value": round(gvi_value, 4),
                    "capture_date": info["capture_date"],
                    "img_count": len(valid_paths),
                }
            )
        except Exception as exc:  # noqa: BLE001
            print(f"\nSkip {grid_id}: {exc}")
            continue

    df_final = pd.DataFrame(gvi_results)
    df_final.to_csv(OUTPUT_CSV, index=False)

    total_seconds = time.time() - start_time
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    print("\n" + "=" * 45)
    print("GVI calculation finished")
    print(f"End: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Elapsed: {int(hours)}h {int(minutes)}m {int(seconds)}s")
    print(f"Output: {OUTPUT_CSV}")
    print(f"Rows: {len(df_final)}")
    if len(df_final):
        print(f"Mean GVI: {df_final['gvi_value'].mean():.2f}%")
    print("=" * 45)


if __name__ == "__main__":
    main()
