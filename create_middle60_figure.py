#!/usr/bin/env python3
"""Original phone photo beside the middle-60% crop and its SegFormer GVI."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "paper" / "figures" / "fig_middle60_crop.png"
MODEL_ID = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
VEGETATION_IDS = {8, 9}

EXAMPLES = [
    (ROOT / "validation" / "TimePhoto_20260903_175952.jpg", "Trees and pavement"),
    (ROOT / "validation" / "TimePhoto_20260903_155024.jpg", "Trees, building, and road"),
]


def open_rgb(path: Path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def middle60(img: Image.Image) -> Image.Image:
    width, height = img.size
    top, bottom = int(height * 0.2), int(height * 0.8)
    return img.crop((0, top, width, bottom))


def on_canvas(full: Image.Image, content: np.ndarray) -> np.ndarray:
    canvas = np.full(np.asarray(full).shape, 255, dtype=np.uint8)
    height = canvas.shape[0]
    top, bottom = int(height * 0.2), int(height * 0.8)
    canvas[top:bottom] = content
    return canvas


def segment(model, processor, image: Image.Image, device) -> np.ndarray:
    processor.size = {"height": 1024, "width": 1024}
    inputs = processor(images=[image], return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
    labels = (
        torch.nn.functional.interpolate(
            logits,
            size=image.size[::-1],
            mode="bilinear",
            align_corners=False,
        )
        .argmax(dim=1)[0]
        .cpu()
        .numpy()
    )
    return labels


def overlay(image: Image.Image, labels: np.ndarray) -> tuple[np.ndarray, float]:
    rgb = np.asarray(image).copy()
    green = np.isin(labels, list(VEGETATION_IDS))
    rgb[green] = (rgb[green] * 0.35 + np.array([46, 160, 67]) * 0.65).astype(np.uint8)
    gvi = 100.0 * float(green.mean())
    return rgb, gvi


def shade_discarded(image: Image.Image) -> np.ndarray:
    rgb = np.asarray(image).copy()
    height = rgb.shape[0]
    top, bottom = int(height * 0.2), int(height * 0.8)
    dim = rgb.copy()
    dim[:top] = (dim[:top] * 0.35).astype(np.uint8)
    dim[bottom:] = (dim[bottom:] * 0.35).astype(np.uint8)
    return dim, top, bottom


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 4))
    print(f"Device: {device}  infer=1024")
    processor = SegformerImageProcessor.from_pretrained(MODEL_ID)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID).to(device)
    model.eval()

    fig, axes = plt.subplots(2, 3, figsize=(9.2, 10.4), dpi=140)
    for row, (path, title) in enumerate(EXAMPLES):
        full = open_rgb(path)
        crop = middle60(full)
        labels = segment(model, processor, crop, device)
        masked, gvi = overlay(crop, labels)
        shaded, top, bottom = shade_discarded(full)
        panels = [
            (shaded, f"{title}\nOriginal"),
            (on_canvas(full, np.asarray(crop)), "Middle 60%"),
            (on_canvas(full, masked), f"Middle 60% GVI\n{gvi:.1f}%"),
        ]
        for ax, (image, label) in zip(axes[row], panels):
            ax.imshow(image)
            ax.axhline(top, color="#222222", lw=0.6)
            ax.axhline(bottom, color="#222222", lw=0.6)
            ax.set_title(label, fontsize=10)
            ax.set_axis_off()
        print(f"{path.name}  GVI {gvi:.2f}%")

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
