"""Exploratory Data Analysis (EDA) report generator for prepared plant disease datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import ARTIFACTS_DIR, PROCESSED_DIR, REPORTS_DIR, ensure_directories


def generate_eda(manifest_csv: Path, artifacts_dir: Path, sample_grid_count: int = 12) -> dict:
    """Compute real dataset statistics, imbalance ratio, pixel stats, and visual charts."""
    df = pd.read_csv(manifest_csv)
    if df.empty:
        raise ValueError("Manifest is empty.")

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Class distribution plot
    counts = df["label"].value_counts().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(11, max(7, len(counts) * 0.28)))
    colors = ["#10B981" if "healthy" in lbl.lower() else "#052E16" for lbl in counts.index]
    counts.plot(kind="barh", color=colors, ax=ax)
    ax.set_title("FloraGuard AI — Class Distribution (Deduplicated Unique Images)")
    ax.set_xlabel("Number of Images")
    ax.set_ylabel("Class Label")
    plt.tight_layout()
    fig.savefig(artifacts_dir / "eda_class_distribution.png", dpi=140)
    plt.close(fig)

    # 2. Sample images grid + pixel/resolution stats
    sample_rows = df.sample(n=min(sample_grid_count, len(df)), random_state=42)
    cols = 4
    rows = int(np.ceil(len(sample_rows) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax in axes_flat:
        ax.axis("off")

    rgb_means = []
    rgb_stds = []
    widths, heights = [], []

    for ax, (_, row) in zip(axes_flat, sample_rows.iterrows()):
        try:
            with Image.open(row["filepath"]) as im:
                rgb = im.convert("RGB")
                widths.append(rgb.size[0])
                heights.append(rgb.size[1])
                arr = np.asarray(rgb, dtype=np.float32) / 255.0
                rgb_means.append(arr.mean(axis=(0, 1)))
                rgb_stds.append(arr.std(axis=(0, 1)))
                ax.imshow(rgb.resize((224, 224)))
                ax.set_title(str(row["label"]).replace("___", "\n")[:34], fontsize=8)
        except Exception:
            ax.set_title("Unreadable", fontsize=8)

    plt.suptitle("FloraGuard AI — Sample Prepared Leaf Images", fontsize=13)
    plt.tight_layout()
    fig.savefig(artifacts_dir / "eda_sample_grid.png", dpi=130)
    plt.close(fig)

    # 3. Pixel distribution across a deterministic sample (up to 300 images)
    stat_sample = df.sample(n=min(300, len(df)), random_state=42)
    r_vals, g_vals, b_vals = [], [], []
    all_w, all_h = [], []
    for fp in stat_sample["filepath"].tolist():
        try:
            with Image.open(fp) as im:
                all_w.append(im.size[0])
                all_h.append(im.size[1])
                arr = np.asarray(im.convert("RGB").resize((64, 64)), dtype=np.uint8)
                r_vals.append(arr[:, :, 0].mean())
                g_vals.append(arr[:, :, 1].mean())
                b_vals.append(arr[:, :, 2].mean())
        except Exception:
            continue

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(r_vals, bins=25, alpha=0.55, color="#EF4444", label="Red mean")
    ax.hist(g_vals, bins=25, alpha=0.55, color="#16A34A", label="Green mean")
    ax.hist(b_vals, bins=25, alpha=0.55, color="#3B82F6", label="Blue mean")
    ax.set_title("FloraGuard AI — RGB Channel Mean Intensity Distribution (n=sample)")
    ax.set_xlabel("Pixel Intensity [0..255]")
    ax.set_ylabel("Image Count")
    ax.legend()
    plt.tight_layout()
    fig.savefig(artifacts_dir / "eda_pixel_distribution.png", dpi=140)
    plt.close(fig)

    max_count = int(counts.max())
    min_count = int(counts.min())
    imbalance_ratio = round(float(max_count / max(1, min_count)), 2)

    eda_summary = {
        "total_images": int(len(df)),
        "num_classes": int(df["label"].nunique()),
        "num_crops": int(df["crop"].nunique()) if "crop" in df.columns else None,
        "healthy_images": int(df["is_healthy"].sum()) if "is_healthy" in df.columns else None,
        "diseased_images": int((~df["is_healthy"]).sum()) if "is_healthy" in df.columns else None,
        "max_class_count": max_count,
        "max_class_label": str(counts.index[-1]),
        "min_class_count": min_count,
        "min_class_label": str(counts.index[0]),
        "imbalance_ratio": imbalance_ratio,
        "sample_mean_width": round(float(np.mean(all_w)), 1) if all_w else None,
        "sample_mean_height": round(float(np.mean(all_h)), 1) if all_h else None,
        "channel_means_0_255": {
            "R": round(float(np.mean(r_vals)), 2) if r_vals else None,
            "G": round(float(np.mean(g_vals)), 2) if g_vals else None,
            "B": round(float(np.mean(b_vals)), 2) if b_vals else None,
        },
        "splits": df["split"].value_counts().to_dict() if "split" in df.columns else {},
    }
    (artifacts_dir / "eda_summary.json").write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")
    (REPORTS_DIR / "eda_summary.json").write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")
    return eda_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EDA report and visualizations.")
    parser.add_argument("--manifest", type=str, default=str(PROCESSED_DIR / "dataset_manifest.csv"))
    args = parser.parse_args()

    ensure_directories()
    summary = generate_eda(Path(args.manifest), ARTIFACTS_DIR)
    print(f"[eda] {json.dumps(summary, indent=2)}")


if __name__ == "__main__":
    main()
