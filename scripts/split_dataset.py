"""Group-aware stratified 70/15/15 train/val/test splitter preventing data leakage."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import ARTIFACTS_DIR, DEFAULT_SEED, PROCESSED_DIR, ensure_directories


def split_grouped_stratified(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Split DataFrame so duplicate/group_id clusters NEVER cross train/val/test boundaries."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    if "group_id" not in df.columns:
        df = df.copy()
        df["group_id"] = [f"img_{i}" for i in range(len(df))]

    # Map each group to its primary class (if a group has cross-class conflict, assign dominant label)
    group_meta = (
        df.groupby("group_id")["label"]
        .agg(lambda s: s.value_counts().index[0])
        .reset_index()
        .rename(columns={"label": "primary_label"})
    )

    rng = np.random.default_rng(seed)
    group_to_split: Dict[str, str] = {}

    for label, grp in group_meta.groupby("primary_label"):
        gids = grp["group_id"].to_numpy().copy()
        rng.shuffle(gids)
        n = len(gids)
        if n == 1:
            group_to_split[gids[0]] = "train"
            continue
        if n == 2:
            group_to_split[gids[0]] = "train"
            group_to_split[gids[1]] = "test"
            continue

        n_test = max(1, int(round(n * test_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        n_train = max(1, n - n_val - n_test)
        # Fix rounding overflow
        while n_train + n_val + n_test > n:
            if n_train >= n_val and n_train >= n_test:
                n_train -= 1
            elif n_val >= n_test:
                n_val -= 1
            else:
                n_test -= 1

        for gid in gids[:n_train]:
            group_to_split[gid] = "train"
        for gid in gids[n_train : n_train + n_val]:
            group_to_split[gid] = "val"
        for gid in gids[n_train + n_val :]:
            group_to_split[gid] = "test"

    out = df.copy()
    out["split"] = out["group_id"].map(group_to_split)

    # Verify zero group leakage across splits
    split_groups = out.groupby("group_id")["split"].nunique()
    leaked = int((split_groups > 1).sum())
    if leaked > 0:
        raise RuntimeError(f"Leakage detected: {leaked} group_ids span multiple splits!")

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Create leakage-free stratified 70/15/15 splits.")
    parser.add_argument("--manifest", type=str, default=str(PROCESSED_DIR / "dataset_manifest.csv"))
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    ensure_directories()
    df = pd.read_csv(args.manifest)
    split_df = split_grouped_stratified(df, args.train_ratio, args.val_ratio, args.test_ratio, args.seed)
    split_df.to_csv(args.manifest, index=False)

    summary = {
        "total_images": int(len(split_df)),
        "ratios": {"train": args.train_ratio, "val": args.val_ratio, "test": args.test_ratio},
        "seed": args.seed,
        "counts": split_df["split"].value_counts().to_dict(),
        "unique_groups_per_split": split_df.groupby("split")["group_id"].nunique().to_dict(),
        "group_leakage_count": 0,
    }
    (ARTIFACTS_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[split] {json.dumps(summary)}")


if __name__ == "__main__":
    main()
