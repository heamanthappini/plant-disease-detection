"""IID and Dirichlet non-IID dataset partitioning for simulated agricultural FL clients.

IMPORTANT:
    Partitioning operates ONLY on the training split so that validation and final
    held-out test splits remain strictly isolated from all federated clients.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


def partition_iid(
    train_df: pd.DataFrame,
    num_clients: int = 4,
    seed: int = 42,
) -> Dict[int, pd.DataFrame]:
    """Stratified IID split of training samples across K simulated clients."""
    rng = np.random.default_rng(seed)
    client_indices: Dict[int, List[int]] = {i: [] for i in range(num_clients)}

    for _, group in train_df.groupby("class_index"):
        idxs = group.index.to_numpy().copy()
        rng.shuffle(idxs)
        splits = np.array_split(idxs, num_clients)
        for cid, chunk in enumerate(splits):
            client_indices[cid].extend(chunk.tolist())

    partitions: Dict[int, pd.DataFrame] = {}
    for cid in range(num_clients):
        part = train_df.loc[client_indices[cid]].sample(frac=1.0, random_state=seed + cid)
        partitions[cid] = part.reset_index(drop=True)
    return partitions


def partition_dirichlet_non_iid(
    train_df: pd.DataFrame,
    num_clients: int = 4,
    alpha: float = 0.5,
    min_samples_per_client: int = 10,
    seed: int = 42,
) -> Dict[int, pd.DataFrame]:
    """Dirichlet label-skew non-IID split across K clients (lower alpha = stronger skew)."""
    if alpha <= 0:
        raise ValueError("Dirichlet concentration alpha must be > 0.")
    rng = np.random.default_rng(seed)
    max_attempts = 20

    for _ in range(max_attempts):
        client_indices: Dict[int, List[int]] = {i: [] for i in range(num_clients)}
        for _, group in train_df.groupby("class_index"):
            idxs = group.index.to_numpy().copy()
            rng.shuffle(idxs)
            proportions = rng.dirichlet(np.repeat(alpha, num_clients))
            counts = np.floor(proportions * len(idxs)).astype(int)
            # Distribute remainder safely
            remainder = len(idxs) - int(counts.sum())
            for r in range(remainder):
                counts[int(np.argmax(proportions * len(idxs) - counts))] += 1
            start = 0
            for cid, c in enumerate(counts):
                client_indices[cid].extend(idxs[start : start + int(c)].tolist())
                start += int(c)

        if all(len(client_indices[c]) >= min(min_samples_per_client, max(1, len(train_df) // num_clients)) for c in range(num_clients)):
            partitions: Dict[int, pd.DataFrame] = {}
            for cid in range(num_clients):
                partitions[cid] = (
                    train_df.loc[client_indices[cid]]
                    .sample(frac=1.0, random_state=seed + cid)
                    .reset_index(drop=True)
                )
            return partitions

    # Graceful fallback to IID if extreme alpha with tiny dataset
    return partition_iid(train_df, num_clients=num_clients, seed=seed)


def save_federated_partitions(
    partitions: Dict[int, pd.DataFrame],
    output_dir: Path,
    strategy: str,
    alpha: float | None = None,
) -> Dict[str, object]:
    """Save client partition CSVs and distribution summary JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, object] = {
        "strategy": strategy,
        "alpha": alpha,
        "num_clients": len(partitions),
        "clients": {},
    }
    for cid, df in partitions.items():
        csv_path = output_dir / f"client_{cid + 1}_manifest.csv"
        df.to_csv(csv_path, index=False)
        dist = df["label"].value_counts().to_dict() if "label" in df.columns else {}
        summary["clients"][f"client_{cid + 1}"] = {
            "client_id": cid + 1,
            "sample_count": int(len(df)),
            "unique_classes": int(df["class_index"].nunique()),
            "manifest_path": str(csv_path),
            "class_distribution": {str(k): int(v) for k, v in dist.items()},
        }
    (output_dir / "partition_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
