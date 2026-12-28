from dataclasses import dataclass
import hashlib
import json
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class DataSplitBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    manifest: dict


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def build_dataloaders(cfg: dict) -> DataSplitBundle:
    seed = int(cfg["seed"])
    data_cfg = cfg["data"]
    in_features = int(cfg["model"]["in_features"])
    gen = torch.Generator().manual_seed(seed)
    weights = torch.randn(in_features, generator=gen)

    def _make_split(n_samples: int) -> tuple[TensorDataset, str]:
        x = torch.randn(n_samples, in_features, generator=gen)
        logits = x @ weights - 2.3
        probs = torch.sigmoid(logits)
        y = torch.bernoulli(probs, generator=gen)
        checksum = _tensor_sha256(x)
        return TensorDataset(x, y), checksum

    train_ds, train_hash = _make_split(int(data_cfg["train_samples"]))
    val_ds, val_hash = _make_split(int(data_cfg["val_samples"]))
    test_ds, test_hash = _make_split(int(data_cfg["test_samples"]))

    batch_size = int(data_cfg["batch_size"])
    num_workers = int(data_cfg["num_workers"])

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        worker_init_fn=_seed_worker,
        generator=torch.Generator().manual_seed(seed + 1),
    )

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    manifest = {
        "seed": seed,
        "in_features": in_features,
        "splits": {
            "train": {"rows": len(train_ds), "x_sha256": train_hash},
            "val": {"rows": len(val_ds), "x_sha256": val_hash},
            "test": {"rows": len(test_ds), "x_sha256": test_hash},
        },
    }

    return DataSplitBundle(train_loader, val_loader, test_loader, manifest)


def save_manifest(manifest: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
