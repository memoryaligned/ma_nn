import torch
import numpy as np
import torch.nn as nn
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader


@torch.inference_mode()
def evaluate_dataset(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.42,
    max_steps: int | None = None,
) -> dict[str, float]:
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    losses: list[float] = []
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for step, (x_batch, y_batch) in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        logits = model(x_batch)
        losses.append(float(criterion(logits, y_batch).item()))
        all_probs.append(torch.sigmoid(logits).cpu().numpy())
        all_targets.append(y_batch.cpu().numpy())

    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_targets).astype(int)
    y_pred = (y_prob >= threshold).astype(int)

    has_both_classes = len(np.unique(y_true)) > 1

    return {
        "bce_loss": float(np.mean(losses)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both_classes else 0.0,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both_classes else 0.0,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
    }
