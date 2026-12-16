"""Module A — Multi-label loss functions and positive class weighting (SPEC v2.2 §3.3)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_pos_weight(y_train: np.ndarray, cap: float = 15.0) -> np.ndarray:
    """Compute per-class positive weights `w_j = min(cap, sqrt(N_neg,j / N_pos,j))` from raw train labels.

    Raises ValueError if any class has zero positives or zero negatives (no silent inf/0 weights).
    """
    if y_train.ndim != 2 or y_train.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D label array, got shape {y_train.shape}")
    if cap <= 0:
        raise ValueError(f"weight_cap must be positive, got {cap}")

    pos = (y_train >= 0.5).sum(axis=0).astype(np.float64)
    neg = (y_train < 0.5).sum(axis=0).astype(np.float64)

    if np.any(pos == 0) or np.any(neg == 0):
        raise ValueError(
            f"Cannot compute pos_weight: degenerate class distribution pos={pos.tolist()}, neg={neg.tolist()}"
        )

    weights = np.minimum(cap, np.sqrt(neg / pos))
    return weights.astype(np.float32)


class MultiLabelFocalLoss(nn.Module):
    """Optional P2 Multi-Label Focal Loss operating directly on raw logits."""

    def __init__(self, gamma: float = 2.0, alpha: float | None = None) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.alpha = float(alpha) if alpha is not None else None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = targets * probs + (1.0 - targets) * (1.0 - probs)
        modulating = (1.0 - p_t).clamp(min=0.0) ** self.gamma
        loss = modulating * bce
        if self.alpha is not None:
            alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
            loss = alpha_t * loss
        return loss.mean()


def build_loss(
    name: str,
    pos_weight: np.ndarray | torch.Tensor | None = None,
    config: dict[str, Any] | None = None,
) -> nn.Module:
    """Build multi-label loss module (`bce`, `weighted_bce`, or P2 `focal`)."""
    cfg = config or {}
    key = name.strip().lower()
    if key == "bce":
        return nn.BCEWithLogitsLoss()
    if key == "weighted_bce":
        if pos_weight is None:
            raise ValueError("weighted_bce requires explicit pos_weight computed from raw training split")
        w_tensor = (
            pos_weight.detach().clone().float()
            if isinstance(pos_weight, torch.Tensor)
            else torch.as_tensor(pos_weight, dtype=torch.float32)
        )
        return nn.BCEWithLogitsLoss(pos_weight=w_tensor)
    if key in ("focal", "focal_loss"):
        gamma = float(cfg.get("focal_gamma", 2.0))
        alpha = cfg.get("focal_alpha", None)
        return MultiLabelFocalLoss(gamma=gamma, alpha=alpha)
    raise ValueError(f"Unsupported loss '{name}'. Expected 'bce', 'weighted_bce', or 'focal'.")
