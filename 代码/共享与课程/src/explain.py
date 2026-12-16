"""Module C — Multi-label Grad-CAM explainability on valid wafer regions (SPEC v2.2 §7.2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src import LABEL_ORDER, NUM_CLASSES, WAFER_SHAPE
from src.dataset import encode, validate_wafer
from src.predict import load_checkpoint_bundle


def gradcam(
    wafer: np.ndarray,
    checkpoint: str | Path | dict[str, Any],
    class_index: int | str,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Compute single-class multi-label Grad-CAM from raw target logit (SPEC v2.2 §7.2).

    - Runs in `eval()` mode with gradients explicitly enabled (never inside `inference_mode`).
    - Masks output strictly to valid wafer region `(wafer != 0)`.
    - Returns `is_zero=True` with all-zero heatmap if gradient or ReLU activation vanishes.
    - Guarantees removal of forward/backward hooks and gradient cleanup.
    """
    if isinstance(class_index, str):
        if class_index not in LABEL_ORDER:
            raise ValueError(f"Unknown defect class '{class_index}'")
        cls_idx = LABEL_ORDER.index(class_index)
    else:
        cls_idx = int(class_index)
        if not (0 <= cls_idx < NUM_CLASSES):
            raise ValueError(f"class_index {cls_idx} out of range [0, {NUM_CLASSES - 1}]")

    arr = validate_wafer(wafer)
    valid_mask = (arr != 0).astype(np.float32)
    x_np = encode(arr)

    bundle = load_checkpoint_bundle(checkpoint, device=device)
    model: torch.nn.Module = bundle["model"]
    dev: torch.device = bundle["device"]

    if not hasattr(model, "get_gradcam_target_layer"):
        return {
            "heatmap": np.zeros(WAFER_SHAPE, dtype=np.float32),
            "class_index": cls_idx,
            "class_name": LABEL_ORDER[cls_idx],
            "target_layer": None,
            "supported": False,
            "is_zero": True,
            "logit": 0.0,
        }

    target_layer = model.get_gradcam_target_layer()
    target_layer_name = (
        "backbone.layer4[-1]" if bundle["meta"]["arch"] == "resnet18" else target_layer.__class__.__name__
    )

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _fwd_hook(_module: torch.nn.Module, _inp: Any, out: torch.Tensor) -> None:
        activations.append(out.detach())

    def _bwd_hook(_module: torch.nn.Module, _grad_in: Any, grad_out: Any) -> None:
        gradients.append(grad_out[0].detach())

    h_fwd = target_layer.register_forward_hook(_fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(_bwd_hook)

    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            x_tensor = torch.from_numpy(x_np).unsqueeze(0).to(dev)
            x_tensor.requires_grad_(True)
            logits = model(x_tensor)
            target_logit = logits[0, cls_idx]
            logit_val = float(target_logit.detach().cpu().item())
            target_logit.backward()

        if not activations or not gradients:
            return {
                "heatmap": np.zeros(WAFER_SHAPE, dtype=np.float32),
                "class_index": cls_idx,
                "class_name": LABEL_ORDER[cls_idx],
                "target_layer": target_layer_name,
                "supported": True,
                "is_zero": True,
                "logit": logit_val,
            }

        feat = activations[0]       # [1, C, H, W]
        grad = gradients[0]         # [1, C, H, W]
        weights = grad.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
        cam = F.relu((weights * feat).sum(dim=1, keepdim=True))  # [1, 1, H, W]
        cam_up = F.interpolate(cam, size=WAFER_SHAPE, mode="bilinear", align_corners=False)
        cam_np = cam_up.squeeze().cpu().numpy().astype(np.float32)

        # Mask strictly to valid wafer area before normalization check
        cam_valid = cam_np * valid_mask
        max_val = float(cam_valid.max())
        min_val = float(cam_valid[valid_mask > 0].min()) if np.any(valid_mask > 0) else 0.0

        if max_val <= 1e-12 or (max_val - min_val) <= 1e-12:
            heatmap = np.zeros(WAFER_SHAPE, dtype=np.float32)
            is_zero = True
        else:
            heatmap = np.where(valid_mask > 0, (cam_valid - min_val) / (max_val - min_val), 0.0).astype(
                np.float32
            )
            is_zero = False

        return {
            "heatmap": heatmap,
            "class_index": cls_idx,
            "class_name": LABEL_ORDER[cls_idx],
            "target_layer": target_layer_name,
            "supported": True,
            "is_zero": is_zero,
            "logit": logit_val,
        }
    finally:
        h_fwd.remove()
        h_bwd.remove()
        model.zero_grad(set_to_none=True)
