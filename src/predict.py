"""Module C — Shared validated inference & `.npy` upload loader (SPEC v2.2 §7.1)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src import INPUT_SHAPE, LABEL_ORDER, NUM_CLASSES
from src.dataset import encode, label_to_fine_class, validate_wafer
from src.evaluate import DECODE_MODES, decode_predictions, sigmoid
from src.model import build_model
from src.paths import resolve_data_path

MAX_UPLOAD_BYTES = 1_048_576  # 1 MB


def load_uploaded_npy(source: str | Path | bytes | io.BytesIO, max_bytes: int = MAX_UPLOAD_BYTES) -> np.ndarray:
    """Safely load and validate a single 52x52 discrete wafer `.npy` file (allow_pickle=False, <=1MB)."""
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.exists():
            raise FileNotFoundError(f"File not found: {p}")
        if p.suffix.lower() != ".npy":
            raise ValueError(f"Unsupported file extension '{p.suffix}'; only single .npy wafer files are accepted")
        size = p.stat().st_size
        if size > max_bytes:
            raise ValueError(f".npy file size ({size} bytes) exceeds 1 MB limit")
        raw_bytes = p.read_bytes()
    elif isinstance(source, bytes):
        if len(source) > max_bytes:
            raise ValueError(f".npy payload ({len(source)} bytes) exceeds 1 MB limit")
        raw_bytes = source
    elif hasattr(source, "getvalue"):
        raw_bytes = source.getvalue()
        if len(raw_bytes) > max_bytes:
            raise ValueError(f"Uploaded .npy ({len(raw_bytes)} bytes) exceeds 1 MB limit")
    elif hasattr(source, "read"):
        raw_bytes = source.read(max_bytes + 1)
        if len(raw_bytes) > max_bytes:
            raise ValueError("Uploaded .npy exceeds 1 MB limit")
    else:
        raise TypeError(f"Unsupported .npy source type: {type(source).__name__}")

    try:
        arr = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
    except Exception as exc:
        raise ValueError(f"Invalid or unsafe .npy file (pickle disallowed): {exc}") from exc

    return validate_wafer(arr)


def load_checkpoint_bundle(
    checkpoint: str | Path | dict[str, Any],
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load and strictly validate a project checkpoint (`arch`, `input_shape`, `label_order`, `thresholds`, `state_dict`)."""
    if isinstance(checkpoint, dict) and "model" in checkpoint and "meta" in checkpoint:
        return checkpoint

    ckpt_path = resolve_data_path(checkpoint) if isinstance(checkpoint, (str, Path)) else None
    if ckpt_path is not None:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint file does not exist: {ckpt_path}")
        try:
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except Exception as exc:
            raise ValueError(f"Corrupted or unreadable checkpoint {ckpt_path}: {exc}") from exc
    elif isinstance(checkpoint, dict):
        payload = checkpoint
    else:
        raise TypeError(f"Unsupported checkpoint argument: {type(checkpoint).__name__}")

    if not isinstance(payload, dict):
        raise ValueError("Checkpoint payload must be a dictionary")

    required_keys = ("experiment_id", "arch", "input_shape", "label_order", "state_dict")
    missing = [k for k in required_keys if k not in payload]
    if missing:
        raise ValueError(f"Checkpoint missing mandatory contract keys: {missing}")

    if tuple(payload["input_shape"]) != INPUT_SHAPE:
        raise ValueError(f"Incompatible input_shape {payload['input_shape']}; expected {list(INPUT_SHAPE)}")
    if tuple(payload["label_order"]) != LABEL_ORDER:
        raise ValueError(f"Incompatible label_order {payload['label_order']}; expected {list(LABEL_ORDER)}")
    if not str(payload["experiment_id"]).strip():
        raise ValueError("Checkpoint experiment_id cannot be empty")

    thresholds = payload.get("thresholds")
    if thresholds is None and ckpt_path is not None:
        thr_file = ckpt_path.parent / "thresholds.json"
        if thr_file.exists():
            thresholds = json.loads(thr_file.read_text(encoding="utf-8")).get("thresholds")

    if thresholds is None:
        raise ValueError("Checkpoint lacks fitted validation thresholds (`thresholds` field or sibling thresholds.json)")

    thr_arr = np.asarray(thresholds, dtype=np.float32)
    if thr_arr.shape != (NUM_CLASSES,) or np.any((thr_arr <= 0.0) | (thr_arr >= 1.0)):
        raise ValueError(f"Invalid validation thresholds in checkpoint: {thresholds}")

    dev = torch.device(device)
    model = build_model(str(payload["arch"]), num_classes=NUM_CLASSES)
    try:
        model.load_state_dict(payload["state_dict"], strict=True)
    except Exception as exc:
        raise ValueError(f"Incompatible state_dict for arch '{payload['arch']}': {exc}") from exc
    model.to(dev)
    model.eval()

    return {
        "model": model,
        "device": dev,
        "thresholds": thr_arr,
        "meta": {
            "experiment_id": str(payload["experiment_id"]),
            "arch": str(payload["arch"]),
            "seed": payload.get("seed"),
            "run_id": payload.get("run_id"),
            "best_step": payload.get("best_step"),
            "best_macro_ap": payload.get("best_macro_ap"),
            "checkpoint_path": str(ckpt_path) if ckpt_path else None,
        },
    }


def predict(
    wafer: np.ndarray,
    checkpoint: str | Path | dict[str, Any],
    decode_mode: str = "raw",
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Shared single-wafer inference contract (SPEC v2.2 §7.1)."""
    if decode_mode not in DECODE_MODES:
        raise ValueError(f"Invalid decode_mode '{decode_mode}'. Expected one of {DECODE_MODES}")

    x_np = encode(wafer)
    bundle = load_checkpoint_bundle(checkpoint, device=device)
    model: torch.nn.Module = bundle["model"]
    dev: torch.device = bundle["device"]
    thresholds: np.ndarray = bundle["thresholds"]

    model.eval()
    with torch.inference_mode():
        x_tensor = torch.from_numpy(x_np).unsqueeze(0).to(dev)
        logits_np = model(x_tensor).squeeze(0).detach().cpu().numpy().astype(np.float32)

    scores = sigmoid(logits_np)
    raw_labels = decode_predictions(logits_np, mode="raw", thresholds=thresholds)
    labels = decode_predictions(logits_np, mode=decode_mode, thresholds=thresholds)
    active_classes = [LABEL_ORDER[i] for i in range(NUM_CLASSES) if int(labels[i]) == 1]

    return {
        "logits": logits_np,
        "scores": scores,
        "raw_labels": raw_labels,
        "labels": labels,
        "active_classes": active_classes,
        "fine_class": label_to_fine_class(labels),
        "order": int(labels.sum()),
        "model_id": bundle["meta"]["experiment_id"],
        "arch": bundle["meta"]["arch"],
        "decode_mode": decode_mode,
        "thresholds": thresholds.copy(),
    }
