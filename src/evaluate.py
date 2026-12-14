"""Module C — Unified evaluation metrics, threshold search, and constraint decoding (SPEC v2.2 §5-§6).

Implements:
- `sigmoid(logits)`
- `compute_macro_ap(y_true, logits_or_scores)` (checkpoint selection metric)
- `build_threshold_candidates(weight_j, include_weight_candidate)`
- `fit_val_thresholds(y_val, logits_val, pos_weight, loss_name)`
- `decode_predictions(logits, mode, thresholds)` (`raw`, `val_threshold`, `val_threshold+constraint`)
- `compute_metrics(y_true, y_pred)` (Overall/Order 0..4/Order 3+4 EMR & n, Macro-F1, Per-class P/R/F1/support)
- `evaluate_checkpoint(...)` & CLI saving `metrics.csv`, `per_class.csv`, `predictions.csv`, `thresholds.json`
"""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from src import DECODE_MODES, LABEL_ORDER, NUM_CLASSES
from src.archive import load_checked_checkpoint
from src.augment import compute_pairs_fingerprint, load_pairs_manifest
from src.dataset import WaferCorpus, WaferDataset, load_data, verify_split_integrity
from src.model import build_model
from src.paths import (
    REPO_ROOT,
    read_registry,
    result_roots,
    write_text_batch,
    find_registered_run,
    resolve_data_path,
    resolve_registry_path,
)

TEST_EVAL_LOCKED_STATUSES = frozenset({"locked_for_test", "locked", "frozen"})


class TestSplitSealedError(RuntimeError):
    """Raised when `--split test` is invoked before D6 formal run lock in frozen_registry.json."""

    __test__ = False


def sigmoid(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    return expit(x).astype(np.float32)


def _binary_labels(values: np.ndarray, name: str) -> np.ndarray:
    """Metric inputs are hard labels. Soft targets belong only to training."""
    arr = np.asarray(values)
    if (arr.ndim != 2 or arr.shape[1] != NUM_CLASSES or arr.dtype.kind not in "fiub"
            or not np.isin(arr, (0, 1)).all()):
        raise ValueError(f"Expected binary [N, {NUM_CLASSES}] values for {name}")
    return arr.astype(np.int32, copy=False)


def compute_macro_ap(
    y_true: np.ndarray,
    scores_or_logits: np.ndarray,
    require_valid: bool = True,
) -> tuple[float, int]:
    """Compute Macro-AP across classes having both positive and negative examples (SPEC v2.2 §5.1)."""
    yt = _binary_labels(y_true, "y_true")
    sc = np.asarray(scores_or_logits, dtype=np.float64)
    if not np.isfinite(sc).all():
        raise ValueError("Nonfinite scores in compute_macro_ap")
    if yt.shape != sc.shape:
        raise ValueError(f"Shape mismatch in compute_macro_ap: {yt.shape} vs {sc.shape}")

    n = yt.shape[0]
    aps: list[float] = []
    for j in range(NUM_CLASSES):
        pos = int(yt[:, j].sum())
        if 0 < pos < n:
            aps.append(float(average_precision_score(yt[:, j], sc[:, j])))

    if not aps:
        if require_valid:
            raise ValueError("Split block: zero valid classes with both positive and negative examples for Macro-AP")
        return 0.0, 0
    return float(np.mean(aps)), len(aps)


def build_threshold_candidates(
    weight_j: float | None = None,
    include_weight_candidate: bool = True,
) -> list[float]:
    """Build SPEC v2.2 §6 threshold grid: {0.01, 0.025} U [0.05..0.95 step 0.025] U {0.96..0.99} U {w/(1+w)}."""
    grid = [0.01, 0.025]
    grid.extend(round(0.05 + 0.025 * k, 6) for k in range(37))  # 0.05 .. 0.95 inclusive
    grid.extend([0.96, 0.97, 0.98, 0.99])
    if include_weight_candidate and weight_j is not None and math.isfinite(weight_j) and weight_j > 0:
        w_cand = float(weight_j / (1.0 + weight_j))
        if 0.0 < w_cand < 1.0:
            grid.append(round(w_cand, 8))
    return sorted({t for t in grid if 0.0 < t < 1.0})


def fit_val_thresholds(
    y_val: np.ndarray,
    logits_val: np.ndarray,
    pos_weight: list[float] | np.ndarray | None = None,
    loss_name: str = "weighted_bce",
) -> dict[str, Any]:
    """Fit per-class F1-optimal thresholds strictly on validation logits (SPEC v2.2 §6).

    Tie-breaking: closest to 0.5, then smaller threshold value.
    Degenerate class (zero positives or zero negatives): keep 0.5.
    """
    yt = _binary_labels(y_val, "y_val")
    if not len(yt) or np.shape(logits_val) != yt.shape or not np.isfinite(logits_val).all():
        raise ValueError("Validation logits must be finite, nonempty and match y_val")
    probs = sigmoid(logits_val)
    n = yt.shape[0]

    loss_key = loss_name.strip().lower()
    include_w = loss_key in ("bce", "weighted_bce")
    if loss_key == "bce":
        w_vec = [1.0] * NUM_CLASSES
    elif pos_weight is not None:
        weights = np.asarray(pos_weight, dtype=np.float64)
        if weights.shape != (NUM_CLASSES,) or not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("Invalid pos_weight for validation thresholds")
        w_vec = weights.tolist()
    else:
        w_vec = [1.0] * NUM_CLASSES

    thresholds: list[float] = []
    per_class_fit: dict[str, Any] = {}

    for j, cls_name in enumerate(LABEL_ORDER):
        pos = int(yt[:, j].sum())
        if pos == 0 or pos == n:
            thresholds.append(0.5)
            per_class_fit[cls_name] = {"threshold": 0.5, "val_f1": 0.0, "degenerate": True}
            continue

        cands = build_threshold_candidates(w_vec[j], include_weight_candidate=include_w)
        best_t = 0.5
        best_f1 = -1.0

        y_col = yt[:, j]
        p_col = probs[:, j]
        for t in cands:
            pred_col = (p_col >= t).astype(np.int32)
            tp = int(((pred_col == 1) & (y_col == 1)).sum())
            fp = int(((pred_col == 1) & (y_col == 0)).sum())
            fn = int(((pred_col == 0) & (y_col == 1)).sum())
            denom = 2 * tp + fp + fn
            f1 = (2.0 * tp / denom) if denom > 0 else 0.0

            if f1 > best_f1 + 1e-12:
                best_f1 = f1
                best_t = t
            elif abs(f1 - best_f1) <= 1e-12:
                # Tie-breaker 1: closest to 0.5; Tie-breaker 2: smaller threshold
                cur_dist = abs(t - 0.5)
                best_dist = abs(best_t - 0.5)
                if cur_dist < best_dist - 1e-12 or (abs(cur_dist - best_dist) <= 1e-12 and t < best_t):
                    best_t = t

        thresholds.append(float(best_t))
        per_class_fit[cls_name] = {
            "threshold": float(best_t),
            "val_f1": round(float(best_f1), 6),
            "degenerate": False,
        }

    return {
        "protocol": "spec_v2.2_extended_grid_f1",
        "loss_name": loss_key,
        "thresholds": thresholds,
        "by_class": {LABEL_ORDER[j]: thresholds[j] for j in range(NUM_CLASSES)},
        "fit_details": per_class_fit,
    }


def _apply_dataset_constraints_single(
    active: np.ndarray,
    logits_row: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    """Apply SPEC v2.2 §6 logit-margin mutual exclusion rules to a single 8-dim prediction."""
    out = active.astype(np.int32, copy=True)
    if out.sum() <= 1:
        return out

    t_clipped = np.clip(thresholds.astype(np.float64), 1e-6, 1.0 - 1e-6)
    logit_thr = np.log(t_clipped / (1.0 - t_clipped))
    margins = logits_row.astype(np.float64) - logit_thr

    # 1. C (0) vs D (1): keep larger margin; tie -> keep C (index 0)
    if out[0] == 1 and out[1] == 1:
        if margins[1] > margins[0] + 1e-12:
            out[0] = 0
        else:
            out[1] = 0

    # 2. EL (2) vs ER (3): keep larger margin; tie -> keep EL (index 2)
    if out[2] == 1 and out[3] == 1:
        if margins[3] > margins[2] + 1e-12:
            out[2] = 0
        else:
            out[3] = 0

    # 3. NF (5) / R (7) co-occurrence with any other active class (including NF+R)
    active_idxs = [i for i in range(NUM_CLASSES) if out[i] == 1]
    if len(active_idxs) > 1 and (5 in active_idxs or 7 in active_idxs):
        # Find active index with maximum margin (tie -> smaller index in LABEL_ORDER)
        best_idx = active_idxs[0]
        best_margin = margins[best_idx]
        for idx in active_idxs[1:]:
            if margins[idx] > best_margin + 1e-12:
                best_margin = margins[idx]
                best_idx = idx

        if best_idx in (5, 7):
            out[:] = 0
            out[best_idx] = 1
        else:
            out[5] = 0
            out[7] = 0

    return out


def decode_predictions(
    logits: np.ndarray,
    mode: str = "raw",
    thresholds: list[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Decode raw logits `[N, 8]` or `[8]` under `raw`, `val_threshold`, or `val_threshold+constraint`."""
    arr = np.asarray(logits, dtype=np.float32)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] != NUM_CLASSES:
        raise ValueError(f"Expected logits shape (N, 8) or (8,), got {logits.shape}")

    if not len(arr) or not np.isfinite(arr).all():
        raise ValueError("Decoding requires nonempty finite logits")
    probs = sigmoid(arr)
    key = mode.strip().lower()
    if key in ("raw", "raw@0.5"):
        preds = (probs >= 0.5).astype(np.int32)
    elif key in ("val_threshold", "val_threshold+constraint"):
        if thresholds is None:
            thr = np.full((NUM_CLASSES,), 0.5, dtype=np.float32)
        else:
            thr = np.asarray(thresholds, dtype=np.float32)
            if (thr.shape != (NUM_CLASSES,) or not np.isfinite(thr).all()
                    or np.any((thr <= 0.0) | (thr >= 1.0))):
                raise ValueError("Expected 8 finite thresholds strictly between zero and one")
        preds = (probs >= thr[None, :]).astype(np.int32)
        if key == "val_threshold+constraint":
            preds = np.stack(
                [_apply_dataset_constraints_single(preds[i], arr[i], thr) for i in range(len(preds))],
                axis=0,
            )
    else:
        raise ValueError(f"Unsupported decode mode '{mode}'. Expected one of {DECODE_MODES}")

    return preds[0] if single else preds


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute unified multi-label metrics (EMR overall & by order 0..4 & 3+4, Macro-F1, Per-Class)."""
    yt = _binary_labels(y_true, "y_true")
    yp = _binary_labels(y_pred, "y_pred")
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch in compute_metrics: {yt.shape} vs {yp.shape}")

    n_total = yt.shape[0]
    if n_total == 0:
        raise ValueError("Cannot compute metrics on empty sample set")

    exact_match = np.all(yt == yp, axis=1)
    overall_emr = float(np.mean(exact_match))

    prec, rec, f1, sup = precision_recall_fscore_support(
        yt, yp, average=None, zero_division=0
    )
    macro_f1 = float(np.mean(f1))

    per_class: list[dict[str, Any]] = []
    for j, cls_name in enumerate(LABEL_ORDER):
        per_class.append(
            {
                "class": cls_name,
                "precision": float(prec[j]),
                "recall": float(rec[j]),
                "f1": float(f1[j]),
                "support": int((yt[:, j] == 1).sum()),
            }
        )

    orders = yt.sum(axis=1)
    groups: dict[str, dict[str, Any]] = {
        "overall": {"n": int(n_total), "emr": overall_emr, "macro_f1": macro_f1}
    }
    for o in range(5):
        mask = orders == o
        cnt = int(mask.sum())
        if cnt > 0:
            g_f1 = float(
                np.mean(
                    precision_recall_fscore_support(yt[mask], yp[mask], average=None, zero_division=0)[2]
                )
            )
            groups[f"order_{o}"] = {"n": cnt, "emr": float(np.mean(exact_match[mask])), "macro_f1": g_f1}
        else:
            groups[f"order_{o}"] = {"n": 0, "emr": None, "macro_f1": None}

    mask_34 = (orders == 3) | (orders == 4)
    cnt_34 = int(mask_34.sum())
    if cnt_34 > 0:
        g34_f1 = float(
            np.mean(
                precision_recall_fscore_support(yt[mask_34], yp[mask_34], average=None, zero_division=0)[2]
            )
        )
        groups["order_3_4"] = {"n": cnt_34, "emr": float(np.mean(exact_match[mask_34])), "macro_f1": g34_f1}
    else:
        groups["order_3_4"] = {"n": 0, "emr": None, "macro_f1": None}

    return {
        "n": int(n_total),
        "emr": overall_emr,
        "macro_f1": macro_f1,
        "groups": groups,
        "per_class": per_class,
    }


@torch.no_grad()
def infer_split_logits(
    model: torch.nn.Module,
    dataset: WaferDataset,
    batch_size: int = 256,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Run deterministic inference on a WaferDataset returning `(logits, y_true, sample_ids)`."""
    model.eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_logits: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_ids: list[str] = []
    for x, y, sids in loader:
        x = x.to(device)
        out = model(x)
        all_logits.append(out.detach().cpu().numpy().astype(np.float32))
        all_y.append(y.numpy().astype(np.float32))
        all_ids.extend(list(sids))
    return np.concatenate(all_logits, axis=0), np.concatenate(all_y, axis=0), all_ids


def assert_test_eval_allowed(
    ckpt_file: Path,
    ckpt: dict[str, Any],
    registry_path: str | Path | None = None,
) -> dict[str, Any]:
    """Ensure `--split test` only runs after D6 formal run list is locked and includes this checkpoint."""
    reg_path = resolve_registry_path(registry_path)
    if not reg_path.exists():
        raise TestSplitSealedError(
            f"Test split evaluation is sealed: locked registry not found at '{reg_path}'."
        )

    try:
        registry = read_registry(reg_path)
    except Exception as exc:
        raise TestSplitSealedError(
            f"Test split evaluation is sealed: failed to read registry '{reg_path}': {exc}"
        ) from exc

    status = str(registry.get("status", "")).strip().lower()
    if status not in TEST_EVAL_LOCKED_STATUSES:
        raise TestSplitSealedError(
            f"Test split evaluation is sealed while registry status is '{status or 'missing'}' ({reg_path}). "
            "Lock the formal run manifest with status 'locked_for_test' or 'frozen' at D6 before evaluating test."
        )

    models = registry.get("models", {})
    exp_id = str(ckpt.get("experiment_id", "")).strip()
    if not isinstance(models, dict) or exp_id not in models:
        raise TestSplitSealedError(
            f"Test split evaluation is sealed: experiment '{exp_id}' is not registered in '{reg_path}'."
        )

    runs = models[exp_id].get("runs", {})
    if not isinstance(runs, dict) or not runs:
        raise TestSplitSealedError(
            f"Test split evaluation is sealed: experiment '{exp_id}' has no locked runs in '{reg_path}'."
        )

    ckpt_resolved = ckpt_file.resolve()
    ckpt_run_dir = ckpt_resolved.parent
    ckpt_seed = str(ckpt["seed"]) if ckpt.get("seed") is not None else None
    ckpt_run_id = str(ckpt["run_id"]) if ckpt.get("run_id") else None

    if ckpt_resolved.name != "best.pth":
        raise TestSplitSealedError(
            f"Test split evaluation only permits locked 'best.pth' checkpoints, got '{ckpt_file.name}'."
        )

    if ckpt_seed is None or not ckpt_run_id:
        raise TestSplitSealedError("Locked test checkpoint lacks seed or run_id")
    rel_run = runs.get(ckpt_seed)
    if rel_run and Path(rel_run).name == ckpt_run_id:
        if any((base / rel_run).resolve() == ckpt_run_dir for base in result_roots(registry=reg_path)):
            return registry

    raise TestSplitSealedError(
        f"Test split evaluation is sealed: checkpoint '{ckpt_file}' does not match any locked run "
        f"for experiment '{exp_id}' (seed={ckpt_seed}) in '{reg_path}'."
    )


def resolve_checkpoint_thresholds(
    payload: dict[str, Any],
    ckpt_path: Path | None = None,
    expected_dataset_fp: str | None = None,
    expected_split_fp: str | None = None,
) -> np.ndarray:
    """Authoritative threshold loader shared by `evaluate.py` and `predict.py`.

    - Always uses the frozen validation thresholds stored inside the checkpoint (`payload['thresholds']`).
    - Never silently refits thresholds during evaluation or inference.
    - If a sibling `thresholds.json` exists next to `ckpt_path`, verifies exact agreement on thresholds,
      `best_step`, and provenance fingerprints; any discrepancy raises `ValueError` reporting run & diffs.
    """
    exp_id = str(payload.get("experiment_id", "unknown"))
    run_id = payload.get("run_id")
    run_desc = (
        f"experiment={exp_id}, run_id={run_id}, path={ckpt_path}"
        if ckpt_path is not None
        else f"experiment={exp_id}, run_id={run_id}"
    )

    ckpt_thr_raw = payload.get("thresholds")
    if ckpt_thr_raw is None:
        raise ValueError(
            f"Checkpoint lacks frozen validation thresholds (`thresholds` field) for {run_desc}; "
            "refusing to fall back to sidecar JSON or refit thresholds on the fly."
        )

    thr_arr = np.asarray(ckpt_thr_raw, dtype=np.float32)
    if (
        thr_arr.shape != (NUM_CLASSES,)
        or not np.all(np.isfinite(thr_arr))
        or np.any((thr_arr <= 0.0) | (thr_arr >= 1.0))
    ):
        raise ValueError(f"Invalid frozen validation thresholds in checkpoint ({run_desc}): {ckpt_thr_raw}")

    if ckpt_path is not None:
        thr_file = ckpt_path.parent / "thresholds.json"
        if thr_file.exists():
            try:
                thr_info = json.loads(thr_file.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError(
                    f"Corrupted sibling thresholds.json at '{thr_file}' ({run_desc}): {exc}"
                ) from exc

            json_thr_raw = thr_info.get("thresholds")
            if json_thr_raw is None:
                raise ValueError(
                    f"Sibling thresholds.json at '{thr_file}' ({run_desc}) is missing 'thresholds' field."
                )
            json_thr = np.asarray(json_thr_raw, dtype=np.float32)
            if json_thr.shape != (NUM_CLASSES,) or not np.all(np.isfinite(json_thr)):
                raise ValueError(
                    f"Sibling thresholds.json at '{thr_file}' ({run_desc}) has invalid thresholds: {json_thr_raw}"
                )

            diffs = [
                f"{LABEL_ORDER[j]}: ckpt={float(thr_arr[j]):.6f} vs thresholds.json={float(json_thr[j]):.6f}"
                for j in range(NUM_CLASSES)
                if abs(float(thr_arr[j]) - float(json_thr[j])) > 1e-6
            ]
            if diffs:
                raise ValueError(
                    f"Threshold mismatch between checkpoint and sibling thresholds.json "
                    f"(run_dir='{ckpt_path.parent}', {run_desc}): " + "; ".join(diffs)
                )

            if (
                thr_info.get("best_step") is not None
                and payload.get("best_step") is not None
                and int(thr_info["best_step"]) != int(payload["best_step"])
            ):
                raise ValueError(
                    f"best_step mismatch between checkpoint ({payload['best_step']}) and sibling "
                    f"thresholds.json ({thr_info['best_step']}) in run_dir='{ckpt_path.parent}' ({run_desc})"
                )

            ds_fp = expected_dataset_fp or payload.get("dataset_fingerprint")
            if ds_fp and thr_info.get("dataset_fingerprint") and str(thr_info["dataset_fingerprint"]) != str(ds_fp):
                raise ValueError(
                    f"dataset_fingerprint mismatch in sibling thresholds.json ({thr_info['dataset_fingerprint']}) "
                    f"vs expected ({ds_fp}) in run_dir='{ckpt_path.parent}'"
                )

            sp_fp = expected_split_fp or payload.get("split_fingerprint")
            if sp_fp and thr_info.get("split_fingerprint") and str(thr_info["split_fingerprint"]) != str(sp_fp):
                raise ValueError(
                    f"split_fingerprint mismatch in sibling thresholds.json ({thr_info['split_fingerprint']}) "
                    f"vs expected ({sp_fp}) in run_dir='{ckpt_path.parent}'"
                )

    return thr_arr


def _first_locked_test(
    directory: Path, match: dict[str, Any], split_name: str, checkpoint: Path | None,
    exp_id: str, registry_path: str | Path | None,
) -> bool:
    """An exact, locked best checkpoint may publish its test split once."""
    if (split_name != "test" or match["status"] not in {"locked", "locked_for_test"}
            or checkpoint is None or not checkpoint.is_file() or checkpoint.resolve() != match["root"] / "best.pth"
            or directory.resolve() != match["root"] or match["experiment_id"] != exp_id
            or Path(match["registry_path"]).resolve() != resolve_registry_path(registry_path).resolve()):
        return False
    if any((directory / f).exists() for f in ("metrics_test.csv", "per_class_test.csv", "predictions.csv")):
        return False
    for name in ("metrics.csv", "per_class.csv"):
        if (directory / name).is_file():
            frame = pd.read_csv(directory / name)
            if "split" not in frame or not frame["split"].eq("val").all():
                return False
    return True


def _check_export_directory(directory: Path, registry_path: str | Path | None) -> None:
    if find_registered_run(directory, extra_registry_path=registry_path):
        raise FileExistsError(f"Refusing to overwrite registered run or descendant '{directory}'")
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise FileExistsError(f"Evaluation export requires a fresh, empty directory: '{directory}'")


def evaluate_from_logits(
    logits: np.ndarray,
    y_true: np.ndarray,
    sample_ids: list[str],
    thresholds: list[float] | np.ndarray,
    exp_id: str,
    split_name: str = "val",
    run_dir: Path | None = None,
    save_outputs: bool = True,
    require_valid: bool = True,
    *,
    registry_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate precomputed logits without permission to publish into a registered run."""
    return _evaluate_from_logits(
        logits=logits, y_true=y_true, sample_ids=sample_ids, thresholds=thresholds, exp_id=exp_id,
        split_name=split_name, run_dir=run_dir, save_outputs=save_outputs, require_valid=require_valid,
        registry_path=registry_path, source_checkpoint=None,
    )


def _evaluate_from_logits(
    *, logits: np.ndarray, y_true: np.ndarray, sample_ids: list[str], thresholds: list[float] | np.ndarray,
    exp_id: str, split_name: str, run_dir: Path | None, save_outputs: bool, require_valid: bool,
    registry_path: str | Path | None, source_checkpoint: Path | None,
) -> dict[str, Any]:
    """Only evaluate_checkpoint may provide the source for an authorized first test write."""
    if split_name not in {"val", "test"}:
        raise ValueError(f"Unsupported evaluation split: {split_name!r}")
    if (logits.shape != (len(sample_ids), NUM_CLASSES) or y_true.shape != logits.shape
            or not np.isfinite(logits).all() or not np.isin(y_true, [0, 1]).all()
            or not all(isinstance(s, str) and s.strip() for s in sample_ids)
            or len(sample_ids) != len(set(sample_ids))):
        raise ValueError("Invalid logits, labels or sample IDs for evaluation")
    probs = sigmoid(logits)
    macro_ap, valid_ap_classes = compute_macro_ap(y_true, logits, require_valid=require_valid)

    metrics_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    decoded_by_mode: dict[str, np.ndarray] = {}
    summary_by_mode: dict[str, Any] = {}

    for mode in DECODE_MODES:
        preds = decode_predictions(logits, mode=mode, thresholds=thresholds)
        decoded_by_mode[mode] = preds
        m = compute_metrics(y_true, preds)
        summary_by_mode[mode] = m
        for g_name, g_vals in m["groups"].items():
            metrics_rows.append(
                {
                    "experiment": exp_id,
                    "split": split_name,
                    "variant": mode,
                    "group": g_name,
                    "n": g_vals["n"],
                    "emr": g_vals["emr"],
                    "macro_f1": g_vals["macro_f1"],
                    "macro_ap": macro_ap if g_name == "overall" else None,
                    "valid_ap_classes": valid_ap_classes if g_name == "overall" else None,
                }
            )
        for pc in m["per_class"]:
            per_class_rows.append(
                {
                    "experiment": exp_id,
                    "split": split_name,
                    "variant": mode,
                    **pc,
                }
            )

    if save_outputs and run_dir is not None:
        suffix = "" if split_name == "test" else f"_{split_name}"
        df_m = pd.DataFrame(metrics_rows)
        df_pc = pd.DataFrame(per_class_rows)
        match = find_registered_run(run_dir, extra_registry_path=registry_path)
        if match and not _first_locked_test(run_dir, match, split_name, source_checkpoint, exp_id, registry_path):
            raise FileExistsError(f"Refusing to overwrite registered run '{run_dir}'")
        files = {
            run_dir / f"metrics_{split_name}.csv": df_m.to_csv(index=False),
            run_dir / f"per_class_{split_name}.csv": df_pc.to_csv(index=False),
        }
        for base_name, new_df in (("metrics.csv", df_m), ("per_class.csv", df_pc)):
            combined_path = run_dir / base_name
            if combined_path.exists():
                old_df = pd.read_csv(io.StringIO(combined_path.read_text(encoding="utf-8")))
                if (set(old_df) != set(new_df) or not old_df["experiment"].eq(exp_id).all()
                        or not old_df["split"].isin(["val", "test"]).all()):
                    raise ValueError(f"Inconsistent evaluation archive: {combined_path}")
                old_df = old_df[old_df["split"] != split_name]
                merged_df = pd.concat([old_df, new_df], ignore_index=True)
            else:
                merged_df = new_df
            files[combined_path] = merged_df.to_csv(index=False)

        pred_records: list[dict[str, Any]] = []
        for i, sid in enumerate(sample_ids):
            row: dict[str, Any] = {
                "split": split_name,
                "sample_id": sid,
                "y_true": json.dumps([int(v) for v in y_true[i].tolist()]),
                "logits": json.dumps([round(float(v), 6) for v in logits[i].tolist()]),
                "scores": json.dumps([round(float(v), 6) for v in probs[i].tolist()]),
            }
            for mode in DECODE_MODES:
                row[f"pred_{mode}"] = json.dumps([int(v) for v in decoded_by_mode[mode][i].tolist()])
            pred_records.append(row)
        files[run_dir / f"predictions{suffix}.csv"] = pd.DataFrame(pred_records).to_csv(index=False)
        write_text_batch(files)

    return {
        "experiment_id": exp_id,
        "split": split_name,
        "macro_ap": macro_ap,
        "valid_ap_classes": valid_ap_classes,
        "thresholds": [float(t) for t in thresholds],
        "modes": summary_by_mode,
        "run_dir": str(run_dir) if run_dir is not None else None,
    }


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    split_name: str = "val",
    corpus: WaferCorpus | None = None,
    batch_size: int = 256,
    device: str | None = None,
    save_outputs: bool | None = None,
    registry_path: str | Path | None = None,
    require_valid: bool = True,
    output_dir: str | Path | None = None,
    overwrite_registered: bool = False,
) -> dict[str, Any]:
    """Evaluate a saved `best.pth` checkpoint across all 3 mandatory decode modes (SPEC v2.2 §5.2).

    Use a new, empty output directory for independent re-evaluation. Existing
    registered archives are immutable, including snapshots and storage mirrors.
    """
    if split_name not in {"val", "test"}:
        raise ValueError(f"Unsupported evaluation split: {split_name!r}")
    if overwrite_registered:
        raise ValueError("overwrite_registered is disabled. Use a fresh output_dir instead.")
    ckpt_file = resolve_data_path(checkpoint_path)
    run_dir = ckpt_file.parent
    ckpt = load_checked_checkpoint(ckpt_file, registry_path)

    if split_name == "test":
        assert_test_eval_allowed(ckpt_file, ckpt, registry_path=registry_path)

    reg_match = find_registered_run(run_dir, extra_registry_path=registry_path)
    target_out_dir = Path(output_dir) if output_dir is not None else run_dir
    effective_save = save_outputs is not False
    if output_dir is not None:
        if effective_save:
            _check_export_directory(target_out_dir, registry_path)
    elif reg_match and not _first_locked_test(
        run_dir, reg_match, split_name, ckpt_file, ckpt["experiment_id"], registry_path
    ):
        if save_outputs is True:
            raise FileExistsError(
                f"Refusing to overwrite evaluation artifacts in protected registered run '{run_dir}'. "
                "Use --read-only or a fresh --output-dir."
            )
        effective_save = False
    elif (run_dir / "metadata.json").exists() and effective_save:
        meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        for key in ("experiment_id", "run_id", "seed", "dataset_fingerprint", "split_fingerprint", "best_step"):
            if meta.get(key) != ckpt.get(key):
                raise ValueError(f"{key} mismatch between metadata and checkpoint in '{run_dir}'")
        # Existing unregistered validation archives (including proxy runs) also default to read-only.
        if save_outputs is None and split_name == "val" and (run_dir / "metrics_val.csv").exists():
            effective_save = False

    arch = ckpt["arch"]
    exp_id = ckpt["experiment_id"]
    cfg = ckpt.get("config", {})
    split_rel = cfg.get("split_path", "splits/standard.json")
    split_file = REPO_ROOT / split_rel if not Path(split_rel).is_absolute() else Path(split_rel)
    split_data = json.loads(split_file.read_text(encoding="utf-8"))

    if corpus is None:
        corpus = load_data(cfg.get("data_path", "data/raw.npz"))

    verified_fp = verify_split_integrity(
        corpus,
        split_data,
        split_file=split_file,
        experiment_id=exp_id,
        augmentation=cfg.get("augmentation"),
        require_parent=True,
    )

    # Strictly match checkpoint's provenance fingerprints against current dataset & split
    ckpt_ds_fp = ckpt.get("dataset_fingerprint")
    ckpt_split_fp = ckpt.get("split_fingerprint")
    if not ckpt_ds_fp or not ckpt_split_fp:
        raise ValueError(
            f"Checkpoint '{ckpt_file}' lacks required dataset_fingerprint / split_fingerprint provenance."
        )
    if str(ckpt_ds_fp) != verified_fp["dataset_fingerprint"]:
        raise ValueError(
            f"Dataset fingerprint mismatch: checkpoint={ckpt_ds_fp} vs current corpus={verified_fp['dataset_fingerprint']}"
        )
    if str(ckpt_split_fp) != verified_fp["split_fingerprint"]:
        raise ValueError(
            f"Split fingerprint mismatch: checkpoint={ckpt_split_fp} vs current split={verified_fp['split_fingerprint']}"
        )

    ckpt_pairs_fp = ckpt.get("pairs_fingerprint")
    if bool(ckpt_pairs_fp) != bool(cfg.get("pairs_path")):
        raise ValueError("Checkpoint pairs_fingerprint and configured pairs_path must be present together")
    if ckpt_pairs_fp:
        cur_pairs_fp = compute_pairs_fingerprint(load_pairs_manifest(cfg["pairs_path"]))
        if cur_pairs_fp != str(ckpt_pairs_fp):
            raise ValueError(
                f"Synthetic pairs manifest fingerprint mismatch: checkpoint={ckpt_pairs_fp} vs current={cur_pairs_fp}"
            )

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(arch).to(dev)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    # Authoritative frozen thresholds from checkpoint (verified against sibling thresholds.json if present;
    # never silently refit thresholds during formal evaluation)
    thresholds = resolve_checkpoint_thresholds(
        ckpt,
        ckpt_path=ckpt_file,
        expected_dataset_fp=verified_fp["dataset_fingerprint"],
        expected_split_fp=verified_fp["split_fingerprint"],
    )
    id_key = f"{split_name}_ids"
    if id_key not in split_data:
        raise ValueError(f"Split '{split_name}' not found in {split_file}")

    eval_ds = WaferDataset.from_split(corpus, split_data[id_key])
    logits, y_true, sample_ids = infer_split_logits(model, eval_ds, batch_size=batch_size, device=dev)
    if effective_save and output_dir is not None:
        _check_export_directory(target_out_dir, registry_path)
    evaluation = dict(
        logits=logits,
        y_true=y_true,
        sample_ids=sample_ids,
        thresholds=thresholds,
        exp_id=exp_id,
        split_name=split_name,
        run_dir=target_out_dir,
        save_outputs=effective_save,
        require_valid=require_valid,
        registry_path=registry_path,
    )
    if effective_save and reg_match and output_dir is None:
        return _evaluate_from_logits(**evaluation, source_checkpoint=ckpt_file)
    return evaluate_from_logits(**evaluation)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified multi-label wafer evaluation")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best.pth")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--registry", type=str, default=None, help="Optional path to locked frozen_registry.json")
    parser.add_argument("--output-dir", type=str, default=None, help="Optional separate directory to save evaluation CSVs")
    parser.add_argument("--read-only", action="store_true", help="Do not write CSV outputs (default for protected registered runs)")
    args = parser.parse_args()

    save_opt: bool | None = False if args.read_only else None
    res = evaluate_checkpoint(
        args.checkpoint,
        split_name=args.split,
        batch_size=args.batch_size,
        save_outputs=save_opt,
        registry_path=args.registry,
        output_dir=args.output_dir,
    )
    raw_m = res["modes"]["raw"]
    thr_m = res["modes"]["val_threshold"]
    con_m = res["modes"]["val_threshold+constraint"]
    print(
        f"[{res['experiment_id']} | {args.split}] Macro-AP={res['macro_ap']:.4f} "
        f"(valid_cls={res['valid_ap_classes']}/{NUM_CLASSES}) | "
        f"EMR raw={raw_m['emr']:.4f}, thr={thr_m['emr']:.4f}, thr+con={con_m['emr']:.4f} | "
        f"Macro-F1 raw={raw_m['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
