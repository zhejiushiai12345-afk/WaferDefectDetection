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
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from src import LABEL_ORDER, NUM_CLASSES
from src.dataset import WaferCorpus, WaferDataset, load_data
from src.model import build_model
from src.paths import REPO_ROOT, atomic_copy, resolve_data_path

DECODE_MODES = ("raw", "val_threshold", "val_threshold+constraint")


def sigmoid(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x))).astype(np.float32)


def compute_macro_ap(
    y_true: np.ndarray,
    scores_or_logits: np.ndarray,
    require_valid: bool = True,
) -> tuple[float, int]:
    """Compute Macro-AP across classes having both positive and negative examples (SPEC v2.2 §5.1)."""
    yt = (np.asarray(y_true) >= 0.5).astype(np.int32)
    sc = np.asarray(scores_or_logits, dtype=np.float64)
    if yt.shape != sc.shape or yt.ndim != 2 or yt.shape[1] != NUM_CLASSES:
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
    yt = (np.asarray(y_val) >= 0.5).astype(np.int32)
    probs = sigmoid(logits_val)
    n = yt.shape[0]

    loss_key = loss_name.strip().lower()
    include_w = loss_key in ("bce", "weighted_bce")
    if loss_key == "bce":
        w_vec = [1.0] * NUM_CLASSES
    elif pos_weight is not None:
        w_vec = [float(x) for x in np.asarray(pos_weight).tolist()]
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

    probs = sigmoid(arr)
    key = mode.strip().lower()
    if key in ("raw", "raw@0.5"):
        preds = (probs >= 0.5).astype(np.int32)
    elif key in ("val_threshold", "val_threshold+constraint"):
        if thresholds is None:
            thr = np.full((NUM_CLASSES,), 0.5, dtype=np.float32)
        else:
            thr = np.asarray(thresholds, dtype=np.float32)
            if thr.shape != (NUM_CLASSES,):
                raise ValueError(f"Expected 8 thresholds, got shape {thr.shape}")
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
    yt = (np.asarray(y_true) >= 0.5).astype(np.int32)
    yp = (np.asarray(y_pred) >= 0.5).astype(np.int32)
    if yt.shape != yp.shape or yt.ndim != 2 or yt.shape[1] != NUM_CLASSES:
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


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    split_name: str = "val",
    corpus: WaferCorpus | None = None,
    batch_size: int = 256,
    device: str | None = None,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Evaluate a saved `best.pth` checkpoint across all 3 mandatory decode modes (SPEC v2.2 §5.2)."""
    ckpt_file = resolve_data_path(checkpoint_path)
    run_dir = ckpt_file.parent
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)

    arch = ckpt["arch"]
    exp_id = ckpt["experiment_id"]
    cfg = ckpt.get("config", {})
    split_rel = cfg.get("split_path", "splits/standard.json")
    split_file = REPO_ROOT / split_rel if not Path(split_rel).is_absolute() else Path(split_rel)
    split_data = json.loads(split_file.read_text(encoding="utf-8"))

    if corpus is None:
        corpus = load_data(cfg.get("data_path", "data/raw.npz"))

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(arch).to(dev)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    # Load or fit validation thresholds strictly on validation split
    thr_file = run_dir / "thresholds.json"
    if thr_file.exists():
        thr_info = json.loads(thr_file.read_text(encoding="utf-8"))
    else:
        val_ds = WaferDataset.from_split(corpus, split_data["val_ids"])
        val_logits, val_y, _ = infer_split_logits(model, val_ds, batch_size=batch_size, device=dev)
        thr_info = fit_val_thresholds(
            val_y,
            val_logits,
            pos_weight=ckpt.get("pos_weight"),
            loss_name=cfg.get("loss", "weighted_bce"),
        )
        thr_info["checkpoint_path"] = str(ckpt_file)
        if save_outputs:
            thr_file.write_text(json.dumps(thr_info, indent=2, ensure_ascii=False), encoding="utf-8")

    thresholds = thr_info["thresholds"]
    id_key = f"{split_name}_ids"
    if id_key not in split_data:
        raise ValueError(f"Split '{split_name}' not found in {split_file}")

    eval_ds = WaferDataset.from_split(corpus, split_data[id_key])
    logits, y_true, sample_ids = infer_split_logits(model, eval_ds, batch_size=batch_size, device=dev)
    probs = sigmoid(logits)
    macro_ap, valid_ap_classes = compute_macro_ap(y_true, logits, require_valid=False)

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

    if save_outputs:
        suffix = "" if split_name == "test" else f"_{split_name}"
        # Append or write split-specific CSVs plus unified metrics.csv / per_class.csv
        df_m = pd.DataFrame(metrics_rows)
        df_pc = pd.DataFrame(per_class_rows)
        df_m.to_csv(run_dir / f"metrics_{split_name}.csv", index=False)
        df_pc.to_csv(run_dir / f"per_class_{split_name}.csv", index=False)

        # Keep combined metrics.csv & per_class.csv updated across val/test
        for base_name, new_df in (("metrics.csv", df_m), ("per_class.csv", df_pc)):
            combined_path = run_dir / base_name
            if combined_path.exists():
                old_df = pd.read_csv(combined_path)
                old_df = old_df[old_df["split"] != split_name]
                merged_df = pd.concat([old_df, new_df], ignore_index=True)
            else:
                merged_df = new_df
            merged_df.to_csv(combined_path, index=False)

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
        pd.DataFrame(pred_records).to_csv(run_dir / f"predictions{suffix}.csv", index=False)

    return {
        "experiment_id": exp_id,
        "split": split_name,
        "macro_ap": macro_ap,
        "valid_ap_classes": valid_ap_classes,
        "thresholds": thresholds,
        "modes": summary_by_mode,
        "run_dir": str(run_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified multi-label wafer evaluation")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best.pth")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    res = evaluate_checkpoint(args.checkpoint, split_name=args.split, batch_size=args.batch_size)
    raw_m = res["modes"]["raw"]
    thr_m = res["modes"]["val_threshold"]
    con_m = res["modes"]["val_threshold+constraint"]
    print(
        f"[{res['experiment_id']} | {args.split}] Macro-AP={res['macro_ap']:.4f} | "
        f"EMR raw={raw_m['emr']:.4f}, thr={thr_m['emr']:.4f}, thr+con={con_m['emr']:.4f} | "
        f"Macro-F1 raw={raw_m['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
