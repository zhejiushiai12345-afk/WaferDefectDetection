"""Zero-GPU Statistical Rigor Audit (Post-Review T3 + Round-3 Hardening).

Reads frozen/diagnostic predictions, metadata, and manifests strictly read-only
(never touches `frozen_registry.json`, `diagnostic_registry.json`, Drive checkpoints,
or historical CSVs) and writes reproducible supplemental tables under:
    results/error_analysis/statistical_audit/

All integrity checks use explicit exceptions (never `assert`), ensuring identical
verification behavior under `python -O`.

Outputs:
1. `dedup_order34_summary.csv`:
   Record-level (n=1,700) vs unique-matrix (n=1,600; identical to 16-class equal-weight mean)
   EMR, 8-class vs 6-supported-class Macro-F1, NF/R FP count, worst/best combo EMR,
   and exact verification against archived `metrics_test.csv`.
2. `dedup_order34_per_combo.csv`:
   14 models x 3 decode modes x 16 unique high-order combos (exact n=100 per class).
3. `dedup_paired_bootstrap_ci.csv`:
   Fixed-model paired Bootstrap 95% CIs (both unstratified and 16-combo stratified,
   seed=42, B=100,000), 16-combo win/tie/loss, leave-one-combo-out min/max, full-precision
   exact two-sided McNemar p-values, and 20-test Holm-adjusted p-values.
4. `augmentation_exposure_and_donor_coverage.csv`:
   Pool proportions, verified full-epoch and best-step (`selected`) draw counts & S label mass
   via training-identical DataLoader replay, provenance-checked ordered manifest fingerprints,
   logged vs reconstructed draw flags, and single-S donor coverage.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import precision_recall_fscore_support

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import LABEL_ORDER, NUM_CLASSES
from src.augment import compute_pairs_fingerprint
from src.dataset import load_data, verify_split_integrity
from src.evaluate import DECODE_MODES
from src.archive import read_predictions, read_run_metadata, read_test_metrics, registered_runs, verify_document, verify_run_file
from src.paths import write_audit_tables

ALL_MODELS_ORDERED: list[tuple[str, str]] = [
    ("A1", "frozen"),
    ("A2", "frozen"),
    ("A3", "frozen"),
    ("A4", "frozen"),
    ("A5", "frozen"),
    ("B1", "frozen"),
    ("B2", "frozen"),
    ("B3", "frozen"),
    ("B4", "frozen"),
    ("B5", "frozen"),
    ("B2_real_resample", "diagnostic"),
    ("B6_local_s5", "diagnostic"),
    ("B6_local_all13", "diagnostic"),
    ("B6_full_or_all13", "diagnostic"),
]

BOOTSTRAP_PAIRS: list[tuple[str, str]] = [
    ("B6_local_all13", "B6_full_or_all13"),
    ("B6_full_or_all13", "B2"),
    ("B6_local_all13", "B2"),
    ("B6_local_s5", "B2_real_resample"),
    ("B2_real_resample", "B1"),
    ("B6_local_s5", "B1"),
    ("B4", "B1"),
    ("B6_local_all13", "B2_real_resample"),
    ("B3", "B2"),
    ("A2", "A1"),
]

def _require(cond: bool, msg: str) -> None:
    """Explicit runtime guard (never stripped under `python -O`)."""
    if not cond:
        raise ValueError(msg)


def _exact_mcnemar_p(b_cnt: int, c_cnt: int) -> float:
    n = b_cnt + c_cnt
    if n == 0:
        return 1.0
    return float(binomtest(min(b_cnt, c_cnt), n, p=0.5, alternative="two-sided").pvalue)


def _holm_adjust(p_values: list[float]) -> list[float]:
    """Compute step-down Holm-Bonferroni adjusted p-values across a family of tests."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, pval) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(pval))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def _macro_f1_all8_and_supported(yt: np.ndarray, yp: np.ndarray) -> tuple[float, float, int]:
    _, _, f1, _ = precision_recall_fscore_support(yt, yp, average=None, zero_division=0)
    sup = (yt == 1).sum(axis=0) > 0
    return float(np.mean(f1)), float(np.mean(f1[sup])), int(sup.sum())


def _paired_bootstrap_ci(
    ok_a: np.ndarray,
    ok_b: np.ndarray,
    n_bootstrap: int = 100_000,
    seed: int = 42,
    chunk_size: int = 10_000,
) -> tuple[float, float]:
    """Paired percentile Bootstrap 95% CI (in percentage points) for EMR(A) - EMR(B)."""
    diff = ok_a.astype(np.int8) - ok_b.astype(np.int8)
    n = len(diff)
    p_pos = float((diff == 1).sum()) / n
    p_neg = float((diff == -1).sum()) / n
    p_zero = max(0.0, 1.0 - p_pos - p_neg)
    probs = np.array([p_pos, p_neg, p_zero], dtype=np.float64)
    probs /= probs.sum()

    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_bootstrap, dtype=np.float64)
    pos = 0
    while pos < n_bootstrap:
        m = min(chunk_size, n_bootstrap - pos)
        draws = rng.multinomial(n, probs, size=m)
        boot_diffs[pos : pos + m] = (draws[:, 0] - draws[:, 1]) / n * 100.0
        pos += m

    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    return float(lo), float(hi)


def _stratified_paired_bootstrap_ci(
    ok_a: np.ndarray,
    ok_b: np.ndarray,
    combo_labels: list[str],
    n_bootstrap: int = 100_000,
    seed: int = 42,
    chunk_size: int = 10_000,
) -> tuple[float, float]:
    """16-combo stratified paired percentile Bootstrap 95% CI (resampling within each combo)."""
    diff = ok_a.astype(np.int8) - ok_b.astype(np.int8)
    n_total = len(diff)
    strata: list[tuple[int, np.ndarray]] = []
    for fc in sorted(set(combo_labels)):
        idxs = [i for i, c in enumerate(combo_labels) if c == fc]
        sub = diff[idxs]
        n_c = len(sub)
        p_pos = float((sub == 1).sum()) / n_c
        p_neg = float((sub == -1).sum()) / n_c
        p_zero = max(0.0, 1.0 - p_pos - p_neg)
        probs = np.array([p_pos, p_neg, p_zero], dtype=np.float64)
        probs /= probs.sum()
        strata.append((n_c, probs))

    rng = np.random.default_rng(seed)
    boot_diffs = np.zeros(n_bootstrap, dtype=np.float64)
    pos = 0
    while pos < n_bootstrap:
        m = min(chunk_size, n_bootstrap - pos)
        acc = np.zeros(m, dtype=np.float64)
        for n_c, probs in strata:
            draws = rng.multinomial(n_c, probs, size=m)
            acc += (draws[:, 0] - draws[:, 1])
        boot_diffs[pos : pos + m] = acc / n_total * 100.0
        pos += m

    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    return float(lo), float(hi)


def _recover_verified_budget(run_dir: Path, meta: dict[str, Any]) -> dict[str, Any]:
    """Cross-check exact fixed-step execution. A configured cap cannot prove completed work."""
    cfg_path, log_path = run_dir / "config.json", run_dir / "train_log.csv"
    if not cfg_path.is_file() or not log_path.is_file():
        raise ValueError(f"Cannot verify training budget for '{run_dir}': need config.json and train_log.csv")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    log = pd.read_csv(log_path)
    _require(not log.empty and {"step", "is_best"}.issubset(log), f"Incomplete training log in {run_dir}")
    steps = log["step"]
    flags = log["is_best"]
    _require(steps.dtype.kind in "iu" and steps.is_unique and steps.is_monotonic_increasing
             and steps.iloc[0] > 0 and flags.isin([0, 1]).all() and flags.iloc[0] == 1,
             f"Invalid steps or best flags in {log_path}")
    actual = int(steps.iloc[-1])
    best = int(steps[flags == 1].iloc[-1])
    if "val_macro_ap" in log:
        ap = log["val_macro_ap"].to_numpy(dtype=float)
        _require(np.isfinite(ap).all() and ((ap >= 0) & (ap <= 1)).all()
                 and float(ap.max()) - float(ap[steps.to_numpy() == best][0]) <= 1.01e-6,
                 f"Best step conflicts with validation Macro-AP in {log_path}")
    values = {"seed": cfg.get("seed"), "batch_size": cfg.get("batch_size"),
              "actual_steps": actual, "best_step": best}
    for key, value in values.items():
        _require(type(value) is int and value >= (0 if key == "seed" else 1),
                 f"Cannot verify training budget: invalid {key} in {run_dir}")
        if meta.get(key) is not None:
            _require(type(meta[key]) is int and meta[key] == value, f"Budget {key} mismatch in {run_dir}")
    for source in (cfg, meta):
        if source.get("max_steps") is not None:
            _require(source["max_steps"] == actual, f"Fixed-step log ends before/after max_steps in {run_dir}")
    interval = cfg.get("eval_interval")
    if interval is not None:
        _require(type(interval) is int and interval > 0 and list(steps) == [*range(interval, actual, interval), actual],
                 f"Missing or unexpected evaluation step in {log_path}")
    pointer = run_dir / "latest_best.json"
    if pointer.exists():
        idx = json.loads(pointer.read_text(encoding="utf-8"))
        _require(idx.get("best_step") == best and idx.get("snapshot_rel") == f"snapshots/step_{best:06d}",
                 f"Best snapshot conflicts with training log in {run_dir}")
    fallback = any(meta.get(key) is None for key in values)
    return {**values, "budget_source": "config_and_train_log" if fallback else "metadata"}


def _replay_group_b_training_draws(
    raw_y: np.ndarray,
    aug_y: np.ndarray | None,
    *,
    seed: int = 42,
    max_steps: int = 2130,
    batch_size: int = 128,
    raw_ids: list[str] | None = None,
    aug_ids: list[str] | None = None,
    snapshot_step: int | None = None,
    return_batches: bool = False,
) -> dict[str, Any] | tuple[int, int, np.ndarray]:
    """Deterministically replay the exact `src/train.py` epoch-draw & DataLoader loop.

    When `snapshot_step` is None and `return_batches` is False, returns `(raw_drawn, aug_drawn, label_mass)`
    for backward compatibility. Otherwise returns a detailed dict with optional selected-step snapshot
    and per-batch sample IDs & label tensors.
    """
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    n_raw = len(raw_y)
    n_aug = 0 if aug_y is None else len(aug_y)
    total_pool = n_raw + n_aug

    rng = np.random.default_rng(seed)
    global_step = 0
    epoch_idx = 0
    raw_drawn = 0
    aug_drawn = 0
    label_mass = np.zeros(NUM_CLASSES, dtype=np.float64)
    selected_snap: dict[str, Any] | None = None
    batches_trace: list[dict[str, Any]] = []

    while global_step < max_steps:
        epoch_idx += 1
        chosen = rng.choice(total_pool, size=n_raw, replace=False)
        g_torch = torch.Generator()
        g_torch.manual_seed(seed + epoch_idx)
        ep_ds = TensorDataset(torch.from_numpy(chosen.astype(np.int64)))
        loader = DataLoader(ep_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=g_torch)

        for (batch_pool_t,) in loader:
            if global_step >= max_steps:
                break
            batch_pool_idx = batch_pool_t.numpy()
            is_raw = batch_pool_idx < n_raw
            raw_idxs = batch_pool_idx[is_raw]
            aug_idxs = batch_pool_idx[~is_raw] - n_raw

            raw_drawn += int(len(raw_idxs))
            aug_drawn += int(len(aug_idxs))
            if len(raw_idxs) > 0:
                label_mass += raw_y[raw_idxs].sum(axis=0)
            if len(aug_idxs) > 0 and aug_y is not None:
                label_mass += aug_y[aug_idxs].sum(axis=0)
            global_step += 1

            if return_batches:
                b_ids: list[str] = []
                b_ys: list[np.ndarray] = []
                for p_idx in batch_pool_idx.tolist():
                    if p_idx < n_raw:
                        b_ids.append(raw_ids[p_idx] if raw_ids is not None else f"raw_{p_idx}")
                        b_ys.append(raw_y[p_idx])
                    else:
                        a_idx = p_idx - n_raw
                        b_ids.append(aug_ids[a_idx] if aug_ids is not None else f"aug_{a_idx}")
                        b_ys.append(aug_y[a_idx] if aug_y is not None else np.zeros(NUM_CLASSES))
                batches_trace.append(
                    {
                        "step": global_step,
                        "epoch": epoch_idx,
                        "sample_ids": b_ids,
                        "labels": np.asarray(b_ys, dtype=np.float64),
                        "is_aug": (~is_raw).astype(np.int32),
                    }
                )

            if snapshot_step is not None and global_step == snapshot_step:
                selected_snap = {
                    "step": global_step,
                    "epoch": epoch_idx,
                    "raw_drawn": raw_drawn,
                    "aug_drawn": aug_drawn,
                    "label_mass": label_mass.copy(),
                }

    if snapshot_step is None and not return_batches:
        return raw_drawn, aug_drawn, label_mass

    return {
        "raw_drawn": raw_drawn,
        "aug_drawn": aug_drawn,
        "label_mass": label_mass,
        "selected": selected_snap,
        "batches": batches_trace,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    _require(len(rows) > 0, f"Manifest '{path}' is empty")
    return rows


def run_audit(
    out_dir: Path | None = None,
    n_bootstrap: int = 100_000,
    repo_root: Path | None = None,
    results_root: Path | None = None,
    manifests_root: Path | None = None,
) -> dict[str, Path]:
    _require(type(n_bootstrap) is int and n_bootstrap > 0, "bootstrap must be a positive integer")
    r_root = Path(repo_root) if repo_root is not None else REPO_ROOT
    m_root = Path(manifests_root) if manifests_root is not None else r_root
    if out_dir is not None:
        target_dir = Path(out_dir)
    elif n_bootstrap == 100_000:
        target_dir = r_root / "results" / "error_analysis" / "statistical_audit"
    else:
        target_dir = r_root / "results" / "error_analysis" / f"statistical_audit_custom_B{n_bootstrap}"

    corpus = load_data()
    std_file = r_root / "splits" / "standard.json"
    cg_file = r_root / "splits" / "comp_gen.json"
    std = json.loads(std_file.read_text(encoding="utf-8"))
    cg = json.loads(cg_file.read_text(encoding="utf-8"))
    verify_split_integrity(corpus, std, split_file=std_file)
    verify_split_integrity(corpus, cg, split_file=cg_file, require_parent=True)

    reg_map = registered_runs(r_root, results_root=results_root)
    expected_test_ids = [str(s) for s in std["test_ids"]]
    expected_test_idxs = [corpus.id_to_index[sid] for sid in expected_test_ids]
    expected_test_y = corpus.y[expected_test_idxs].astype(np.int32)

    # Load & provenance-verify predictions, metadata, and archived metrics_test.csv for all 14 models
    preds_by_model: dict[str, dict[str, np.ndarray]] = {}
    meta_by_model: dict[str, dict[str, Any]] = {}
    archived_emr: dict[tuple[str, str], float] = {}
    budgets: dict[str, dict[str, Any]] = {}

    for exp_id, expected_tier in ALL_MODELS_ORDERED:
        _require(exp_id in reg_map, f"Missing model '{exp_id}' in registries")
        tier, run_dir, rel_run = reg_map[exp_id]
        _require(tier == expected_tier, f"Registry tier mismatch for {exp_id}: got {tier}, expected {expected_tier}")

        split = std if exp_id.startswith("A") else cg
        meta = read_run_metadata(run_dir, rel_run, corpus, split)
        meta_by_model[exp_id] = meta
        budgets[exp_id] = _recover_verified_budget(run_dir, meta)
        verify_run_file(rel_run, run_dir / "train_log.csv")
        df_m = read_test_metrics(run_dir, rel_run)
        _, _, preds_by_model[exp_id] = read_predictions(run_dir, rel_run, "test", corpus, expected_test_ids)
        for mode in DECODE_MODES:
            sub = df_m[(df_m["variant"] == mode) & (df_m["group"] == "order_3_4")]
            _require(len(sub) == 1, f"Expected single order_3_4 row in metrics_test.csv for {exp_id}/{mode}")
            archived_emr[(exp_id, mode)] = float(sub["emr"].iloc[0])

    orders = np.array([int(corpus.orders[i]) for i in expected_test_idxs], dtype=np.int32)
    fine_classes = [corpus.fine_classes[i] for i in expected_test_idxs]
    hashes = [corpus.matrix_hashes[i] for i in expected_test_idxs]

    seen_hashes: set[str] = set()
    is_unique = np.zeros(len(expected_test_idxs), dtype=bool)
    for pos, h in enumerate(hashes):
        if h not in seen_hashes:
            seen_hashes.add(h)
            is_unique[pos] = True

    mask_o34_raw = orders >= 3
    mask_o34_uniq = mask_o34_raw & is_unique
    _require(int(mask_o34_raw.sum()) == 1700, f"Expected 1700 raw order_3_4 records, got {int(mask_o34_raw.sum())}")
    _require(int(mask_o34_uniq.sum()) == 1600, f"Expected 1600 unique order_3_4 matrices, got {int(mask_o34_uniq.sum())}")

    uniq_o34_pos = np.where(mask_o34_uniq)[0]
    uniq_fc_counts = Counter(fine_classes[p] for p in uniq_o34_pos)
    _require(len(uniq_fc_counts) == 16, f"Expected 16 high-order classes, got {len(uniq_fc_counts)}")
    _require(set(uniq_fc_counts.values()) == {100}, f"Expected exact 100 unique wafers per class, got {uniq_fc_counts}")

    # 1. Summary & 2. Per-combo tables
    summary_rows: list[dict[str, Any]] = []
    per_combo_rows: list[dict[str, Any]] = []

    for exp_id, tier in ALL_MODELS_ORDERED:
        for mode in DECODE_MODES:
            yp_all = preds_by_model[exp_id][mode]
            yt_raw = expected_test_y[mask_o34_raw]
            yp_raw = yp_all[mask_o34_raw]
            yt_u = expected_test_y[mask_o34_uniq]
            yp_u = yp_all[mask_o34_uniq]

            emr_raw = float(np.all(yt_raw == yp_raw, axis=1).mean())
            emr_u = float(np.all(yt_u == yp_u, axis=1).mean())
            arch_val = archived_emr[(exp_id, mode)]
            matches_csv = bool(abs(emr_raw - arch_val) < 1e-6)
            _require(matches_csv, f"EMR mismatch vs metrics_test.csv for {exp_id}/{mode}: {emr_raw} vs {arch_val}")

            f1_all8_raw, f1_sup6_raw, n_sup_raw = _macro_f1_all8_and_supported(yt_raw, yp_raw)
            f1_all8_u, f1_sup6_u, n_sup_u = _macro_f1_all8_and_supported(yt_u, yp_u)
            _require(n_sup_raw == 6 and n_sup_u == 6, f"Expected 6 supported classes on order_3_4 for {exp_id}/{mode}")

            nfr_fp_raw = int((yp_raw[:, 5] == 1).sum() + (yp_raw[:, 7] == 1).sum())
            nfr_fp_u = int((yp_u[:, 5] == 1).sum() + (yp_u[:, 7] == 1).sum())
            _require(
                nfr_fp_raw == 0 and nfr_fp_u == 0,
                f"Unexpected NF/R FP on order_3_4 for {exp_id}/{mode}: raw={nfr_fp_raw}, uniq={nfr_fp_u}",
            )

            combo_emrs: dict[str, float] = {}
            for fc in sorted(uniq_fc_counts.keys()):
                c_pos = [p for p in uniq_o34_pos if fine_classes[p] == fc]
                yt_c = expected_test_y[c_pos]
                yp_c = yp_all[c_pos]
                c_emr = float(np.all(yt_c == yp_c, axis=1).mean())
                combo_emrs[fc] = c_emr
                per_combo_rows.append(
                    {
                        "experiment": exp_id,
                        "registry_tier": tier,
                        "decode_mode": mode,
                        "order": int(yt_c[0].sum()),
                        "fine_class": fc,
                        "n_unique": len(c_pos),
                        "emr_unique": round(c_emr, 6),
                        "fn_S": int(((yt_c[:, 6] == 1) & (yp_c[:, 6] == 0)).sum()),
                        "fn_L": int(((yt_c[:, 4] == 1) & (yp_c[:, 4] == 0)).sum()),
                    }
                )

            eq_weight_emr = float(np.mean(list(combo_emrs.values())))
            _require(abs(emr_u - eq_weight_emr) < 1e-12, "Unique EMR must equal 16-class equal-weight mean")

            worst_fc = min(combo_emrs, key=lambda k: (combo_emrs[k], k))
            best_fc = max(combo_emrs, key=lambda k: (combo_emrs[k], k))

            summary_rows.append(
                {
                    "experiment": exp_id,
                    "registry_tier": tier,
                    "decode_mode": mode,
                    "n_raw_records": 1700,
                    "emr_raw_records": round(emr_raw, 6),
                    "archived_metrics_test_emr": round(arch_val, 6),
                    "matches_archived_csv": matches_csv,
                    "n_unique_matrices": 1600,
                    "emr_unique_matrices_eq16": round(emr_u, 6),
                    "delta_unique_minus_raw_pp": round((emr_u - emr_raw) * 100.0, 4),
                    "macro_f1_all8_raw": round(f1_all8_raw, 6),
                    "macro_f1_supported6_raw": round(f1_sup6_raw, 6),
                    "macro_f1_all8_unique": round(f1_all8_u, 6),
                    "macro_f1_supported6_unique": round(f1_sup6_u, 6),
                    "supported_class_count": 6,
                    "order34_nfr_fp_raw": nfr_fp_raw,
                    "order34_nfr_fp_unique": nfr_fp_u,
                    "worst_combo_name": worst_fc,
                    "worst_combo_emr": round(combo_emrs[worst_fc], 6),
                    "best_combo_name": best_fc,
                    "best_combo_emr": round(combo_emrs[best_fc], 6),
                }
            )

    # 3. Paired Bootstrap CIs (unstratified + 16-combo stratified) & Holm-adjusted McNemar p-values
    boot_rows: list[dict[str, Any]] = []
    yt_u = expected_test_y[mask_o34_uniq]
    uniq_combo_labels = [fine_classes[p] for p in uniq_o34_pos]
    sorted_combos = sorted(uniq_fc_counts.keys())

    for mode in ("raw", "val_threshold+constraint"):
        for model_a, model_b in BOOTSTRAP_PAIRS:
            ok_a = np.all(preds_by_model[model_a][mode][mask_o34_uniq] == yt_u, axis=1)
            ok_b = np.all(preds_by_model[model_b][mode][mask_o34_uniq] == yt_u, axis=1)
            a_only = int((ok_a & ~ok_b).sum())
            b_only = int((~ok_a & ok_b).sum())
            diff_pp = float((ok_a.mean() - ok_b.mean()) * 100.0)
            ci_lo, ci_hi = _paired_bootstrap_ci(ok_a, ok_b, n_bootstrap=n_bootstrap, seed=42)
            s_lo, s_hi = _stratified_paired_bootstrap_ci(
                ok_a, ok_b, uniq_combo_labels, n_bootstrap=n_bootstrap, seed=42
            )

            # Per-combo win/tie/loss and leave-one-combo-out delta range
            c_better = c_tie = c_worse = 0
            loco_deltas: list[float] = []
            for fc in sorted_combos:
                in_c = np.array([lbl == fc for lbl in uniq_combo_labels], dtype=bool)
                d_c = float(ok_a[in_c].mean() - ok_b[in_c].mean())
                if d_c > 1e-12:
                    c_better += 1
                elif d_c < -1e-12:
                    c_worse += 1
                else:
                    c_tie += 1
                loco_deltas.append(float((ok_a[~in_c].mean() - ok_b[~in_c].mean()) * 100.0))

            boot_rows.append(
                {
                    "decode_mode": mode,
                    "model_a": model_a,
                    "model_b": model_b,
                    "n_unique": 1600,
                    "emr_a_unique": round(float(ok_a.mean()), 6),
                    "emr_b_unique": round(float(ok_b.mean()), 6),
                    "diff_a_minus_b_pp": round(diff_pp, 4),
                    "ci95_low_pp": round(ci_lo, 4),
                    "ci95_high_pp": round(ci_hi, 4),
                    "stratified_ci95_low_pp": round(s_lo, 4),
                    "stratified_ci95_high_pp": round(s_hi, 4),
                    "ci_crosses_zero": bool(ci_lo <= 0.0 <= ci_hi),
                    "a_only_ok": a_only,
                    "b_only_ok": b_only,
                    "net_diff_unique": a_only - b_only,
                    "combos_better": c_better,
                    "combos_tie": c_tie,
                    "combos_worse": c_worse,
                    "leave_one_combo_out_min_pp": round(min(loco_deltas), 4),
                    "leave_one_combo_out_max_pp": round(max(loco_deltas), 4),
                    "mcnemar_exact_p_unique": _exact_mcnemar_p(a_only, b_only),
                    "holm_adjusted_p_20": 0.0,
                    "n_bootstrap": n_bootstrap,
                    "bootstrap_seed": 42,
                    "uncertainty_scope": "fixed_model_sample_bootstrap_only",
                    "multiple_testing_note": "unadjusted_per_pair_95pct_ci_and_exact_p_with_holm20_ref",
                }
            )

    holm_ps = _holm_adjust([float(r["mcnemar_exact_p_unique"]) for r in boot_rows])
    for r, hp in zip(boot_rows, holm_ps):
        r["holm_adjusted_p_20"] = hp

    # 4. Augmentation exposure (full 30-epoch + selected best_step), provenance-checked manifests & S-donor coverage
    cg_train_ids = cg["train_ids"]
    cg_train_idxs = [corpus.id_to_index[sid] for sid in cg_train_ids]
    raw_y_b = corpus.y[cg_train_idxs]
    single_s_train_total = sum(1 for i in cg_train_idxs if corpus.fine_classes[i] == "S")
    _require(single_s_train_total == 800, f"Expected 800 single-S wafers in comp_gen.train, got {single_s_train_total}")

    b_models_meta: list[tuple[str, str | None, str]] = [
        ("B1", None, "none"),
        ("B2", "synthetic/pairs.jsonl", "union_hard"),
        ("B3", "synthetic/pairs.jsonl", "union_hard"),
        ("B4", "synthetic/b4_mixup_pairs.jsonl", "soft_mix"),
        ("B5", "synthetic/b5_cutmix_pairs.jsonl", "soft_mix"),
        ("B2_real_resample", "synthetic/b2_real_resample_pairs.jsonl", "real_resample"),
        ("B6_local_s5", "synthetic/local_transplant_s5_pairs.jsonl", "local_transplant"),
        ("B6_local_all13", "synthetic/local_transplant_all13_pairs.jsonl", "local_transplant"),
        ("B6_full_or_all13", "synthetic/local_transplant_all13_pairs.jsonl", "local_transplant"),
    ]

    exposure_rows: list[dict[str, Any]] = []
    for exp_id, manifest_rel, kind in b_models_meta:
        tier, run_dir, _ = reg_map[exp_id]
        meta = meta_by_model[exp_id]
        budget = budgets[exp_id]

        aug_y: np.ndarray | None = None
        unique_s_donors: int | None = None
        n_aug_pool = 0
        union_order_counts = {0: 0, 1: 0, 2: 0}
        manifest_fp = ""

        if manifest_rel is not None:
            m_path = m_root / manifest_rel
            _require(m_path.exists(), f"Missing manifest '{m_path}' for {exp_id}")
            recs = _load_jsonl(m_path)
            manifest_fp = compute_pairs_fingerprint(recs)

            meta_pfp = meta.get("pairs_fingerprint")
            _require(
                bool(meta_pfp),
                f"Augmented run {exp_id} metadata is missing 'pairs_fingerprint' required for ordered manifest check",
            )
            _require(
                str(meta_pfp) == manifest_fp,
                f"Ordered pairs_fingerprint mismatch for {exp_id}: metadata={meta_pfp} vs manifest '{m_path}'={manifest_fp}",
            )

            verify_document(manifest_rel, recs)
            n_aug_pool = len(recs)
            if kind == "real_resample":
                idxs = [corpus.id_to_index[str(r["source_id"])] for r in recs]
                aug_y = corpus.y[idxs]
                union_order_counts[2] = n_aug_pool
            elif kind == "soft_mix":
                aug_y = np.asarray([r["label"] for r in recs], dtype=np.float64)
                for r in recs:
                    ia = corpus.id_to_index[str(r["source_id_a"])]
                    ib = corpus.id_to_index[str(r["source_id_b"])]
                    u_ord = int(np.logical_or(corpus.y[ia] >= 0.5, corpus.y[ib] >= 0.5).sum())
                    union_order_counts[u_ord] = union_order_counts.get(u_ord, 0) + 1
            else:
                aug_y = np.asarray([r["label"] for r in recs], dtype=np.float64)
                union_order_counts[2] = n_aug_pool
                if kind == "union_hard":
                    s_ids = {
                        str(r["source_id_b"]) if r.get("class_b") == "S" else str(r["source_id_a"])
                        for r in recs
                        if "S" in (r.get("class_a"), r.get("class_b"))
                    }
                    unique_s_donors = len(s_ids)
                elif kind == "local_transplant":
                    s_ids = {str(r["donor_id"]) for r in recs if r.get("donor_class") == "S"}
                    unique_s_donors = len(s_ids)
        else:
            _require(
                meta.get("pairs_fingerprint") in (None, ""),
                f"Unaugmented run {exp_id} unexpectedly records pairs_fingerprint={meta.get('pairs_fingerprint')}",
            )

        steps_per_epoch = math.ceil(len(raw_y_b) / budget["batch_size"])
        _require(
            budget["actual_steps"] % steps_per_epoch == 0,
            f"Expected full-epoch budget for {exp_id}, got steps={budget['actual_steps']} vs steps_per_epoch={steps_per_epoch}",
        )

        replay = _replay_group_b_training_draws(
            raw_y_b,
            aug_y,
            seed=budget["seed"],
            max_steps=budget["actual_steps"],
            batch_size=budget["batch_size"],
            snapshot_step=budget["best_step"],
        )
        _require(isinstance(replay, dict), f"Expected replay details for {exp_id}")
        raw_drawn_rep = int(replay["raw_drawn"])
        aug_drawn_rep = int(replay["aug_drawn"])
        cum_label_mass = replay["label_mass"]
        sel = replay["selected"]
        _require(sel is not None, f"Failed to capture selected best_step={budget['best_step']} snapshot for {exp_id}")

        for field, expected in (("raw_train_samples", len(raw_y_b)), ("generated_augmented_samples", n_aug_pool),
                                ("total_pool_samples", len(raw_y_b) + n_aug_pool),
                                ("raw_samples_drawn_total", raw_drawn_rep),
                                ("augmented_samples_drawn_total", aug_drawn_rep)):
            if meta.get(field) is not None:
                _require(type(meta[field]) is int and meta[field] == expected,
                         f"Replay {field} mismatch for {exp_id}: metadata={meta[field]}, replay={expected}")
        logged_aug = meta.get("augmented_samples_drawn_total")
        if exp_id == "B1":
            aug_draws_source = "not_applicable"
            aug_draws_val = 0
        elif logged_aug is not None:
            _require(
                int(logged_aug) == aug_drawn_rep,
                f"Replay mismatch for {exp_id}: logged={logged_aug}, replay={aug_drawn_rep}",
            )
            aug_draws_source = "logged"
            aug_draws_val = int(logged_aug)
        else:
            aug_draws_source = "reconstructed"
            aug_draws_val = int(aug_drawn_rep)

        sel_total_draws = int(sel["raw_drawn"] + sel["aug_drawn"])
        sel_s_mass = float(sel["label_mass"][LABEL_ORDER.index("S")])
        total_pool = len(raw_y_b) + n_aug_pool
        row: dict[str, Any] = {
            "experiment": exp_id,
            "registry_tier": tier,
            "pairs_fingerprint_verified": manifest_fp,
            "raw_train_pool": len(raw_y_b),
            "aug_pool_size": n_aug_pool,
            "total_pool_size": total_pool,
            "aug_pool_fraction": round(n_aug_pool / total_pool, 6),
            "budget_steps": budget["actual_steps"],
            "budget_full_epochs": budget["actual_steps"] // steps_per_epoch,
            "budget_source": budget["budget_source"],
            "best_step": budget["best_step"],
            "best_epoch": int(sel["epoch"]),
            "selected_raw_draws": int(sel["raw_drawn"]),
            "selected_aug_draws": int(sel["aug_drawn"]),
            "selected_cum_mass_S": round(sel_s_mass, 2),
            "selected_S_per_100_draws": round(sel_s_mass / max(sel_total_draws, 1) * 100.0, 4),
            "raw_draws_replay": raw_drawn_rep,
            "aug_draws_value": aug_draws_val,
            "aug_draws_source": aug_draws_source,
            "aug_manifest_union_order0": union_order_counts.get(0, 0),
            "aug_manifest_union_order1": union_order_counts.get(1, 0),
            "aug_manifest_union_order2": union_order_counts.get(2, 0),
            "unique_s_donors_used": unique_s_donors if unique_s_donors is not None else "",
            "single_s_train_total": single_s_train_total,
            "s_donor_coverage_pct": (
                round(unique_s_donors / single_s_train_total * 100.0, 2)
                if unique_s_donors is not None
                else ""
            ),
            "label_mass_source": "reconstructed_dataloader_replay_full_epochs",
            "total_positive_label_mass": round(float(cum_label_mass.sum()), 2),
        }
        for j, cls_name in enumerate(LABEL_ORDER):
            row[f"cum_mass_{cls_name}"] = round(float(cum_label_mass[j]), 2)
        exposure_rows.append(row)

    outputs = {
        "summary": target_dir / "dedup_order34_summary.csv",
        "per_combo": target_dir / "dedup_order34_per_combo.csv",
        "bootstrap": target_dir / "dedup_paired_bootstrap_ci.csv",
        "exposure": target_dir / "augmentation_exposure_and_donor_coverage.csv",
    }
    write_audit_tables({
        outputs["summary"]: pd.DataFrame(summary_rows).to_csv(index=False),
        outputs["per_combo"]: pd.DataFrame(per_combo_rows).to_csv(index=False),
        outputs["bootstrap"]: pd.DataFrame(boot_rows).to_csv(index=False),
        outputs["exposure"]: pd.DataFrame(exposure_rows).to_csv(index=False),
    }, canonical=r_root / "results/error_analysis/statistical_audit", default_run=n_bootstrap == 100_000)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-GPU statistical rigor audit (T3)")
    parser.add_argument("--bootstrap", type=int, default=100_000, help="Bootstrap resamples (default: 100000)")
    parser.add_argument("--out-dir", type=str, default=None, help="Optional independent output directory")
    args = parser.parse_args()
    outs = run_audit(out_dir=Path(args.out_dir) if args.out_dir else None, n_bootstrap=args.bootstrap)
    for k, p in outs.items():
        print(f"[OK] {k:10s} -> {p}")


if __name__ == "__main__":
    main()
