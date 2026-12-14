"""Zero-GPU Wafer Boundary Deviation & CPU Counterfactual Clipping Audit (Post-Review T5 + Round-3 Hardening).

Strictly read-only against frozen datasets, splits, registries, and checkpoints.
All integrity checks use explicit exceptions (never `assert`), ensuring identical
verification behavior under `python -O`.

Modes:
- Strict default (`diagnostic_mismatch_mode=False`): requires exact 8-dim prediction
  parity between CPU unclipped inference and archived predictions (`predictions_val.csv`
  / `predictions.csv`) before writing CSVs. Fails fast with exact sample mismatch details
  (e.g., B5 validation borderline L-label GPU-vs-CPU logit drift) without writing partial
  or misleading tables.
- Diagnostic mode (`--diagnostic-mismatch-mode`): still enforces strict checkpoint,
  threshold, ID, label, and fingerprint verification, records truthful computed booleans
  (`pre_clip_matches_archived_raw/con`), pairs unclipped vs clipped on the same CPU, and
  exports `pre_clip_archive_mismatches.csv` detailing every borderline discrepancy.

Custom `--models` (other than the default 5) or `--diagnostic-mismatch-mode` automatically
write to an isolated directory unless `--out-dir` is explicitly given, protecting standard
tables under `results/error_analysis/boundary_audit/`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import LABEL_ORDER, NUM_CLASSES
from src.dataset import encode, load_data, verify_split_integrity
from src.evaluate import decode_predictions, resolve_checkpoint_thresholds, sigmoid
from src.archive import load_checked_checkpoint, read_predictions, read_run_metadata, registered_runs, verify_run_file
from src.paths import write_audit_tables
from src.predict import load_checkpoint_bundle

ALL_14_MODELS: list[str] = [
    "A1", "A2", "A3", "A4", "A5",
    "B1", "B2", "B3", "B4", "B5",
    "B2_real_resample", "B6_local_s5", "B6_local_all13", "B6_full_or_all13",
]
DEFAULT_CLIP_MODELS: list[str] = ["A1", "B1", "B2", "B4", "B6_local_s5"]


def _require(cond: bool, msg: str) -> None:
    """Explicit runtime guard (never stripped under `python -O`)."""
    if not cond:
        raise ValueError(msg)


def _parse_vec_col(series: pd.Series) -> np.ndarray:
    return np.asarray([json.loads(x) for x in series], dtype=np.int32)


def _parse_float_col(series: pd.Series) -> np.ndarray:
    return np.asarray([json.loads(x) for x in series], dtype=np.float64)


def _infer_logits_cpu(model: torch.nn.Module, wafers: list[np.ndarray], batch_size: int = 128) -> np.ndarray:
    x_all = torch.from_numpy(np.stack([encode(w) for w in wafers], axis=0))
    chunks: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x_all), batch_size):
            logits = model(x_all[start : start + batch_size]).cpu().numpy()
            chunks.append(logits)
    return np.concatenate(chunks, axis=0)


def _collect_archive_mismatches(
    exp_id: str,
    split_label: str,
    pred_fname: str,
    sids: list[str],
    yt: np.ndarray,
    thresholds: np.ndarray,
    cpu_logits: np.ndarray,
    arch_logits: np.ndarray,
    arch_scores: np.ndarray,
    cpu_raw: np.ndarray,
    arch_raw: np.ndarray,
    cpu_con: np.ndarray,
    arch_con: np.ndarray,
) -> list[dict[str, Any]]:
    cpu_scores = sigmoid(cpu_logits).astype(np.float64)
    records: list[dict[str, Any]] = []
    for mode_name, pred_cpu, pred_arch in (
        ("raw", cpu_raw, arch_raw),
        ("val_threshold+constraint", cpu_con, arch_con),
    ):
        diff_mask = pred_cpu != pred_arch
        for i in range(len(sids)):
            if not diff_mask[i].any():
                continue
            for j in range(NUM_CLASSES):
                if not diff_mask[i, j]:
                    continue
                thr_j = 0.5 if mode_name == "raw" else float(thresholds[j])
                records.append(
                    {
                        "experiment": exp_id,
                        "split": split_label,
                        "archived_file": pred_fname,
                        "sample_id": sids[i],
                        "decode_mode": mode_name,
                        "label": LABEL_ORDER[j],
                        "y_true": int(yt[i, j]),
                        "archived_pred": int(pred_arch[i, j]),
                        "cpu_pred": int(pred_cpu[i, j]),
                        "archived_score": round(float(arch_scores[i, j]), 6),
                        "cpu_score": round(float(cpu_scores[i, j]), 6),
                        "threshold": round(thr_j, 6),
                        "archived_dist_to_thr": round(abs(float(arch_scores[i, j]) - thr_j), 6),
                        "cpu_dist_to_thr": round(abs(float(cpu_scores[i, j]) - thr_j), 6),
                        "abs_logit_diff": round(abs(float(cpu_logits[i, j]) - float(arch_logits[i, j])), 6),
                    }
                )
    return records


def run_audit(
    models_to_clip: list[str] | None = None,
    out_dir: Path | None = None,
    diagnostic_mismatch_mode: bool = False,
    repo_root: Path | None = None,
) -> dict[str, Path]:
    r_root = Path(repo_root) if repo_root is not None else REPO_ROOT
    clip_models = list(DEFAULT_CLIP_MODELS if models_to_clip is None else models_to_clip)
    _require(bool(clip_models) and len(clip_models) == len(set(clip_models))
             and set(clip_models) <= set(ALL_14_MODELS), "Unknown, duplicate or empty clipping model selection")
    is_default_run = (clip_models == DEFAULT_CLIP_MODELS) and (not diagnostic_mismatch_mode)

    if out_dir is not None:
        target_dir = Path(out_dir)
    elif is_default_run:
        target_dir = r_root / "results" / "error_analysis" / "boundary_audit"
    elif diagnostic_mismatch_mode:
        target_dir = r_root / "results" / "error_analysis" / "boundary_audit_diagnostic"
    else:
        target_dir = r_root / "results" / "error_analysis" / "boundary_audit_custom"

    corpus = load_data()
    std_file = r_root / "splits" / "standard.json"
    cg_file = r_root / "splits" / "comp_gen.json"
    std = json.loads(std_file.read_text(encoding="utf-8"))
    cg = json.loads(cg_file.read_text(encoding="utf-8"))
    verify_split_integrity(corpus, std, split_file=std_file)
    verify_split_integrity(corpus, cg, split_file=cg_file, require_parent=True)

    runs = registered_runs(r_root)

    # Reference circular valid mask v0 strictly from normal wafers in comp_gen.train
    cg_train_idxs = [corpus.id_to_index[sid] for sid in cg["train_ids"]]
    norm_tr_idxs = [i for i in cg_train_idxs if corpus.fine_classes[i] == "Normal"]
    _require(len(norm_tr_idxs) > 0, "No Normal wafers found in comp_gen.train")
    v0 = corpus.wafers[norm_tr_idxs[0]] != 0
    for i in norm_tr_idxs[1:]:
        _require(
            bool(np.array_equal(corpus.wafers[i] != 0, v0)),
            "Normal training wafers do not share single v0 mask",
        )

    # 1. Mask deviation summary: strictly separate 0 < d <= 4 vs d > 4
    splits_to_audit: list[tuple[str, list[int]]] = [
        ("comp_gen.train", cg_train_idxs),
        ("comp_gen.val", [corpus.id_to_index[sid] for sid in cg["val_ids"]]),
        ("standard.test", [corpus.id_to_index[sid] for sid in std["test_ids"]]),
    ]

    seen_h: set[str] = set()
    uniq_test_idxs: list[int] = []
    for sid in std["test_ids"]:
        idx = corpus.id_to_index[sid]
        h = corpus.matrix_hashes[idx]
        if h not in seen_h:
            seen_h.add(h)
            uniq_test_idxs.append(idx)
    uniq_o34_idxs = [i for i in uniq_test_idxs if corpus.orders[i] >= 3]
    splits_to_audit.append(("standard.test_order34_unique", uniq_o34_idxs))

    dev_rows: list[dict[str, Any]] = []
    for sp_name, idxs in splits_to_audit:
        d14_cnt = d14_has_s = 0
        d14_missing_inside_v0 = d14_extra_failed_outside_v0 = d14_extra_normal_outside_v0 = 0
        d14_hist = {1: 0, 2: 0, 3: 0, 4: 0}

        dgt4_cnt = dgt4_has_nfr = dgt4_nf_cnt = dgt4_r_cnt = 0
        dgt4_missing_inside_v0 = dgt4_extra_normal_outside_v0 = dgt4_extra_failed_outside_v0 = 0
        total_nfr = total_s = 0

        for idx in idxs:
            w = corpus.wafers[idx]
            v = w != 0
            has_s = bool(corpus.y[idx, 6] == 1)
            is_nf = bool(corpus.y[idx, 5] == 1)
            is_r = bool(corpus.y[idx, 7] == 1)
            has_nfr = is_nf or is_r
            total_s += int(has_s)
            total_nfr += int(has_nfr)

            extra_out = v & (~v0)
            miss_in = (~v) & v0
            d = int(extra_out.sum() + miss_in.sum())

            if 0 < d <= 4:
                d14_cnt += 1
                d14_has_s += int(has_s)
                d14_hist[d] = d14_hist.get(d, 0) + 1
                miss_px = int(miss_in.sum())
                ext_fail = int(((w == 2) & extra_out).sum())
                ext_norm = int(((w == 1) & extra_out).sum())
                d14_missing_inside_v0 += miss_px
                d14_extra_failed_outside_v0 += ext_fail
                d14_extra_normal_outside_v0 += ext_norm
                _require(has_s, f"Non-S sample with 0<d<=4 in {sp_name}: {corpus.sample_ids[idx]}")
                _require(miss_px == 0, f"Unexpected missing pixel inside v0 for 0<d<=4 in {sp_name}")
                _require(ext_norm == 0, f"Unexpected normal die outside v0 for 0<d<=4 in {sp_name}")
                _require(ext_fail == d, f"Expected all outside-v0 diffs to be wafer==2 for 0<d<=4 in {sp_name}")
            elif d > 4:
                dgt4_cnt += 1
                dgt4_has_nfr += int(has_nfr)
                dgt4_nf_cnt += int(is_nf)
                dgt4_r_cnt += int(is_r)
                dgt4_missing_inside_v0 += int(miss_in.sum())
                dgt4_extra_normal_outside_v0 += int(((w == 1) & extra_out).sum())
                dgt4_extra_failed_outside_v0 += int(((w == 2) & extra_out).sum())

        dev_rows.append(
            {
                "split": sp_name,
                "n_total": len(idxs),
                "total_with_S": total_s,
                "total_NF_or_R": total_nfr,
                "d_1_to_4_count": d14_cnt,
                "d_1_to_4_all_have_S": bool(d14_has_s == d14_cnt),
                "d_1_to_4_d1": d14_hist[1],
                "d_1_to_4_d2": d14_hist[2],
                "d_1_to_4_d3": d14_hist[3],
                "d_1_to_4_d4": d14_hist[4],
                "d_1_to_4_missing_inside_v0": d14_missing_inside_v0,
                "d_1_to_4_extra_failed_outside_v0": d14_extra_failed_outside_v0,
                "d_1_to_4_extra_normal_outside_v0": d14_extra_normal_outside_v0,
                "d_gt_4_count": dgt4_cnt,
                "d_gt_4_tp_nfr": dgt4_has_nfr,
                "d_gt_4_fp_nfr": dgt4_cnt - dgt4_has_nfr,
                "d_gt_4_fn_nfr": total_nfr - dgt4_has_nfr,
                "d_gt_4_nf_count": dgt4_nf_cnt,
                "d_gt_4_r_count": dgt4_r_cnt,
                "d_gt_4_missing_inside_v0": dgt4_missing_inside_v0,
                "d_gt_4_extra_normal_outside_v0": dgt4_extra_normal_outside_v0,
                "d_gt_4_extra_failed_outside_v0": dgt4_extra_failed_outside_v0,
            }
        )

    # 2. All 14 models group recall comparison on order 3+4 with S (raw & unique)
    group_rows: list[dict[str, Any]] = []
    expected_test_ids = [str(s) for s in std["test_ids"]]
    sids = expected_test_ids
    diffs = np.array([int(np.sum((corpus.wafers[corpus.id_to_index[s]] != 0) != v0)) for s in sids])
    ords = np.array([int(corpus.orders[corpus.id_to_index[s]]) for s in sids])
    seen_local: set[str] = set()
    uniq_mask = np.zeros(len(sids), dtype=bool)
    for pos, s in enumerate(sids):
        h = corpus.matrix_hashes[corpus.id_to_index[s]]
        if h not in seen_local:
            seen_local.add(h)
            uniq_mask[pos] = True

    test_frames = {}
    for exp_id in ALL_14_MODELS:
        _, run_dir, rel = runs[exp_id]
        split = std if exp_id.startswith("A") else cg
        read_run_metadata(run_dir, rel, corpus, split)
        frame, yt, predictions = read_predictions(run_dir, rel, "test", corpus, sids)
        if exp_id in clip_models:
            test_frames[exp_id] = frame
        pr, pc = predictions["raw"], predictions["val_threshold+constraint"]

        for scope_name, extra_mask in (("raw_records", np.ones(len(sids), dtype=bool)), ("unique_matrices", uniq_mask)):
            base = extra_mask & (ords >= 3) & (yt[:, 6] == 1)
            m0 = base & (diffs == 0)
            m14 = base & (diffs > 0) & (diffs <= 4)
            for mode_name, pred_arr in (("raw", pr), ("val_threshold+constraint", pc)):
                r0 = float((pred_arr[m0, 6] == 1).mean())
                r14 = float((pred_arr[m14, 6] == 1).mean())
                group_rows.append(
                    {
                        "experiment": exp_id,
                        "scope": scope_name,
                        "decode_mode": mode_name,
                        "n_d0": int(m0.sum()),
                        "n_d1_4": int(m14.sum()),
                        "s_recall_d0": round(r0, 6),
                        "s_recall_d1_4": round(r14, 6),
                        "diff_d1_4_minus_d0_pp": round((r14 - r0) * 100.0, 4),
                    }
                )

    # 3. CPU Counterfactual Clipping
    val_d14_sids = [
        sid for sid in cg["val_ids"] if 0 < int(np.sum((corpus.wafers[corpus.id_to_index[sid]] != 0) != v0)) <= 4
    ]
    _require(len(val_d14_sids) == 204, f"Expected 204 comp_gen.val samples with 0<d<=4, got {len(val_d14_sids)}")

    test_d14_sids = [
        corpus.sample_ids[idx]
        for idx in uniq_o34_idxs
        if corpus.y[idx, 6] == 1 and 0 < int(np.sum((corpus.wafers[idx] != 0) != v0)) <= 4
    ]
    _require(len(test_d14_sids) == 379, f"Expected 379 unique order3+4 S samples with 0<d<=4, got {len(test_d14_sids)}")

    def _prepare_pair_wafers(sids: list[str]) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
        orig, clip, ys = [], [], []
        for sid in sids:
            idx = corpus.id_to_index[sid]
            w = corpus.wafers[idx]
            wc = w.copy()
            wc[~v0] = 0
            orig.append(w)
            clip.append(wc)
            ys.append(corpus.y[idx])
        return orig, clip, np.asarray(ys, dtype=np.int32)

    val_orig, val_clip, val_y = _prepare_pair_wafers(val_d14_sids)
    test_orig, test_clip, test_y = _prepare_pair_wafers(test_d14_sids)

    clip_rows: list[dict[str, Any]] = []
    mismatch_rows: list[dict[str, Any]] = []

    for exp_id in clip_models:
        _, run_dir, rel = runs[exp_id]
        ckpt_path = run_dir / "best.pth"
        verify_run_file(rel, run_dir / "thresholds.json")
        split = std if exp_id.startswith("A") else cg
        val_frame, _, _ = read_predictions(run_dir, rel, "val", corpus, split["val_ids"])
        ckpt_raw = load_checked_checkpoint(ckpt_path)
        expected_split_fp = std["split_fingerprint"] if exp_id.startswith("A") else cg["split_fingerprint"]
        _require(
            str(ckpt_raw.get("experiment_id")) == exp_id,
            f"Checkpoint experiment_id mismatch for {exp_id}: got {ckpt_raw.get('experiment_id')}",
        )
        _require(
            str(ckpt_raw.get("dataset_fingerprint")) == corpus.dataset_fingerprint,
            f"Checkpoint dataset_fingerprint mismatch for {exp_id}",
        )
        _require(
            str(ckpt_raw.get("split_fingerprint")) == expected_split_fp,
            f"Checkpoint split_fingerprint mismatch for {exp_id}",
        )
        thr = resolve_checkpoint_thresholds(
            ckpt_raw,
            ckpt_path=ckpt_path,
            expected_dataset_fp=corpus.dataset_fingerprint,
            expected_split_fp=expected_split_fp,
        )

        bundle = load_checkpoint_bundle(ckpt_path, device="cpu")
        model = bundle["model"]

        for split_label, sids, orig_w, clip_w, yt, pred_fname in (
            ("comp_gen_val_d1_4", val_d14_sids, val_orig, val_clip, val_y, "predictions_val.csv"),
            ("test_order34_unique_d1_4", test_d14_sids, test_orig, test_clip, test_y, "predictions.csv"),
        ):
            df_arch = (val_frame if pred_fname == "predictions_val.csv" else test_frames[exp_id]).set_index("sample_id")
            missing_sids = [s for s in sids if s not in df_arch.index]
            _require(not missing_sids, f"Archived {pred_fname} for {exp_id} missing sample IDs: {missing_sids[:5]}")

            arch_yt = _parse_vec_col(df_arch.loc[sids, "y_true"])
            _require(
                bool(np.array_equal(arch_yt, yt)),
                f"Archived y_true mismatch in {pred_fname} for {exp_id} on {split_label}",
            )
            arch_raw = _parse_vec_col(df_arch.loc[sids, "pred_raw"])
            arch_con = _parse_vec_col(df_arch.loc[sids, "pred_val_threshold+constraint"])
            arch_logits = _parse_float_col(df_arch.loc[sids, "logits"])
            arch_scores = _parse_float_col(df_arch.loc[sids, "scores"])

            lo = _infer_logits_cpu(model, orig_w)
            lc = _infer_logits_cpu(model, clip_w)

            po_r = decode_predictions(lo, mode="raw")
            pc_r = decode_predictions(lc, mode="raw")
            po_c = decode_predictions(lo, mode="val_threshold+constraint", thresholds=thr)
            pc_c = decode_predictions(lc, mode="val_threshold+constraint", thresholds=thr)

            matches_raw = bool(np.array_equal(po_r, arch_raw))
            matches_con = bool(np.array_equal(po_c, arch_con))
            matches_both = bool(matches_raw and matches_con)

            cur_mismatches = _collect_archive_mismatches(
                exp_id, split_label, pred_fname, sids, yt, thr, lo, arch_logits, arch_scores, po_r, arch_raw, po_c, arch_con
            )
            mismatch_rows.extend(cur_mismatches)

            if not matches_both and not diagnostic_mismatch_mode:
                preview = "; ".join(
                    f"{m['sample_id']}[{m['decode_mode']}/{m['label']}: arch={m['archived_score']}->{m['archived_pred']}, "
                    f"cpu={m['cpu_score']}->{m['cpu_pred']}, thr={m['threshold']}]"
                    for m in cur_mismatches[:5]
                )
                raise ValueError(
                    f"Strict pre-clip archive parity failed for {exp_id} on {split_label} ({pred_fname}): "
                    f"matches_raw={matches_raw}, matches_con={matches_con}, mismatches={len(cur_mismatches)} "
                    f"({preview}). Re-run with --diagnostic-mismatch-mode to log discrepancies and evaluate same-CPU pairs."
                )

            n = len(sids)
            raw_s_bef = int(po_r[:, 6].sum())
            raw_s_aft = int(pc_r[:, 6].sum())
            raw_s_pos_to_neg = int(((po_r[:, 6] == 1) & (pc_r[:, 6] == 0)).sum())
            raw_s_neg_to_pos = int(((po_r[:, 6] == 0) & (pc_r[:, 6] == 1)).sum())
            raw_any_changed = int(np.any(po_r != pc_r, axis=1).sum())

            con_s_bef = int(po_c[:, 6].sum())
            con_s_aft = int(pc_c[:, 6].sum())
            con_s_pos_to_neg = int(((po_c[:, 6] == 1) & (pc_c[:, 6] == 0)).sum())
            con_s_neg_to_pos = int(((po_c[:, 6] == 0) & (pc_c[:, 6] == 1)).sum())
            con_any_changed = int(np.any(po_c != pc_c, axis=1).sum())

            con_emr_bef = int(np.all(po_c == yt, axis=1).sum())
            con_emr_aft = int(np.all(pc_c == yt, axis=1).sum())
            d_logit_s = lc[:, 6] - lo[:, 6]

            row_out: dict[str, Any] = {
                "split": split_label,
                "archived_file_checked": pred_fname,
                "experiment": exp_id,
                "n_samples": n,
                "pre_clip_matches_archived": matches_both,
                "pre_clip_matches_archived_raw": matches_raw,
                "pre_clip_matches_archived_con": matches_con,
                "pre_clip_mismatch_entries": len(cur_mismatches),
                "raw_s_before": raw_s_bef,
                "raw_s_after": raw_s_aft,
                "raw_s_pos_to_neg": raw_s_pos_to_neg,
                "raw_s_neg_to_pos": raw_s_neg_to_pos,
                "raw_any_label_changed": raw_any_changed,
                "raw_s_delta_pp": round((raw_s_aft - raw_s_bef) / n * 100.0, 4),
                "con_s_before": con_s_bef,
                "con_s_after": con_s_aft,
                "con_s_pos_to_neg": con_s_pos_to_neg,
                "con_s_neg_to_pos": con_s_neg_to_pos,
                "con_any_label_changed": con_any_changed,
                "con_s_delta_pp": round((con_s_aft - con_s_bef) / n * 100.0, 4),
                "con_emr_before": con_emr_bef,
                "con_emr_after": con_emr_aft,
                "con_emr_delta_pp": round((con_emr_aft - con_emr_bef) / n * 100.0, 4),
                "mean_delta_logit_s": round(float(np.mean(d_logit_s)), 4),
                "median_delta_logit_s": round(float(np.median(d_logit_s)), 4),
            }
            clip_rows.append(row_out)

    outputs = {
        "mask_deviation": target_dir / "mask_deviation_summary.csv",
        "group_recall_14": target_dir / "group_recall_comparison_14models.csv",
        "counterfactual_clip": target_dir / "counterfactual_clipping_results.csv",
    }
    tables = {
        outputs["mask_deviation"]: pd.DataFrame(dev_rows).to_csv(index=False),
        outputs["group_recall_14"]: pd.DataFrame(group_rows).to_csv(index=False),
        outputs["counterfactual_clip"]: pd.DataFrame(clip_rows).to_csv(index=False),
    }
    if diagnostic_mismatch_mode:
        outputs["archive_mismatches"] = target_dir / "pre_clip_archive_mismatches.csv"
        mm_cols = [
            "experiment", "split", "archived_file", "sample_id", "decode_mode", "label",
            "y_true", "archived_pred", "cpu_pred", "archived_score", "cpu_score",
            "threshold", "archived_dist_to_thr", "cpu_dist_to_thr", "abs_logit_diff",
        ]
        df_mm = pd.DataFrame(mismatch_rows, columns=mm_cols)
        tables[outputs["archive_mismatches"]] = df_mm.to_csv(index=False)
    write_audit_tables(tables, canonical=r_root / "results/error_analysis/boundary_audit", default_run=is_default_run)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-GPU boundary deviation & CPU counterfactual clipping audit (T5)")
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(DEFAULT_CLIP_MODELS),
        help="Comma-separated model IDs or 'all' (default: A1,B1,B2,B4,B6_local_s5)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Optional independent output directory (custom --models/--diagnostic-mismatch-mode auto-isolate if omitted)",
    )
    parser.add_argument(
        "--diagnostic-mismatch-mode",
        action="store_true",
        help="Log CPU-vs-archive borderline discrepancies truthfully instead of aborting, and compare same-CPU unclipped vs clipped pairs",
    )
    args = parser.parse_args()
    models = (
        ALL_14_MODELS
        if args.models.strip().lower() == "all"
        else [m.strip() for m in args.models.split(",") if m.strip()]
    )
    outs = run_audit(
        models_to_clip=models,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        diagnostic_mismatch_mode=args.diagnostic_mismatch_mode,
    )
    for k, p in outs.items():
        print(f"[OK] {k:20s} -> {p}")


if __name__ == "__main__":
    main()
