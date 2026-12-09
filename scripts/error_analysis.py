"""Reproducible paired sample-level error analysis on frozen test predictions (B1-B5 + A2).

Reads strictly from `results/frozen_registry.json` and each locked run's `predictions.csv` &
`thresholds.json`, exporting reproducible CSV summaries to `results/error_analysis/`:
- `order4_breakdown.csv`: Order-4 (n=400) EMR, FN/FP types, cardinality & per-class FN/FP
- `order34_per_class_errors.csv`: Order 3+4 (n=1,700) per-class FN/FP across decode modes
- `paired_contingency.csv`: McNemar paired exact-match tables across model pairs
- `postproc_decomposition.csv`: Step-by-step `raw -> val_threshold -> val_threshold+constraint` transitions
- `threshold_flip_causes.csv`: Exact per-class FN/FP shifts on samples flipped from right to wrong by `val_threshold`
- `frozen_thresholds.csv`: Frozen validation thresholds per model & defect class
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import LABEL_ORDER, NUM_CLASSES
from src.paths import atomic_copy, atomic_write_text, get_drive_root, resolve_data_path, resolve_registry_path

DECODE_MODES = ("raw", "val_threshold", "val_threshold+constraint")
DEFAULT_EXPS = ("A2", "B1", "B2", "B3", "B4", "B5")
PAIRED_COMPARISONS = (
    ("B1", "B2"),
    ("B3", "B2"),
    ("B1", "B3"),
    ("B4", "B1"),
    ("B4", "B3"),
    ("B5", "B3"),
    ("B5", "B2"),
)
DIAGNOSTIC_COMPARISONS = (
    ("B2_real_resample", "B1"),
    ("B2_real_resample", "B2"),
    ("B2_real_resample", "B3"),
    ("B2_real_resample", "B4"),
)


def load_frozen_predictions(
    exps: tuple[str, ...] = DEFAULT_EXPS,
    registry_path: Path | None = None,
    diagnostic_registry_path: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], np.ndarray, list[str], tuple[str, ...]]:
    reg_file = resolve_registry_path(registry_path)
    reg = json.loads(reg_file.read_text(encoding="utf-8"))
    if str(reg.get("status", "")).strip().lower() != "frozen":
        raise RuntimeError(f"Registry at '{reg_file}' is not frozen (status={reg.get('status')}).")

    models = dict(reg.get("models", {}))
    exp_list = list(exps)

    diag_file = diagnostic_registry_path or (REPO_ROOT / "results" / "diagnostic_registry.json")
    if diag_file.exists():
        diag_reg = json.loads(diag_file.read_text(encoding="utf-8"))
        for k, v in diag_reg.get("models", {}).items():
            if k not in models:
                models[k] = v
                exp_list.append(k)

    data: dict[str, dict[str, Any]] = {}
    y_ref: np.ndarray | None = None
    sids_ref: list[str] | None = None

    for exp in exp_list:
        if exp not in models:
            raise KeyError(f"Experiment '{exp}' missing from frozen registry '{reg_file}'")
        demo_seed = str(models[exp].get("demo_seed", 42))
        rel_run = models[exp]["runs"][demo_seed]
        run_dir = resolve_data_path(Path("results") / rel_run)
        df = pd.read_csv(run_dir / "predictions.csv")
        sids = df["sample_id"].tolist()
        y_true = np.array([json.loads(s) for s in df["y_true"]], dtype=np.int32)
        if y_ref is None:
            y_ref = y_true
            sids_ref = sids
        else:
            if sids != sids_ref or not np.array_equal(y_true, y_ref):
                raise ValueError(f"Test sample ID or y_true alignment mismatch for {exp}")

        thr_doc = json.loads((run_dir / "thresholds.json").read_text(encoding="utf-8"))
        data[exp] = {
            "rel_run": rel_run,
            "thresholds": np.array(thr_doc["thresholds"], dtype=np.float32),
            **{m: np.array([json.loads(s) for s in df[f"pred_{m}"]], dtype=np.int32) for m in DECODE_MODES},
        }

    assert y_ref is not None and sids_ref is not None
    return data, y_ref, sids_ref, tuple(exp_list)


def run_error_analysis(out_dir: Path | None = None, mirror_drive: bool = True) -> dict[str, pd.DataFrame]:
    data, y_true, _, all_exps = load_frozen_predictions()
    orders = y_true.sum(axis=1)
    masks = {
        "overall": np.ones(len(y_true), dtype=bool),
        "order_3": orders == 3,
        "order_4": orders == 4,
        "order_3_4": (orders == 3) | (orders == 4),
    }

    # 1. Frozen thresholds table
    thr_rows = []
    for exp in all_exps:
        row: dict[str, Any] = {"experiment": exp, "rel_run": data[exp]["rel_run"]}
        for j, cls in enumerate(LABEL_ORDER):
            row[f"thr_{cls}"] = round(float(data[exp]["thresholds"][j]), 6)
        thr_rows.append(row)
    df_thr = pd.DataFrame(thr_rows)

    # 2. Order-4 (n=400) detailed breakdown
    m4 = masks["order_4"]
    yt4 = y_true[m4]
    n4 = int(m4.sum())
    ord4_rows = []
    for mode in DECODE_MODES:
        for exp in all_exps:
            yp = data[exp][mode][m4]
            fn_mat = (yt4 == 1) & (yp == 0)
            fp_mat = (yt4 == 0) & (yp == 1)
            fn_cnt = fn_mat.sum(axis=1)
            fp_cnt = fp_mat.sum(axis=1)
            pred_ord = Counter(yp.sum(axis=1).tolist())
            fn_hist = Counter(fn_cnt.tolist())
            exact = int(((fn_cnt == 0) & (fp_cnt == 0)).sum())
            row = {
                "decode_mode": mode,
                "experiment": exp,
                "n": n4,
                "exact_match": exact,
                "emr": round(exact / n4, 6),
                "only_fn": int(((fn_cnt > 0) & (fp_cnt == 0)).sum()),
                "only_fp": int(((fn_cnt == 0) & (fp_cnt > 0)).sum()),
                "both_fn_fp": int(((fn_cnt > 0) & (fp_cnt > 0)).sum()),
                **{f"pred_order_{k}": int(pred_ord.get(k, 0)) for k in range(6)},
                **{f"miss_{k}": int(fn_hist.get(k, 0)) for k in range(5)},
                **{f"fn_{LABEL_ORDER[j]}": int(fn_mat[:, j].sum()) for j in range(NUM_CLASSES)},
                **{f"fp_{LABEL_ORDER[j]}": int(fp_mat[:, j].sum()) for j in range(NUM_CLASSES)},
            }
            ord4_rows.append(row)
    df_ord4 = pd.DataFrame(ord4_rows)

    # 3. Order 3+4 (n=1,700) per-class FN/FP breakdown
    m34 = masks["order_3_4"]
    yt34 = y_true[m34]
    n34 = int(m34.sum())
    ord34_rows = []
    for mode in DECODE_MODES:
        for exp in all_exps:
            yp = data[exp][mode][m34]
            fn_mat = (yt34 == 1) & (yp == 0)
            fp_mat = (yt34 == 0) & (yp == 1)
            exact = int(np.all(yp == yt34, axis=1).sum())
            row = {
                "decode_mode": mode,
                "experiment": exp,
                "n": n34,
                "exact_match": exact,
                "emr": round(exact / n34, 6),
                "total_fn": int(fn_mat.sum()),
                "total_fp": int(fp_mat.sum()),
                **{f"fn_{LABEL_ORDER[j]}": int(fn_mat[:, j].sum()) for j in range(NUM_CLASSES)},
                **{f"fp_{LABEL_ORDER[j]}": int(fp_mat[:, j].sum()) for j in range(NUM_CLASSES)},
            }
            ord34_rows.append(row)
    df_ord34 = pd.DataFrame(ord34_rows)

    # 4. Paired exact-match contingency tables
    comparisons = list(PAIRED_COMPARISONS)
    if "B2_real_resample" in data:
        comparisons.extend(DIAGNOSTIC_COMPARISONS)
    paired_rows = []
    for mode in DECODE_MODES:
        for exp_a, exp_b in comparisons:
            for scope in ("overall", "order_3", "order_4", "order_3_4"):
                mask = masks[scope]
                ok_a = np.all(data[exp_a][mode][mask] == y_true[mask], axis=1)
                ok_b = np.all(data[exp_b][mode][mask] == y_true[mask], axis=1)
                both_ok = int((ok_a & ok_b).sum())
                a_only = int((ok_a & ~ok_b).sum())
                b_only = int((~ok_a & ok_b).sum())
                both_bad = int((~ok_a & ~ok_b).sum())
                paired_rows.append(
                    {
                        "decode_mode": mode,
                        "scope": scope,
                        "n": int(mask.sum()),
                        "model_a": exp_a,
                        "model_b": exp_b,
                        "both_correct": both_ok,
                        "a_correct_b_wrong": a_only,
                        "b_correct_a_wrong": b_only,
                        "both_wrong": both_bad,
                        "net_diff_a_minus_b": a_only - b_only,
                        "emr_diff_pp": round((a_only - b_only) * 100.0 / int(mask.sum()), 4),
                    }
                )
    df_paired = pd.DataFrame(paired_rows)

    # 5. Post-processing decomposition + exact causes of raw->val_threshold right-to-wrong flips
    post_rows = []
    flip_rows = []
    for exp in all_exps:
        for scope in ("overall", "order_3", "order_4", "order_3_4"):
            mask = masks[scope]
            yt = y_true[mask]
            p_raw = data[exp]["raw"][mask]
            p_thr = data[exp]["val_threshold"][mask]
            p_con = data[exp]["val_threshold+constraint"][mask]
            ok_raw = np.all(p_raw == yt, axis=1)
            ok_thr = np.all(p_thr == yt, axis=1)
            ok_con = np.all(p_con == yt, axis=1)
            n = int(mask.sum())

            thr_fix = int((~ok_raw & ok_thr).sum())
            thr_break = int((ok_raw & ~ok_thr).sum())
            con_fix = int((~ok_thr & ok_con).sum())
            con_break = int((ok_thr & ~ok_con).sum())
            post_rows.append(
                {
                    "experiment": exp,
                    "scope": scope,
                    "n": n,
                    "raw_emr": round(float(ok_raw.mean()), 6),
                    "val_threshold_emr": round(float(ok_thr.mean()), 6),
                    "val_threshold_constraint_emr": round(float(ok_con.mean()), 6),
                    "thr_fixed": thr_fix,
                    "thr_broken": thr_break,
                    "thr_net": thr_fix - thr_break,
                    "con_fixed": con_fix,
                    "con_broken": con_break,
                    "con_net": con_fix - con_break,
                }
            )

            # Inspect exact per-class new FN / new FP on samples broken by val_threshold
            broken_mask = ok_raw & ~ok_thr
            if int(broken_mask.sum()) > 0:
                new_fn = (yt[broken_mask] == 1) & (p_thr[broken_mask] == 0)
                new_fp = (yt[broken_mask] == 0) & (p_thr[broken_mask] == 1)
                flip_rows.append(
                    {
                        "experiment": exp,
                        "scope": scope,
                        "broken_samples": int(broken_mask.sum()),
                        **{f"new_fn_{LABEL_ORDER[j]}": int(new_fn[:, j].sum()) for j in range(NUM_CLASSES)},
                        **{f"new_fp_{LABEL_ORDER[j]}": int(new_fp[:, j].sum()) for j in range(NUM_CLASSES)},
                    }
                )

    df_post = pd.DataFrame(post_rows)
    df_flips = pd.DataFrame(flip_rows)

    tables = {
        "frozen_thresholds.csv": df_thr,
        "order4_breakdown.csv": df_ord4,
        "order34_per_class_errors.csv": df_ord34,
        "paired_contingency.csv": df_paired,
        "postproc_decomposition.csv": df_post,
        "threshold_flip_causes.csv": df_flips,
    }

    target_dir = out_dir or (REPO_ROOT / "results" / "error_analysis")
    target_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = get_drive_root(create=True) / "results" / "error_analysis" if mirror_drive else None

    for fname, df in tables.items():
        csv_text = df.to_csv(index=False)
        dst = target_dir / fname
        atomic_write_text(dst, csv_text)
        if drive_dir is not None and drive_dir.resolve() != target_dir.resolve():
            drive_dir.mkdir(parents=True, exist_ok=True)
            atomic_copy(dst, drive_dir / fname)

    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible paired error analysis on frozen B1-B5 predictions")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--no-drive-mirror", action="store_true")
    args = parser.parse_args()

    out = Path(args.out_dir) if args.out_dir else None
    tables = run_error_analysis(out_dir=out, mirror_drive=not args.no_drive_mirror)
    print("Exported reproducible error analysis tables:")
    for k, df in tables.items():
        print(f" - {k}: {len(df)} rows")

    print("\n[Threshold right->wrong flip causes on order_3_4 & order_4]")
    flips = tables["threshold_flip_causes.csv"]
    sub = flips[flips["scope"].isin(["order_3_4", "order_4"])]
    for _, r in sub.iterrows():
        fns = " ".join(f"{c}:{int(r[f'new_fn_{c}'])}" for c in LABEL_ORDER if int(r[f"new_fn_{c}"]) > 0) or "none"
        fps = " ".join(f"{c}:{int(r[f'new_fp_{c}'])}" for c in LABEL_ORDER if int(r[f"new_fp_{c}"]) > 0) or "none"
        print(f"  {r['experiment']} [{r['scope']:9s}] broken={int(r['broken_samples']):2d} | new_FN=[{fns}] | new_FP=[{fps}]")


if __name__ == "__main__":
    main()
