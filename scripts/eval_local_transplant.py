"""Recheck the paired local-transplant results and their matched full-image OR control.

The original Stage 3 comparison froze the two local candidates together. The default
recheck also includes the later same-source full-image control. All requested runs
must already be registered. Outputs go to a fresh directory. Unpublished subsets stay local.
- Primary metric: Order 3+4 (n=1,700) Exact Match Rate under `val_threshold+constraint`.
- Primary comparison: `B6_local_all13` vs `B2_real_resample` (plus full comparisons against B1, B4, B2, B3, B6_local_s5).
- Reports `raw@0.5`, `val_threshold`, and `val_threshold+constraint` across `overall`, `order_3`, `order_4`,
  `order_3_4`, `order_3_4_with_S`, and `order_3_4_no_S`, along with exact McNemar paired tables and actual
  augmented sample draw counts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import LABEL_ORDER, NUM_CLASSES
from src.archive import read_predictions, read_run_metadata, verify_document, verify_run_file
from src.dataset import load_data, verify_split_integrity
from src.evaluate import DECODE_MODES, evaluate_checkpoint
from src.paths import read_registry, report_directories, resolve_data_path, write_text_batch

SCRATCH_IDX = LABEL_ORDER.index("S")
DEFAULT_BASELINES: tuple[str, ...] = ("A2", "B1", "B2", "B3", "B4", "B2_real_resample")
DEFAULT_CANDIDATES: tuple[str, ...] = ("B6_local_s5", "B6_local_all13", "B6_full_or_all13")

PAIRED_SPECS_SEED42: tuple[tuple[str, str], ...] = (
    # Primary pre-registered comparison
    ("B6_local_all13", "B2_real_resample"),
    # Matched comparisons on identical 2,253 diversified pairs (when B6_full_or_all13 is included)
    ("B6_full_or_all13", "B2"),
    ("B6_local_all13", "B6_full_or_all13"),
    ("B6_full_or_all13", "B3"),
    ("B6_full_or_all13", "B2_real_resample"),
    ("B6_full_or_all13", "B1"),
    ("B6_full_or_all13", "B6_local_s5"),
    # Secondary all-13 comparisons
    ("B6_local_all13", "B1"),
    ("B6_local_all13", "B4"),
    ("B6_local_all13", "B2"),
    ("B6_local_all13", "B3"),
    ("B6_local_all13", "B6_local_s5"),
    # S5 scratch-only comparisons
    ("B6_local_s5", "B1"),
    ("B6_local_s5", "B2_real_resample"),
    ("B6_local_s5", "B4"),
    ("B6_local_s5", "B2"),
    ("B6_local_s5", "B3"),
)


def _exact_mcnemar_p(a_only: int, b_only: int) -> float:
    n_disc = int(a_only) + int(b_only)
    if n_disc == 0:
        return 1.0
    return float(binomtest(min(int(a_only), int(b_only)), n=n_disc, p=0.5, alternative="two-sided").pvalue)


def _load_run_entry(
    exp_id: str,
    seed: int,
    frozen_reg: dict[str, Any],
    diag_reg: dict[str, Any],
) -> tuple[Path, str, Path]:
    """Resolve `(run_dir, rel_run, registry_file_used)` for `(exp_id, seed)`."""
    s_key = str(seed)
    for reg_doc, reg_path in (
        (diag_reg, REPO_ROOT / "results" / "diagnostic_registry.json"),
        (frozen_reg, REPO_ROOT / "results" / "frozen_registry.json"),
    ):
        models = reg_doc.get("models", {})
        if exp_id in models and s_key in models[exp_id].get("runs", {}):
            rel_run = str(models[exp_id]["runs"][s_key])
            run_dir = resolve_data_path(Path("results") / rel_run)
            return run_dir, rel_run, reg_path
    raise KeyError(
        f"Run for experiment='{exp_id}', seed={seed} not found in diagnostic_registry.json or frozen_registry.json"
    )


def run_evaluation(
    seed: int = 42,
    candidates: tuple[str, ...] = DEFAULT_CANDIDATES,
    baselines: tuple[str, ...] = DEFAULT_BASELINES,
    force_reval: bool = False,
    out_dir: Path | None = None,
    mirror_drive: bool = False,
) -> dict[str, pd.DataFrame]:
    frozen_path = REPO_ROOT / "results" / "frozen_registry.json"
    diag_path = REPO_ROOT / "results" / "diagnostic_registry.json"
    frozen_reg = read_registry(frozen_path)
    diag_reg = read_registry(diag_path)
    verify_document("results/frozen_registry.json", frozen_reg)
    verify_document("results/diagnostic_registry.json", diag_reg)
    if any(reg["status"] != "frozen" for reg in (frozen_reg, diag_reg)):
        raise ValueError("Both registries must be frozen for historical rechecks")
    if not candidates or set(frozen_reg["models"]) & set(diag_reg["models"]):
        raise ValueError("Missing candidates or ambiguous experiment registration")
    if mirror_drive and (set(candidates) != set(DEFAULT_CANDIDATES) or set(baselines) != set(DEFAULT_BASELINES)):
        raise ValueError("Partial comparisons are local only. Omit --mirror-drive.")

    # Enforce simultaneous lock: all requested candidates must be registered before evaluating any on test
    resolved_runs: dict[str, tuple[Path, str, Path]] = {}
    missing_cands: list[str] = []
    for exp_id in candidates:
        try:
            resolved_runs[exp_id] = _load_run_entry(exp_id, seed, frozen_reg, diag_reg)
        except KeyError:
            missing_cands.append(f"{exp_id} (seed={seed})")
    if missing_cands:
        raise RuntimeError(
            "Simultaneous dual-candidate evaluation block: register all candidates in "
            f"results/diagnostic_registry.json first. Missing: {', '.join(missing_cands)}"
        )

    all_exps: list[str] = []
    for exp_id in baselines:
        if exp_id not in resolved_runs:
            resolved_runs[exp_id] = _load_run_entry(exp_id, seed, frozen_reg, diag_reg)
        if exp_id not in all_exps:
            all_exps.append(exp_id)
    for exp_id in candidates:
        if exp_id not in all_exps:
            all_exps.append(exp_id)

    target_dir, drive_dir = report_directories("local-transplant", out_dir, mirror_drive)
    corpus = load_data("data/raw.npz")
    splits = {}
    for name in ("standard", "comp_gen"):
        path = REPO_ROOT / "splits" / f"{name}.json"
        splits[name] = json.loads(path.read_text(encoding="utf-8"))
        verify_split_integrity(corpus, splits[name], split_file=path, require_parent=True)
    ids = splits["standard"]["test_ids"]
    y_ref = corpus.y[[corpus.id_to_index[sid] for sid in ids]].astype(np.int32)
    data: dict[str, dict[str, Any]] = {}
    for exp_id in all_exps:
        run_dir, rel_run, reg_used = resolved_runs[exp_id]
        split = splits["standard" if exp_id.startswith("A") else "comp_gen"]
        verify_run_file(rel_run, run_dir / "metadata.json")
        meta_doc = read_run_metadata(run_dir, rel_run, corpus, split)
        threshold_file = run_dir / "thresholds.json"
        verify_run_file(rel_run, threshold_file)
        thr_doc = json.loads(threshold_file.read_text(encoding="utf-8"))
        regenerate = ((force_reval and exp_id in candidates) or not (run_dir / "predictions.csv").exists())
        prediction_dir = run_dir
        if regenerate:
            prediction_dir = target_dir / "predictions" / rel_run
            ckpt_path = run_dir / "best.pth"
            print(f"[Eval] Re-evaluating {exp_id} (seed={seed}) -> {prediction_dir}")
            evaluate_checkpoint(
                ckpt_path, split_name="test", corpus=corpus, save_outputs=True,
                registry_path=reg_used, output_dir=prediction_dir,
            )
        _, _, decoded = read_predictions(prediction_dir, rel_run, "test", corpus, ids, regenerated=regenerate)
        data[exp_id] = {
            "rel_run": rel_run, "meta": meta_doc,
            "thresholds": np.array(thr_doc["thresholds"], dtype=np.float32), **decoded,
        }

    orders = y_ref.sum(axis=1)
    has_s = y_ref[:, SCRATCH_IDX] == 1
    m34 = (orders == 3) | (orders == 4)
    scopes: dict[str, np.ndarray] = {
        "overall": np.ones(len(y_ref), dtype=bool),
        "order_3": orders == 3,
        "order_4": orders == 4,
        "order_3_4": m34,
        "order_3_4_with_S": m34 & has_s,
        "order_3_4_no_S": m34 & (~has_s),
    }

    # 1. Summary table
    sum_rows: list[dict[str, Any]] = []
    m4 = scopes["order_4"]
    yt4 = y_ref[m4]
    for mode in DECODE_MODES:
        for exp_id in all_exps:
            d = data[exp_id]
            meta = d["meta"]
            yp = d[mode]
            exact = np.all(yp == y_ref, axis=1)
            yp4 = yp[m4]
            fn4 = (yt4 == 1) & (yp4 == 0)
            fp4 = (yt4 == 0) & (yp4 == 1)
            row: dict[str, Any] = {
                "seed": seed,
                "decode_mode": mode,
                "experiment": exp_id,
                "rel_run": d["rel_run"],
                "device": meta.get("device", ""),
                "best_step": int(meta.get("best_step", 0)),
                "val_macro_ap": round(float(meta.get("best_val_macro_ap", 0.0)), 6),
                "raw_samples_drawn": int(meta.get("raw_samples_drawn_total", 0)),
                "augmented_samples_drawn": int(meta.get("augmented_samples_drawn_total", 0)),
                "pairs_fingerprint": meta.get("pairs_fingerprint") or "",
            }
            for sc_name, mask in scopes.items():
                n_sc = int(mask.sum())
                ok_sc = int(exact[mask].sum())
                row[f"{sc_name}_n"] = n_sc
                row[f"{sc_name}_exact"] = ok_sc
                row[f"{sc_name}_emr"] = round(ok_sc / max(n_sc, 1), 6)
            for j, cls in enumerate(LABEL_ORDER):
                row[f"ord4_fn_{cls}"] = int(fn4[:, j].sum())
            row["ord4_total_fp"] = int(fp4.sum())
            for j, cls in enumerate(LABEL_ORDER):
                row[f"thr_{cls}"] = round(float(d["thresholds"][j]), 4)
            sum_rows.append(row)
    df_sum = pd.DataFrame(sum_rows)

    # 2. Paired contingency table
    if seed == 42:
        pair_specs = [p for p in PAIRED_SPECS_SEED42 if p[0] in data and p[1] in data]
    else:
        pair_specs = [
            (c, b)
            for c in candidates
            for b in baselines
            if c in data and b in data and c != b
        ]

    paired_rows: list[dict[str, Any]] = []
    for mode in DECODE_MODES:
        for exp_a, exp_b in pair_specs:
            for sc_name, mask in scopes.items():
                ok_a = np.all(data[exp_a][mode][mask] == y_ref[mask], axis=1)
                ok_b = np.all(data[exp_b][mode][mask] == y_ref[mask], axis=1)
                both_ok = int((ok_a & ok_b).sum())
                a_only = int((ok_a & ~ok_b).sum())
                b_only = int((~ok_a & ok_b).sum())
                both_bad = int((~ok_a & ~ok_b).sum())
                n_sc = int(mask.sum())
                net = a_only - b_only
                paired_rows.append(
                    {
                        "seed": seed,
                        "decode_mode": mode,
                        "scope": sc_name,
                        "n": n_sc,
                        "model_a": exp_a,
                        "model_b": exp_b,
                        "emr_a": round(float(ok_a.mean()), 6),
                        "emr_b": round(float(ok_b.mean()), 6),
                        "delta_pp": round(net / max(n_sc, 1) * 100.0, 4),
                        "both_ok": both_ok,
                        "a_corrected_b": a_only,
                        "a_regressed_b": b_only,
                        "both_bad": both_bad,
                        "net_diff": net,
                        "mcnemar_exact_p": round(_exact_mcnemar_p(a_only, b_only), 6),
                    }
                )
    df_paired = pd.DataFrame(paired_rows, columns=[
        "seed", "decode_mode", "scope", "n", "model_a", "model_b", "emr_a", "emr_b", "delta_pp",
        "both_ok", "a_corrected_b", "a_regressed_b", "both_bad", "net_diff", "mcnemar_exact_p",
    ])
    suffix = "" if seed == 42 else f"_seed{seed}"
    tables = {
        f"local_transplant_test_summary{suffix}.csv": df_sum.to_csv(index=False),
        f"local_transplant_test_paired{suffix}.csv": df_paired.to_csv(index=False),
    }
    write_text_batch({root / name: text for root in (target_dir, drive_dir) if root is not None
                      for name, text in tables.items()})

    # Concise decision-gate printout
    print(f"\n=== LOCAL TRANSPLANT TEST SUMMARY (seed={seed}, val_threshold+constraint) ===")
    sub_con = df_sum[df_sum["decode_mode"] == "val_threshold+constraint"][
        [
            "experiment",
            "val_macro_ap",
            "augmented_samples_drawn",
            "overall_emr",
            "order_3_emr",
            "order_4_emr",
            "order_3_4_emr",
            "order_3_4_with_S_emr",
            "order_3_4_no_S_emr",
            "ord4_fn_S",
            "ord4_fn_L",
        ]
    ]
    print(sub_con.to_string(index=False))

    print(f"\n=== PRIMARY & KEY PAIRED COMPARISONS (seed={seed}, order_3_4 n=1,700, val_threshold+constraint) ===")
    sub_p = df_paired[
        (df_paired["decode_mode"] == "val_threshold+constraint") & (df_paired["scope"] == "order_3_4")
    ][["model_a", "model_b", "emr_a", "emr_b", "a_corrected_b", "a_regressed_b", "net_diff", "delta_pp", "mcnemar_exact_p"]]
    print(sub_p.to_string(index=False))

    if "B6_full_or_all13" in data and "B6_local_all13" in data and "B2" in data:
        r_div = sub_p[(sub_p["model_a"] == "B6_full_or_all13") & (sub_p["model_b"] == "B2")].iloc[0]
        r_op = sub_p[(sub_p["model_a"] == "B6_local_all13") & (sub_p["model_b"] == "B6_full_or_all13")].iloc[0]
        r_tot = sub_p[(sub_p["model_a"] == "B6_local_all13") & (sub_p["model_b"] == "B2")].iloc[0]
        print(
            "\n[MATCHED-RUN COMPARISONS (order_3_4 n=1,700, val_threshold+constraint)]\n"
            f"  1) Change of source pairs (B6_full_or_all13 vs old B2): {r_div['emr_a']*100:.2f}% vs {r_div['emr_b']*100:.2f}% "
            f"| corr={int(r_div['a_corrected_b'])}, reg={int(r_div['a_regressed_b'])}, net={int(r_div['net_diff']):+d} ({r_div['delta_pp']:+.2f} pp, p={r_div['mcnemar_exact_p']:.4g})\n"
            f"  2) Change of operator (B6_local_all13 vs B6_full_or_all13, same 2,253 pairs): {r_op['emr_a']*100:.2f}% vs {r_op['emr_b']*100:.2f}% "
            f"| corr={int(r_op['a_corrected_b'])}, reg={int(r_op['a_regressed_b'])}, net={int(r_op['net_diff']):+d} ({r_op['delta_pp']:+.2f} pp, p={r_op['mcnemar_exact_p']:.4g})\n"
            f"  3) Total combined shift (B6_local_all13 vs old B2): {r_tot['emr_a']*100:.2f}% vs {r_tot['emr_b']*100:.2f}% "
            f"| net={int(r_tot['net_diff']):+d} ({r_tot['delta_pp']:+.2f} pp)"
        )

    if "B6_local_all13" in data and "B2_real_resample" in data:
        row_gate = sub_p[(sub_p["model_a"] == "B6_local_all13") & (sub_p["model_b"] == "B2_real_resample")].iloc[0]
        passed_gate = bool(row_gate["emr_a"] > row_gate["emr_b"])
        print(
            f"\n[STAGE 4 REPLICATION GATE] B6_local_all13={row_gate['emr_a']*100:.2f}% vs "
            f"B2_real_resample={row_gate['emr_b']*100:.2f}% | "
            f"corrected={int(row_gate['a_corrected_b'])}, regressed={int(row_gate['a_regressed_b'])}, "
            f"net={int(row_gate['net_diff']):+d} ({row_gate['delta_pp']:+.2f} pp, p={row_gate['mcnemar_exact_p']:.4g}) -> "
            f"{'TRIGGER paired seed=43 replication' if passed_gate else 'BELOW gate (check scratch subset / scope as targeted)'}"
        )

    return {"summary": df_sum, "paired": df_paired}


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-registered Stage 3 test evaluation for local_transplant runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidates", type=str, nargs="+", default=list(DEFAULT_CANDIDATES))
    parser.add_argument("--baselines", type=str, nargs="+", default=list(DEFAULT_BASELINES))
    parser.add_argument("--force-reval", action="store_true")
    parser.add_argument("--out-dir", type=str, default=None)
    mirror = parser.add_mutually_exclusive_group()
    mirror.add_argument("--mirror-drive", action="store_true", help="Copy this recheck to a fresh Drive directory")
    mirror.add_argument("--no-drive-mirror", action="store_true", help="Keep results local (default)")
    args = parser.parse_args()

    out = Path(args.out_dir) if args.out_dir else None
    run_evaluation(
        seed=args.seed,
        candidates=tuple(args.candidates),
        baselines=tuple(args.baselines),
        force_reval=args.force_reval,
        out_dir=out,
        mirror_drive=args.mirror_drive,
    )


if __name__ == "__main__":
    main()
