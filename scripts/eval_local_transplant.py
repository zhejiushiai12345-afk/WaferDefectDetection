"""Pre-registered Stage 3 unified test evaluation & paired comparison for B6_local_s5 & B6_local_all13.

Enforces the frozen Stage 2 evaluation protocol:
- Never modifies `results/frozen_registry.json`; reads new candidates from `results/diagnostic_registry.json`.
- For seed=42 (primary dual-candidate evaluation), requires BOTH `B6_local_s5` and `B6_local_all13`
  to be registered before evaluating either on `standard.test` (simultaneous freeze discipline).
- Primary metric: Order 3+4 (n=1,700) Exact Match Rate under `val_threshold+constraint`.
- Primary comparison: `B6_local_all13` vs `B2_real_resample` (plus full comparisons against B1, B4, B2, B3, B6_local_s5).
- Reports `raw@0.5`, `val_threshold`, and `val_threshold+constraint` across `overall`, `order_3`, `order_4`,
  `order_3_4`, `order_3_4_with_S`, and `order_3_4_no_S`, along with exact McNemar paired tables and actual
  augmented sample draw counts.
"""

from __future__ import annotations

import argparse
import io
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
from src.dataset import load_data
from src.evaluate import DECODE_MODES, evaluate_checkpoint
from src.paths import atomic_copy, atomic_write_text, get_drive_root, resolve_data_path

SCRATCH_IDX = LABEL_ORDER.index("S")
DEFAULT_BASELINES: tuple[str, ...] = ("A2", "B1", "B2", "B3", "B4", "B2_real_resample")
DEFAULT_CANDIDATES: tuple[str, ...] = ("B6_local_s5", "B6_local_all13")

PAIRED_SPECS_SEED42: tuple[tuple[str, str], ...] = (
    # Primary pre-registered comparison
    ("B6_local_all13", "B2_real_resample"),
    # Causal 2-factor decomposition on identical 2,253 diversified pairs (when B6_full_or_all13 is included)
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
    mirror_drive: bool = True,
) -> dict[str, pd.DataFrame]:
    frozen_path = REPO_ROOT / "results" / "frozen_registry.json"
    diag_path = REPO_ROOT / "results" / "diagnostic_registry.json"
    frozen_reg = json.loads(frozen_path.read_text(encoding="utf-8"))
    diag_reg = json.loads(diag_path.read_text(encoding="utf-8"))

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

    # Evaluate any candidate missing test `predictions.csv` (strictly via frozen checkpoint thresholds)
    corpus = None
    for exp_id in candidates:
        run_dir, _, reg_used = resolved_runs[exp_id]
        pred_csv = run_dir / "predictions.csv"
        if force_reval or not pred_csv.exists():
            if corpus is None:
                corpus = load_data("data/raw.npz")
            ckpt_path = run_dir / "best.pth"
            print(f"[Eval] Running frozen test evaluation for {exp_id} (seed={seed}) from {ckpt_path} ...")
            evaluate_checkpoint(
                ckpt_path,
                split_name="test",
                corpus=corpus,
                save_outputs=True,
                registry_path=reg_used,
            )

    # Load test predictions, thresholds, and training metadata with strict sample alignment checks
    data: dict[str, dict[str, Any]] = {}
    y_ref: np.ndarray | None = None
    sids_ref: list[str] | None = None
    for exp_id in all_exps:
        run_dir, rel_run, _ = resolved_runs[exp_id]
        pred_csv = run_dir / "predictions.csv"
        if not pred_csv.exists():
            raise FileNotFoundError(f"Missing test predictions.csv for {exp_id} at '{pred_csv}'")
        df = pd.read_csv(io.StringIO(pred_csv.read_text(encoding="utf-8")))
        sids = df["sample_id"].tolist()
        y_true = np.array([json.loads(s) for s in df["y_true"]], dtype=np.int32)
        if y_ref is None:
            y_ref = y_true
            sids_ref = sids
        else:
            if sids != sids_ref or not np.array_equal(y_true, y_ref):
                raise ValueError(f"Test sample ID or y_true alignment mismatch for {exp_id}")

        thr_doc = json.loads((run_dir / "thresholds.json").read_text(encoding="utf-8"))
        meta_doc = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        data[exp_id] = {
            "rel_run": rel_run,
            "meta": meta_doc,
            "thresholds": np.array(thr_doc["thresholds"], dtype=np.float32),
            **{m: np.array([json.loads(s) for s in df[f"pred_{m}"]], dtype=np.int32) for m in DECODE_MODES},
        }

    assert y_ref is not None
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
    df_paired = pd.DataFrame(paired_rows)

    # Save outputs atomically and mirror to Google Drive
    suffix = "" if seed == 42 else f"_seed{seed}"
    target_dir = out_dir or (REPO_ROOT / "results" / "error_analysis" / "local_transplant_eval")
    target_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = (
        get_drive_root(create=True) / "results" / "error_analysis" / "local_transplant_eval"
        if mirror_drive
        else None
    )

    for fname, df_out in (
        (f"local_transplant_test_summary{suffix}.csv", df_sum),
        (f"local_transplant_test_paired{suffix}.csv", df_paired),
    ):
        dst = target_dir / fname
        atomic_write_text(dst, df_out.to_csv(index=False))
        if drive_dir is not None and drive_dir.resolve() != target_dir.resolve():
            drive_dir.mkdir(parents=True, exist_ok=True)
            atomic_copy(dst, drive_dir / fname)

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
            "\n[2-FACTOR CAUSAL ATTRIBUTION (order_3_4 n=1,700, val_threshold+constraint)]\n"
            f"  1) Pure pair diversity (B6_full_or_all13 vs old B2): {r_div['emr_a']*100:.2f}% vs {r_div['emr_b']*100:.2f}% "
            f"| corr={int(r_div['a_corrected_b'])}, reg={int(r_div['a_regressed_b'])}, net={int(r_div['net_diff']):+d} ({r_div['delta_pp']:+.2f} pp, p={r_div['mcnemar_exact_p']:.4g})\n"
            f"  2) Pure local transplant (B6_local_all13 vs B6_full_or_all13, same 2,253 pairs): {r_op['emr_a']*100:.2f}% vs {r_op['emr_b']*100:.2f}% "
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
    parser.add_argument("--no-drive-mirror", action="store_true")
    args = parser.parse_args()

    out = Path(args.out_dir) if args.out_dir else None
    run_evaluation(
        seed=args.seed,
        candidates=tuple(args.candidates),
        baselines=tuple(args.baselines),
        force_reval=args.force_reval,
        out_dir=out,
        mirror_drive=not args.no_drive_mirror,
    )


if __name__ == "__main__":
    main()
