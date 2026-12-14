"""Evaluate developmental held-out L+S proxy arms on held-out real L+S & unseen single-L wafers.

Never reads or touches `standard.test`. Requires an explicit `--seed` and supports evaluating either
all 4 arms or an explicit subset (e.g. `--seed 43 --arms P_LS_none P_LS_local_or`), writing isolated
per-seed outputs to a new local directory. An explicit mirror always gets a fresh directory.

Evaluates each requested arm's independently recorded or only completed checkpoint for `seed` on:
1. `eval_ls_ids` (200 hash-deduplicated held-out real `L+S` wafers):
   - Primary metric: `raw@0.5` EMR (plus `val_threshold` and `val_threshold+constraint`)
   - `S` miss rate (FN_S), `L` miss rate (FN_L), extra false positives
2. `eval_single_l_ids` (100 unseen validation real single-defect `L` wafers):
   - False `S` alarm rate (`FP_S`), single-`L` EMR
3. `eval_single_s_ids` (100 unseen validation real single-defect `S` wafers):
   - `S` recall, single-`S` EMR
4. `val_ids` (2,002 non-`L+S` validation wafers): overall Macro-AP & EMR
5. Paired McNemar contingency tables (with exact two-sided p-value) and single-`L` `FP_S` deltas.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import LABEL_ORDER
from src.augment import compute_pairs_fingerprint, load_pairs_manifest
from src.dataset import WaferDataset, load_data, verify_split_integrity
from src.evaluate import DECODE_MODES, compute_macro_ap, decode_predictions, infer_split_logits, resolve_checkpoint_thresholds
from src.model import build_model
from src.archive import load_checked_checkpoint, verify_run_file
from src.paths import archive_index, get_drive_root, report_directories, write_text_batch

PROXY_ARMS: tuple[str, ...] = ("P_LS_none", "P_LS_full_or", "P_LS_local_or", "P_LS_rand_or")
PAIRED_ARMS: tuple[tuple[str, str], ...] = (
    ("P_LS_local_or", "P_LS_none"),
    ("P_LS_local_or", "P_LS_rand_or"),
    ("P_LS_local_or", "P_LS_full_or"),
    ("P_LS_rand_or", "P_LS_none"),
    ("P_LS_full_or", "P_LS_none"),
)


def mcnemar_exact_pvalue(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial p-value for discordant counts (b, c)."""
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    k = min(int(b), int(c))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * tail))


def _resolve_arms(arms: Sequence[str] | None) -> list[str]:
    if arms is None or len(arms) == 0:
        return list(PROXY_ARMS)
    resolved: list[str] = []
    for arm in arms:
        if arm not in PROXY_ARMS:
            raise ValueError(f"Unknown proxy arm '{arm}'. Expected subset of {PROXY_ARMS}")
        if arm not in resolved:
            resolved.append(arm)
    return resolved


def _resolve_paired_arms(selected_arms: Sequence[str]) -> list[tuple[str, str]]:
    arm_set = set(selected_arms)
    pairs = [(a, b) for (a, b) in PAIRED_ARMS if a in arm_set and b in arm_set]
    if not pairs and len(selected_arms) >= 2:
        pairs = [(selected_arms[1], selected_arms[0])]
    return pairs


def _find_completed_run(exp_id: str, seed: int) -> Path:
    drive_root = get_drive_root(create=False)
    base = drive_root / "results" / exp_id / f"seed{seed}"
    if not base.exists():
        base = REPO_ROOT / "results" / exp_id / f"seed{seed}"
    if not base.exists():
        raise FileNotFoundError(f"No runs directory found for {exp_id} seed={seed} under Drive or repo results/")
    candidates = []
    for child in sorted(base.iterdir()):
        meta_p = child / "metadata.json"
        ckpt_p = child / "best.pth"
        if child.is_dir() and meta_p.exists() and ckpt_p.exists():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if meta.get("status") == "completed":
                candidates.append(child)
    if not candidates:
        raise FileNotFoundError(f"No completed run found for {exp_id} seed={seed} under {base}")
    index = archive_index()
    pinned = [p for p in candidates if f"{exp_id}/seed{seed}/{p.name}" in index]
    if len(pinned) == 1:
        return pinned[0]
    if len(candidates) != 1:
        raise ValueError(f"Ambiguous completed runs for {exp_id} seed={seed} under {base}")
    return candidates[0]


def _load_baseline_seed_tables(baseline_seed: int) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    eval_root = REPO_ROOT / "results" / "proxy_ls_eval"
    candidates = [
        (
            eval_root / f"seed{baseline_seed}" / f"proxy_ls_seed{baseline_seed}_summary.csv",
            eval_root / f"seed{baseline_seed}" / f"proxy_ls_seed{baseline_seed}_paired.csv",
        ),
    ]
    if baseline_seed == 42:
        candidates.append((eval_root / "proxy_ls_summary.csv", eval_root / "proxy_ls_paired.csv"))
    for sum_p, pair_p in candidates:
        if sum_p.exists() and pair_p.exists():
            return pd.read_csv(sum_p), pd.read_csv(pair_p)
    return None, None


def evaluate_proxy_ls(
    seed: int,
    arms: Sequence[str] | None = None,
    out_dir: Path | None = None,
    mirror_drive: bool = False,
    device: str = "cpu",
    data_path: str | Path = "data/raw.npz",
    split_path: str | Path | None = None,
    baseline_seed: int | None = 42,
) -> dict[str, Any]:
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Proxy seed must be an integer in [0, 2**32)")
    expected = ("P_LS_none", "P_LS_local_or") if seed == 43 else PROXY_ARMS
    selected_arms = _resolve_arms(expected if arms is None else arms)
    if mirror_drive and set(selected_arms) != set(expected):
        raise ValueError("Partial proxy evaluation is local only. Omit --mirror-drive.")
    selected_pairs = _resolve_paired_arms(selected_arms)

    corpus = load_data(data_path)
    sp_path = Path(split_path) if split_path is not None else (REPO_ROOT / "splits" / "proxy_ls.json")
    if not sp_path.is_absolute():
        sp_path = REPO_ROOT / sp_path
    split_data = json.loads(sp_path.read_text(encoding="utf-8"))
    verified_fp = verify_split_integrity(corpus, split_data, split_file=sp_path, require_parent=True)

    eval_ls_ids = split_data["eval_ls_ids"]
    eval_l_ids = split_data["eval_single_l_ids"]
    eval_s_ids = split_data["eval_single_s_ids"]
    val_ids = split_data["val_ids"]

    ds_ls = WaferDataset.from_split(corpus, eval_ls_ids)
    ds_l = WaferDataset.from_split(corpus, eval_l_ids)
    ds_s = WaferDataset.from_split(corpus, eval_s_ids)
    ds_val = WaferDataset.from_split(corpus, val_ids)

    idx_l = LABEL_ORDER.index("L")
    idx_s = LABEL_ORDER.index("S")

    summary_rows: list[dict[str, Any]] = []
    preds_by_arm: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    y_ls_ref: np.ndarray | None = None
    y_l_ref: np.ndarray | None = None

    for exp_id in selected_arms:
        run_dir = _find_completed_run(exp_id, seed=seed)
        ckpt_path = run_dir / "best.pth"
        rel = f"{exp_id}/seed{seed}/{run_dir.name}"
        if rel in archive_index():
            verify_run_file(rel, run_dir / "thresholds.json")
            verify_run_file(rel, run_dir / "metadata.json")
        ckpt = load_checked_checkpoint(ckpt_path)
        meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))

        # Hard provenance & seed isolation checks (never silently read a wrong seed or arm)
        if str(meta.get("experiment_id")) != exp_id or str(ckpt.get("experiment_id")) != exp_id:
            raise ValueError(
                f"Experiment mismatch under {run_dir}: expected {exp_id}, "
                f"got meta={meta.get('experiment_id')} ckpt={ckpt.get('experiment_id')}"
            )
        meta_seed = meta.get("seed")
        ckpt_seed = ckpt.get("seed", ckpt.get("config", {}).get("seed"))
        if type(meta_seed) is not int or type(ckpt_seed) is not int or meta_seed != seed or ckpt_seed != seed:
            raise ValueError(
                f"Seed mismatch under {run_dir}: requested seed={seed}, "
                f"got meta.seed={meta_seed}, ckpt.seed={ckpt_seed}"
            )
        if meta.get("run_id") != run_dir.name or ckpt.get("run_id") != run_dir.name:
            raise ValueError(f"Run identity mismatch for {rel}")
        for field in ("dataset_fingerprint", "split_fingerprint", "pairs_fingerprint", "best_step"):
            if meta.get(field) != ckpt.get(field):
                raise ValueError(f"Metadata/checkpoint {field} mismatch for {rel}")
        if str(ckpt["dataset_fingerprint"]) != verified_fp["dataset_fingerprint"]:
            raise ValueError(
                f"Dataset fingerprint mismatch for {exp_id} seed={seed}: "
                f"ckpt={ckpt['dataset_fingerprint']} vs current={verified_fp['dataset_fingerprint']}"
            )
        if str(ckpt["split_fingerprint"]) != verified_fp["split_fingerprint"]:
            raise ValueError(
                f"Split fingerprint mismatch for {exp_id} seed={seed}: "
                f"ckpt={ckpt['split_fingerprint']} vs current={verified_fp['split_fingerprint']}"
            )
        cfg = ckpt.get("config", {})
        if ckpt.get("pairs_fingerprint") and cfg.get("pairs_path"):
            cur_pfp = compute_pairs_fingerprint(load_pairs_manifest(cfg["pairs_path"]))
            if cur_pfp != str(ckpt["pairs_fingerprint"]):
                raise ValueError(
                    f"Pairs fingerprint mismatch for {exp_id} seed={seed}: "
                    f"ckpt={ckpt['pairs_fingerprint']} vs current={cur_pfp}"
                )

        thresholds = resolve_checkpoint_thresholds(
            ckpt,
            ckpt_path=ckpt_path,
            expected_dataset_fp=verified_fp["dataset_fingerprint"],
            expected_split_fp=verified_fp["split_fingerprint"],
        )

        model = build_model(ckpt["arch"]).to(device)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.eval()

        logits_ls, y_ls, _ = infer_split_logits(model, ds_ls, batch_size=256, device=device)
        logits_l, y_l, _ = infer_split_logits(model, ds_l, batch_size=256, device=device)
        logits_s, y_s, _ = infer_split_logits(model, ds_s, batch_size=256, device=device)
        logits_val, y_val, _ = infer_split_logits(model, ds_val, batch_size=256, device=device)
        val_ap, _ = compute_macro_ap(y_val, logits_val, require_valid=True)

        y_ls_bin = (y_ls >= 0.5).astype(np.int32)
        y_l_bin = (y_l >= 0.5).astype(np.int32)
        y_s_bin = (y_s >= 0.5).astype(np.int32)
        y_val_bin = (y_val >= 0.5).astype(np.int32)
        y_ls_ref = y_ls_bin
        y_l_ref = y_l_bin

        preds_by_arm[exp_id] = {"ls": {}, "l": {}}
        for mode in DECODE_MODES:
            p_ls = decode_predictions(logits_ls, mode=mode, thresholds=thresholds)
            p_l = decode_predictions(logits_l, mode=mode, thresholds=thresholds)
            p_s = decode_predictions(logits_s, mode=mode, thresholds=thresholds)
            p_val = decode_predictions(logits_val, mode=mode, thresholds=thresholds)

            preds_by_arm[exp_id]["ls"][mode] = p_ls
            preds_by_arm[exp_id]["l"][mode] = p_l

            ls_emr = float(np.mean(np.all(p_ls == y_ls_bin, axis=1)))
            ls_fn_s = int(((y_ls_bin[:, idx_s] == 1) & (p_ls[:, idx_s] == 0)).sum())
            ls_fn_l = int(((y_ls_bin[:, idx_l] == 1) & (p_ls[:, idx_l] == 0)).sum())
            ls_extra_fp_samples = int((((y_ls_bin == 0) & (p_ls == 1)).any(axis=1)).sum())

            l_emr = float(np.mean(np.all(p_l == y_l_bin, axis=1)))
            l_fp_s = int((p_l[:, idx_s] == 1).sum())
            l_fn_l = int((p_l[:, idx_l] == 0).sum())

            s_emr = float(np.mean(np.all(p_s == y_s_bin, axis=1)))
            s_fn_s = int((p_s[:, idx_s] == 0).sum())
            val_emr = float(np.mean(np.all(p_val == y_val_bin, axis=1)))

            summary_rows.append(
                {
                    "seed": seed,
                    "experiment": exp_id,
                    "run_id": run_dir.name,
                    "git_commit": str(meta.get("git_commit", "")),
                    "device": meta.get("device"),
                    "best_step": int(meta["best_step"]),
                    "aug_drawn": int(meta.get("augmented_samples_drawn_total", 0)),
                    "decode_mode": mode,
                    "val_macro_ap": round(float(val_ap), 6),
                    "val_emr": round(val_emr, 6),
                    "ls_n": len(y_ls_bin),
                    "ls_emr": round(ls_emr, 6),
                    "ls_exact": int(np.all(p_ls == y_ls_bin, axis=1).sum()),
                    "ls_fn_S": ls_fn_s,
                    "ls_fn_S_rate": round(ls_fn_s / len(y_ls_bin), 6),
                    "ls_fn_L": ls_fn_l,
                    "ls_fn_L_rate": round(ls_fn_l / len(y_ls_bin), 6),
                    "ls_extra_fp_samples": ls_extra_fp_samples,
                    "single_L_n": len(y_l_bin),
                    "single_L_emr": round(l_emr, 6),
                    "single_L_fp_S": l_fp_s,
                    "single_L_fp_S_rate": round(l_fp_s / len(y_l_bin), 6),
                    "single_L_fn_L": l_fn_l,
                    "single_S_n": len(y_s_bin),
                    "single_S_emr": round(s_emr, 6),
                    "single_S_fn_S": s_fn_s,
                    "thr_L": round(float(thresholds[idx_l]), 4),
                    "thr_S": round(float(thresholds[idx_s]), 4),
                }
            )

    paired_rows: list[dict[str, Any]] = []
    if y_ls_ref is None or y_l_ref is None:
        raise ValueError("No valid proxy arms were selected")
    for mode in DECODE_MODES:
        for arm_a, arm_b in selected_pairs:
            ok_a = np.all(preds_by_arm[arm_a]["ls"][mode] == y_ls_ref, axis=1)
            ok_b = np.all(preds_by_arm[arm_b]["ls"][mode] == y_ls_ref, axis=1)
            a_only = int((ok_a & ~ok_b).sum())
            b_only = int((~ok_a & ok_b).sum())
            fp_s_a = int((preds_by_arm[arm_a]["l"][mode][:, idx_s] == 1).sum())
            fp_s_b = int((preds_by_arm[arm_b]["l"][mode][:, idx_s] == 1).sum())
            paired_rows.append(
                {
                    "seed": seed,
                    "decode_mode": mode,
                    "scope": f"held_out_real_LS_{len(y_ls_ref)}",
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "both_correct": int((ok_a & ok_b).sum()),
                    "a_correct_b_wrong": a_only,
                    "b_correct_a_wrong": b_only,
                    "both_wrong": int((~ok_a & ~ok_b).sum()),
                    "net_diff": a_only - b_only,
                    "emr_diff_pp": round((a_only - b_only) * 100.0 / len(y_ls_ref), 2),
                    "mcnemar_exact_p": round(mcnemar_exact_pvalue(a_only, b_only), 8),
                    "single_L_fp_S_a": fp_s_a,
                    "single_L_fp_S_b": fp_s_b,
                    "single_L_fp_S_delta": fp_s_a - fp_s_b,
                }
            )

    df_sum = pd.DataFrame(summary_rows)
    df_pair = pd.DataFrame(paired_rows, columns=[
        "seed", "decode_mode", "scope", "arm_a", "arm_b", "both_correct",
        "a_correct_b_wrong", "b_correct_a_wrong", "both_wrong", "net_diff", "emr_diff_pp",
        "mcnemar_exact_p", "single_L_fp_S_a", "single_L_fp_S_b", "single_L_fp_S_delta",
    ])
    target_dir, drive_dir = report_directories(f"proxy-ls-{seed}", out_dir, mirror_drive)
    written_paths = {
        "summary_csv": target_dir / f"proxy_ls_seed{seed}_summary.csv",
        "paired_csv": target_dir / f"proxy_ls_seed{seed}_paired.csv",
    }
    tables = {written_paths["summary_csv"]: df_sum.to_csv(index=False),
              written_paths["paired_csv"]: df_pair.to_csv(index=False)}
    if drive_dir is not None:
        tables.update({drive_dir / path.name: text for path, text in tables.items()})
    write_text_batch(tables)

    print(f"=== HELD-OUT REAL L+S PROXY EVALUATION (seed={seed}, arms={selected_arms}, Primary: raw@0.5) ===")
    print(f"Saved -> {written_paths['summary_csv']} & {written_paths['paired_csv']}")
    for mode in DECODE_MODES:
        print(f"\n--- Decode Mode: {mode} ---")
        sub = df_sum[df_sum["decode_mode"] == mode]
        for _, r in sub.iterrows():
            print(
                f"  {r['experiment']:14s} (seed={int(r['seed'])}, aug={int(r['aug_drawn']):4d}): "
                f"L+S EMR={r['ls_emr']*100:5.2f}% ({int(r['ls_exact']):3d}/{int(r['ls_n'])}) | "
                f"FN_S={int(r['ls_fn_S']):3d} ({r['ls_fn_S_rate']*100:5.2f}%) FN_L={int(r['ls_fn_L']):3d} | "
                f"Single-L FP_S={int(r['single_L_fp_S']):2d}/{int(r['single_L_n'])} ({r['single_L_fp_S_rate']*100:4.1f}%) | "
                f"Val(non-LS) AP={r['val_macro_ap']:.4f} EMR={r['val_emr']*100:5.2f}%"
            )

    if not df_pair.empty:
        print(f"\n=== PAIRED MCNEMAR ON HELD-OUT REAL L+S (seed={seed}, n={len(y_ls_ref)}) ===")
        for mode in ("raw", "val_threshold+constraint"):
            print(f"--- {mode} ---")
            for _, r in df_pair[df_pair["decode_mode"] == mode].iterrows():
                print(
                    f"  {r['arm_a']:14s} vs {r['arm_b']:14s}: "
                    f"纠正(A对B错)={int(r['a_correct_b_wrong']):3d}, 判错(B对A错)={int(r['b_correct_a_wrong']):3d}, "
                    f"净差={int(r['net_diff']):+4d} ({r['emr_diff_pp']:+.2f} pp, p={r['mcnemar_exact_p']:.2e}) | "
                    f"Single-L FP_S: {int(r['single_L_fp_S_a'])} vs {int(r['single_L_fp_S_b'])}"
                )

    if baseline_seed is not None and baseline_seed != seed:
        base_sum, base_pair = _load_baseline_seed_tables(int(baseline_seed))
        if base_sum is not None and base_pair is not None:
            print(f"\n=== SIDE-BY-SIDE SEED COMPARISON (seed={baseline_seed} vs seed={seed}) ===")
            for mode in ("raw", "val_threshold+constraint"):
                for arm_a, arm_b in selected_pairs:
                    cur_rows = df_pair[
                        (df_pair["decode_mode"] == mode) & (df_pair["arm_a"] == arm_a) & (df_pair["arm_b"] == arm_b)
                    ]
                    ref_rows = base_pair[
                        (base_pair["decode_mode"] == mode)
                        & (base_pair["arm_a"] == arm_a)
                        & (base_pair["arm_b"] == arm_b)
                    ]
                    if len(cur_rows) == 1 and len(ref_rows) == 1:
                        cr, rr = cur_rows.iloc[0], ref_rows.iloc[0]
                        print(
                            f"  [{mode:24s}] {arm_a} vs {arm_b} | "
                            f"seed={baseline_seed}: {int(rr['a_correct_b_wrong'])}/{int(rr['b_correct_a_wrong'])} "
                            f"(net {int(rr['net_diff']):+d}, {rr['emr_diff_pp']:+.2f} pp) | "
                            f"seed={seed}: {int(cr['a_correct_b_wrong'])}/{int(cr['b_correct_a_wrong'])} "
                            f"(net {int(cr['net_diff']):+d}, {cr['emr_diff_pp']:+.2f} pp)"
                        )

    return {
        "seed": seed,
        "arms": selected_arms,
        "summary": df_sum,
        "paired": df_pair,
        **written_paths,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate held-out L+S proxy runs for an explicit seed and arm subset"
    )
    parser.add_argument(
        "--seed",
        type=int,
        required=True,
        help="Explicit training seed to evaluate (e.g. 42 or 43); never silently defaults to 42",
    )
    parser.add_argument(
        "--arms",
        type=str,
        nargs="+",
        choices=PROXY_ARMS,
        default=None,
        help="Explicit list of proxy arms to evaluate (default: registered seed-43 pair or all four seed-42 arms)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Optional output directory (default: new local temporary directory)",
    )
    mirror = parser.add_mutually_exclusive_group()
    mirror.add_argument("--mirror-drive", action="store_true", help="Copy this recheck to a fresh Drive directory")
    mirror.add_argument("--no-drive-mirror", action="store_true", help="Keep results local (default)")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--data-path", type=str, default="data/raw.npz")
    parser.add_argument("--split-path", type=str, default=None)
    parser.add_argument(
        "--baseline-seed",
        type=int,
        default=42,
        help="Optional reference seed to display side-by-side when evaluating another seed",
    )
    args = parser.parse_args()
    evaluate_proxy_ls(
        seed=args.seed,
        arms=args.arms,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        mirror_drive=args.mirror_drive,
        device=args.device,
        data_path=args.data_path,
        split_path=args.split_path,
        baseline_seed=args.baseline_seed,
    )


if __name__ == "__main__":
    main()
