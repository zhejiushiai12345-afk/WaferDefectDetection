"""Evaluate the 4 developmental held-out L+S proxy arms on held-out real L+S & unseen single-L wafers.

Never reads or touches `standard.test`. Evaluates the latest completed `seed42` checkpoint for each arm
(`P_LS_none`, `P_LS_full_or`, `P_LS_local_or`, `P_LS_rand_or`) on:
1. `eval_ls_ids` (200 hash-deduplicated held-out real `L+S` wafers):
   - Primary metric: `raw@0.5` EMR (plus `val_threshold` and `val_threshold+constraint`)
   - `S` miss rate (FN_S), `L` miss rate (FN_L), extra false positives
2. `eval_single_l_ids` (100 unseen validation real single-defect `L` wafers):
   - False `S` alarm rate (`FP_S`), single-`L` EMR
3. `eval_single_s_ids` (100 unseen validation real single-defect `S` wafers):
   - `S` recall, single-`S` EMR
4. `val_ids` (2,002 non-`L+S` validation wafers): overall Macro-AP & EMR
5. Paired McNemar contingency tables across arms on `eval_ls_ids` and `eval_single_l_ids`.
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

from src import LABEL_ORDER
from src.augment import compute_pairs_fingerprint, load_pairs_manifest
from src.dataset import WaferDataset, load_data, verify_split_integrity
from src.evaluate import DECODE_MODES, compute_macro_ap, decode_predictions, infer_split_logits, resolve_checkpoint_thresholds
from src.model import build_model
from src.paths import atomic_copy, atomic_write_text, get_drive_root

PROXY_ARMS = ("P_LS_none", "P_LS_full_or", "P_LS_local_or", "P_LS_rand_or")
PAIRED_ARMS = (
    ("P_LS_local_or", "P_LS_none"),
    ("P_LS_local_or", "P_LS_rand_or"),
    ("P_LS_local_or", "P_LS_full_or"),
    ("P_LS_rand_or", "P_LS_none"),
    ("P_LS_full_or", "P_LS_none"),
)


def _find_latest_completed_run(exp_id: str, seed: int = 42) -> Path:
    drive_root = get_drive_root(create=False)
    base = drive_root / "results" / exp_id / f"seed{seed}"
    if not base.exists():
        base = REPO_ROOT / "results" / exp_id / f"seed{seed}"
    if not base.exists():
        raise FileNotFoundError(f"No runs directory found for {exp_id} seed={seed}")
    candidates = []
    for child in sorted(base.iterdir()):
        meta_p = child / "metadata.json"
        ckpt_p = child / "best.pth"
        if child.is_dir() and meta_p.exists() and ckpt_p.exists():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if meta.get("status") == "completed":
                candidates.append(child)
    if not candidates:
        raise FileNotFoundError(f"No completed run found for {exp_id} under {base}")
    return candidates[-1]


def evaluate_proxy_ls(out_dir: Path | None = None, mirror_drive: bool = True, device: str = "cpu") -> None:
    corpus = load_data("data/raw.npz")
    split_path = REPO_ROOT / "splits" / "proxy_ls.json"
    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    verified_fp = verify_split_integrity(corpus, split_data, split_file=split_path)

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

    for exp_id in PROXY_ARMS:
        run_dir = _find_latest_completed_run(exp_id, seed=42)
        ckpt_path = run_dir / "best.pth"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))

        # Verify strict provenance
        assert str(ckpt["dataset_fingerprint"]) == verified_fp["dataset_fingerprint"]
        assert str(ckpt["split_fingerprint"]) == verified_fp["split_fingerprint"]
        cfg = ckpt.get("config", {})
        if ckpt.get("pairs_fingerprint") and cfg.get("pairs_path"):
            cur_pfp = compute_pairs_fingerprint(load_pairs_manifest(cfg["pairs_path"]))
            assert cur_pfp == str(ckpt["pairs_fingerprint"])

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
                    "experiment": exp_id,
                    "run_id": run_dir.name,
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
    assert y_ls_ref is not None and y_l_ref is not None
    for mode in DECODE_MODES:
        for arm_a, arm_b in PAIRED_ARMS:
            ok_a = np.all(preds_by_arm[arm_a]["ls"][mode] == y_ls_ref, axis=1)
            ok_b = np.all(preds_by_arm[arm_b]["ls"][mode] == y_ls_ref, axis=1)
            a_only = int((ok_a & ~ok_b).sum())
            b_only = int((~ok_a & ok_b).sum())
            paired_rows.append(
                {
                    "decode_mode": mode,
                    "scope": "held_out_real_LS_200",
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "both_correct": int((ok_a & ok_b).sum()),
                    "a_correct_b_wrong": a_only,
                    "b_correct_a_wrong": b_only,
                    "both_wrong": int((~ok_a & ~ok_b).sum()),
                    "net_diff": a_only - b_only,
                    "emr_diff_pp": round((a_only - b_only) * 100.0 / len(y_ls_ref), 2),
                }
            )

    df_sum = pd.DataFrame(summary_rows)
    df_pair = pd.DataFrame(paired_rows)

    target_dir = out_dir or (REPO_ROOT / "results" / "proxy_ls_eval")
    target_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = get_drive_root(create=True) / "results" / "proxy_ls_eval" if mirror_drive else None
    for fname, df in (("proxy_ls_summary.csv", df_sum), ("proxy_ls_paired.csv", df_pair)):
        dst = target_dir / fname
        atomic_write_text(dst, df.to_csv(index=False))
        if drive_dir is not None and drive_dir.resolve() != target_dir.resolve():
            drive_dir.mkdir(parents=True, exist_ok=True)
            atomic_copy(dst, drive_dir / fname)

    print("=== HELD-OUT REAL L+S PROXY EVALUATION (Primary: raw@0.5) ===")
    for mode in DECODE_MODES:
        print(f"\n--- Decode Mode: {mode} ---")
        sub = df_sum[df_sum["decode_mode"] == mode]
        for _, r in sub.iterrows():
            print(
                f"  {r['experiment']:14s} (aug={int(r['aug_drawn']):4d}): "
                f"L+S EMR={r['ls_emr']*100:5.2f}% ({int(r['ls_exact']):3d}/200) | "
                f"FN_S={int(r['ls_fn_S']):3d} ({r['ls_fn_S_rate']*100:5.2f}%) FN_L={int(r['ls_fn_L']):3d} | "
                f"Single-L FP_S={int(r['single_L_fp_S']):2d}/100 ({r['single_L_fp_S_rate']*100:4.1f}%) | "
                f"Val(non-LS) AP={r['val_macro_ap']:.4f} EMR={r['val_emr']*100:5.2f}%"
            )

    print("\n=== PAIRED MCNEMAR ON HELD-OUT REAL L+S (n=200) ===")
    for mode in ("raw", "val_threshold+constraint"):
        print(f"--- {mode} ---")
        for _, r in df_pair[df_pair["decode_mode"] == mode].iterrows():
            print(
                f"  {r['arm_a']:14s} vs {r['arm_b']:14s}: "
                f"A对B错={int(r['a_correct_b_wrong']):3d}, B对A错={int(r['b_correct_a_wrong']):3d}, "
                f"净差={int(r['net_diff']):+4d} ({r['emr_diff_pp']:+.2f} pp)"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate held-out L+S proxy 4-arm runs")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--no-drive-mirror", action="store_true")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    evaluate_proxy_ls(
        out_dir=Path(args.out_dir) if args.out_dir else None,
        mirror_drive=not args.no_drive_mirror,
        device=args.device,
    )


if __name__ == "__main__":
    main()
