"""Zero-training morphological & domain-shift audit: Real 2-mixed (comp_gen.train) vs B2 vs B3.

Strictly uses ONLY Group B's allowed training data (`comp_gen.train` order-2 real wafers +
offline `B2.npz`, `B3.npz`, `pairs.jsonl`). Never reads `val_ids` or `test_ids`.

A new report directory contains the following CSVs.
- `domain_shift_summary.csv`: Overall, Scratch-containing (5 classes), and non-Scratch (8 classes) feature comparison
- `domain_shift_by_class.csv`: Per-fine-class morphological comparison across the 13 two-mixed classes
- `domain_shift_discriminator.csv`: Strictly source-disjoint Real-vs-B2 and Real-vs-B3 LogisticRegression ROC-AUC
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import label as cc_label
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.augment import ALLOWED_TWO_MIX_COMBINATIONS, load_pairs_manifest, load_verified_union_pool
from src.dataset import hash_wafer, load_data, verify_split_integrity
from src.paths import atomic_copy, atomic_write_text, report_directories, resolve_data_path

STRUCT_8 = np.ones((3, 3), dtype=int)
ALLOWED_FC_SET = {f"{a}+{b}" for a, b in ALLOWED_TWO_MIX_COMBINATIONS}


def extract_wafer_morphology(wafer: np.ndarray) -> dict[str, float]:
    """Compute interpretable morphological features on a single discrete 52x52 wafer map."""
    valid = wafer != 0
    fails = wafer == 2
    valid_dies = int(valid.sum())
    fail_count = int(fails.sum())
    fail_ratio = fail_count / max(valid_dies, 1)

    if fail_count == 0:
        return {
            "valid_dies": float(valid_dies),
            "fail_count": 0.0,
            "fail_ratio": 0.0,
            "iso1_count": 0.0,
            "iso1_density": 0.0,
            "iso1_share_of_fails": 0.0,
            "iso_le2_count": 0.0,
            "iso_le2_density": 0.0,
            "cc_count": 0.0,
            "largest_cc_ratio": 0.0,
            "mean_cc_size": 0.0,
            "thin_cc_pixels": 0.0,
            "thin_cc_share": 0.0,
        }

    cc, n_cc = cc_label(fails, structure=STRUCT_8)
    sizes = np.bincount(cc.ravel())[1:]  # exclude background label 0
    iso1_count = int((sizes == 1).sum())
    iso_le2_pixels = int(sizes[sizes <= 2].sum())
    largest_cc = int(sizes.max())

    # Proxy for elongated/thin structures (relevant to Scratch): components with area>=4 and low bbox fill
    thin_pixels = 0
    large_idxs = np.where(sizes >= 4)[0] + 1
    for comp_id in large_idxs:
        rs, cs = np.where(cc == comp_id)
        h_box = int(rs.max() - rs.min() + 1)
        w_box = int(cs.max() - cs.min() + 1)
        span = max(h_box, w_box)
        fill = len(rs) / float(h_box * w_box)
        if span >= 5 and fill <= 0.35:
            thin_pixels += len(rs)

    return {
        "valid_dies": float(valid_dies),
        "fail_count": float(fail_count),
        "fail_ratio": float(fail_ratio),
        "iso1_count": float(iso1_count),
        "iso1_density": float(iso1_count / max(valid_dies, 1)),
        "iso1_share_of_fails": float(iso1_count / max(fail_count, 1)),
        "iso_le2_count": float(iso_le2_pixels),
        "iso_le2_density": float(iso_le2_pixels / max(valid_dies, 1)),
        "cc_count": float(n_cc),
        "largest_cc_ratio": float(largest_cc / max(fail_count, 1)),
        "mean_cc_size": float(fail_count / max(n_cc, 1)),
        "thin_cc_pixels": float(thin_pixels),
        "thin_cc_share": float(thin_pixels / max(fail_count, 1)),
    }


def evaluate_source_disjoint_discriminator(
    df_real: pd.DataFrame,
    df_syn: pd.DataFrame,
    feature_cols: list[str],
    n_repeats: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate Real-vs-Synthetic ROC-AUC with STRICTLY disjoint source wafers across train/eval splits."""
    rng = np.random.default_rng(seed)
    all_sources = sorted(set(df_syn["source_id_a"].tolist()) | set(df_syn["source_id_b"].tolist()))
    real_indices = np.arange(len(df_real))

    aucs: list[float] = []
    n_train_syn_list: list[int] = []
    n_eval_syn_list: list[int] = []

    for _ in range(n_repeats):
        perm_src = rng.permutation(all_sources)
        split_pt = int(round(0.6 * len(perm_src)))
        train_src = set(perm_src[:split_pt].tolist())
        eval_src = set(perm_src[split_pt:].tolist())

        syn_tr_mask = df_syn["source_id_a"].isin(train_src) & df_syn["source_id_b"].isin(train_src)
        syn_ev_mask = df_syn["source_id_a"].isin(eval_src) & df_syn["source_id_b"].isin(eval_src)
        syn_tr = df_syn[syn_tr_mask]
        syn_ev = df_syn[syn_ev_mask]
        if len(syn_tr) < 10 or len(syn_ev) < 10:
            continue

        # Assert zero source-wafer overlap between train and eval synthetic partitions
        tr_used = set(syn_tr["source_id_a"]) | set(syn_tr["source_id_b"])
        ev_used = set(syn_ev["source_id_a"]) | set(syn_ev["source_id_b"])
        if tr_used & ev_used:
            raise ValueError("Source wafer leakage between discriminator train and evaluation splits")

        perm_real = rng.permutation(real_indices)
        r_pt = int(round(0.6 * len(perm_real)))
        real_tr = df_real.iloc[perm_real[:r_pt]]
        real_ev = df_real.iloc[perm_real[r_pt:]]

        X_tr = np.vstack([real_tr[feature_cols].to_numpy(), syn_tr[feature_cols].to_numpy()])
        y_tr = np.concatenate([np.zeros(len(real_tr), dtype=int), np.ones(len(syn_tr), dtype=int)])
        X_ev = np.vstack([real_ev[feature_cols].to_numpy(), syn_ev[feature_cols].to_numpy()])
        y_ev = np.concatenate([np.zeros(len(real_ev), dtype=int), np.ones(len(syn_ev), dtype=int)])

        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
        clf.fit(X_tr, y_tr)
        scores = clf.predict_proba(X_ev)[:, 1]
        aucs.append(float(roc_auc_score(y_ev, scores)))
        n_train_syn_list.append(len(syn_tr))
        n_eval_syn_list.append(len(syn_ev))

    return {
        "n_splits": len(aucs),
        "mean_roc_auc": round(float(np.mean(aucs)), 4) if aucs else None,
        "std_roc_auc": round(float(np.std(aucs, ddof=1)), 4) if len(aucs) > 1 else 0.0,
        "mean_n_train_syn": round(float(np.mean(n_train_syn_list)), 1) if n_train_syn_list else 0.0,
        "mean_n_eval_syn": round(float(np.mean(n_eval_syn_list)), 1) if n_eval_syn_list else 0.0,
    }


def run_domain_shift_audit(out_dir: Path | None = None, mirror_drive: bool = False) -> dict[str, pd.DataFrame]:
    corpus = load_data("data/raw.npz")
    cg_path = REPO_ROOT / "splits" / "comp_gen.json"
    cg = json.loads(cg_path.read_text(encoding="utf-8"))
    verify_split_integrity(corpus, cg, split_file=cg_path, require_parent=True)

    # Strictly comp_gen.train real samples only (ZERO val/test access):
    # collect Normal (order 0), allowed single-defect sources (order 1 excl NF/R), and real 2-mixed (order 2)
    real_rows: list[dict[str, Any]] = []
    real_01_rows: list[dict[str, Any]] = []
    for sid in cg["train_ids"]:
        idx = corpus.id_to_index[sid]
        order = int(corpus.orders[idx])
        fc = corpus.fine_classes[idx]
        w = corpus.wafers[idx]
        if order == 0:
            real_01_rows.append(
                {
                    "group": "Real_0_normal",
                    "sample_id": sid,
                    "fine_class": fc,
                    "has_scratch": False,
                    "mask_hash": hash_wafer((w != 0).astype(np.uint8)),
                    "source_id_a": sid,
                    "source_id_b": sid,
                    **extract_wafer_morphology(w),
                }
            )
            continue
        if order == 1 and fc not in ("NF", "R"):
            real_01_rows.append(
                {
                    "group": "Real_1_single_src",
                    "sample_id": sid,
                    "fine_class": fc,
                    "has_scratch": (fc == "S"),
                    "mask_hash": hash_wafer((w != 0).astype(np.uint8)),
                    "source_id_a": sid,
                    "source_id_b": sid,
                    **extract_wafer_morphology(w),
                }
            )
            continue
        if order != 2 or fc not in ALLOWED_FC_SET:
            continue
        feats = extract_wafer_morphology(w)
        real_rows.append(
            {
                "group": "Real_2mix",
                "sample_id": sid,
                "fine_class": fc,
                "has_scratch": ("S" in fc.split("+")),
                "mask_hash": hash_wafer((w != 0).astype(np.uint8)),
                "source_id_a": sid,
                "source_id_b": sid,
                **feats,
            }
        )
    df_real = pd.DataFrame(real_rows)
    df_real_01 = pd.DataFrame(real_01_rows)

    pairs = load_pairs_manifest("synthetic/pairs.jsonl")
    b2_wafers, _, _, _ = load_verified_union_pool(
        corpus, cg, resolve_data_path("synthetic/B2.npz"), "synthetic/pairs.jsonl", "union_direct",
    )
    b3_wafers, _, _, _ = load_verified_union_pool(
        corpus, cg, resolve_data_path("synthetic/B3.npz"), "synthetic/pairs.jsonl", "union_denoised",
    )

    b2_rows, b3_rows, pair_decomp_rows = [], [], []
    for i, rec in enumerate(pairs):
        fc = str(rec["fine_class"])
        has_s = "S" in fc.split("+")
        ia = corpus.id_to_index[str(rec["source_id_a"])]
        ib = corpus.id_to_index[str(rec["source_id_b"])]
        wa = corpus.wafers[ia]
        wb = corpus.wafers[ib]
        valid = (wa != 0) & (wb != 0)
        n_valid = max(int(valid.sum()), 1)
        fa = (wa == 2) & valid
        fb = (wb == 2) & valid
        p_a = float(fa.sum()) / n_valid
        p_b = float(fb.sum()) / n_valid
        p_inter = float((fa & fb).sum()) / n_valid
        p_union = float((fa | fb).sum()) / n_valid
        # Exact identity: p_union == p_a + p_b - p_inter
        if not abs(p_union - (p_a + p_b - p_inter)) < 1e-9:
            raise ValueError("Intersection/union pixel counts are inconsistent")
        pair_decomp_rows.append(
            {
                "pair_id": str(rec["pair_id"]),
                "fine_class": fc,
                "class_a": str(rec["class_a"]),
                "class_b": str(rec["class_b"]),
                "has_scratch": has_s,
                "p_a": p_a,
                "p_b": p_b,
                "p_inter": p_inter,
                "p_union": p_union,
                "p_indep_ref": p_a + p_b - p_a * p_b,
                "overlap_vs_indep": p_inter - (p_a * p_b),
            }
        )
        common = {
            "sample_id": str(rec["pair_id"]),
            "fine_class": fc,
            "has_scratch": has_s,
            "mask_hash": str(rec["mask_hash"]),
            "source_id_a": str(rec["source_id_a"]),
            "source_id_b": str(rec["source_id_b"]),
        }
        b2_rows.append({"group": "B2_direct", **common, **extract_wafer_morphology(b2_wafers[i])})
        b3_rows.append({"group": "B3_denoised", **common, **extract_wafer_morphology(b3_wafers[i])})

    df_b2 = pd.DataFrame(b2_rows)
    df_b3 = pd.DataFrame(b3_rows)
    df_pair_decomp_raw = pd.DataFrame(pair_decomp_rows)

    decomp_summary_rows = []
    for a, b in ALLOWED_TWO_MIX_COMBINATIONS:
        fc = f"{a}+{b}"
        sub = df_pair_decomp_raw[df_pair_decomp_raw["fine_class"] == fc]
        real_fc_fr = float(df_real[df_real["fine_class"] == fc]["fail_ratio"].mean())
        decomp_summary_rows.append(
            {
                "fine_class": fc,
                "class_a": a,
                "class_b": b,
                "has_scratch": ("S" in (a, b)),
                "n_pairs": len(sub),
                "real_2mix_fail_ratio": round(real_fc_fr, 6),
                "p_a_mean": round(float(sub["p_a"].mean()), 6),
                "p_b_mean": round(float(sub["p_b"].mean()), 6),
                "p_inter_mean": round(float(sub["p_inter"].mean()), 6),
                "p_union_mean": round(float(sub["p_union"].mean()), 6),
                "excess_over_real": round(float(sub["p_union"].mean()) - real_fc_fr, 6),
                "p_indep_ref_mean": round(float(sub["p_indep_ref"].mean()), 6),
                "overlap_minus_indep": round(float(sub["overlap_vs_indep"].mean()), 6),
            }
        )
    # Append overall aggregate row
    all_real_fr = float(df_real["fail_ratio"].mean())
    decomp_summary_rows.append(
        {
            "fine_class": "ALL_13",
            "class_a": "*",
            "class_b": "*",
            "has_scratch": None,
            "n_pairs": len(df_pair_decomp_raw),
            "real_2mix_fail_ratio": round(all_real_fr, 6),
            "p_a_mean": round(float(df_pair_decomp_raw["p_a"].mean()), 6),
            "p_b_mean": round(float(df_pair_decomp_raw["p_b"].mean()), 6),
            "p_inter_mean": round(float(df_pair_decomp_raw["p_inter"].mean()), 6),
            "p_union_mean": round(float(df_pair_decomp_raw["p_union"].mean()), 6),
            "excess_over_real": round(float(df_pair_decomp_raw["p_union"].mean()) - all_real_fr, 6),
            "p_indep_ref_mean": round(float(df_pair_decomp_raw["p_indep_ref"].mean()), 6),
            "overlap_minus_indep": round(float(df_pair_decomp_raw["overlap_vs_indep"].mean()), 6),
        }
    )
    df_pair_decomp = pd.DataFrame(decomp_summary_rows)

    # Check exact valid-mask alignment between real 2-mixed and synthetic pools
    real_masks = set(df_real["mask_hash"])
    syn_masks = set(df_b2["mask_hash"])
    shared_masks = real_masks & syn_masks

    df_all = pd.concat([df_real, df_b2, df_b3], ignore_index=True)
    df_matched = df_all[df_all["mask_hash"].isin(shared_masks)].copy()

    metric_cols = [
        "fail_count",
        "fail_ratio",
        "iso1_count",
        "iso1_density",
        "iso1_share_of_fails",
        "iso_le2_count",
        "iso_le2_density",
        "cc_count",
        "largest_cc_ratio",
        "mean_cc_size",
        "thin_cc_pixels",
        "thin_cc_share",
    ]

    # 1. Summary across Real 0/1 baselines + All 13 classes, Scratch (5), non-Scratch (8), and mask-matched subset
    summary_rows = []
    for grp in ("Real_0_normal", "Real_1_single_src"):
        g = df_real_01[df_real_01["group"] == grp]
        row: dict[str, Any] = {"subset": "train_source_baseline", "group": grp, "n": len(g)}
        for col in metric_cols:
            row[f"{col}_mean"] = round(float(g[col].mean()), 6)
            row[f"{col}_median"] = round(float(g[col].median()), 6)
        summary_rows.append(row)

    subsets = [
        ("all_13_classes", df_all),
        ("matched_mask_all_13", df_matched),
        ("scratch_5_classes", df_all[df_all["has_scratch"]]),
        ("non_scratch_8_classes", df_all[~df_all["has_scratch"]]),
    ]
    for sub_name, sub_df in subsets:
        for grp in ("Real_2mix", "B2_direct", "B3_denoised"):
            g = sub_df[sub_df["group"] == grp]
            row = {"subset": sub_name, "group": grp, "n": len(g)}
            for col in metric_cols:
                row[f"{col}_mean"] = round(float(g[col].mean()), 6)
                row[f"{col}_median"] = round(float(g[col].median()), 6)
            summary_rows.append(row)
    df_summary = pd.DataFrame(summary_rows)

    # 2. Per fine-class comparison
    class_rows = []
    for a, b in ALLOWED_TWO_MIX_COMBINATIONS:
        fc = f"{a}+{b}"
        for grp in ("Real_2mix", "B2_direct", "B3_denoised"):
            g = df_all[(df_all["fine_class"] == fc) & (df_all["group"] == grp)]
            row = {
                "fine_class": fc,
                "has_scratch": ("S" in (a, b)),
                "group": grp,
                "n": len(g),
                "fail_ratio_mean": round(float(g["fail_ratio"].mean()), 6),
                "iso1_count_mean": round(float(g["iso1_count"].mean()), 3),
                "iso1_density_mean": round(float(g["iso1_density"].mean()), 6),
                "cc_count_mean": round(float(g["cc_count"].mean()), 3),
                "largest_cc_ratio_mean": round(float(g["largest_cc_ratio"].mean()), 6),
                "thin_cc_pixels_mean": round(float(g["thin_cc_pixels"].mean()), 3),
            }
            class_rows.append(row)
    df_by_class = pd.DataFrame(class_rows)

    # 3. Source-disjoint Real vs Synthetic discriminator ROC-AUC
    feature_sets = {
        "iso1_density_only": ["iso1_density"],
        "fail_ratio_only": ["fail_ratio"],
        "basic_6_morph": [
            "fail_ratio",
            "iso1_density",
            "iso_le2_density",
            "cc_count",
            "largest_cc_ratio",
            "mean_cc_size",
        ],
    }
    disc_rows = []
    for sub_name, r_sub, b2_sub, b3_sub in (
        ("all_13_classes", df_real, df_b2, df_b3),
        ("matched_mask_all_13", df_real[df_real["mask_hash"].isin(shared_masks)], df_b2[df_b2["mask_hash"].isin(shared_masks)], df_b3[df_b3["mask_hash"].isin(shared_masks)]),
        ("scratch_5_classes", df_real[df_real["has_scratch"]], df_b2[df_b2["has_scratch"]], df_b3[df_b3["has_scratch"]]),
        ("non_scratch_8_classes", df_real[~df_real["has_scratch"]], df_b2[~df_b2["has_scratch"]], df_b3[~df_b3["has_scratch"]]),
    ):
        for syn_name, syn_sub in (("Real_vs_B2", b2_sub), ("Real_vs_B3", b3_sub)):
            for fs_name, cols in feature_sets.items():
                stats = evaluate_source_disjoint_discriminator(r_sub, syn_sub, cols, n_repeats=5, seed=42)
                disc_rows.append(
                    {
                        "subset": sub_name,
                        "task": syn_name,
                        "feature_set": fs_name,
                        "n_real_total": len(r_sub),
                        "n_syn_total": len(syn_sub),
                        **stats,
                    }
                )
    df_disc = pd.DataFrame(disc_rows)

    tables = {
        "domain_shift_summary.csv": df_summary,
        "domain_shift_by_class.csv": df_by_class,
        "domain_shift_discriminator.csv": df_disc,
        "pair_union_decomposition.csv": df_pair_decomp,
    }

    target_dir, drive_dir = report_directories("domain_shift_audit", out_dir, mirror_drive)

    for fname, df in tables.items():
        dst = target_dir / fname
        atomic_write_text(dst, df.to_csv(index=False))
        if drive_dir is not None and drive_dir.resolve() != target_dir.resolve():
            drive_dir.mkdir(parents=True, exist_ok=True)
            atomic_copy(dst, drive_dir / fname)

    print(f"Mask overlap: real_masks={len(real_masks)}, syn_masks={len(syn_masks)}, shared={len(shared_masks)}")
    print(f"Samples: Real_2mix={len(df_real)}, B2={len(df_b2)}, B3={len(df_b3)} | matched_mask Real={len(df_real[df_real['mask_hash'].isin(shared_masks)])}, Syn={len(df_b2[df_b2['mask_hash'].isin(shared_masks)])}")
    print("\n=== MORPHOLOGY SUMMARY ===")
    for sub in ("train_source_baseline", "all_13_classes", "scratch_5_classes", "non_scratch_8_classes"):
        print(f"\n[{sub}]")
        for _, r in df_summary[df_summary["subset"] == sub].iterrows():
            print(
                f"  {r['group']:17s} (n={int(r['n']):4d}): fail_ratio={r['fail_ratio_mean']:.4f} | "
                f"iso1_cnt={r['iso1_count_mean']:6.2f} (dens={r['iso1_density_mean']:.5f}) | "
                f"iso_le2_px={r['iso_le2_count_mean']:6.2f} | cc_cnt={r['cc_count_mean']:6.2f} | "
                f"largest_cc={r['largest_cc_ratio_mean']:.4f}"
            )
    print("\n=== PAIR-LEVEL EXACT UNION DECOMPOSITION (p_union = p_A + p_B - p_inter) ===")
    for _, r in df_pair_decomp.iterrows():
        print(
            f"  {r['fine_class']:6s} (n={int(r['n_pairs']):4d}): Real={r['real_2mix_fail_ratio']:.4f} | "
            f"p_A={r['p_a_mean']:.4f} + p_B={r['p_b_mean']:.4f} - p_inter={r['p_inter_mean']:.4f} = "
            f"p_union={r['p_union_mean']:.4f} (excess={r['excess_over_real']:+.4f}, inter-pApB={r['overlap_minus_indep']:+.4f})"
        )

    print("\n=== SOURCE-DISJOINT DISCRIMINATOR ROC-AUC (5 repeats) ===")
    for _, r in df_disc.iterrows():
        print(
            f"  {r['subset']:22s} | {r['task']:10s} | {r['feature_set']:18s} | "
            f"AUC={r['mean_roc_auc']:.4f} +/- {r['std_roc_auc']:.4f} (eval_syn~{r['mean_n_eval_syn']:.0f})"
        )

    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit train-only morphological domain shift: Real 2-mix vs B2 vs B3")
    parser.add_argument("--out-dir", type=str, default=None)
    mirror = parser.add_mutually_exclusive_group()
    mirror.add_argument("--mirror-drive", action="store_true", help="Copy this recheck to a fresh Drive directory")
    mirror.add_argument("--no-drive-mirror", action="store_true", help="Keep results local (default)")
    args = parser.parse_args()

    out = Path(args.out_dir) if args.out_dir else None
    run_domain_shift_audit(out_dir=out, mirror_drive=args.mirror_drive)


if __name__ == "__main__":
    main()
