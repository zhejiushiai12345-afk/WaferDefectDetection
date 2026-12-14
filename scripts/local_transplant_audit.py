"""Stage 1 Zero-GPU Audit — Diversified 13-Combo Local Foreground Transplant QA & Galleries.

Strictly uses ONLY `comp_gen.train` samples (ZERO validation or test access).
On the EXACT same diversified 2,253 strictly valid-mask-matched pairs (and its verbatim 866-pair
5-scratch-combo subset):
1. Generates & verifies `synthetic/local_transplant_all13_pairs.jsonl` (2,253 pairs) and
   `synthetic/local_transplant_s5_pairs.jsonl` (866 verbatim subset) under the new output directory. Drive mirroring is opt-in.
2. Compares `Real_2mix` (comp_gen.train, n=2,600) vs `SamePair_Full_OR` vs `Local_Transplant`
   across all 13 combos and aggregates (`ALL_13`, `S5_SCRATCH`, `NON_S8`).
3. Exports reproducible CSV tables in the new report directory.
   - `local_transplant_pair_diversity.csv`
   - `local_transplant_extraction_qa.csv`
   - `local_transplant_combo_summary.csv`
4. Exports crisp 13-combo visual inspection sheets in the new report directory.
   - `local_transplant_gallery_typical_13.png` (median net-added per combo)
   - `local_transplant_gallery_min_net_13.png` (minimum net-added per combo)
   - `local_transplant_gallery_max_overlap_13.png` (maximum overlap ratio per combo)
   - `local_transplant_gallery_edge_cases.png` (all fallback pairs + ring/edge extreme cases)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.domain_shift_audit import extract_wafer_morphology
from src.augment import (
    ALLOWED_TWO_MIX_COMBINATIONS,
    LOCAL_TRANSPLANT_ROLE_MAP,
    LOCAL_TRANSPLANT_SCRATCH_COMBOS,
    build_local_transplant_manifests,
    extract_donor_foreground,
    reconstruct_local_transplant_wafer,
    save_local_transplant_artifacts,
    verify_local_transplant_manifest,
)
from src.dataset import load_data, verify_split_integrity
from src.paths import atomic_copy, atomic_write_text, report_directories

BASIC_6_MORPH = [
    "fail_ratio",
    "iso1_density",
    "iso_le2_density",
    "cc_count",
    "largest_cc_ratio",
    "mean_cc_size",
]

ORDERED_13_COMBOS: tuple[str, ...] = (
    # 5 scratch combos first (exact S5 subset)
    "C+S",
    "D+S",
    "EL+S",
    "ER+S",
    "L+S",
    # 3 Center-donor combos
    "C+EL",
    "C+ER",
    "C+L",
    # 3 Donut-donor combos
    "D+EL",
    "D+ER",
    "D+L",
    # 2 Edge-donor combos (L host)
    "EL+L",
    "ER+L",
)
if set(ORDERED_13_COMBOS) != {f"{a}+{b}" for a, b in ALLOWED_TWO_MIX_COMBINATIONS}:
    raise ValueError("Incomplete combo order")


def eval_source_disjoint_auc_hosts_donors(
    df_real: pd.DataFrame,
    df_syn: pd.DataFrame,
    feature_cols: list[str],
    n_repeats: int = 5,
    seed: int = 42,
) -> tuple[float | None, float]:
    """Strictly source-disjoint Real vs Synthetic LogisticRegression ROC-AUC (zero host/donor overlap)."""
    rng = np.random.default_rng(seed)
    all_h = sorted(set(df_syn["host_id"].tolist()))
    all_d = sorted(set(df_syn["donor_id"].tolist()))
    real_idxs = np.arange(len(df_real))

    aucs: list[float] = []
    for _ in range(n_repeats):
        ph = rng.permutation(all_h)
        pd_perm = rng.permutation(all_d)
        tr_h = set(ph[: int(round(0.6 * len(ph)))].tolist())
        ev_h = set(ph[int(round(0.6 * len(ph))) :].tolist())
        tr_d = set(pd_perm[: int(round(0.6 * len(pd_perm)))].tolist())
        ev_d = set(pd_perm[int(round(0.6 * len(pd_perm))) :].tolist())

        syn_tr = df_syn[df_syn["host_id"].isin(tr_h) & df_syn["donor_id"].isin(tr_d)]
        syn_ev = df_syn[df_syn["host_id"].isin(ev_h) & df_syn["donor_id"].isin(ev_d)]
        if len(syn_tr) < 10 or len(syn_ev) < 10:
            continue
        train_sources = set(syn_tr["host_id"]) | set(syn_tr["donor_id"])
        eval_sources = set(syn_ev["host_id"]) | set(syn_ev["donor_id"])
        if train_sources & eval_sources:
            raise ValueError("Source leakage between discriminator train and evaluation splits")

        pr = rng.permutation(real_idxs)
        r_pt = int(round(0.6 * len(pr)))
        real_tr = df_real.iloc[pr[:r_pt]]
        real_ev = df_real.iloc[pr[r_pt:]]

        X_tr = np.vstack([real_tr[feature_cols].to_numpy(), syn_tr[feature_cols].to_numpy()])
        y_tr = np.concatenate([np.zeros(len(real_tr), dtype=int), np.ones(len(syn_tr), dtype=int)])
        X_ev = np.vstack([real_ev[feature_cols].to_numpy(), syn_ev[feature_cols].to_numpy()])
        y_ev = np.concatenate([np.zeros(len(real_ev), dtype=int), np.ones(len(syn_ev), dtype=int)])

        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
        clf.fit(X_tr, y_tr)
        aucs.append(float(roc_auc_score(y_ev, clf.predict_proba(X_ev)[:, 1])))

    if not aucs:
        return None, 0.0
    return round(float(np.mean(aucs)), 4), round(float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0, 4)


def render_wafer_rgb(
    wafer: np.ndarray,
    highlight_mask: np.ndarray | None = None,
    overlap_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Render 52x52 discrete wafer as uint8 RGB.

    0=dark slate, 1=steel blue, 2=coral red; optional yellow=extracted/net-added, cyan=overlap.
    """
    rgb = np.zeros((52, 52, 3), dtype=np.uint8)
    rgb[wafer == 0] = [36, 41, 51]
    rgb[wafer == 1] = [56, 122, 184]
    rgb[wafer == 2] = [230, 61, 61]
    if overlap_mask is not None:
        rgb[overlap_mask] = [80, 230, 255]
    if highlight_mask is not None:
        rgb[highlight_mask] = [255, 209, 38]
    return rgb


def save_six_column_gallery(
    rows_spec: list[dict[str, Any]],
    title: str,
    out_png: Path,
    scale: int = 2,
) -> None:
    """Save a crisp 6-column comparison sheet: Donor | Extracted FG | Host | Full OR | Local Transplant | Real 2-Mix."""
    if not rows_spec:
        return
    tile = 52 * scale
    pad_x = 10
    pad_y = 22
    left_margin = 165
    top_margin = 48
    n_rows = len(rows_spec)
    n_cols = 6

    w_img = left_margin + n_cols * (tile + pad_x) + pad_x
    h_img = top_margin + n_rows * (tile + pad_y) + pad_y
    canvas = Image.new("RGB", (w_img, h_img), (20, 24, 31))
    draw = ImageDraw.Draw(canvas)

    draw.text((12, 8), title, fill=(240, 244, 248))
    col_titles = [
        "1. Donor (Real)",
        "2. Extracted FG",
        "3. Host (Real)",
        "4. Same-Pair Full OR",
        "5. Local (Y=Net C=Ov)",
        "6. Real 2-Mix Ref",
    ]
    for c_idx, ct in enumerate(col_titles):
        x0 = left_margin + c_idx * (tile + pad_x)
        draw.text((x0 + 2, 28), ct, fill=(185, 205, 230))

    for r_idx, item in enumerate(rows_spec):
        y0 = top_margin + r_idx * (tile + pad_y)
        for li, line in enumerate(item["row_label"].splitlines()):
            draw.text((8, y0 + 18 + li * 15), line, fill=(232, 238, 245))

        wa = item["w_host"]
        wb = item["w_donor"]
        fg = item["fg_mask"]
        w_full = item["w_full_or"]
        w_loc = item["w_local"]
        w_ref = item["w_real_ref"]

        valid = wa != 0
        nv = max(int(valid.sum()), 1)
        fa = (wa == 2) & valid
        net_m = fg & (~fa)
        ov_m = fg & fa

        panels = [
            (
                render_wafer_rgb(wb),
                f"{item['donor_cls']} f={int((wb == 2).sum())}",
            ),
            (
                render_wafer_rgb(wb, highlight_mask=fg),
                f"ext={item['ext_px']}px" + (" FB" if item["fb"] else ""),
            ),
            (
                render_wafer_rgb(wa),
                f"{item['host_cls']} f={int(fa.sum())}",
            ),
            (
                render_wafer_rgb(w_full),
                f"fail={int((w_full == 2).sum()) / nv * 100:.1f}%",
            ),
            (
                render_wafer_rgb(w_loc, highlight_mask=net_m, overlap_mask=ov_m),
                f"+{item['net_px']}px ov={item['ov_ratio'] * 100:.0f}%",
            ),
            (
                render_wafer_rgb(w_ref),
                f"real={int((w_ref == 2).sum()) / max(int((w_ref != 0).sum()), 1) * 100:.1f}%",
            ),
        ]
        for c_idx, (rgb_arr, cap) in enumerate(panels):
            x0 = left_margin + c_idx * (tile + pad_x)
            im = Image.fromarray(rgb_arr, mode="RGB").resize((tile, tile), resample=Image.NEAREST)
            canvas.paste(im, (x0, y0))
            draw.text((x0 + 2, y0 + tile + 3), cap, fill=(215, 222, 232))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def run_stage1_audit(
    ratio: float = 0.25,
    seed: int = 42,
    out_dir: Path | None = None,
    mirror_drive: bool = False,
) -> dict[str, Any]:
    corpus = load_data("data/raw.npz")
    cg_path = REPO_ROOT / "splits" / "comp_gen.json"
    cg = json.loads(cg_path.read_text(encoding="utf-8"))
    verify_split_integrity(corpus, cg, split_file=cg_path, require_parent=True)

    # 1. Build, save, and strictly verify diversified 2,253-pair all13 & verbatim 866-pair s5 manifests
    built = build_local_transplant_manifests(corpus, cg["train_ids"], ratio=ratio, seed=seed)
    target_dir, drive_dir = report_directories("local_transplant_audit", out_dir, mirror_drive)
    saved_syn = save_local_transplant_artifacts(
        built,
        dataset_fingerprint=corpus.dataset_fingerprint,
        split_fingerprint=cg["split_fingerprint"],
        out_dir=target_dir / "synthetic",
        mirror_to_repo=False,
    )
    v_all13 = verify_local_transplant_manifest(
        corpus, cg, saved_syn["local_transplant_all13_pairs"], expected_subset=None
    )
    v_s5 = verify_local_transplant_manifest(
        corpus, cg, saved_syn["local_transplant_s5_pairs"], expected_subset="s5"
    )
    # Confirm verbatim S5 subset identity
    all13_s5_slice = [r for r in v_all13["pairs"] if r["donor_class"] == "S"]
    if v_s5["pairs"] != all13_s5_slice:
        raise ValueError("S5 manifest must be an exact verbatim slice of All-13")
    if drive_dir is not None:
        for f in saved_syn.values():
            atomic_copy(f, drive_dir / "synthetic" / f.name)

    # 2. Extract real order-2 reference morphology strictly from comp_gen.train
    real_by_fc: dict[str, list[tuple[str, np.ndarray]]] = defaultdict(list)
    real_morph_rows: list[dict[str, Any]] = []
    for sid in cg["train_ids"]:
        idx = corpus.id_to_index[sid]
        if int(corpus.orders[idx]) != 2:
            continue
        fc = corpus.fine_classes[idx]
        if fc not in LOCAL_TRANSPLANT_ROLE_MAP:
            continue
        w = corpus.wafers[idx]
        real_by_fc[fc].append((sid, w))
        real_morph_rows.append(
            {
                "fine_class": fc,
                "sample_id": sid,
                **extract_wafer_morphology(w),
            }
        )
    df_real = pd.DataFrame(real_morph_rows)

    # 3. Compute per-pair QA and same-pair Full OR vs Local Transplant morphology across all 2,253 pairs
    qa_rows: list[dict[str, Any]] = []
    full_morph_rows: list[dict[str, Any]] = []
    local_morph_rows: list[dict[str, Any]] = []
    pair_payloads_by_fc: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in v_all13["pairs"]:
        fc = str(rec["fine_class"])
        ih = corpus.id_to_index[str(rec["host_id"])]
        idn = corpus.id_to_index[str(rec["donor_id"])]
        wa = corpus.wafers[ih]
        wb = corpus.wafers[idn]
        valid = wa != 0
        nv = max(int(valid.sum()), 1)

        fg_mask, ext_info = extract_donor_foreground(wb, str(rec["donor_class"]))
        fg_mask = fg_mask & (wb == 2) & valid
        w_loc = reconstruct_local_transplant_wafer(wa, wb, rec, variant="local_transplant")
        w_full = reconstruct_local_transplant_wafer(wa, wb, rec, variant="full_or")

        m_loc = extract_wafer_morphology(w_loc)
        m_full = extract_wafer_morphology(w_full)

        full_morph_rows.append(
            {
                "fine_class": fc,
                "pair_id": rec["pair_id"],
                "host_id": rec["host_id"],
                "donor_id": rec["donor_id"],
                "donor_class": rec["donor_class"],
                **m_full,
            }
        )
        local_morph_rows.append(
            {
                "fine_class": fc,
                "pair_id": rec["pair_id"],
                "host_id": rec["host_id"],
                "donor_id": rec["donor_id"],
                "donor_class": rec["donor_class"],
                **m_loc,
            }
        )

        qa_row = {
            "pair_id": rec["pair_id"],
            "fine_class": fc,
            "is_scratch_combo": int(fc in LOCAL_TRANSPLANT_SCRATCH_COMBOS),
            "host_class": rec["host_class"],
            "donor_class": rec["donor_class"],
            "host_id": rec["host_id"],
            "donor_id": rec["donor_id"],
            "valid_dies": nv,
            "host_fails": int(rec["host_fails"]),
            "donor_fails": int(rec["donor_fails"]),
            "extracted_pixels": int(rec["extracted_pixels"]),
            "overlap_pixels": int(rec["overlap_pixels"]),
            "net_added_pixels": int(rec["net_added_pixels"]),
            "overlap_ratio": float(rec["overlap_ratio"]),
            "local_fails": int(rec["local_fails"]),
            "full_or_fails": int(rec["full_or_fails"]),
            "local_fail_ratio": round(float(rec["local_fails"]) / nv, 6),
            "full_or_fail_ratio": round(float(rec["full_or_fails"]) / nv, 6),
            "used_fallback": int(bool(rec["used_fallback"])),
            "donor_num_components": int(ext_info.get("num_components", 0)),
            "donor_ang_cov12": rec.get("donor_ang_cov12", ""),
            "donor_arc_deg": rec.get("donor_arc_deg", ""),
            "flag_net_lt15": int(int(rec["net_added_pixels"]) < 15),
            "flag_overlap_ge050": int(float(rec["overlap_ratio"]) >= 0.50),
            "flag_overlap_ge070": int(float(rec["overlap_ratio"]) >= 0.70),
        }
        qa_rows.append(qa_row)

        pair_payloads_by_fc[fc].append(
            {
                "rec": rec,
                "ext_info": ext_info,
                "w_host": wa,
                "w_donor": wb,
                "fg_mask": fg_mask,
                "w_local": w_loc,
                "w_full_or": w_full,
            }
        )

    df_qa = pd.DataFrame(qa_rows)
    df_full = pd.DataFrame(full_morph_rows)
    df_loc = pd.DataFrame(local_morph_rows)

    # 4. Pair diversity summary table (per combo + global class reuse across all 13 & S5)
    div_rows: list[dict[str, Any]] = []
    for fc in ORDERED_13_COMBOS:
        sub = df_qa[df_qa["fine_class"] == fc]
        h_vc = sub["host_id"].value_counts()
        d_vc = sub["donor_id"].value_counts()
        div_rows.append(
            {
                "scope": "combo",
                "name": fc,
                "host_class": sub.iloc[0]["host_class"],
                "donor_class": sub.iloc[0]["donor_class"],
                "n_pairs": len(sub),
                "unique_hosts": int(len(h_vc)),
                "unique_donors": int(len(d_vc)),
                "max_host_reuse": int(h_vc.max()),
                "max_donor_reuse": int(d_vc.max()),
            }
        )
    for scope_name, df_sub in (("global_all13_by_class", df_qa), ("global_s5_by_class", df_qa[df_qa["is_scratch_combo"] == 1])):
        by_cls_ids: dict[str, list[str]] = defaultdict(list)
        for _, r in df_sub.iterrows():
            by_cls_ids[r["host_class"]].append(r["host_id"])
            by_cls_ids[r["donor_class"]].append(r["donor_id"])
        for cls in sorted(by_cls_ids.keys()):
            s = pd.Series(by_cls_ids[cls])
            vc = s.value_counts()
            div_rows.append(
                {
                    "scope": scope_name,
                    "name": cls,
                    "host_class": cls,
                    "donor_class": cls,
                    "n_pairs": int(len(s)),
                    "unique_hosts": int(len(vc)),
                    "unique_donors": int(len(vc)),
                    "max_host_reuse": int(vc.max()),
                    "max_donor_reuse": int(vc.max()),
                }
            )
    df_div = pd.DataFrame(div_rows)

    # 5. Per-combo + aggregate QA & morphology comparison table (Real vs Same-Pair Full OR vs Local Transplant)
    summary_rows: list[dict[str, Any]] = []
    group_specs: list[tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]] = []
    for fc in ORDERED_13_COMBOS:
        group_specs.append(
            (
                fc,
                df_real[df_real["fine_class"] == fc],
                df_full[df_full["fine_class"] == fc],
                df_loc[df_loc["fine_class"] == fc],
                df_qa[df_qa["fine_class"] == fc],
            )
        )
    group_specs.extend(
        [
            ("ALL_13", df_real, df_full, df_loc, df_qa),
            (
                "S5_SCRATCH",
                df_real[df_real["fine_class"].isin(LOCAL_TRANSPLANT_SCRATCH_COMBOS)],
                df_full[df_full["fine_class"].isin(LOCAL_TRANSPLANT_SCRATCH_COMBOS)],
                df_loc[df_loc["fine_class"].isin(LOCAL_TRANSPLANT_SCRATCH_COMBOS)],
                df_qa[df_qa["is_scratch_combo"] == 1],
            ),
            (
                "NON_S8",
                df_real[~df_real["fine_class"].isin(LOCAL_TRANSPLANT_SCRATCH_COMBOS)],
                df_full[~df_full["fine_class"].isin(LOCAL_TRANSPLANT_SCRATCH_COMBOS)],
                df_loc[~df_loc["fine_class"].isin(LOCAL_TRANSPLANT_SCRATCH_COMBOS)],
                df_qa[df_qa["is_scratch_combo"] == 0],
            ),
        ]
    )

    for g_name, r_df, f_df, l_df, q_df in group_specs:
        auc_full, auc_full_sd = eval_source_disjoint_auc_hosts_donors(r_df, f_df, BASIC_6_MORPH, n_repeats=5, seed=seed)
        auc_loc, auc_loc_sd = eval_source_disjoint_auc_hosts_donors(r_df, l_df, BASIC_6_MORPH, n_repeats=5, seed=seed)
        host_cls = q_df.iloc[0]["host_class"] if g_name in LOCAL_TRANSPLANT_ROLE_MAP else "MIXED"
        donor_cls = q_df.iloc[0]["donor_class"] if g_name in LOCAL_TRANSPLANT_ROLE_MAP else "MIXED"
        summary_rows.append(
            {
                "group": g_name,
                "host_class": host_cls,
                "donor_class": donor_cls,
                "n_real": int(len(r_df)),
                "n_pairs": int(len(q_df)),
                "unique_hosts": int(q_df["host_id"].nunique()),
                "unique_donors": int(q_df["donor_id"].nunique()),
                "real_fail_ratio_mean": round(float(r_df["fail_ratio"].mean()), 4),
                "full_or_fail_ratio_mean": round(float(f_df["fail_ratio"].mean()), 4),
                "local_fail_ratio_mean": round(float(l_df["fail_ratio"].mean()), 4),
                "delta_full_vs_real": round(float(f_df["fail_ratio"].mean() - r_df["fail_ratio"].mean()), 4),
                "delta_local_vs_real": round(float(l_df["fail_ratio"].mean() - r_df["fail_ratio"].mean()), 4),
                "real_iso1_mean": round(float(r_df["iso1_count"].mean()), 2),
                "full_or_iso1_mean": round(float(f_df["iso1_count"].mean()), 2),
                "local_iso1_mean": round(float(l_df["iso1_count"].mean()), 2),
                "real_cc_mean": round(float(r_df["cc_count"].mean()), 2),
                "full_or_cc_mean": round(float(f_df["cc_count"].mean()), 2),
                "local_cc_mean": round(float(l_df["cc_count"].mean()), 2),
                "real_largest_cc_mean": round(float(r_df["largest_cc_ratio"].mean()), 4),
                "full_or_largest_cc_mean": round(float(f_df["largest_cc_ratio"].mean()), 4),
                "local_largest_cc_mean": round(float(l_df["largest_cc_ratio"].mean()), 4),
                "ext_px_med": round(float(q_df["extracted_pixels"].median()), 1),
                "ext_px_min": int(q_df["extracted_pixels"].min()),
                "ext_px_max": int(q_df["extracted_pixels"].max()),
                "net_px_med": round(float(q_df["net_added_pixels"].median()), 1),
                "net_px_p10": round(float(q_df["net_added_pixels"].quantile(0.10)), 1),
                "net_px_min": int(q_df["net_added_pixels"].min()),
                "overlap_med": round(float(q_df["overlap_ratio"].median()), 4),
                "overlap_p90": round(float(q_df["overlap_ratio"].quantile(0.90)), 4),
                "overlap_max": round(float(q_df["overlap_ratio"].max()), 4),
                "fallback_cnt": int(q_df["used_fallback"].sum()),
                "net_lt15_cnt": int(q_df["flag_net_lt15"].sum()),
                "overlap_ge050_cnt": int(q_df["flag_overlap_ge050"].sum()),
                "overlap_ge070_cnt": int(q_df["flag_overlap_ge070"].sum()),
                "auc6_real_vs_full_or": auc_full,
                "auc6_real_vs_local": auc_loc,
                "auc6_local_std": auc_loc_sd,
            }
        )
    df_sum = pd.DataFrame(summary_rows)

    # 6. Build the 4 visual inspection galleries
    def _make_row(fc: str, tag: str, payload: dict[str, Any], ref_idx: int = 0) -> dict[str, Any]:
        rec = payload["rec"]
        ref_list = real_by_fc[fc]
        _, w_ref = ref_list[ref_idx % len(ref_list)]
        return {
            "row_label": (
                f"{fc} ({rec['host_class']}<-{rec['donor_class']})\n"
                f"{tag}\n"
                f"H:{rec['host_id']}\n"
                f"D:{rec['donor_id']}"
            ),
            "host_cls": rec["host_class"],
            "donor_cls": rec["donor_class"],
            "w_host": payload["w_host"],
            "w_donor": payload["w_donor"],
            "fg_mask": payload["fg_mask"],
            "w_full_or": payload["w_full_or"],
            "w_local": payload["w_local"],
            "w_real_ref": w_ref,
            "ext_px": int(rec["extracted_pixels"]),
            "net_px": int(rec["net_added_pixels"]),
            "ov_ratio": float(rec["overlap_ratio"]),
            "fb": bool(rec["used_fallback"]),
        }

    typical_rows: list[dict[str, Any]] = []
    min_net_rows: list[dict[str, Any]] = []
    max_ov_rows: list[dict[str, Any]] = []
    for r_i, fc in enumerate(ORDERED_13_COMBOS):
        plist = pair_payloads_by_fc[fc]
        by_net = sorted(plist, key=lambda p: (p["rec"]["net_added_pixels"], p["rec"]["pair_id"]))
        by_ov = sorted(plist, key=lambda p: (-p["rec"]["overlap_ratio"], p["rec"]["net_added_pixels"], p["rec"]["pair_id"]))
        typical_rows.append(_make_row(fc, "Typical (P50 net)", by_net[len(by_net) // 2], ref_idx=r_i))
        min_net_rows.append(_make_row(fc, "Min net-added", by_net[0], ref_idx=r_i + 1))
        max_ov_rows.append(_make_row(fc, "Max overlap", by_ov[0], ref_idx=r_i + 2))

    # Edge / failure cases sheet: ALL fallback pairs + multi-arc/smallest D + narrowest/widest EL + thinnest ER + top global overlaps
    edge_rows: list[dict[str, Any]] = []
    seen_pids: set[str] = set()
    all_payloads = [p for fc in ORDERED_13_COMBOS for p in pair_payloads_by_fc[fc]]

    def _add_edge(p: dict[str, Any], tag: str) -> None:
        pid = p["rec"]["pair_id"]
        if pid not in seen_pids and len(edge_rows) < 16:
            seen_pids.add(pid)
            edge_rows.append(_make_row(p["rec"]["fine_class"], tag, p, ref_idx=len(edge_rows)))

    # (a) All fallback cases across the entire 2,253 manifest
    for p in sorted([x for x in all_payloads if x["rec"]["used_fallback"]], key=lambda x: x["rec"]["net_added_pixels"]):
        _add_edge(p, "FALLBACK")
    # (b) Multi-arc D or smallest D
    d_payloads = [x for x in all_payloads if x["rec"]["donor_class"] == "D"]
    for p in sorted(d_payloads, key=lambda x: (-x["ext_info"].get("num_components", 1), x["rec"]["extracted_pixels"]))[:2]:
        nc = p["ext_info"].get("num_components", 1)
        _add_edge(p, f"D edge (arcs={nc})")
    # (c) Smallest & widest EL
    el_payloads = [x for x in all_payloads if x["rec"]["donor_class"] == "EL"]
    if el_payloads:
        el_by_px = sorted(el_payloads, key=lambda x: x["rec"]["extracted_pixels"])
        _add_edge(el_by_px[0], f"EL smallest ({el_by_px[0]['rec'].get('donor_arc_deg', 0):.0f}d)")
        _add_edge(el_by_px[-1], f"EL widest ({el_by_px[-1]['rec'].get('donor_arc_deg', 0):.0f}d)")
    # (d) Thinnest ER
    er_payloads = [x for x in all_payloads if x["rec"]["donor_class"] == "ER"]
    if er_payloads:
        er_by_px = sorted(er_payloads, key=lambda x: x["rec"]["extracted_pixels"])
        _add_edge(er_by_px[0], f"ER thinnest (cov={er_by_px[0]['rec'].get('donor_ang_cov12', 0)}/12)")
    # (e) Top highest-overlap pairs across all 2,253 pairs
    for p in sorted(all_payloads, key=lambda x: (-x["rec"]["overlap_ratio"], x["rec"]["net_added_pixels"])):
        if len(edge_rows) >= 14:
            break
        _add_edge(p, f"TopOv ({p['rec']['overlap_ratio']*100:.0f}%)")

    # 7. Export only into fresh recheck directories.


    for fname, df in (
        ("local_transplant_pair_diversity.csv", df_div),
        ("local_transplant_extraction_qa.csv", df_qa),
        ("local_transplant_combo_summary.csv", df_sum),
    ):
        dst = target_dir / fname
        atomic_write_text(dst, df.to_csv(index=False))
        if drive_dir is not None and drive_dir.resolve() != target_dir.resolve():
            drive_dir.mkdir(parents=True, exist_ok=True)
            atomic_copy(dst, drive_dir / fname)

    gallery_specs = (
        (
            "local_transplant_gallery_typical_13.png",
            "Stage 1 QA: Typical (P50 net-added) Local Foreground Transplant vs Same-Pair Full OR (All 13 Combos, comp_gen.train)",
            typical_rows,
        ),
        (
            "local_transplant_gallery_min_net_13.png",
            "Stage 1 QA: HARDEST Min Net-Added Samples Across All 13 Combos (Check Dual-Defect Visibility)",
            min_net_rows,
        ),
        (
            "local_transplant_gallery_max_overlap_13.png",
            "Stage 1 QA: HARDEST Max Donor-Host Overlap Samples Across All 13 Combos (Yellow=Net Added, Cyan=Overlap)",
            max_ov_rows,
        ),
        (
            "local_transplant_gallery_edge_cases.png",
            "Stage 1 QA: Fallbacks, Ring/Edge Extremes (D multi-arc, EL smallest/widest, ER thinnest) & Top Global Overlaps",
            edge_rows,
        ),
    )
    saved_pngs: list[Path] = []
    for fname, title, rspec in gallery_specs:
        p_dst = target_dir / fname
        save_six_column_gallery(rspec, title, p_dst, scale=2)
        saved_pngs.append(p_dst)
        if drive_dir is not None and drive_dir.resolve() != target_dir.resolve():
            drive_dir.mkdir(parents=True, exist_ok=True)
            atomic_copy(p_dst, drive_dir / fname)

    # Print concise readable console report
    print(f"All-13 pairs={v_all13['num_pairs']} (fp={v_all13['pairs_fingerprint']}), S5 verbatim subset={v_s5['num_pairs']} (fp={v_s5['pairs_fingerprint']})")
    print("\n=== PAIR DIVERSITY (Per Combo) ===")
    print(df_div[df_div["scope"] == "combo"].to_string(index=False))
    print("\n=== GLOBAL SOURCE DIVERSITY BY CLASS (ALL-13) ===")
    print(df_div[df_div["scope"] == "global_all13_by_class"][["name", "n_pairs", "unique_hosts", "max_host_reuse"]].rename(columns={"name": "class", "n_pairs": "total_slots", "unique_hosts": "unique_sources", "max_host_reuse": "max_global_reuse"}).to_string(index=False))
    print("\n=== PER-COMBO & AGGREGATE QA (Real vs Same-Pair Full OR vs Local Transplant) ===")
    cols_show = [
        "group",
        "n_pairs",
        "real_fail_ratio_mean",
        "full_or_fail_ratio_mean",
        "local_fail_ratio_mean",
        "ext_px_med",
        "net_px_med",
        "net_px_min",
        "overlap_med",
        "overlap_max",
        "fallback_cnt",
        "overlap_ge050_cnt",
        "auc6_real_vs_full_or",
        "auc6_real_vs_local",
    ]
    print(df_sum[cols_show].to_string(index=False))
    print("\nSaved galleries:", [str(p) for p in saved_pngs])
    return {
        "saved_syn": saved_syn,
        "df_div": df_div,
        "df_qa": df_qa,
        "df_sum": df_sum,
        "galleries": saved_pngs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Zero-GPU 13-Combo Local Foreground Transplant QA & Galleries")
    parser.add_argument("--ratio", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=None)
    mirror = parser.add_mutually_exclusive_group()
    mirror.add_argument("--mirror-drive", action="store_true", help="Copy this recheck to a fresh Drive directory")
    mirror.add_argument("--no-drive-mirror", action="store_true", help="Keep results local (default)")
    args = parser.parse_args()

    out = Path(args.out_dir) if args.out_dir else None
    run_stage1_audit(
        ratio=args.ratio,
        seed=args.seed,
        out_dir=out,
        mirror_drive=args.mirror_drive,
    )


if __name__ == "__main__":
    main()
