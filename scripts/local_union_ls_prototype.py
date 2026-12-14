"""Zero-GPU L+S Host-Background-Preserving Local Union Prototype (train-only).

Strictly uses ONLY `comp_gen.train` samples (ZERO validation or test access).
On fixed (L_host, S_donor) pairs, compares:
1. Real_L+S (n=200 from comp_gen.train)
2. B2_full_OR: full-wafer L_host | S_donor
3. B3_denoised_OR: clean_mask(L_host, 'L', 1) | S_donor
4. Local_Scratch_OR: L_host | extract_scratch_candidate(S_donor)
5. Random_Matched_OR: L_host | random k pixels from S_donor (k == extracted scratch pixels)

Evaluated on BOTH:
- `orig_b2_173`: exact 173 L+S pairs from `synthetic/pairs.jsonl` (164 unique L, 12 unique S)
- `diverse_173`: 173 strictly mask-matched pairs from `comp_gen.train` with 173 unique L and 173 unique S

A new report directory contains the following files.
- `ls_prototype_distribution.csv`: full quantiles (mean, std, P10, P25, median, P75, P90)
- `ls_prototype_discriminator.csv`: strictly source-disjoint Real_L+S vs synthetic ROC-AUC
- `ls_prototype_extraction_qa.csv`: per-pair scratch extraction QA metrics
- `ls_prototype_gallery.png`: visual inspection sheet (4 typical + 2 smallest + 2 lowest-elongation edge cases)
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
from scipy.ndimage import label as cc_label
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.domain_shift_audit import extract_wafer_morphology
from src.augment import clean_mask, load_pairs_manifest
from src.dataset import hash_wafer, load_data, verify_split_integrity
from src.paths import atomic_copy, atomic_write_text, report_directories

STRUCT_8 = np.ones((3, 3), dtype=int)


def _component_geometry(pts: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Return `(span, elongation, mean_pt, principal_unit_vec)` for a component's `(N, 2)` coordinates."""
    span = float(np.hypot(pts[:, 0].max() - pts[:, 0].min(), pts[:, 1].max() - pts[:, 1].min()))
    mean_pt = pts.mean(axis=0)
    if len(pts) < 2:
        return span, 1.0, mean_pt, np.array([1.0, 0.0], dtype=np.float64)
    centered = pts - mean_pt
    cov = (centered.T @ centered) / max(len(pts) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    l_min = max(float(eigvals[0]), 0.0)
    l_max = max(float(eigvals[1]), 0.0)
    elong = float(np.sqrt((l_max + 1e-6) / (l_min + 0.25)))
    principal = eigvecs[:, 1]
    norm = float(np.linalg.norm(principal))
    if norm > 0:
        principal = principal / norm
    return span, elong, mean_pt, principal


def extract_scratch_candidate(wafer_s: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract an estimated scratch candidate mask from a single-defect `S` wafer using 8-CC linear geometry.

    Because MixedWM38 provides wafer-level labels only, the extracted mask is explicitly an estimated
    candidate region rather than ground-truth pixel segmentation.
    """
    valid = wafer_s != 0
    fails = (wafer_s == 2) & valid
    cc, n_cc = cc_label(fails, structure=STRUCT_8)
    if n_cc == 0:
        return np.zeros_like(fails, dtype=bool), {
            "extracted_pixels": 0,
            "num_components": 0,
            "primary_pixels": 0,
            "primary_span": 0.0,
            "primary_elongation": 0.0,
            "used_fallback": True,
        }

    sizes = np.bincount(cc.ravel())[1:]
    candidates: list[dict[str, Any]] = []
    for cid in np.where(sizes >= 5)[0] + 1:
        pts = np.argwhere(cc == cid).astype(np.float64)
        span, elong, mean_pt, pvec = _component_geometry(pts)
        score = span * min(elong, 8.0)
        candidates.append(
            {
                "cid": int(cid),
                "size": int(len(pts)),
                "pts": pts,
                "span": span,
                "elong": elong,
                "mean_pt": mean_pt,
                "pvec": pvec,
                "score": score,
            }
        )

    if not candidates:
        # Extreme fallback: largest component regardless of size
        top_cid = int(np.argmax(sizes)) + 1
        mask = cc == top_cid
        pts = np.argwhere(mask).astype(np.float64)
        span, elong, _, _ = _component_geometry(pts)
        return mask, {
            "extracted_pixels": int(mask.sum()),
            "num_components": 1,
            "primary_pixels": int(mask.sum()),
            "primary_span": round(span, 3),
            "primary_elongation": round(elong, 3),
            "used_fallback": True,
        }

    strong = [c for c in candidates if c["size"] >= 10 and c["span"] >= 12.0 and c["elong"] >= 2.2]
    used_fallback = False
    if strong:
        strong.sort(key=lambda c: c["score"], reverse=True)
        primary = strong[0]
    else:
        candidates.sort(key=lambda c: c["score"], reverse=True)
        primary = candidates[0]
        used_fallback = True

    selected_cids = [primary["cid"]]
    # Include broken collinear scratch pieces aligned with primary's PCA axis and near primary endpoints
    p_pts = primary["pts"]
    p_mean = primary["mean_pt"]
    p_vec = primary["pvec"]
    p_perp = np.array([-p_vec[1], p_vec[0]], dtype=np.float64)

    for cand in candidates:
        if cand["cid"] == primary["cid"]:
            continue
        if cand["size"] < 5 or cand["elong"] < 2.0 or cand["span"] < 5.0:
            continue
        # Direction alignment |cos(theta)| >= 0.85
        cos_align = abs(float(np.dot(cand["pvec"], p_vec)))
        if cos_align < 0.85:
            continue
        # Mean perpendicular distance to primary line <= 2.5 px
        rel = cand["pts"] - p_mean
        perp_dist = float(np.mean(np.abs(rel @ p_perp)))
        if perp_dist > 2.5:
            continue
        # Minimum Euclidean pixel gap to primary <= 6.0 px
        diff = cand["pts"][:, None, :] - p_pts[None, :, :]
        min_gap = float(np.sqrt((diff ** 2).sum(axis=2)).min())
        if min_gap <= 6.0:
            selected_cids.append(cand["cid"])

    out_mask = np.isin(cc, selected_cids)
    return out_mask, {
        "extracted_pixels": int(out_mask.sum()),
        "num_components": len(selected_cids),
        "primary_pixels": int(primary["size"]),
        "primary_span": round(float(primary["span"]), 3),
        "primary_elongation": round(float(primary["elong"]), 3),
        "used_fallback": used_fallback,
    }


def extract_extended_features(wafer: np.ndarray) -> dict[str, float]:
    """Morphological features from domain_shift_audit plus max elongated component span & elongation."""
    feats = extract_wafer_morphology(wafer)
    fails = (wafer == 2) & (wafer != 0)
    cc, n_cc = cc_label(fails, structure=STRUCT_8)
    max_span = 0.0
    max_elong = 1.0
    if n_cc > 0:
        sizes = np.bincount(cc.ravel())[1:]
        for cid in np.where(sizes >= 5)[0] + 1:
            pts = np.argwhere(cc == cid).astype(np.float64)
            span, elong, _, _ = _component_geometry(pts)
            if span > max_span:
                max_span = span
            if elong > max_elong:
                max_elong = elong
    feats["max_cc_span"] = float(max_span)
    feats["max_cc_elongation"] = float(max_elong)
    return feats


def compose_wafer(valid: np.ndarray, fail_mask: np.ndarray) -> np.ndarray:
    out = np.where(valid, 1, 0).astype(np.uint8)
    out[valid & fail_mask] = 2
    return out


def build_diverse_ls_pairs(
    corpus: Any,
    comp_gen_train_ids: list[str],
    target_n: int = 173,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build 173 strictly valid-mask-matched L+S pairs using unique L hosts and unique S donors."""
    rng = np.random.default_rng(seed)
    l_buckets: dict[str, list[int]] = defaultdict(list)
    s_buckets: dict[str, list[int]] = defaultdict(list)
    for sid in comp_gen_train_ids:
        idx = corpus.id_to_index[sid]
        if int(corpus.orders[idx]) != 1:
            continue
        fc = corpus.fine_classes[idx]
        if fc not in ("L", "S"):
            continue
        mh = hash_wafer((corpus.wafers[idx] != 0).astype(np.uint8))
        if fc == "L":
            l_buckets[mh].append(idx)
        else:
            s_buckets[mh].append(idx)

    # Pick largest shared valid-mask bucket first (contains nearly all wafers)
    common = sorted(
        [(min(len(l_buckets[mh]), len(s_buckets[mh])), mh) for mh in (set(l_buckets) & set(s_buckets))],
        reverse=True,
    )
    pairs: list[dict[str, Any]] = []
    for _, mh in common:
        la = list(l_buckets[mh])
        sb = list(s_buckets[mh])
        k = min(len(la), len(sb), target_n - len(pairs))
        if k <= 0:
            break
        ia_pick = rng.choice(la, size=k, replace=False)
        ib_pick = rng.choice(sb, size=k, replace=False)
        for ia, ib in zip(ia_pick.tolist(), ib_pick.tolist()):
            pairs.append(
                {
                    "pair_id": f"div_ls_{len(pairs):04d}",
                    "source_id_a": corpus.sample_ids[ia],
                    "source_id_b": corpus.sample_ids[ib],
                    "mask_hash": mh,
                }
            )
        if len(pairs) >= target_n:
            break
    return pairs


def eval_source_disjoint_auc(
    df_real: pd.DataFrame,
    df_syn: pd.DataFrame,
    feature_cols: list[str],
    n_repeats: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Strictly source-disjoint Real_L+S vs synthetic LogisticRegression ROC-AUC."""
    rng = np.random.default_rng(seed)
    all_a = sorted(set(df_syn["source_id_a"].tolist()))
    all_b = sorted(set(df_syn["source_id_b"].tolist()))
    real_idxs = np.arange(len(df_real))

    aucs: list[float] = []
    ev_ns: list[int] = []
    for _ in range(n_repeats):
        pa = rng.permutation(all_a)
        pb = rng.permutation(all_b)
        tr_a = set(pa[: int(round(0.6 * len(pa)))].tolist())
        ev_a = set(pa[int(round(0.6 * len(pa))) :].tolist())
        tr_b = set(pb[: int(round(0.6 * len(pb)))].tolist())
        ev_b = set(pb[int(round(0.6 * len(pb))) :].tolist())

        syn_tr = df_syn[df_syn["source_id_a"].isin(tr_a) & df_syn["source_id_b"].isin(tr_b)]
        syn_ev = df_syn[df_syn["source_id_a"].isin(ev_a) & df_syn["source_id_b"].isin(ev_b)]
        if len(syn_tr) < 10 or len(syn_ev) < 10:
            continue

        train_sources = set(syn_tr["source_id_a"]) | set(syn_tr["source_id_b"])
        eval_sources = set(syn_ev["source_id_a"]) | set(syn_ev["source_id_b"])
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
        ev_ns.append(len(syn_ev))

    return {
        "n_splits": len(aucs),
        "mean_roc_auc": round(float(np.mean(aucs)), 4) if aucs else None,
        "std_roc_auc": round(float(np.std(aucs, ddof=1)), 4) if len(aucs) > 1 else 0.0,
        "mean_eval_syn": round(float(np.mean(ev_ns)), 1) if ev_ns else 0.0,
    }


def render_wafer_rgb(wafer: np.ndarray, highlight_mask: np.ndarray | None = None) -> np.ndarray:
    """Render 52x52 discrete wafer as uint8 RGB (0=dark gray, 1=steel blue, 2=coral red; optional yellow highlight)."""
    rgb = np.zeros((52, 52, 3), dtype=np.uint8)
    rgb[wafer == 0] = [36, 41, 51]
    rgb[wafer == 1] = [56, 122, 184]
    rgb[wafer == 2] = [230, 61, 61]
    if highlight_mask is not None:
        rgb[highlight_mask] = [255, 209, 38]
    return rgb


def save_inspection_gallery(
    gallery_items: list[dict[str, Any]],
    real_ls_wafers: list[tuple[str, np.ndarray]],
    out_png: Path,
) -> None:
    """Save crisp Pillow visual inspection sheet: 8 synthetic prototype rows + 1 bottom row of 6 Real L+S references."""
    scale = 3
    tile = 52 * scale  # 156x156 px per wafer
    pad_x = 14
    pad_y = 26
    left_margin = 145
    top_margin = 54
    n_rows = len(gallery_items) + 1
    n_cols = 6

    w_img = left_margin + n_cols * (tile + pad_x) + pad_x
    h_img = top_margin + n_rows * (tile + pad_y) + pad_y
    canvas = Image.new("RGB", (w_img, h_img), (20, 24, 31))
    draw = ImageDraw.Draw(canvas)

    draw.text(
        (16, 10),
        "L+S Host-Background-Preserving Local Union Prototype vs B2 Full OR vs Random Matched Control (Train-Only)",
        fill=(240, 244, 248),
    )

    col_titles = [
        "1. L Host (Real)",
        "2. S Donor (Real)",
        "3. Extracted Scratch",
        "4. B2 Full OR",
        "5. Local Scratch OR",
        "6. Random Matched OR",
    ]
    for c_idx, title in enumerate(col_titles):
        x0 = left_margin + c_idx * (tile + pad_x)
        draw.text((x0 + 4, 32), title, fill=(185, 205, 230))

    def _paste_tile(rgb_arr: np.ndarray, r_idx: int, c_idx: int, caption: str) -> None:
        x0 = left_margin + c_idx * (tile + pad_x)
        y0 = top_margin + r_idx * (tile + pad_y)
        im = Image.fromarray(rgb_arr, mode="RGB").resize((tile, tile), resample=Image.NEAREST)
        canvas.paste(im, (x0, y0))
        if caption:
            draw.text((x0 + 2, y0 + tile + 4), caption, fill=(215, 222, 230))

    for r_idx, item in enumerate(gallery_items):
        y0 = top_margin + r_idx * (tile + pad_y)
        for line_i, line in enumerate(item["row_label"].splitlines()):
            draw.text((10, y0 + 52 + line_i * 15), line, fill=(230, 235, 242))

        panels = [
            (render_wafer_rgb(item["wa"]), f"L fail={float((item['wa']==2).sum()/max((item['wa']!=0).sum(),1))*100:.1f}%"),
            (render_wafer_rgb(item["wb"]), f"S fail={float((item['wb']==2).sum()/max((item['wb']!=0).sum(),1))*100:.1f}%"),
            (
                render_wafer_rgb(
                    compose_wafer(item["valid"], np.zeros_like(item["valid"])),
                    highlight_mask=item["s_mask"],
                ),
                f"k={item['k']}px sp={item['span']:.0f} el={item['elong']:.1f}" + (" FB" if item["fb"] else ""),
            ),
            (render_wafer_rgb(item["w_b2"]), f"fail={item['fr_b2']*100:.1f}%"),
            (
                render_wafer_rgb(item["w_local"], highlight_mask=item["s_mask"] & (item["wa"] != 2)),
                f"fail={item['fr_local']*100:.1f}% (+{item['net_local']}px)",
            ),
            (
                render_wafer_rgb(item["w_rand"], highlight_mask=item["r_mask"] & (item["wa"] != 2)),
                f"fail={item['fr_rand']*100:.1f}% (+{item['net_rand']}px)",
            ),
        ]
        for c_idx, (rgb_arr, cap) in enumerate(panels):
            _paste_tile(rgb_arr, r_idx, c_idx, cap)

    # Bottom row: 6 real L+S references from comp_gen.train
    r_last = n_rows - 1
    y_last = top_margin + r_last * (tile + pad_y)
    draw.text((10, y_last + 55), "Real L+S", fill=(255, 215, 90))
    draw.text((10, y_last + 72), "References", fill=(255, 215, 90))
    draw.text((10, y_last + 89), "(comp_gen.train)", fill=(180, 190, 205))
    for c_idx in range(n_cols):
        sid, rw = real_ls_wafers[c_idx]
        fr = float((rw == 2).sum() / max((rw != 0).sum(), 1))
        _paste_tile(render_wafer_rgb(rw), r_last, c_idx, f"{sid} fail={fr*100:.1f}%")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def run_prototype(out_dir: Path | None = None, mirror_drive: bool = False, seed: int = 42) -> None:
    corpus = load_data("data/raw.npz")
    cg_path = REPO_ROOT / "splits" / "comp_gen.json"
    cg = json.loads(cg_path.read_text(encoding="utf-8"))
    verify_split_integrity(corpus, cg, split_file=cg_path, require_parent=True)

    # Real L+S wafers strictly from comp_gen.train (n=200)
    real_rows = []
    real_wafers_list: list[tuple[str, np.ndarray]] = []
    for sid in cg["train_ids"]:
        idx = corpus.id_to_index[sid]
        if corpus.fine_classes[idx] != "L+S":
            continue
        w = corpus.wafers[idx]
        real_wafers_list.append((sid, w))
        real_rows.append(
            {
                "pair_set": "real_ref",
                "variant": "Real_L+S",
                "sample_id": sid,
                "source_id_a": sid,
                "source_id_b": sid,
                **extract_extended_features(w),
            }
        )
    df_real = pd.DataFrame(real_rows)

    orig_ls_pairs = [r for r in load_pairs_manifest("synthetic/pairs.jsonl") if r["fine_class"] == "L+S"]
    diverse_ls_pairs = build_diverse_ls_pairs(corpus, cg["train_ids"], target_n=len(orig_ls_pairs), seed=seed)

    rng = np.random.default_rng(seed)
    dist_rows = []
    disc_rows = []
    qa_rows = []
    diverse_gallery_pool: list[dict[str, Any]] = []

    stat_cols = [
        "fail_ratio",
        "iso1_count",
        "iso1_density",
        "cc_count",
        "largest_cc_ratio",
        "max_cc_span",
        "max_cc_elongation",
        "thin_cc_pixels",
    ]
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
        "morph_plus_shape_8": [
            "fail_ratio",
            "iso1_density",
            "iso_le2_density",
            "cc_count",
            "largest_cc_ratio",
            "mean_cc_size",
            "max_cc_span",
            "max_cc_elongation",
        ],
    }

    # Add Real_L+S baseline rows once to distribution CSV
    for col in stat_cols:
        vals = df_real[col].to_numpy()
        dist_rows.append(
            {
                "pair_set": "real_ref",
                "variant": "Real_L+S",
                "n": len(df_real),
                "metric": col,
                "mean": round(float(np.mean(vals)), 6),
                "std": round(float(np.std(vals, ddof=1)), 6),
                "p10": round(float(np.percentile(vals, 10)), 6),
                "p25": round(float(np.percentile(vals, 25)), 6),
                "median": round(float(np.median(vals)), 6),
                "p75": round(float(np.percentile(vals, 75)), 6),
                "p90": round(float(np.percentile(vals, 90)), 6),
            }
        )

    for set_name, pair_list in (("orig_b2_173", orig_ls_pairs), ("diverse_173", diverse_ls_pairs)):
        variant_frames: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for rec in pair_list:
            sid_a = str(rec["source_id_a"])
            sid_b = str(rec["source_id_b"])
            wa = corpus.wafers[corpus.id_to_index[sid_a]]
            wb = corpus.wafers[corpus.id_to_index[sid_b]]
            valid = (wa != 0) & (wb != 0)
            fa = (wa == 2) & valid
            fb = (wb == 2) & valid

            # 1. B2 full OR
            w_b2 = compose_wafer(valid, fa | fb)
            # 2. B3 denoised OR (L cleaned with max_area=1, S protected)
            fa_clean = clean_mask(fa, "L", max_area=1)
            w_b3 = compose_wafer(valid, fa_clean | fb)
            # 3. Local Scratch OR (keep L host 100% intact, transplant ONLY extracted scratch from S donor)
            s_mask, s_info = extract_scratch_candidate(wb)
            s_mask = s_mask & valid
            k_ext = int(s_mask.sum())
            net_local_mask = s_mask & (~fa)
            net_local = int(net_local_mask.sum())
            w_local = compose_wafer(valid, fa | net_local_mask)

            # 4. Exact Net-Added Random Matched OR: sample EXACTLY `net_local` pixels from
            # donor-failed & host-normal (`fb & ~fa`) so w_local and w_rand have IDENTICAL final fail_ratio!
            donor_only_coords = np.argwhere(fb & (~fa))
            r_mask = np.zeros_like(valid, dtype=bool)
            if net_local > 0 and len(donor_only_coords) > 0:
                pick_n = min(net_local, len(donor_only_coords))
                chosen = rng.choice(len(donor_only_coords), size=pick_n, replace=False)
                pts = donor_only_coords[chosen]
                r_mask[pts[:, 0], pts[:, 1]] = True
            w_rand = compose_wafer(valid, fa | r_mask)
            net_rand = int((r_mask & (~fa)).sum())
            if net_local != net_rand or (w_local == 2).sum() != (w_rand == 2).sum():
                raise ValueError(f"Net-added mismatch on {rec['pair_id']}: {net_local} vs {net_rand}")
            qa_rows.append(
                {
                    "pair_set": set_name,
                    "pair_id": str(rec["pair_id"]),
                    "source_id_a": sid_a,
                    "source_id_b": sid_b,
                    "donor_total_fails": int(fb.sum()),
                    "host_total_fails": int(fa.sum()),
                    "donor_only_available": int(len(donor_only_coords)),
                    "extracted_pixels": k_ext,
                    "extracted_share_of_donor": round(k_ext / max(int(fb.sum()), 1), 4),
                    "net_added_local": net_local,
                    "net_added_random": net_rand,
                    "net_added_abs_diff": abs(net_local - net_rand),
                    "num_components": s_info["num_components"],
                    "primary_span": s_info["primary_span"],
                    "primary_elongation": s_info["primary_elongation"],
                    "used_fallback": int(s_info["used_fallback"]),
                    "flag_small_lt10": int(k_ext < 10),
                    "flag_large_gt140": int(k_ext > 140),
                }
            )

            for v_name, w_img in (
                ("B2_full_OR", w_b2),
                ("B3_denoised_OR", w_b3),
                ("Local_Scratch_OR", w_local),
                ("Random_Matched_OR", w_rand),
            ):
                variant_frames[v_name].append(
                    {
                        "pair_set": set_name,
                        "variant": v_name,
                        "sample_id": str(rec["pair_id"]),
                        "source_id_a": sid_a,
                        "source_id_b": sid_b,
                        **extract_extended_features(w_img),
                    }
                )

            if set_name == "diverse_173":
                n_val = max(int(valid.sum()), 1)
                diverse_gallery_pool.append(
                    {
                        "pair_id": str(rec["pair_id"]),
                        "sid_a": sid_a,
                        "sid_b": sid_b,
                        "wa": wa,
                        "wb": wb,
                        "valid": valid,
                        "s_mask": s_mask,
                        "r_mask": r_mask,
                        "w_b2": w_b2,
                        "w_local": w_local,
                        "w_rand": w_rand,
                        "k": k_ext,
                        "span": s_info["primary_span"],
                        "elong": s_info["primary_elongation"],
                        "fb": s_info["used_fallback"],
                        "fr_b2": float((w_b2 == 2).sum() / n_val),
                        "fr_local": float((w_local == 2).sum() / n_val),
                        "fr_rand": float((w_rand == 2).sum() / n_val),
                        "net_local": net_local,
                        "net_rand": net_rand,
                    }
                )

        # Summarize quantiles and source-disjoint ROC-AUC for each variant
        for v_name in ("B2_full_OR", "B3_denoised_OR", "Local_Scratch_OR", "Random_Matched_OR"):
            df_v = pd.DataFrame(variant_frames[v_name])
            for col in stat_cols:
                vals = df_v[col].to_numpy()
                dist_rows.append(
                    {
                        "pair_set": set_name,
                        "variant": v_name,
                        "n": len(df_v),
                        "metric": col,
                        "mean": round(float(np.mean(vals)), 6),
                        "std": round(float(np.std(vals, ddof=1)), 6),
                        "p10": round(float(np.percentile(vals, 10)), 6),
                        "p25": round(float(np.percentile(vals, 25)), 6),
                        "median": round(float(np.median(vals)), 6),
                        "p75": round(float(np.percentile(vals, 75)), 6),
                        "p90": round(float(np.percentile(vals, 90)), 6),
                    }
                )

            for fs_name, cols in feature_sets.items():
                auc_stats = eval_source_disjoint_auc(df_real, df_v, cols, n_repeats=5, seed=seed)
                disc_rows.append(
                    {
                        "pair_set": set_name,
                        "variant": v_name,
                        "feature_set": fs_name,
                        "unique_a": int(df_v["source_id_a"].nunique()),
                        "unique_b": int(df_v["source_id_b"].nunique()),
                        **auc_stats,
                    }
                )

    df_dist = pd.DataFrame(dist_rows)
    df_disc = pd.DataFrame(disc_rows)
    df_qa = pd.DataFrame(qa_rows)

    # Curate 8 non-cherry-picked inspection rows from diverse_173:
    # 4 typical (P25, P45, P65, P85 of extracted_pixels), 2 smallest k, 2 lowest elongation
    by_k = sorted(diverse_gallery_pool, key=lambda d: d["k"])
    by_e = sorted(diverse_gallery_pool, key=lambda d: d["elong"])
    chosen_ids: set[str] = set()
    gallery_rows: list[dict[str, Any]] = []

    def _pick(cand: dict[str, Any], tag: str) -> None:
        if cand["pair_id"] not in chosen_ids:
            chosen_ids.add(cand["pair_id"])
            gallery_rows.append({**cand, "row_label": f"{tag}\n{cand['sid_a']}+{cand['sid_b']}"})

    n_p = len(by_k)
    for frac, tag in ((0.25, "Typical P25"), (0.45, "Typical P45"), (0.65, "Typical P65"), (0.85, "Typical P85")):
        _pick(by_k[int(frac * (n_p - 1))], tag)
    for c in by_k:
        if len(gallery_rows) >= 6:
            break
        _pick(c, "Edge: Smallest")
    for c in by_e:
        if len(gallery_rows) >= 8:
            break
        _pick(c, "Edge: LowElong")

    target_dir, drive_dir = report_directories("local_union_ls_prototype", out_dir, mirror_drive)

    for fname, df in (
        ("ls_prototype_distribution.csv", df_dist),
        ("ls_prototype_discriminator.csv", df_disc),
        ("ls_prototype_extraction_qa.csv", df_qa),
    ):
        dst = target_dir / fname
        atomic_write_text(dst, df.to_csv(index=False))
        if drive_dir is not None and drive_dir.resolve() != target_dir.resolve():
            drive_dir.mkdir(parents=True, exist_ok=True)
            atomic_copy(dst, drive_dir / fname)

    png_path = target_dir / "ls_prototype_gallery.png"
    save_inspection_gallery(gallery_rows, real_wafers_list[:6], png_path)
    if drive_dir is not None and drive_dir.resolve() != target_dir.resolve():
        atomic_copy(png_path, drive_dir / "ls_prototype_gallery.png")

    # Print concise audit summary to stdout
    print("=== SCRATCH EXTRACTION QA (diverse_173 vs orig_b2_173) ===")
    for sname in ("diverse_173", "orig_b2_173"):
        q = df_qa[df_qa["pair_set"] == sname]
        print(
            f"  {sname:11s} (n={len(q)}, uniq_L={q['source_id_a'].nunique()}, uniq_S={q['source_id_b'].nunique()}): "
            f"k_px med={q['extracted_pixels'].median():.1f} (P10={q['extracted_pixels'].quantile(0.1):.0f}, "
            f"P90={q['extracted_pixels'].quantile(0.9):.0f}, min={q['extracted_pixels'].min()}, max={q['extracted_pixels'].max()}) | "
            f"net_added_local med={q['net_added_local'].median():.1f}, net_added_rand med={q['net_added_random'].median():.1f} | "
            f"fallback={int(q['used_fallback'].sum())}/{len(q)}, <10px={int(q['flag_small_lt10'].sum())}, >140px={int(q['flag_large_gt140'].sum())}"
        )

    print("\n=== DISTRIBUTION COMPARISON (diverse_173 vs Real_L+S) ===")
    for metric in ("fail_ratio", "iso1_count", "cc_count", "largest_cc_ratio", "max_cc_span", "max_cc_elongation"):
        print(f"\n[{metric}]")
        sub_r = df_dist[(df_dist["pair_set"] == "real_ref") & (df_dist["metric"] == metric)].iloc[0]
        print(
            f"  {'Real_L+S':18s}: mean={sub_r['mean']:.4f} | P10={sub_r['p10']:.4f} P25={sub_r['p25']:.4f} "
            f"med={sub_r['median']:.4f} P75={sub_r['p75']:.4f} P90={sub_r['p90']:.4f}"
        )
        for v_name in ("B2_full_OR", "B3_denoised_OR", "Local_Scratch_OR", "Random_Matched_OR"):
            sub_v = df_dist[(df_dist["pair_set"] == "diverse_173") & (df_dist["variant"] == v_name) & (df_dist["metric"] == metric)].iloc[0]
            print(
                f"  {v_name:18s}: mean={sub_v['mean']:.4f} | P10={sub_v['p10']:.4f} P25={sub_v['p25']:.4f} "
                f"med={sub_v['median']:.4f} P75={sub_v['p75']:.4f} P90={sub_v['p90']:.4f}"
            )

    print("\n=== SOURCE-DISJOINT DISCRIMINATOR ROC-AUC (diverse_173: 173 uniq L x 173 uniq S) ===")
    for _, r in df_disc[df_disc["pair_set"] == "diverse_173"].iterrows():
        print(
            f"  {r['variant']:18s} | {r['feature_set']:18s} | "
            f"AUC={r['mean_roc_auc']:.4f} +/- {r['std_roc_auc']:.4f} (eval_syn~{r['mean_eval_syn']:.0f})"
        )
    print(f"\nSaved inspection gallery PNG -> {png_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-GPU L+S Local Union vs Random Matched Prototype")
    parser.add_argument("--out-dir", type=str, default=None)
    mirror = parser.add_mutually_exclusive_group()
    mirror.add_argument("--mirror-drive", action="store_true", help="Copy this recheck to a fresh Drive directory")
    mirror.add_argument("--no-drive-mirror", action="store_true", help="Keep results local (default)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = Path(args.out_dir) if args.out_dir else None
    run_prototype(out_dir=out, mirror_drive=args.mirror_drive, seed=args.seed)


if __name__ == "__main__":
    main()
