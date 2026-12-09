"""Module B — Direct Union & 8-Connected Denoised Union Synthesis (SPEC v2.2 §4).

Implements:
- `clean_mask(f, cls, max_area=1)` with Scratch ('S') protection
- `union_mix(a, b, ya, yb, cls_a, cls_b, denoise=False, allow_iou_fallback=False, max_area=1)`
- `is_legal_two_mix_pair(cls_a, cls_b)` (13 valid two-mixed combinations)
- `build_pairs(corpus, comp_gen_split, ratio=0.25, max_area=1, allow_iou_fallback=True, seed=42)`
- Offline CLI generating `synthetic/pairs.jsonl`, `synthetic/B2.npz`, and `synthetic/B3.npz`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import label as cc_label

from src import LABEL_ORDER, NUM_CLASSES, WAFER_SHAPE
from src.dataset import (
    WaferCorpus,
    encode,
    hash_wafer,
    label_to_fine_class,
    load_data,
    validate_wafer,
    verify_split_integrity,
)
from src.paths import REPO_ROOT, atomic_copy, atomic_write_text, get_drive_root, resolve_data_path

ALLOWED_SINGLE_SOURCES = ("C", "D", "EL", "ER", "L", "S")
FORBIDDEN_PAIRS = frozenset({frozenset({"C", "D"}), frozenset({"EL", "ER"})})

ALLOWED_TWO_MIX_COMBINATIONS: tuple[tuple[str, str], ...] = tuple(
    (LABEL_ORDER[i], LABEL_ORDER[j])
    for i in range(NUM_CLASSES)
    for j in range(i + 1, NUM_CLASSES)
    if LABEL_ORDER[i] in ALLOWED_SINGLE_SOURCES
    and LABEL_ORDER[j] in ALLOWED_SINGLE_SOURCES
    and frozenset({LABEL_ORDER[i], LABEL_ORDER[j]}) not in FORBIDDEN_PAIRS
)
# Sanity check: C(6,2) - 2 = 13 valid two-mixed classes
assert len(ALLOWED_TWO_MIX_COMBINATIONS) == 13


def is_legal_two_mix_pair(cls_a: str, cls_b: str) -> tuple[bool, str]:
    """Check whether two single-defect class codes form a legal MixedWM38 2-mixed combination."""
    if cls_a not in LABEL_ORDER or cls_b not in LABEL_ORDER:
        return False, f"Unknown defect label in ({cls_a}, {cls_b})"
    if cls_a == cls_b:
        return False, f"Cannot mix identical defect classes ({cls_a} + {cls_b})"
    if cls_a in ("NF", "R") or cls_b in ("NF", "R"):
        return False, f"Near-full (NF) and Random (R) cannot participate in union synthesis ({cls_a} + {cls_b})"
    if frozenset({cls_a, cls_b}) in FORBIDDEN_PAIRS:
        return False, f"Mutually exclusive spatial pair ({cls_a} + {cls_b}) is prohibited"
    return True, "ok"


def clean_mask(f: np.ndarray, cls: str, max_area: int = 1) -> np.ndarray:
    """8-neighborhood isolated defect denoising with Scratch ('S') protection (SPEC v2.2 §4.2)."""
    f_bool = np.asarray(f, dtype=bool)
    if cls == "S" or max_area <= 0:
        return f_bool.copy()
    cc, _ = cc_label(f_bool, structure=np.ones((3, 3), dtype=int))
    sizes = np.bincount(cc.ravel())
    # Background label 0 is excluded by `f_bool & ...`
    return f_bool & (sizes[cc] > max_area)


def union_mix(
    a: np.ndarray,
    b: np.ndarray,
    ya: np.ndarray,
    yb: np.ndarray,
    cls_a: str,
    cls_b: str,
    denoise: bool = False,
    allow_iou_fallback: bool = False,
    max_area: int = 1,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Synthesize a 2-mixed wafer map from two validated single-defect sources (SPEC v2.2 §4.2)."""
    arr_a = validate_wafer(a)
    arr_b = validate_wafer(b)

    legal, reason = is_legal_two_mix_pair(cls_a, cls_b)
    if not legal:
        raise ValueError(reason)

    ya_arr = np.asarray(ya, dtype=np.float32)
    yb_arr = np.asarray(yb, dtype=np.float32)
    if ya_arr.shape != (NUM_CLASSES,) or yb_arr.shape != (NUM_CLASSES,):
        raise ValueError("ya and yb must be 8-dim label vectors")
    if int((ya_arr >= 0.5).sum()) != 1 or int((yb_arr >= 0.5).sum()) != 1:
        raise ValueError("Union synthesis only accepts single-defect source wafers (order == 1)")
    if ya_arr[LABEL_ORDER.index(cls_a)] < 0.5 or yb_arr[LABEL_ORDER.index(cls_b)] < 0.5:
        raise ValueError("Source label vectors do not match declared class names")

    va = arr_a != 0
    vb = arr_b != 0
    valid = va & vb
    fa_raw = arr_a == 2
    fb_raw = arr_b == 2

    if not fa_raw.any() or not fb_raw.any():
        raise ValueError("Source wafer has zero failed dies")

    if np.array_equal(va, vb):
        match_mode = "strict"
        iou = 1.0
    else:
        union_area = int((va | vb).sum())
        iou = float(valid.sum() / union_area) if union_area > 0 else 0.0
        lost_fail = bool(np.any((fa_raw | fb_raw) & ~valid))
        if not allow_iou_fallback or iou < 0.98 or lost_fail:
            raise ValueError(
                f"Incompatible wafer masks (IoU={iou:.4f}, lost_fail={lost_fail}, fallback={allow_iou_fallback})"
            )
        match_mode = "iou_fallback"

    if denoise:
        fa = clean_mask(fa_raw, cls_a, max_area=max_area)
        fb = clean_mask(fb_raw, cls_b, max_area=max_area)
        if not fa.any() or not fb.any():
            raise ValueError("Denoising removed entire source defect")
    else:
        fa = fa_raw
        fb = fb_raw

    out = np.where(valid, 1, 0).astype(np.uint8)
    out[valid & (fa | fb)] = 2
    y_mix = np.logical_or(ya_arr >= 0.5, yb_arr >= 0.5).astype(np.float32)

    info = {
        "match_mode": match_mode,
        "mask_iou": round(float(iou), 6),
        "valid_dies": int(valid.sum()),
        "source_a_fails_raw": int(fa_raw.sum()),
        "source_b_fails_raw": int(fb_raw.sum()),
        "source_a_fails_used": int(fa.sum()),
        "source_b_fails_used": int(fb.sum()),
        "merged_fails": int((out == 2).sum()),
        "scratch_protected": (cls_a == "S" or cls_b == "S"),
    }
    return out, y_mix, info


def make_paired_b2_b3(
    a: np.ndarray,
    b: np.ndarray,
    ya: np.ndarray,
    yb: np.ndarray,
    cls_a: str,
    cls_b: str,
    allow_iou_fallback: bool = False,
    max_area: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Produce paired Direct Union (B2) and Denoised Union (B3) outputs from the exact same pair."""
    out_b2, y_b2, info_b2 = union_mix(
        a, b, ya, yb, cls_a, cls_b, denoise=False, allow_iou_fallback=allow_iou_fallback, max_area=max_area
    )
    out_b3, y_b3, info_b3 = union_mix(
        a, b, ya, yb, cls_a, cls_b, denoise=True, allow_iou_fallback=allow_iou_fallback, max_area=max_area
    )
    diff_mask = (out_b2 == 2) & (out_b3 == 1)
    meta = {
        **info_b3,
        "b2_fails": info_b2["merged_fails"],
        "b3_fails": info_b3["merged_fails"],
        "deleted_pixels": int(diff_mask.sum()),
        "identical_b2_b3": bool(np.array_equal(out_b2, out_b3)),
        "a_occluded_by_b": bool(np.all((a == 2) <= (b == 2))),
        "b_occluded_by_a": bool(np.all((b == 2) <= (a == 2))),
    }
    assert np.array_equal(y_b2, y_b3)
    return out_b2, out_b3, y_b2, meta


def build_pairs(
    corpus: WaferCorpus,
    comp_gen_train_ids: list[str],
    ratio: float = 0.25,
    max_area: int = 1,
    allow_iou_fallback: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate offline paired B2 and B3 synthetic pools strictly from `comp_gen.train` single defects."""
    rng = np.random.default_rng(seed)
    train_id_set = set(comp_gen_train_ids)

    # Verify zero leakage and index single-defect sources by class & valid-mask hash
    existing_train_hashes = {
        corpus.matrix_hashes[corpus.id_to_index[sid]] for sid in comp_gen_train_ids
    }
    single_by_cls: dict[str, list[int]] = defaultdict(list)
    valid_mask_hashes: dict[int, str] = {}

    for sid in comp_gen_train_ids:
        idx = corpus.id_to_index[sid]
        order = int(corpus.orders[idx])
        if order >= 3:
            raise ValueError(f"High-order sample {sid} found inside comp_gen_train_ids!")
        if order == 1:
            cls = corpus.fine_classes[idx]
            if cls in ALLOWED_SINGLE_SOURCES:
                single_by_cls[cls].append(idx)
                vm = (corpus.wafers[idx] != 0).astype(np.uint8)
                valid_mask_hashes[idx] = hash_wafer(vm)

    target_total = int(round(ratio * len(comp_gen_train_ids)))
    if target_total <= 0:
        raise ValueError(f"Target synthetic count must be positive, got {target_total}")

    num_combos = len(ALLOWED_TWO_MIX_COMBINATIONS)
    base_quota = target_total // num_combos
    rem = target_total % num_combos

    used_source_pairs: set[tuple[str, str]] = set()
    b2_seen_hashes = set(existing_train_hashes)
    b3_seen_hashes = set(existing_train_hashes)

    pairs_manifest: list[dict[str, Any]] = []
    b2_wafers: list[np.ndarray] = []
    b3_wafers: list[np.ndarray] = []
    syn_labels: list[np.ndarray] = []

    for c_idx, (cls_a, cls_b) in enumerate(ALLOWED_TWO_MIX_COMBINATIONS):
        quota = base_quota + (1 if c_idx < rem else 0)
        pool_a = list(single_by_cls.get(cls_a, []))
        pool_b = list(single_by_cls.get(cls_b, []))
        if not pool_a or not pool_b or quota == 0:
            continue

        # Bucket by exact valid-region hash first (strict match priority)
        buckets_a: dict[str, list[int]] = defaultdict(list)
        buckets_b: dict[str, list[int]] = defaultdict(list)
        for ia in pool_a:
            buckets_a[valid_mask_hashes[ia]].append(ia)
        for ib in pool_b:
            buckets_b[valid_mask_hashes[ib]].append(ib)

        common_masks = sorted(set(buckets_a.keys()) & set(buckets_b.keys()))
        strict_candidates: list[tuple[int, int]] = []
        for mh in common_masks:
            la = buckets_a[mh]
            lb = buckets_b[mh]
            # Sample shuffled cartesian pairs within matching valid mask
            ia_perm = rng.permutation(la)
            ib_perm = rng.permutation(lb)
            for ia in ia_perm:
                for ib in ib_perm[: min(len(ib_perm), 12)]:
                    strict_candidates.append((int(ia), int(ib)))
        if strict_candidates:
            strict_candidates = [strict_candidates[i] for i in rng.permutation(len(strict_candidates))]

        # Prepare bounded IoU fallback candidates if strict candidates aren't enough
        fallback_candidates: list[tuple[int, int]] = []
        if allow_iou_fallback and len(strict_candidates) < quota * 2:
            max_trials = max(quota * 30, 500)
            ia_rand = rng.choice(pool_a, size=max_trials, replace=True)
            ib_rand = rng.choice(pool_b, size=max_trials, replace=True)
            for ia, ib in zip(ia_rand.tolist(), ib_rand.tolist()):
                if valid_mask_hashes[ia] != valid_mask_hashes[ib]:
                    fallback_candidates.append((int(ia), int(ib)))

        generated_for_combo = 0
        for pass_mode, cand_list in (("strict", strict_candidates), ("fallback", fallback_candidates)):
            if generated_for_combo >= quota:
                break
            use_fb = pass_mode == "fallback"
            for ia, ib in cand_list:
                if generated_for_combo >= quota:
                    break
                sid_a = corpus.sample_ids[ia]
                sid_b = corpus.sample_ids[ib]
                assert sid_a in train_id_set and sid_b in train_id_set
                pair_key = (sid_a, sid_b) if sid_a < sid_b else (sid_b, sid_a)
                if pair_key in used_source_pairs:
                    continue

                try:
                    out_b2, out_b3, y_mix, meta = make_paired_b2_b3(
                        corpus.wafers[ia],
                        corpus.wafers[ib],
                        corpus.y[ia],
                        corpus.y[ib],
                        cls_a,
                        cls_b,
                        allow_iou_fallback=use_fb,
                        max_area=max_area,
                    )
                except ValueError:
                    continue

                # Prefer non-occluded pairs where neither source defect is 100% hidden
                if meta["a_occluded_by_b"] or meta["b_occluded_by_a"]:
                    continue

                h_b2 = hash_wafer(out_b2)
                h_b3 = hash_wafer(out_b3)
                if h_b2 in b2_seen_hashes or h_b3 in b3_seen_hashes:
                    continue

                used_source_pairs.add(pair_key)
                b2_seen_hashes.add(h_b2)
                b3_seen_hashes.add(h_b3)

                pair_id = f"syn_{len(pairs_manifest):05d}"
                fc = label_to_fine_class(y_mix)
                record = {
                    "pair_id": pair_id,
                    "source_id_a": sid_a,
                    "source_id_b": sid_b,
                    "class_a": cls_a,
                    "class_b": cls_b,
                    "fine_class": fc,
                    "label": [int(v) for v in y_mix.tolist()],
                    "mask_hash": hash_wafer((out_b2 != 0).astype(np.uint8)),
                    "mask_iou": meta["mask_iou"],
                    "match_mode": meta["match_mode"],
                    "max_area": max_area,
                    "seed": seed,
                    "deleted_pixels": meta["deleted_pixels"],
                    "identical_b2_b3": meta["identical_b2_b3"],
                    "scratch_protected": meta["scratch_protected"],
                    "b2_fails": meta["b2_fails"],
                    "b3_fails": meta["b3_fails"],
                }
                pairs_manifest.append(record)
                b2_wafers.append(out_b2)
                b3_wafers.append(out_b3)
                syn_labels.append(y_mix)
                generated_for_combo += 1

    if not pairs_manifest:
        raise RuntimeError("Core synthesis block: failed to generate any legal compatible 2-mixed pairs")

    b2_arr = np.stack(b2_wafers, axis=0).astype(np.uint8)
    b3_arr = np.stack(b3_wafers, axis=0).astype(np.uint8)
    y_arr = np.stack(syn_labels, axis=0).astype(np.float32)
    pair_ids = [r["pair_id"] for r in pairs_manifest]

    qa_summary = {
        "target_count": target_total,
        "actual_count": len(pairs_manifest),
        "strict_match_count": sum(1 for r in pairs_manifest if r["match_mode"] == "strict"),
        "iou_fallback_count": sum(1 for r in pairs_manifest if r["match_mode"] == "iou_fallback"),
        "identical_b2_b3_ratio": round(
            sum(1 for r in pairs_manifest if r["identical_b2_b3"]) / len(pairs_manifest), 4
        ),
        "mean_deleted_pixels": round(
            float(np.mean([r["deleted_pixels"] for r in pairs_manifest])), 3
        ),
        "nonzero_deleted_pairs": sum(1 for r in pairs_manifest if r["deleted_pixels"] > 0),
        "by_fine_class": {
            f"{a}+{b}": sum(1 for r in pairs_manifest if r["fine_class"] == f"{a}+{b}")
            for a, b in ALLOWED_TWO_MIX_COMBINATIONS
        },
    }

    return {
        "pairs": pairs_manifest,
        "b2_wafers": b2_arr,
        "b3_wafers": b3_arr,
        "y": y_arr,
        "pair_ids": pair_ids,
        "qa_summary": qa_summary,
    }


def compute_pairs_fingerprint(pairs: list[dict[str, Any]]) -> str:
    """Compute canonical OS-independent 16-char SHA-256 fingerprint over ordered synthetic/resample pair records."""
    if pairs and pairs[0].get("mode") == "proxy_ls":
        canonical_proxy = [
            [
                str(r["pair_id"]),
                "proxy_ls",
                str(r["source_id_a"]),
                str(r["source_id_b"]),
                str(r["fine_class"]),
                [int(v) for v in r["label"]],
                str(r.get("mask_hash", "")),
                int(r.get("seed", 0)),
                [[int(p[0]), int(p[1])] for p in r["local_added_coords"]],
                [[int(p[0]), int(p[1])] for p in r["random_added_coords"]],
            ]
            for r in pairs
        ]
        return hashlib.sha256(json.dumps(canonical_proxy, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]

    if pairs and pairs[0].get("mode") == "real_resample":
        canonical_real = [
            [
                str(r["pair_id"]),
                "real_resample",
                str(r["source_id"]),
                str(r.get("matched_b2_pair_id", "")),
                str(r["fine_class"]),
                [int(v) for v in r["label"]],
                str(r.get("mask_hash", "")),
                int(r.get("seed", 0)),
                int(r.get("slot_repeat_index", 0)),
            ]
            for r in pairs
        ]
        return hashlib.sha256(json.dumps(canonical_real, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]

    if pairs and pairs[0].get("mode") in ("mixup", "cutmix"):
        canonical_soft = [
            [
                str(r["pair_id"]),
                str(r["mode"]),
                str(r["source_id_a"]),
                str(r["source_id_b"]),
                str(r.get("fine_class_a", "")),
                str(r.get("fine_class_b", "")),
                str(r.get("mask_hash", "")),
                int(r.get("seed", 0)),
                round(float(r.get("alpha", 0.0)), 6),
                round(float(r.get("lam", r.get("lam_eff", 0.0))), 8),
                [int(v) for v in r["box"]] if "box" in r else None,
                int(r.get("valid_area", -1)),
                int(r.get("replaced_area", -1)),
                [round(float(v), 6) for v in r["label"]],
            ]
            for r in pairs
        ]
        return hashlib.sha256(json.dumps(canonical_soft, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]

    canonical = [
        [
            str(r["pair_id"]),
            str(r["source_id_a"]),
            str(r["source_id_b"]),
            str(r["class_a"]),
            str(r["class_b"]),
            [int(v) for v in r["label"]],
            str(r.get("mask_hash", "")),
            int(r.get("max_area", 0)),
            int(r.get("b2_fails", -1)),
            int(r.get("b3_fails", -1)),
            int(r.get("deleted_pixels", -1)),
        ]
        for r in pairs
    ]
    return hashlib.sha256(json.dumps(canonical, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def compute_synthetic_pool_fingerprint(wafers: np.ndarray, y: np.ndarray, pair_ids: list[str]) -> str:
    """Compute 16-char SHA-256 fingerprint over a synthetic pool's wafers, labels, and ordered pair IDs."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(wafers.astype(np.uint8, copy=False)).tobytes())
    h.update(np.ascontiguousarray(y.astype(np.float32, copy=False)).tobytes())
    h.update(json.dumps([str(s) for s in pair_ids], separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()[:16]


def resolve_pairs_manifest_path(pairs_path: str | Path) -> Path:
    """Resolve `pairs.jsonl` preferring explicit path > frozen repo manifest > Drive/cache."""
    p = Path(pairs_path)
    if p.is_absolute():
        return resolve_data_path(p)
    repo_candidate = REPO_ROOT / p
    if repo_candidate.exists():
        return repo_candidate
    return resolve_data_path(p)


def load_pairs_manifest(pairs_path: str | Path) -> list[dict[str, Any]]:
    """Load ordered synthetic pair records from a JSONL manifest."""
    resolved = resolve_pairs_manifest_path(pairs_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Synthetic pairs manifest not found at {resolved}")
    rows = [
        json.loads(line)
        for line in resolved.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"Synthetic pairs manifest at {resolved} is empty")
    return rows


def verify_synthetic_pool(
    corpus: WaferCorpus,
    split_data: dict[str, Any],
    syn_wafers: np.ndarray,
    syn_y: np.ndarray,
    syn_ids: list[str],
    pairs_path: str | Path,
    augmentation: str,
    expected_max_area: int | None = None,
    npz_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strictly verify a B2/B3 synthetic .npz pool against the frozen pairs manifest, split, and raw corpus."""
    if augmentation not in ("union_direct", "union_denoised"):
        raise ValueError(f"Unsupported synthetic augmentation mode: '{augmentation}'")

    pairs = load_pairs_manifest(pairs_path)
    expected_ids = [str(r["pair_id"]) for r in pairs]
    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError("Synthetic pairs manifest contains duplicate pair_id entries")

    if len(syn_wafers) != len(pairs) or len(syn_y) != len(pairs) or len(syn_ids) != len(pairs):
        raise ValueError(
            f"Synthetic pool count mismatch against {pairs_path}: "
            f"wafers={len(syn_wafers)}, y={len(syn_y)}, pair_ids={len(syn_ids)}, manifest={len(pairs)}"
        )

    if list(syn_ids) != expected_ids:
        for i, (got_id, exp_id) in enumerate(zip(syn_ids, expected_ids)):
            if got_id != exp_id:
                raise ValueError(
                    f"Synthetic pair_id/order mismatch at index {i}: npz='{got_id}' vs manifest='{exp_id}'"
                )

    if syn_wafers.ndim != 3 or syn_wafers.shape[1:] != WAFER_SHAPE:
        raise ValueError(f"Invalid synthetic wafers shape {syn_wafers.shape}; expected (N, 52, 52)")
    if np.any((syn_wafers < 0) | (syn_wafers > 2)):
        raise ValueError("Synthetic wafers contain illegal values outside {0, 1, 2}")
    if not np.all((syn_wafers != 0).any(axis=(1, 2))):
        raise ValueError("Synthetic pool contains wafer(s) with empty valid region")
    if not np.all((syn_wafers == 2).any(axis=(1, 2))):
        raise ValueError("Synthetic pool contains wafer(s) with zero failed dies")

    expected_y = np.array([r["label"] for r in pairs], dtype=np.float32)
    if syn_y.shape != expected_y.shape:
        raise ValueError(f"Synthetic label shape mismatch: {syn_y.shape} vs {expected_y.shape}")
    if not np.array_equal(syn_y >= 0.5, expected_y >= 0.5):
        mismatch_idxs = np.where(np.any((syn_y >= 0.5) != (expected_y >= 0.5), axis=1))[0][:5].tolist()
        raise ValueError(
            f"Synthetic labels in .npz do not match {pairs_path} at indices {mismatch_idxs}"
        )
    if not np.all((syn_y >= 0.5).sum(axis=1) == 2):
        raise ValueError("All B2/B3 synthetic samples must be strictly order-2 labels")

    raw_train_set = set(split_data["train_ids"])
    idx_a_list: list[int] = []
    idx_b_list: list[int] = []
    for i, r in enumerate(pairs):
        sid_a = str(r["source_id_a"])
        sid_b = str(r["source_id_b"])
        if sid_a not in raw_train_set or sid_b not in raw_train_set:
            raise ValueError(
                f"Synthetic pair '{r['pair_id']}' references non-training source(s): ({sid_a}, {sid_b})"
            )
        ia = corpus.id_to_index[sid_a]
        ib = corpus.id_to_index[sid_b]
        if int(corpus.orders[ia]) != 1 or int(corpus.orders[ib]) != 1:
            raise ValueError(
                f"Synthetic pair '{r['pair_id']}' sources must be single-defect (order=1): ({sid_a}, {sid_b})"
            )
        cls_a = str(r["class_a"])
        cls_b = str(r["class_b"])
        if corpus.fine_classes[ia] != cls_a or corpus.fine_classes[ib] != cls_b:
            raise ValueError(
                f"Synthetic pair '{r['pair_id']}' source class mismatch against raw corpus: "
                f"manifest=({cls_a},{cls_b}) vs corpus=({corpus.fine_classes[ia]},{corpus.fine_classes[ib]})"
            )
        legal, reason = is_legal_two_mix_pair(cls_a, cls_b)
        if not legal:
            raise ValueError(f"Illegal synthetic pair '{r['pair_id']}': {reason}")
        expected_or = np.logical_or(corpus.y[ia] >= 0.5, corpus.y[ib] >= 0.5).astype(int)
        if not np.array_equal(expected_or, np.asarray(r["label"], dtype=int)):
            raise ValueError(
                f"Synthetic pair '{r['pair_id']}' label {r['label']} does not equal OR of sources ({sid_a}, {sid_b})"
            )
        if expected_max_area is not None and expected_max_area > 0 and "max_area" in r:
            if int(r["max_area"]) != int(expected_max_area):
                raise ValueError(
                    f"Synthetic pair '{r['pair_id']}' max_area={r['max_area']} "
                    f"does not match config max_area={expected_max_area}"
                )
        idx_a_list.append(ia)
        idx_b_list.append(ib)

    # Pixel-exact verification of B2 (direct union) or B3 (denoised union) against raw corpus and manifest
    wa = corpus.wafers[idx_a_list]
    wb = corpus.wafers[idx_b_list]
    valid = (wa != 0) & (wb != 0)
    if not np.array_equal(syn_wafers != 0, valid):
        raise ValueError("Synthetic pool valid wafer masks do not match source intersection masks in raw corpus")

    for i, r in enumerate(pairs):
        if "mask_hash" in r and hash_wafer((syn_wafers[i] != 0).astype(np.uint8)) != r["mask_hash"]:
            raise ValueError(f"Synthetic wafer mask_hash mismatch at pair '{r['pair_id']}'")

    expected_b2 = np.where(valid, 1, 0).astype(np.uint8)
    expected_b2[valid & ((wa == 2) | (wb == 2))] = 2

    if augmentation == "union_direct":
        if not np.array_equal(syn_wafers, expected_b2):
            raise ValueError(
                "B2 synthetic wafers in .npz do not match direct union recomputed from raw corpus and pairs manifest"
            )
        if all("b2_fails" in r for r in pairs):
            exp_fails = np.array([int(r["b2_fails"]) for r in pairs], dtype=np.int64)
            got_fails = (syn_wafers == 2).sum(axis=(1, 2))
            if not np.array_equal(got_fails, exp_fails):
                raise ValueError("B2 failed-die counts do not match b2_fails recorded in pairs manifest")
    else:
        if not np.all((syn_wafers == 2) <= (expected_b2 == 2)):
            raise ValueError("B3 denoised wafers contain failed dies not present in direct union")
        if all("b3_fails" in r for r in pairs):
            exp_fails = np.array([int(r["b3_fails"]) for r in pairs], dtype=np.int64)
            got_fails = (syn_wafers == 2).sum(axis=(1, 2))
            if not np.array_equal(got_fails, exp_fails):
                raise ValueError("B3 failed-die counts do not match b3_fails recorded in pairs manifest")
        if all("deleted_pixels" in r for r in pairs):
            exp_del = np.array([int(r["deleted_pixels"]) for r in pairs], dtype=np.int64)
            got_del = ((expected_b2 == 2) & (syn_wafers == 1)).sum(axis=(1, 2))
            if not np.array_equal(got_del, exp_del):
                raise ValueError("B3 deleted pixel counts do not match deleted_pixels recorded in pairs manifest")
        for i, r in enumerate(pairs):
            max_a = int(r.get("max_area", expected_max_area or 1))
            fa = clean_mask(wa[i] == 2, str(r["class_a"]), max_area=max_a)
            fb = clean_mask(wb[i] == 2, str(r["class_b"]), max_area=max_a)
            exp_b3_i = np.where(valid[i], 1, 0).astype(np.uint8)
            exp_b3_i[valid[i] & (fa | fb)] = 2
            if not np.array_equal(syn_wafers[i], exp_b3_i):
                raise ValueError(
                    f"B3 denoised wafer at '{r['pair_id']}' does not match denoised union recomputed from raw corpus"
                )

    pairs_fp = compute_pairs_fingerprint(pairs)
    syn_fp = compute_synthetic_pool_fingerprint(syn_wafers, syn_y, syn_ids)

    # Check optional embedded provenance metadata when present in newly saved .npz files
    if npz_meta:
        expected_variant = "B2" if augmentation == "union_direct" else "B3"
        if npz_meta.get("variant") and str(npz_meta["variant"]) != expected_variant:
            raise ValueError(
                f"Synthetic .npz variant mismatch: file says '{npz_meta['variant']}', "
                f"expected '{expected_variant}' for augmentation='{augmentation}'"
            )
        if npz_meta.get("dataset_fingerprint") and str(npz_meta["dataset_fingerprint"]) != corpus.dataset_fingerprint:
            raise ValueError(
                f"Synthetic .npz dataset_fingerprint ({npz_meta['dataset_fingerprint']}) "
                f"does not match corpus ({corpus.dataset_fingerprint})"
            )
        if npz_meta.get("split_fingerprint") and str(npz_meta["split_fingerprint"]) != split_data.get("split_fingerprint"):
            raise ValueError(
                f"Synthetic .npz split_fingerprint ({npz_meta['split_fingerprint']}) "
                f"does not match split ({split_data.get('split_fingerprint')})"
            )
        if npz_meta.get("pairs_fingerprint") and str(npz_meta["pairs_fingerprint"]) != pairs_fp:
            raise ValueError(
                f"Synthetic .npz pairs_fingerprint ({npz_meta['pairs_fingerprint']}) "
                f"does not match manifest ({pairs_fp})"
            )

    return {
        "pairs_fingerprint": pairs_fp,
        "synthetic_fingerprint": syn_fp,
        "num_pairs": len(pairs),
    }


def save_synthetic_artifacts(
    result: dict[str, Any],
    out_dir: Path | None = None,
    dataset_fingerprint: str | None = None,
    split_fingerprint: str | None = None,
    mirror_to_repo: bool | None = None,
) -> dict[str, Path]:
    """Save `pairs.jsonl`, `qa_summary.json`, `B2.npz`, and `B3.npz` to Drive (and manifest to repo)."""
    drive_syn = (out_dir or (get_drive_root(create=True) / "synthetic"))
    drive_syn.mkdir(parents=True, exist_ok=True)
    should_mirror = (out_dir is None) if mirror_to_repo is None else mirror_to_repo
    repo_syn = REPO_ROOT / "synthetic"

    pairs_fp = compute_pairs_fingerprint(result["pairs"])
    qa_doc = dict(result["qa_summary"])
    qa_doc["pairs_fingerprint"] = pairs_fp
    if dataset_fingerprint:
        qa_doc["dataset_fingerprint"] = dataset_fingerprint
    if split_fingerprint:
        qa_doc["split_fingerprint"] = split_fingerprint

    jsonl_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in result["pairs"]) + "\n"
    qa_text = json.dumps(qa_doc, indent=2, ensure_ascii=False)

    pairs_drive = drive_syn / "pairs.jsonl"
    qa_drive = drive_syn / "qa_summary.json"
    atomic_write_text(pairs_drive, jsonl_text)
    atomic_write_text(qa_drive, qa_text)

    if should_mirror and drive_syn.resolve() != repo_syn.resolve():
        repo_syn.mkdir(parents=True, exist_ok=True)
        atomic_write_text(repo_syn / "pairs.jsonl", jsonl_text)
        atomic_write_text(repo_syn / "qa_summary.json", qa_text)

    pair_ids_arr = np.array(result["pair_ids"])
    for variant, name, arr in (("B2", "B2.npz", result["b2_wafers"]), ("B3", "B3.npz", result["b3_wafers"])):
        dst = drive_syn / name
        tmp = drive_syn / f".tmp_{name}"
        extra: dict[str, Any] = {
            "variant": np.array(variant),
            "pairs_fingerprint": np.array(pairs_fp),
        }
        if dataset_fingerprint:
            extra["dataset_fingerprint"] = np.array(dataset_fingerprint)
        if split_fingerprint:
            extra["split_fingerprint"] = np.array(split_fingerprint)
        np.savez_compressed(tmp, wafers=arr, y=result["y"], pair_ids=pair_ids_arr, **extra)
        actual_tmp = tmp if tmp.exists() else Path(str(tmp) + ".npz")
        atomic_copy(actual_tmp, dst)
        actual_tmp.unlink(missing_ok=True)

    return {
        "pairs_jsonl": pairs_drive,
        "qa_json": qa_drive,
        "b2_npz": drive_syn / "B2.npz",
        "b3_npz": drive_syn / "B3.npz",
    }


def is_legal_low_order_soft_pair(ya: np.ndarray, yb: np.ndarray) -> tuple[bool, str]:
    """Check SPEC v2.2 §6 low-order support rules for Mixup/CutMix source pairs.

    Union of active labels must have support <= 2, forbid NF(5)/R(7) co-occurrence with any
    other defect class, and forbid mutually exclusive C(0)+D(1) and EL(2)+ER(3).
    """
    union_y = (np.asarray(ya) >= 0.5) | (np.asarray(yb) >= 0.5)
    support = int(union_y.sum())
    if support > 2:
        return False, f"Union support {support} exceeds low-order limit 2"
    if support > 1 and (bool(union_y[5]) or bool(union_y[7])):
        return False, "Near-full (NF) and Random (R) cannot co-occur with other defects"
    if (bool(union_y[0]) and bool(union_y[1])) or (bool(union_y[2]) and bool(union_y[3])):
        return False, "Mutually exclusive spatial pair (C+D or EL+ER) is prohibited"
    return True, "ok"


def reconstruct_soft_mix_sample(
    wa: np.ndarray,
    wb: np.ndarray,
    ya: np.ndarray,
    yb: np.ndarray,
    record: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically reconstruct `(x: float32[3,52,52], y: float32[8])` from a verified B4/B5 record."""
    mode = str(record["mode"]).strip().lower()
    if mode == "mixup":
        lam = float(record["lam"])
        x = (lam * encode(wa) + (1.0 - lam) * encode(wb)).astype(np.float32)
        y = (lam * np.asarray(ya, dtype=np.float32) + (1.0 - lam) * np.asarray(yb, dtype=np.float32)).astype(
            np.float32
        )
        return x, y
    if mode == "cutmix":
        y1, y2, x1, x2 = (int(v) for v in record["box"])
        valid = wa != 0
        box_mask = np.zeros(WAFER_SHAPE, dtype=bool)
        box_mask[y1:y2, x1:x2] = True
        replace_mask = box_mask & valid
        w_out = wa.copy()
        w_out[replace_mask] = wb[replace_mask]
        lam_eff = float(record["lam_eff"])
        x = encode(w_out)
        y = (
            lam_eff * np.asarray(ya, dtype=np.float32)
            + (1.0 - lam_eff) * np.asarray(yb, dtype=np.float32)
        ).astype(np.float32)
        return x, y
    raise ValueError(f"Unsupported soft-mix mode '{mode}'")


def build_soft_mix_manifest(
    corpus: WaferCorpus,
    comp_gen_train_ids: list[str],
    mode: str,
    ratio: float = 0.25,
    alpha: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a reproducible offline Mixup (B4) or CutMix (B5) manifest aligned to B2/B3 target count."""
    mode_key = mode.strip().lower()
    if mode_key not in ("mixup", "cutmix"):
        raise ValueError(f"Unsupported soft-mix mode '{mode}'. Expected 'mixup' or 'cutmix'.")
    eff_alpha = float(alpha if alpha is not None else (0.4 if mode_key == "mixup" else 1.0))
    if eff_alpha <= 0.0:
        raise ValueError(f"alpha must be positive, got {eff_alpha}")

    rng = np.random.default_rng(seed)
    train_id_set = set(comp_gen_train_ids)
    target_total = int(round(ratio * len(comp_gen_train_ids)))
    if target_total <= 0:
        raise ValueError(f"Target soft-mix count must be positive, got {target_total}")

    # Bucket comp_gen.train samples by exact valid wafer mask hash (strict mask match only per SPEC §6)
    mask_buckets: dict[str, list[int]] = defaultdict(list)
    idx_to_mask_hash: dict[int, str] = {}
    for sid in comp_gen_train_ids:
        idx = corpus.id_to_index[sid]
        if int(corpus.orders[idx]) >= 3:
            raise ValueError(f"High-order sample {sid} found inside comp_gen_train_ids!")
        mh = hash_wafer((corpus.wafers[idx] != 0).astype(np.uint8))
        mask_buckets[mh].append(idx)
        idx_to_mask_hash[idx] = mh

    eligible_buckets = [(mh, idxs) for mh, idxs in sorted(mask_buckets.items()) if len(idxs) >= 2]
    if not eligible_buckets:
        raise RuntimeError(f"Soft-mix ({mode_key}) block: no valid-mask bucket has >=2 training samples")

    bucket_weights = np.array([len(idxs) * (len(idxs) - 1) for _, idxs in eligible_buckets], dtype=np.float64)
    bucket_probs = bucket_weights / bucket_weights.sum()

    used_pairs: set[tuple[str, str]] = set()
    manifest: list[dict[str, Any]] = []
    h, w = WAFER_SHAPE
    prefix = "mix" if mode_key == "mixup" else "cut"

    max_attempts = max(target_total * 40, 20_000)
    attempts = 0
    while len(manifest) < target_total and attempts < max_attempts:
        attempts += 1
        b_choice = int(rng.choice(len(eligible_buckets), p=bucket_probs))
        mh, b_idxs = eligible_buckets[b_choice]
        pos_a, pos_b = rng.choice(len(b_idxs), size=2, replace=False)
        ia = int(b_idxs[int(pos_a)])
        ib = int(b_idxs[int(pos_b)])
        sid_a = corpus.sample_ids[ia]
        sid_b = corpus.sample_ids[ib]
        assert sid_a in train_id_set and sid_b in train_id_set

        pair_key = (sid_a, sid_b) if sid_a < sid_b else (sid_b, sid_a)
        if pair_key in used_pairs:
            continue

        ya = corpus.y[ia]
        yb = corpus.y[ib]
        legal, _ = is_legal_low_order_soft_pair(ya, yb)
        if not legal:
            continue

        wa = corpus.wafers[ia]
        wb = corpus.wafers[ib]
        valid = wa != 0
        if not np.array_equal(valid, wb != 0):
            continue

        union_order = int(np.logical_or(ya >= 0.5, yb >= 0.5).sum())
        pair_id = f"{prefix}_{len(manifest):05d}"

        if mode_key == "mixup":
            lam = float(rng.beta(eff_alpha, eff_alpha))
            lam = float(np.clip(lam, 1e-4, 1.0 - 1e-4))
            y_mix = lam * ya + (1.0 - lam) * yb
            rec: dict[str, Any] = {
                "pair_id": pair_id,
                "mode": "mixup",
                "source_id_a": sid_a,
                "source_id_b": sid_b,
                "fine_class_a": corpus.fine_classes[ia],
                "fine_class_b": corpus.fine_classes[ib],
                "union_order": union_order,
                "mask_hash": mh,
                "seed": seed,
                "alpha": eff_alpha,
                "lam": round(lam, 8),
                "label": [round(float(v), 6) for v in y_mix.tolist()],
            }
        else:
            valid_area = int(valid.sum())
            if valid_area <= 1:
                continue
            chosen_box: list[int] | None = None
            chosen_replaced = 0
            chosen_lam_raw = 0.0
            for _ in range(20):
                lam_raw = float(rng.beta(eff_alpha, eff_alpha))
                cut_ratio = math.sqrt(max(0.0, 1.0 - lam_raw))
                cut_h = max(1, int(round(h * cut_ratio)))
                cut_w = max(1, int(round(w * cut_ratio)))
                cy = int(rng.integers(0, h))
                cx = int(rng.integers(0, w))
                y1 = max(0, cy - cut_h // 2)
                y2 = min(h, cy + (cut_h - cut_h // 2))
                x1 = max(0, cx - cut_w // 2)
                x2 = min(w, cx + (cut_w - cut_w // 2))
                if y2 <= y1 or x2 <= x1:
                    continue
                box_mask = np.zeros(WAFER_SHAPE, dtype=bool)
                box_mask[y1:y2, x1:x2] = True
                replaced_area = int((box_mask & valid).sum())
                if 0 < replaced_area < valid_area:
                    chosen_box = [int(y1), int(y2), int(x1), int(x2)]
                    chosen_replaced = replaced_area
                    chosen_lam_raw = lam_raw
                    break
            if chosen_box is None:
                continue
            lam_eff = 1.0 - (chosen_replaced / float(valid_area))
            y_mix = lam_eff * ya + (1.0 - lam_eff) * yb
            rec = {
                "pair_id": pair_id,
                "mode": "cutmix",
                "source_id_a": sid_a,
                "source_id_b": sid_b,
                "fine_class_a": corpus.fine_classes[ia],
                "fine_class_b": corpus.fine_classes[ib],
                "union_order": union_order,
                "mask_hash": mh,
                "seed": seed,
                "alpha": eff_alpha,
                "lam_raw": round(chosen_lam_raw, 8),
                "box": chosen_box,
                "valid_area": valid_area,
                "replaced_area": chosen_replaced,
                "lam_eff": round(lam_eff, 8),
                "label": [round(float(v), 6) for v in y_mix.tolist()],
            }

        used_pairs.add(pair_key)
        manifest.append(rec)

    if not manifest:
        raise RuntimeError(f"Soft-mix ({mode_key}) block: failed to generate any legal low-order pairs")

    lams = [float(r["lam"] if mode_key == "mixup" else r["lam_eff"]) for r in manifest]
    qa_summary = {
        "mode": mode_key,
        "alpha": eff_alpha,
        "seed": seed,
        "ratio": ratio,
        "target_count": target_total,
        "actual_count": len(manifest),
        "shortfall": int(target_total - len(manifest)),
        "mean_lam": round(float(np.mean(lams)), 4),
        "min_lam": round(float(np.min(lams)), 4),
        "max_lam": round(float(np.max(lams)), 4),
        "by_union_order": {
            str(o): sum(1 for r in manifest if int(r["union_order"]) == o) for o in (0, 1, 2)
        },
        "pairs_fingerprint": compute_pairs_fingerprint(manifest),
    }

    return {
        "pairs": manifest,
        "pair_ids": [r["pair_id"] for r in manifest],
        "qa_summary": qa_summary,
    }


def verify_soft_mix_manifest(
    corpus: WaferCorpus,
    split_data: dict[str, Any],
    pairs_path: str | Path,
    augmentation: str,
    expected_alpha: float | None = None,
) -> dict[str, Any]:
    """Strictly verify an offline B4 (Mixup) or B5 (CutMix) manifest against raw corpus & comp_gen split."""
    mode_key = augmentation.strip().lower()
    if mode_key not in ("mixup", "cutmix"):
        raise ValueError(f"Unsupported soft-mix augmentation: '{augmentation}'")

    pairs = load_pairs_manifest(pairs_path)
    pair_ids = [str(r["pair_id"]) for r in pairs]
    if len(set(pair_ids)) != len(pair_ids):
        raise ValueError(f"Soft-mix manifest '{pairs_path}' contains duplicate pair_id entries")

    raw_train_set = set(split_data["train_ids"])
    h, w = WAFER_SHAPE
    for r in pairs:
        if str(r.get("mode", "")).strip().lower() != mode_key:
            raise ValueError(
                f"Soft-mix manifest record '{r.get('pair_id')}' mode='{r.get('mode')}' "
                f"does not match augmentation='{mode_key}'"
            )
        sid_a = str(r["source_id_a"])
        sid_b = str(r["source_id_b"])
        if sid_a == sid_b:
            raise ValueError(f"Soft-mix pair '{r['pair_id']}' mixes identical sample '{sid_a}'")
        if sid_a not in raw_train_set or sid_b not in raw_train_set:
            raise ValueError(
                f"Soft-mix pair '{r['pair_id']}' references non-training source(s): ({sid_a}, {sid_b})"
            )
        ia = corpus.id_to_index[sid_a]
        ib = corpus.id_to_index[sid_b]
        if int(corpus.orders[ia]) >= 3 or int(corpus.orders[ib]) >= 3:
            raise ValueError(f"Soft-mix pair '{r['pair_id']}' references high-order source(s)")
        legal, reason = is_legal_low_order_soft_pair(corpus.y[ia], corpus.y[ib])
        if not legal:
            raise ValueError(f"Illegal soft-mix pair '{r['pair_id']}': {reason}")

        va = corpus.wafers[ia] != 0
        vb = corpus.wafers[ib] != 0
        if not np.array_equal(va, vb):
            raise ValueError(f"Soft-mix pair '{r['pair_id']}' source valid masks do not match")
        if "mask_hash" in r and hash_wafer(va.astype(np.uint8)) != str(r["mask_hash"]):
            raise ValueError(f"Soft-mix pair '{r['pair_id']}' mask_hash mismatch against raw corpus")
        if expected_alpha is not None and "alpha" in r:
            if abs(float(r["alpha"]) - float(expected_alpha)) > 1e-6:
                raise ValueError(
                    f"Soft-mix pair '{r['pair_id']}' alpha={r['alpha']} != config alpha={expected_alpha}"
                )

        if mode_key == "mixup":
            lam = float(r["lam"])
            if not (0.0 < lam < 1.0):
                raise ValueError(f"Mixup pair '{r['pair_id']}' has invalid lam={lam}")
            exp_y = lam * corpus.y[ia] + (1.0 - lam) * corpus.y[ib]
        else:
            box = r.get("box")
            if not isinstance(box, list) or len(box) != 4:
                raise ValueError(f"CutMix pair '{r['pair_id']}' has invalid box={box}")
            y1, y2, x1, x2 = (int(v) for v in box)
            if not (0 <= y1 < y2 <= h and 0 <= x1 < x2 <= w):
                raise ValueError(f"CutMix pair '{r['pair_id']}' box out of bounds: {box}")
            box_mask = np.zeros(WAFER_SHAPE, dtype=bool)
            box_mask[y1:y2, x1:x2] = True
            valid_area = int(va.sum())
            replaced_area = int((box_mask & va).sum())
            if replaced_area <= 0 or replaced_area >= valid_area:
                raise ValueError(
                    f"CutMix pair '{r['pair_id']}' degenerate replaced_area={replaced_area}/{valid_area}"
                )
            if "valid_area" in r and int(r["valid_area"]) != valid_area:
                raise ValueError(f"CutMix pair '{r['pair_id']}' valid_area mismatch")
            if "replaced_area" in r and int(r["replaced_area"]) != replaced_area:
                raise ValueError(f"CutMix pair '{r['pair_id']}' replaced_area mismatch")
            lam_eff = 1.0 - (replaced_area / float(valid_area))
            if abs(float(r["lam_eff"]) - lam_eff) > 1e-6:
                raise ValueError(
                    f"CutMix pair '{r['pair_id']}' lam_eff={r['lam_eff']} != recomputed {lam_eff:.8f}"
                )
            exp_y = lam_eff * corpus.y[ia] + (1.0 - lam_eff) * corpus.y[ib]

        got_y = np.asarray(r["label"], dtype=np.float32)
        if got_y.shape != (NUM_CLASSES,) or not np.allclose(got_y, exp_y, atol=1e-5):
            raise ValueError(f"Soft-mix pair '{r['pair_id']}' label mismatch against recomputed soft target")
        if int((got_y > 0).sum()) > 2:
            raise ValueError(f"Soft-mix pair '{r['pair_id']}' soft label support exceeds 2")

    pairs_fp = compute_pairs_fingerprint(pairs)
    return {
        "pairs": pairs,
        "pairs_fingerprint": pairs_fp,
        "synthetic_fingerprint": pairs_fp,
        "num_pairs": len(pairs),
    }


def save_soft_mix_artifacts(
    result: dict[str, Any],
    mode: str,
    out_dir: Path | None = None,
    dataset_fingerprint: str | None = None,
    split_fingerprint: str | None = None,
    mirror_to_repo: bool | None = None,
) -> dict[str, Path]:
    """Save offline B4/B5 manifest JSONL & QA summary to Drive and mirror lightweight manifests to repo."""
    mode_key = mode.strip().lower()
    if mode_key == "mixup":
        pairs_name, qa_name = "b4_mixup_pairs.jsonl", "b4_qa_summary.json"
    elif mode_key == "cutmix":
        pairs_name, qa_name = "b5_cutmix_pairs.jsonl", "b5_qa_summary.json"
    else:
        raise ValueError(f"Unsupported soft-mix mode '{mode}'")

    drive_syn = out_dir or (get_drive_root(create=True) / "synthetic")
    drive_syn.mkdir(parents=True, exist_ok=True)
    should_mirror = (out_dir is None) if mirror_to_repo is None else mirror_to_repo
    repo_syn = REPO_ROOT / "synthetic"

    qa_doc = dict(result["qa_summary"])
    if dataset_fingerprint:
        qa_doc["dataset_fingerprint"] = dataset_fingerprint
    if split_fingerprint:
        qa_doc["split_fingerprint"] = split_fingerprint

    jsonl_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in result["pairs"]) + "\n"
    qa_text = json.dumps(qa_doc, indent=2, ensure_ascii=False)

    pairs_drive = drive_syn / pairs_name
    qa_drive = drive_syn / qa_name
    atomic_write_text(pairs_drive, jsonl_text)
    atomic_write_text(qa_drive, qa_text)

    if should_mirror and drive_syn.resolve() != repo_syn.resolve():
        repo_syn.mkdir(parents=True, exist_ok=True)
        atomic_write_text(repo_syn / pairs_name, jsonl_text)
        atomic_write_text(repo_syn / qa_name, qa_text)

    return {
        "pairs_jsonl": pairs_drive,
        "qa_json": qa_drive,
    }


def build_real_resample_manifest(
    corpus: WaferCorpus,
    comp_gen_train_ids: list[str],
    b2_pairs: list[dict[str, Any]],
    seed: int = 42,
) -> dict[str, Any]:
    """Build a slot-aligned real 2-mixed resampling manifest matching B2's exact 2,253 slots & 13-class quotas.

    Draws strictly from real order-2 samples inside `comp_gen.train_ids` (never excluded_train, val, or test).
    Draws without replacement inside each class whenever available_real >= quota; wraps with replacement only if
    a class has fewer real samples than its quota, and explicitly records unique count and repeats per class.
    """
    rng = np.random.default_rng(seed)
    train_id_set = set(comp_gen_train_ids)

    real_two_by_fc: dict[str, list[int]] = defaultdict(list)
    for sid in comp_gen_train_ids:
        idx = corpus.id_to_index[sid]
        order = int(corpus.orders[idx])
        if order >= 3:
            raise ValueError(f"High-order sample {sid} found inside comp_gen_train_ids!")
        if order == 2:
            fc = corpus.fine_classes[idx]
            if fc in {f"{a}+{b}" for a, b in ALLOWED_TWO_MIX_COMBINATIONS}:
                real_two_by_fc[fc].append(idx)

    # Pre-shuffle available real order-2 wafers per fine class deterministically
    shuffled_by_fc: dict[str, list[int]] = {}
    for fc, idxs in sorted(real_two_by_fc.items()):
        perm = rng.permutation(len(idxs))
        shuffled_by_fc[fc] = [idxs[int(p)] for p in perm]

    cursor_by_fc: dict[str, int] = defaultdict(int)
    seen_counts_in_slots: dict[str, int] = defaultdict(int)
    manifest: list[dict[str, Any]] = []

    for i, b2_rec in enumerate(b2_pairs):
        fc = str(b2_rec["fine_class"])
        avail = shuffled_by_fc.get(fc, [])
        if not avail:
            raise ValueError(f"No real order-2 training samples found in comp_gen.train for fine_class='{fc}'")
        c = cursor_by_fc[fc]
        idx = avail[c % len(avail)]
        cursor_by_fc[fc] = c + 1

        sid = corpus.sample_ids[idx]
        assert sid in train_id_set
        rep_idx = seen_counts_in_slots[sid]
        seen_counts_in_slots[sid] = rep_idx + 1

        y_vec = [int(v) for v in corpus.y[idx].tolist()]
        if y_vec != [int(v) for v in b2_rec["label"]]:
            raise ValueError(f"Label mismatch aligning slot {i} ({fc}): {y_vec} vs {b2_rec['label']}")

        manifest.append(
            {
                "pair_id": f"r2m_{i:05d}",
                "mode": "real_resample",
                "matched_b2_pair_id": str(b2_rec["pair_id"]),
                "source_id": sid,
                "fine_class": fc,
                "label": y_vec,
                "mask_hash": hash_wafer((corpus.wafers[idx] != 0).astype(np.uint8)),
                "seed": seed,
                "slot_repeat_index": rep_idx,
            }
        )

    by_fc_stats: dict[str, dict[str, int]] = {}
    for a, b in ALLOWED_TWO_MIX_COMBINATIONS:
        fc = f"{a}+{b}"
        fc_recs = [r for r in manifest if r["fine_class"] == fc]
        uniq_ids = {r["source_id"] for r in fc_recs}
        by_fc_stats[fc] = {
            "available_real_in_comp_gen_train": len(real_two_by_fc.get(fc, [])),
            "target_quota": len(fc_recs),
            "unique_selected_in_slots": len(uniq_ids),
            "extra_repeats_within_slots": len(fc_recs) - len(uniq_ids),
        }

    qa_summary = {
        "mode": "real_resample",
        "seed": seed,
        "target_count": len(b2_pairs),
        "actual_count": len(manifest),
        "shortfall": int(len(b2_pairs) - len(manifest)),
        "total_unique_selected_in_slots": len(seen_counts_in_slots),
        "total_extra_repeats_within_slots": int(len(manifest) - len(seen_counts_in_slots)),
        "note": (
            "Each selected real order-2 wafer already appears once in the 9,011 raw comp_gen.train pool; "
            "slot_repeat_index=0 means 1 copy in the 2,253 extra slots (2 copies total in the 11,264 combined pool)."
        ),
        "by_fine_class": by_fc_stats,
        "pairs_fingerprint": compute_pairs_fingerprint(manifest),
    }

    return {
        "pairs": manifest,
        "pair_ids": [r["pair_id"] for r in manifest],
        "qa_summary": qa_summary,
    }


def verify_real_resample_manifest(
    corpus: WaferCorpus,
    split_data: dict[str, Any],
    pairs_path: str | Path,
) -> dict[str, Any]:
    """Strictly verify a B2_real_resample manifest against raw corpus & comp_gen.train (zero leakage)."""
    pairs = load_pairs_manifest(pairs_path)
    pair_ids = [str(r["pair_id"]) for r in pairs]
    if len(set(pair_ids)) != len(pair_ids):
        raise ValueError(f"Real-resample manifest '{pairs_path}' contains duplicate pair_id entries")

    raw_train_set = set(split_data["train_ids"])
    allowed_fcs = {f"{a}+{b}" for a, b in ALLOWED_TWO_MIX_COMBINATIONS}
    for r in pairs:
        if str(r.get("mode", "")).strip().lower() != "real_resample":
            raise ValueError(
                f"Real-resample record '{r.get('pair_id')}' mode='{r.get('mode')}' != 'real_resample'"
            )
        sid = str(r["source_id"])
        if sid not in raw_train_set:
            raise ValueError(f"Real-resample record '{r['pair_id']}' references non-training source '{sid}'")
        idx = corpus.id_to_index[sid]
        if int(corpus.orders[idx]) != 2:
            raise ValueError(
                f"Real-resample record '{r['pair_id']}' source '{sid}' has order={corpus.orders[idx]}, expected 2"
            )
        fc = corpus.fine_classes[idx]
        if fc not in allowed_fcs or fc != str(r["fine_class"]):
            raise ValueError(
                f"Real-resample record '{r['pair_id']}' fine_class mismatch: manifest='{r['fine_class']}' vs corpus='{fc}'"
            )
        exp_y = [int(v) for v in corpus.y[idx].tolist()]
        if [int(v) for v in r["label"]] != exp_y:
            raise ValueError(f"Real-resample record '{r['pair_id']}' label mismatch against corpus")
        if "mask_hash" in r and hash_wafer((corpus.wafers[idx] != 0).astype(np.uint8)) != str(r["mask_hash"]):
            raise ValueError(f"Real-resample record '{r['pair_id']}' mask_hash mismatch against corpus")

    pairs_fp = compute_pairs_fingerprint(pairs)
    return {
        "pairs": pairs,
        "pairs_fingerprint": pairs_fp,
        "synthetic_fingerprint": pairs_fp,
        "num_pairs": len(pairs),
    }


def save_real_resample_artifacts(
    result: dict[str, Any],
    out_dir: Path | None = None,
    dataset_fingerprint: str | None = None,
    split_fingerprint: str | None = None,
    b2_pairs_fingerprint: str | None = None,
    mirror_to_repo: bool | None = None,
) -> dict[str, Path]:
    """Save `b2_real_resample_pairs.jsonl` & QA summary to Drive and mirror to repo `synthetic/`."""
    drive_syn = out_dir or (get_drive_root(create=True) / "synthetic")
    drive_syn.mkdir(parents=True, exist_ok=True)
    should_mirror = (out_dir is None) if mirror_to_repo is None else mirror_to_repo
    repo_syn = REPO_ROOT / "synthetic"

    qa_doc = dict(result["qa_summary"])
    if dataset_fingerprint:
        qa_doc["dataset_fingerprint"] = dataset_fingerprint
    if split_fingerprint:
        qa_doc["split_fingerprint"] = split_fingerprint
    if b2_pairs_fingerprint:
        qa_doc["aligned_b2_pairs_fingerprint"] = b2_pairs_fingerprint

    jsonl_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in result["pairs"]) + "\n"
    qa_text = json.dumps(qa_doc, indent=2, ensure_ascii=False)

    pairs_drive = drive_syn / "b2_real_resample_pairs.jsonl"
    qa_drive = drive_syn / "b2_real_resample_qa_summary.json"
    atomic_write_text(pairs_drive, jsonl_text)
    atomic_write_text(qa_drive, qa_text)

    if should_mirror and drive_syn.resolve() != repo_syn.resolve():
        repo_syn.mkdir(parents=True, exist_ok=True)
        atomic_write_text(repo_syn / "b2_real_resample_pairs.jsonl", jsonl_text)
        atomic_write_text(repo_syn / "b2_real_resample_qa_summary.json", qa_text)

    return {"pairs_jsonl": pairs_drive, "qa_json": qa_drive}


def _component_linear_geometry(pts: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Compute `(span, elongation, mean_pt, principal_unit_vec)` for a component's `(N, 2)` coordinates."""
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
    """Extract an estimated Scratch ('S') candidate mask from a single-defect donor wafer via 8-CC geometry.

    MixedWM38 provides wafer-level labels only; this mask is an estimated candidate region, not pixel GT.
    """
    valid = wafer_s != 0
    fails = (wafer_s == 2) & valid
    cc, n_cc = cc_label(fails, structure=np.ones((3, 3), dtype=int))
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
        span, elong, mean_pt, pvec = _component_linear_geometry(pts)
        candidates.append(
            {
                "cid": int(cid),
                "size": int(len(pts)),
                "pts": pts,
                "span": span,
                "elong": elong,
                "mean_pt": mean_pt,
                "pvec": pvec,
                "score": span * min(elong, 8.0),
            }
        )

    if not candidates:
        top_cid = int(np.argmax(sizes)) + 1
        mask = cc == top_cid
        pts = np.argwhere(mask).astype(np.float64)
        span, elong, _, _ = _component_linear_geometry(pts)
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
    p_pts = primary["pts"]
    p_mean = primary["mean_pt"]
    p_vec = primary["pvec"]
    p_perp = np.array([-p_vec[1], p_vec[0]], dtype=np.float64)

    for cand in candidates:
        if cand["cid"] == primary["cid"]:
            continue
        if cand["size"] < 5 or cand["elong"] < 2.0 or cand["span"] < 5.0:
            continue
        if abs(float(np.dot(cand["pvec"], p_vec))) < 0.85:
            continue
        perp_dist = float(np.mean(np.abs((cand["pts"] - p_mean) @ p_perp)))
        if perp_dist > 2.5:
            continue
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


def build_proxy_ls_split_and_manifest(
    corpus: WaferCorpus,
    comp_gen_split: dict[str, Any],
    target_pairs: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Create held-out `L+S` low-order proxy split and shared 200-pair exact-net-matched manifest.

    - Removes ALL `L+S` samples from `comp_gen.train_ids` and `comp_gen.val_ids`.
    - Deduplicates the removed `comp_gen.train` `L+S` wafers by matrix hash to form `eval_ls_ids`.
    - Records held-out unseen single-defect `L` and `S` IDs from `proxy_ls.val_ids` to audit false alarms.
    - Builds `target_pairs` strictly mask-matched `(L_host, S_donor)` pairs using unique L and unique S
      sources from `proxy_ls.train_ids`, storing exact equal-count `local_added_coords` and `random_added_coords`.
    """
    from src.dataset import compute_split_fingerprint

    rng = np.random.default_rng(seed)
    held_out_fc = "L+S"

    proxy_train_ids: list[str] = []
    removed_train_ls: list[str] = []
    for sid in comp_gen_split["train_ids"]:
        idx = corpus.id_to_index[sid]
        if corpus.fine_classes[idx] == held_out_fc:
            removed_train_ls.append(sid)
        else:
            proxy_train_ids.append(sid)

    # Deduplicate held-out real L+S wafers by matrix hash (deterministic sorted canonical representative)
    hash_to_ls_ids: dict[str, list[str]] = defaultdict(list)
    for sid in sorted(removed_train_ls):
        mh = corpus.matrix_hashes[corpus.id_to_index[sid]]
        hash_to_ls_ids[mh].append(sid)
    eval_ls_ids = sorted(ids[0] for ids in hash_to_ls_ids.values())

    proxy_val_ids: list[str] = []
    removed_val_ls: list[str] = []
    for sid in comp_gen_split["val_ids"]:
        idx = corpus.id_to_index[sid]
        if corpus.fine_classes[idx] == held_out_fc:
            removed_val_ls.append(sid)
        else:
            proxy_val_ids.append(sid)

    eval_single_l_ids = [
        sid for sid in proxy_val_ids if corpus.fine_classes[corpus.id_to_index[sid]] == "L"
    ]
    eval_single_s_ids = [
        sid for sid in proxy_val_ids if corpus.fine_classes[corpus.id_to_index[sid]] == "S"
    ]

    split_doc: dict[str, Any] = {
        "split_name": "proxy_ls",
        "version": "2.2",
        "scope": "developmental_proxy_held_out_two_mix",
        "held_out_class": held_out_fc,
        "dataset_fingerprint": corpus.dataset_fingerprint,
        "parent_split_fingerprint": comp_gen_split["split_fingerprint"],
        "seed": seed,
        "train_ids": proxy_train_ids,
        "val_ids": proxy_val_ids,
        "test_ids": [],
        "eval_ls_ids": eval_ls_ids,
        "eval_single_l_ids": eval_single_l_ids,
        "eval_single_s_ids": eval_single_s_ids,
        "removed_val_ls_ids": removed_val_ls,
        "stats": {
            "train_count": len(proxy_train_ids),
            "val_count": len(proxy_val_ids),
            "eval_ls_raw_count": len(removed_train_ls),
            "eval_ls_unique_hash_count": len(eval_ls_ids),
            "eval_ls_duplicate_dropped": len(removed_train_ls) - len(eval_ls_ids),
            "eval_single_l_count": len(eval_single_l_ids),
            "eval_single_s_count": len(eval_single_s_ids),
            "removed_val_ls_count": len(removed_val_ls),
        },
    }
    split_doc["split_fingerprint"] = compute_split_fingerprint(split_doc)

    # Build diversified strictly mask-matched (L_host, S_donor) pairs from proxy_train_ids ONLY
    l_buckets: dict[str, list[int]] = defaultdict(list)
    s_buckets: dict[str, list[int]] = defaultdict(list)
    for sid in proxy_train_ids:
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

    common_masks = sorted(
        [(min(len(l_buckets[mh]), len(s_buckets[mh])), mh) for mh in (set(l_buckets) & set(s_buckets))],
        reverse=True,
    )
    if not common_masks:
        raise RuntimeError("Proxy L+S block: no shared valid-mask bucket between L and S in proxy_ls.train_ids")

    y_ls = [0, 0, 0, 0, 1, 0, 1, 0]  # L(4) + S(6)
    manifest: list[dict[str, Any]] = []
    used_l: set[str] = set()
    used_s: set[str] = set()

    for _, mh in common_masks:
        if len(manifest) >= target_pairs:
            break
        la = [int(i) for i in rng.permutation(l_buckets[mh])]
        sb = [int(i) for i in rng.permutation(s_buckets[mh])]
        # Pair 1-to-1 without donor/host reuse first
        for ia, ib in zip(la, sb):
            if len(manifest) >= target_pairs:
                break
            sid_a = corpus.sample_ids[ia]
            sid_b = corpus.sample_ids[ib]
            wa = corpus.wafers[ia]
            wb = corpus.wafers[ib]
            valid = (wa != 0) & (wb != 0)
            if not np.array_equal(wa != 0, wb != 0):
                continue
            fa = (wa == 2) & valid
            fb = (wb == 2) & valid
            s_mask, s_info = extract_scratch_candidate(wb)
            net_local_mask = s_mask & (~fa) & valid
            n_net = int(net_local_mask.sum())
            donor_only_coords = np.argwhere(fb & (~fa) & valid)
            if n_net <= 0 or len(donor_only_coords) < n_net:
                continue
            chosen = rng.choice(len(donor_only_coords), size=n_net, replace=False)
            rand_coords = donor_only_coords[chosen]
            local_coords = np.argwhere(net_local_mask)

            used_l.add(sid_a)
            used_s.add(sid_b)
            manifest.append(
                {
                    "pair_id": f"pls_{len(manifest):05d}",
                    "mode": "proxy_ls",
                    "source_id_a": sid_a,
                    "source_id_b": sid_b,
                    "class_a": "L",
                    "class_b": "S",
                    "fine_class": held_out_fc,
                    "label": y_ls,
                    "mask_hash": mh,
                    "seed": seed,
                    "extracted_pixels": int(s_info["extracted_pixels"]),
                    "net_added_pixels": n_net,
                    "primary_span": s_info["primary_span"],
                    "primary_elongation": s_info["primary_elongation"],
                    "used_fallback": bool(s_info["used_fallback"]),
                    "local_added_coords": [[int(r), int(c)] for r, c in local_coords.tolist()],
                    "random_added_coords": [[int(r), int(c)] for r, c in rand_coords.tolist()],
                }
            )

    if not manifest:
        raise RuntimeError("Proxy L+S block: failed to build any valid L+S pairs")

    pairs_fp = compute_pairs_fingerprint(manifest)
    qa_summary = {
        "mode": "proxy_ls",
        "held_out_class": held_out_fc,
        "seed": seed,
        "target_count": target_pairs,
        "actual_count": len(manifest),
        "shortfall": int(target_pairs - len(manifest)),
        "unique_source_a_L": len(used_l),
        "unique_source_b_S": len(used_s),
        "max_reuse_a": max(
            [sum(1 for r in manifest if r["source_id_a"] == s) for s in used_l], default=0
        ),
        "max_reuse_b": max(
            [sum(1 for r in manifest if r["source_id_b"] == s) for s in used_s], default=0
        ),
        "net_added_median": round(float(np.median([r["net_added_pixels"] for r in manifest])), 2),
        "net_added_min": int(min(r["net_added_pixels"] for r in manifest)),
        "net_added_max": int(max(r["net_added_pixels"] for r in manifest)),
        "fallback_count": sum(1 for r in manifest if r["used_fallback"]),
        "pairs_fingerprint": pairs_fp,
        "split_fingerprint": split_doc["split_fingerprint"],
        "dataset_fingerprint": corpus.dataset_fingerprint,
    }
    return {
        "split": split_doc,
        "pairs": manifest,
        "qa_summary": qa_summary,
    }


def reconstruct_proxy_ls_wafer(
    wa: np.ndarray,
    wb: np.ndarray,
    record: dict[str, Any],
    augmentation: str,
) -> np.ndarray:
    """Deterministically reconstruct discrete `(52, 52)` wafer for `proxy_full_or`, `proxy_local_or`, or `proxy_random_or`."""
    aug = augmentation.strip().lower()
    valid = (wa != 0) & (wb != 0)
    fa = (wa == 2) & valid
    if aug == "proxy_full_or":
        fb = (wb == 2) & valid
        merged = fa | fb
    elif aug == "proxy_local_or":
        merged = fa.copy()
        for r, c in record["local_added_coords"]:
            merged[int(r), int(c)] = True
    elif aug == "proxy_random_or":
        merged = fa.copy()
        for r, c in record["random_added_coords"]:
            merged[int(r), int(c)] = True
    else:
        raise ValueError(f"Unsupported proxy augmentation '{augmentation}'")
    out = np.where(valid, 1, 0).astype(np.uint8)
    out[valid & merged] = 2
    return out


def verify_proxy_ls_manifest(
    corpus: WaferCorpus,
    split_data: dict[str, Any],
    pairs_path: str | Path,
) -> dict[str, Any]:
    """Strictly verify `proxy_ls_pairs.jsonl` against raw corpus & `proxy_ls.train_ids` (exact net-added equality)."""
    pairs = load_pairs_manifest(pairs_path)
    pair_ids = [str(r["pair_id"]) for r in pairs]
    if len(set(pair_ids)) != len(pair_ids):
        raise ValueError(f"Proxy L+S manifest '{pairs_path}' contains duplicate pair_id entries")

    train_set = set(split_data["train_ids"])
    expected_y = [0, 0, 0, 0, 1, 0, 1, 0]
    for r in pairs:
        if str(r.get("mode", "")).strip().lower() != "proxy_ls":
            raise ValueError(f"Proxy L+S record '{r.get('pair_id')}' has invalid mode='{r.get('mode')}'")
        sid_a = str(r["source_id_a"])
        sid_b = str(r["source_id_b"])
        if sid_a not in train_set or sid_b not in train_set:
            raise ValueError(f"Proxy L+S record '{r['pair_id']}' references non-training source ({sid_a}, {sid_b})")
        ia = corpus.id_to_index[sid_a]
        ib = corpus.id_to_index[sid_b]
        if corpus.fine_classes[ia] != "L" or corpus.fine_classes[ib] != "S":
            raise ValueError(
                f"Proxy L+S record '{r['pair_id']}' expected (L, S), got ({corpus.fine_classes[ia]}, {corpus.fine_classes[ib]})"
            )
        if [int(v) for v in r["label"]] != expected_y:
            raise ValueError(f"Proxy L+S record '{r['pair_id']}' label mismatch: {r['label']}")

        wa = corpus.wafers[ia]
        wb = corpus.wafers[ib]
        va = wa != 0
        vb = wb != 0
        if not np.array_equal(va, vb):
            raise ValueError(f"Proxy L+S record '{r['pair_id']}' valid wafer masks do not match")
        if "mask_hash" in r and hash_wafer(va.astype(np.uint8)) != str(r["mask_hash"]):
            raise ValueError(f"Proxy L+S record '{r['pair_id']}' mask_hash mismatch")

        loc_c = r.get("local_added_coords", [])
        rnd_c = r.get("random_added_coords", [])
        if len(loc_c) == 0 or len(loc_c) != len(rnd_c) or len(loc_c) != int(r.get("net_added_pixels", -1)):
            raise ValueError(
                f"Proxy L+S record '{r['pair_id']}' net-added pixel count mismatch: "
                f"local={len(loc_c)}, random={len(rnd_c)}, recorded={r.get('net_added_pixels')}"
            )
        # Ensure every local & random added coord is strictly inside donor-failed & host-normal (fb & ~fa)
        fa = (wa == 2) & va
        fb = (wb == 2) & vb
        donor_only = fb & (~fa)
        for tag, coords in (("local_added_coords", loc_c), ("random_added_coords", rnd_c)):
            seen = set()
            for pt in coords:
                rr, cc_i = int(pt[0]), int(pt[1])
                if (rr, cc_i) in seen:
                    raise ValueError(f"Duplicate coordinate {(rr, cc_i)} in {tag} for '{r['pair_id']}'")
                seen.add((rr, cc_i))
                if not (0 <= rr < WAFER_SHAPE[0] and 0 <= cc_i < WAFER_SHAPE[1]) or not bool(donor_only[rr, cc_i]):
                    raise ValueError(
                        f"Coordinate {(rr, cc_i)} in {tag} for '{r['pair_id']}' is not donor-failed & host-normal"
                    )

    pairs_fp = compute_pairs_fingerprint(pairs)
    return {
        "pairs": pairs,
        "pairs_fingerprint": pairs_fp,
        "synthetic_fingerprint": pairs_fp,
        "num_pairs": len(pairs),
    }


def save_proxy_ls_artifacts(
    result: dict[str, Any],
    split_out_dir: Path | None = None,
    syn_out_dir: Path | None = None,
    mirror_to_repo: bool | None = None,
) -> dict[str, Path]:
    """Save `splits/proxy_ls.json`, `synthetic/proxy_ls_pairs.jsonl`, and `synthetic/proxy_ls_qa_summary.json`."""
    s_dir = split_out_dir or (REPO_ROOT / "splits")
    s_dir.mkdir(parents=True, exist_ok=True)
    split_dst = s_dir / "proxy_ls.json"
    atomic_write_text(split_dst, json.dumps(result["split"], indent=2, ensure_ascii=False))

    drive_syn = syn_out_dir or (get_drive_root(create=True) / "synthetic")
    drive_syn.mkdir(parents=True, exist_ok=True)
    should_mirror = (syn_out_dir is None) if mirror_to_repo is None else mirror_to_repo
    repo_syn = REPO_ROOT / "synthetic"

    jsonl_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in result["pairs"]) + "\n"
    qa_text = json.dumps(result["qa_summary"], indent=2, ensure_ascii=False)

    pairs_drive = drive_syn / "proxy_ls_pairs.jsonl"
    qa_drive = drive_syn / "proxy_ls_qa_summary.json"
    atomic_write_text(pairs_drive, jsonl_text)
    atomic_write_text(qa_drive, qa_text)

    if should_mirror and drive_syn.resolve() != repo_syn.resolve():
        repo_syn.mkdir(parents=True, exist_ok=True)
        atomic_write_text(repo_syn / "proxy_ls_pairs.jsonl", jsonl_text)
        atomic_write_text(repo_syn / "proxy_ls_qa_summary.json", qa_text)

    return {
        "split_json": split_dst,
        "pairs_jsonl": pairs_drive,
        "qa_json": qa_drive,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate paired B2/B3 offline synthetic datasets, B4/B5 soft-mix, B2_real_resample, or proxy_ls"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="union",
        choices=["union", "mixup", "cutmix", "soft_all", "real_resample", "proxy_ls"],
        help="Generation mode: union, mixup, cutmix, soft_all, real_resample, or proxy_ls",
    )
    parser.add_argument("--data", type=str, default="data/raw.npz")
    parser.add_argument("--split", type=str, default="splits/comp_gen.json")
    parser.add_argument("--b2-pairs", type=str, default="synthetic/pairs.jsonl")
    parser.add_argument("--ratio", type=float, default=0.25)
    parser.add_argument("--target-pairs", type=int, default=200)
    parser.add_argument("--max-area", type=int, default=1)
    parser.add_argument("--mixup-alpha", type=float, default=0.4)
    parser.add_argument("--cutmix-alpha", type=float, default=1.0)
    parser.add_argument("--no-iou-fallback", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    corpus = load_data(args.data)
    split_path = REPO_ROOT / args.split if not Path(args.split).is_absolute() else Path(args.split)
    comp_gen = json.loads(split_path.read_text(encoding="utf-8"))
    verify_split_integrity(corpus, comp_gen, split_file=split_path)

    if args.mode == "proxy_ls":
        res = build_proxy_ls_split_and_manifest(
            corpus,
            comp_gen,
            target_pairs=args.target_pairs,
            seed=args.seed,
        )
        paths = save_proxy_ls_artifacts(res)
        print("Saved proxy_ls split & manifest:", {k: str(v) for k, v in paths.items()})
        print("Split stats:", json.dumps(res["split"]["stats"], indent=2, ensure_ascii=False))
        print("QA Summary:", json.dumps(res["qa_summary"], indent=2, ensure_ascii=False))
        return

    if args.mode == "union":
        res = build_pairs(
            corpus,
            comp_gen["train_ids"],
            ratio=args.ratio,
            max_area=args.max_area,
            allow_iou_fallback=not args.no_iou_fallback,
            seed=args.seed,
        )
        paths = save_synthetic_artifacts(
            res,
            dataset_fingerprint=corpus.dataset_fingerprint,
            split_fingerprint=comp_gen["split_fingerprint"],
        )
        print("Saved paired synthetic pools:", {k: str(v) for k, v in paths.items()})
        print("QA Summary:", json.dumps(res["qa_summary"], indent=2, ensure_ascii=False))
        return

    if args.mode == "real_resample":
        b2_pairs = load_pairs_manifest(args.b2_pairs)
        res = build_real_resample_manifest(
            corpus,
            comp_gen["train_ids"],
            b2_pairs=b2_pairs,
            seed=args.seed,
        )
        paths = save_real_resample_artifacts(
            res,
            dataset_fingerprint=corpus.dataset_fingerprint,
            split_fingerprint=comp_gen["split_fingerprint"],
            b2_pairs_fingerprint=compute_pairs_fingerprint(b2_pairs),
        )
        print("Saved real_resample manifest:", {k: str(v) for k, v in paths.items()})
        print("QA Summary:", json.dumps(res["qa_summary"], indent=2, ensure_ascii=False))
        return

    modes = ["mixup", "cutmix"] if args.mode == "soft_all" else [args.mode]
    for m in modes:
        alpha = args.mixup_alpha if m == "mixup" else args.cutmix_alpha
        res = build_soft_mix_manifest(
            corpus,
            comp_gen["train_ids"],
            mode=m,
            ratio=args.ratio,
            alpha=alpha,
            seed=args.seed,
        )
        paths = save_soft_mix_artifacts(
            res,
            mode=m,
            dataset_fingerprint=corpus.dataset_fingerprint,
            split_fingerprint=comp_gen["split_fingerprint"],
        )
        print(f"Saved {m} manifest:", {k: str(v) for k, v in paths.items()})
        print(f"{m} QA Summary:", json.dumps(res["qa_summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
