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
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import label as cc_label

from src import LABEL_ORDER, NUM_CLASSES, WAFER_SHAPE
from src.dataset import (
    WaferCorpus,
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
    """Compute canonical OS-independent 16-char SHA-256 fingerprint over ordered synthetic pair records."""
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paired B2/B3 offline synthetic 2-mixed datasets")
    parser.add_argument("--data", type=str, default="data/raw.npz")
    parser.add_argument("--split", type=str, default="splits/comp_gen.json")
    parser.add_argument("--ratio", type=float, default=0.25)
    parser.add_argument("--max-area", type=int, default=1)
    parser.add_argument("--no-iou-fallback", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    corpus = load_data(args.data)
    split_path = REPO_ROOT / args.split if not Path(args.split).is_absolute() else Path(args.split)
    comp_gen = json.loads(split_path.read_text(encoding="utf-8"))
    verify_split_integrity(corpus, comp_gen, split_file=split_path)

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


if __name__ == "__main__":
    main()
