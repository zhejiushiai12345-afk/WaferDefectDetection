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
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import label as cc_label

from src import LABEL_ORDER, NUM_CLASSES
from src.dataset import WaferCorpus, hash_wafer, label_to_fine_class, load_data, validate_wafer
from src.paths import REPO_ROOT, atomic_copy, get_drive_root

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


def save_synthetic_artifacts(result: dict[str, Any], out_dir: Path | None = None) -> dict[str, Path]:
    """Save `pairs.jsonl`, `qa_summary.json`, `B2.npz`, and `B3.npz` to Drive (and manifest to repo)."""
    drive_syn = (out_dir or (get_drive_root(create=True) / "synthetic"))
    drive_syn.mkdir(parents=True, exist_ok=True)
    repo_syn = REPO_ROOT / "synthetic"
    repo_syn.mkdir(parents=True, exist_ok=True)

    jsonl_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in result["pairs"]) + "\n"
    qa_text = json.dumps(result["qa_summary"], indent=2, ensure_ascii=False)

    pairs_drive = drive_syn / "pairs.jsonl"
    qa_drive = drive_syn / "qa_summary.json"
    pairs_drive.write_text(jsonl_text, encoding="utf-8")
    qa_drive.write_text(qa_text, encoding="utf-8")

    if drive_syn.resolve() != repo_syn.resolve():
        (repo_syn / "pairs.jsonl").write_text(jsonl_text, encoding="utf-8")
        (repo_syn / "qa_summary.json").write_text(qa_text, encoding="utf-8")

    pair_ids_arr = np.array(result["pair_ids"])
    for name, arr in (("B2.npz", result["b2_wafers"]), ("B3.npz", result["b3_wafers"])):
        dst = drive_syn / name
        tmp = drive_syn / f".tmp_{name}"
        np.savez_compressed(tmp, wafers=arr, y=result["y"], pair_ids=pair_ids_arr)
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

    res = build_pairs(
        corpus,
        comp_gen["train_ids"],
        ratio=args.ratio,
        max_area=args.max_area,
        allow_iou_fallback=not args.no_iou_fallback,
        seed=args.seed,
    )
    paths = save_synthetic_artifacts(res)
    print("Saved paired synthetic pools:", {k: str(v) for k, v in paths.items()})
    print("QA Summary:", json.dumps(res["qa_summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
