"""Module A — Data loading, validation, One-Hot encoding, and frozen splits (SPEC v2.2 §2).

Implements:
- `validate_wafer(wafer)` & `encode(wafer)` -> float32[3, 52, 52]
- `verify_and_canonicalize_raw_labels(wafers, raw_y)` -> verifies C,D,EL,ER,L,NF,S,R order
- `load_data(path)` -> canonicalized dictionary of wafers, labels, sample_ids, fine_classes, hashes
- `make_splits(data, seed=42, b_two_mix_ratio=0.25)` -> standard.json & comp_gen.json
- `verify_splits(data, standard_split, comp_gen_split)` -> D1 leakage & coverage checks
- `WaferDataset` (PyTorch Dataset)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from src import INPUT_SHAPE, LABEL_ORDER, NUM_CLASSES, WAFER_SHAPE
from src.paths import REPO_ROOT, atomic_copy, atomic_write_text, get_drive_root, resolve_data_path

OFFICIAL_GDRIVE_FILE_ID = "1M59pX-lPqL9APBIbp2AKQRTvngeUK8Va"


def validate_wafer(wafer: np.ndarray) -> np.ndarray:
    """Validate a single 52x52 discrete wafer matrix (values in {0, 1, 2}, valid region non-empty)."""
    if not isinstance(wafer, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(wafer).__name__}")
    if wafer.shape != WAFER_SHAPE:
        raise ValueError(f"Invalid wafer shape {wafer.shape}; expected {WAFER_SHAPE}")
    if wafer.dtype.kind == "f":
        if not np.all(np.isfinite(wafer)) or not np.all(np.equal(wafer, np.floor(wafer))):
            raise ValueError("Floating-point wafer matrix contains non-integer or non-finite values")
    elif wafer.dtype.kind not in ("i", "u"):
        raise ValueError(f"Unsupported wafer dtype {wafer.dtype}")

    arr = wafer.astype(np.uint8, copy=False)
    # Check original values didn't underflow/overflow {0, 1, 2}
    if np.any((wafer < 0) | (wafer > 2)):
        bad_vals = np.unique(wafer[(wafer < 0) | (wafer > 2)]).tolist()
        raise ValueError(f"Wafer matrix contains illegal values outside {{0,1,2}}: {bad_vals}")
    if not np.any(arr != 0):
        raise ValueError("Wafer matrix has empty valid die region (all zeros)")
    return arr


def encode(wafer: np.ndarray) -> np.ndarray:
    """Encode a validated 52x52 wafer map into 3-channel One-Hot float32[3, 52, 52]."""
    arr = validate_wafer(wafer)
    out = np.zeros(INPUT_SHAPE, dtype=np.float32)
    out[0] = (arr == 0).astype(np.float32)
    out[1] = (arr == 1).astype(np.float32)
    out[2] = (arr == 2).astype(np.float32)
    return out


def label_to_fine_class(y_vec: np.ndarray) -> str:
    """Map an 8-dim binary vector to canonical fine-class name ('Normal' or 'C+S', etc.)."""
    active = [LABEL_ORDER[i] for i in range(NUM_CLASSES) if float(y_vec[i]) >= 0.5]
    return "Normal" if not active else "+".join(active)


def hash_wafer(wafer: np.ndarray) -> str:
    """Compute SHA-256 hex digest of normalized uint8(52,52) wafer bytes."""
    arr = np.ascontiguousarray(wafer.astype(np.uint8, copy=False))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def canonical_sample_ids(n: int) -> list[str]:
    """Generate canonical row-indexed sample IDs `wm_00000 .. wm_{n-1}`."""
    if n <= 0:
        return []
    width = max(5, len(str(n - 1)))
    return [f"wm_{i:0{width}d}" for i in range(n)]


def verify_corpus_sample_ids(
    sample_ids: list[str],
    n: int,
    id_to_index: dict[str, int] | None = None,
) -> None:
    """Verify length, uniqueness, row-by-row canonical numbering, and index mapping of `sample_ids`."""
    if len(sample_ids) != n:
        raise ValueError(f"sample_ids length mismatch: got {len(sample_ids)}, expected {n}")
    if len(set(sample_ids)) != n:
        raise ValueError("Duplicate entries detected in corpus sample_ids")
    expected = canonical_sample_ids(n)
    if sample_ids != expected:
        for i, (got, exp) in enumerate(zip(sample_ids, expected)):
            if got != exp:
                raise ValueError(
                    f"Non-canonical or swapped sample_id at row {i}: got '{got}', expected '{exp}'"
                )
    if id_to_index is not None:
        if len(id_to_index) != n:
            raise ValueError(f"id_to_index length mismatch: got {len(id_to_index)}, expected {n}")
        for i, sid in enumerate(sample_ids):
            if id_to_index.get(sid) != i:
                raise ValueError(
                    f"Corrupted id_to_index mapping for '{sid}': got {id_to_index.get(sid)}, expected {i}"
                )


def expected_split_name_for_experiment(
    experiment_id: str,
    augmentation: str | None = None,
) -> str | None:
    """Bind experiment groups & synthetic modes to their mandatory SPEC v2.2 split_name.

    - Group A (`A1`, `A2`, `A3`, `A4`, `A5`, ...): must use `standard`
    - Group B (`B1`, `B2`, `B3`, `B4`, `B5`, ...): must use `comp_gen`
    - Compositional augmentations (`union_direct`, `union_denoised`, `mixup`, `cutmix`): must use `comp_gen`
    """
    aug = (augmentation or "").strip().lower()
    exp = str(experiment_id or "").strip().upper()

    group_req: str | None = None
    if re.fullmatch(r"A\d+(?:[_\-].*)?", exp):
        group_req = "standard"
    elif re.fullmatch(r"B\d+(?:[_\-].*)?", exp):
        group_req = "comp_gen"
    elif re.fullmatch(r"P_LS(?:[_\-].*)?", exp):
        group_req = "proxy_ls"

    aug_req: str | None = None
    if aug in (
        "union_direct",
        "union_denoised",
        "mixup",
        "cutmix",
        "real_resample",
        "local_transplant_s5",
        "local_transplant_all13",
        "full_or_all13",
    ):
        aug_req = "comp_gen"
    elif aug in ("proxy_full_or", "proxy_local_or", "proxy_random_or"):
        aug_req = "proxy_ls"

    if group_req and aug_req and group_req != aug_req:
        raise ValueError(
            f"Conflicting experiment/augmentation split requirement: experiment '{experiment_id}' "
            f"requires '{group_req}' while augmentation '{augmentation}' requires '{aug_req}'"
        )
    return aug_req or group_req


def verify_experiment_split_binding(
    experiment_id: str,
    split_data: dict[str, Any],
    augmentation: str | None = None,
) -> None:
    """Block runs whose experiment group or augmentation uses an incompatible split_name."""
    required = expected_split_name_for_experiment(experiment_id, augmentation=augmentation)
    actual = str(split_data.get("split_name", "")).strip()
    if required is not None and actual != required:
        raise ValueError(
            f"Experiment '{experiment_id}' (augmentation='{augmentation or 'none'}') is bound to "
            f"split_name='{required}', but received split_name='{actual or 'missing'}'"
        )


def compute_dataset_fingerprint(wafers: np.ndarray, y: np.ndarray) -> str:
    """Compute canonical 16-char SHA-256 fingerprint over normalized wafers and multi-label targets."""
    fp_hasher = hashlib.sha256()
    fp_hasher.update(np.ascontiguousarray(wafers.astype(np.uint8, copy=False)).tobytes())
    fp_hasher.update(np.ascontiguousarray(y.astype(np.float32, copy=False)).tobytes())
    return fp_hasher.hexdigest()[:16]


def compute_split_fingerprint(split_data: dict[str, Any]) -> str:
    """Recompute the canonical 16-char SHA-256 fingerprint of a standard or comp_gen split document."""
    split_name = str(split_data.get("split_name", "")).strip()
    if split_name == "standard":
        payload = [
            split_data["dataset_fingerprint"],
            split_data["seed"],
            split_data["train_ids"],
            split_data["val_ids"],
            split_data["test_ids"],
        ]
    elif split_name == "comp_gen":
        payload = [
            split_data["parent_split_fingerprint"],
            split_data["seed"],
            split_data["b_two_mix_ratio"],
            split_data["train_ids"],
            split_data["val_ids"],
            split_data["test_ids"],
        ]
    elif split_name == "proxy_ls":
        payload = [
            split_data["parent_split_fingerprint"],
            split_data["seed"],
            split_data["held_out_class"],
            split_data["train_ids"],
            split_data["val_ids"],
            split_data["eval_ls_ids"],
        ]
    else:
        raise ValueError(f"Unsupported or missing split_name in split JSON: '{split_name}'")
    return hashlib.sha256(json.dumps(payload).encode("utf-8")).hexdigest()[:16]


def verify_split_integrity(
    corpus: WaferCorpus,
    split_data: dict[str, Any],
    split_file: Path | None = None,
    verify_corpus_bytes: bool = True,
    experiment_id: str | None = None,
    augmentation: str | None = None,
) -> dict[str, str]:
    """Verify dataset fingerprint, canonical IDs, split fingerprint, experiment binding, and anti-leakage."""
    verify_corpus_sample_ids(corpus.sample_ids, len(corpus.wafers), corpus.id_to_index)

    if verify_corpus_bytes:
        actual_corpus_fp = compute_dataset_fingerprint(corpus.wafers, corpus.y)
        if actual_corpus_fp != corpus.dataset_fingerprint:
            raise ValueError(
                f"Corpus dataset_fingerprint mismatch: stored={corpus.dataset_fingerprint}, "
                f"recomputed={actual_corpus_fp}"
            )

    if experiment_id is not None or augmentation is not None:
        verify_experiment_split_binding(experiment_id or "", split_data, augmentation=augmentation)

    expected_ds_fp = split_data.get("dataset_fingerprint")
    if not expected_ds_fp:
        raise ValueError("Split file is missing 'dataset_fingerprint'")
    if str(expected_ds_fp) != corpus.dataset_fingerprint:
        raise ValueError(
            f"Dataset version mismatch between corpus ({corpus.dataset_fingerprint}) "
            f"and split '{split_data.get('split_name')}' ({expected_ds_fp})"
        )

    stored_split_fp = split_data.get("split_fingerprint")
    if not stored_split_fp:
        raise ValueError("Split file is missing 'split_fingerprint'")
    recomputed_split_fp = compute_split_fingerprint(split_data)
    if str(stored_split_fp) != recomputed_split_fp:
        raise ValueError(
            f"Split fingerprint mismatch for '{split_data.get('split_name')}': "
            f"stored={stored_split_fp}, recomputed={recomputed_split_fp}"
        )

    train_ids = split_data.get("train_ids", [])
    val_ids = split_data.get("val_ids", [])
    test_ids = split_data.get("test_ids", [])
    s_tr, s_va, s_te = set(train_ids), set(val_ids), set(test_ids)
    if len(s_tr) != len(train_ids) or len(s_va) != len(val_ids) or len(s_te) != len(test_ids):
        raise ValueError("Duplicate sample IDs detected inside train_ids, val_ids, or test_ids")
    if (s_tr & s_va) or (s_tr & s_te) or (s_va & s_te):
        raise ValueError("Split has overlapping sample IDs across train/val/test")

    missing_ids = [sid for sid in (train_ids + val_ids + test_ids) if sid not in corpus.id_to_index]
    if missing_ids:
        raise ValueError(f"Split references {len(missing_ids)} sample ID(s) missing from corpus (e.g. {missing_ids[:5]})")

    if split_data.get("split_name") == "comp_gen":
        for sid in train_ids:
            if int(corpus.orders[corpus.id_to_index[sid]]) >= 3:
                raise ValueError(f"High-order sample {sid} leaked into comp_gen.train")
        for sid in val_ids:
            if int(corpus.orders[corpus.id_to_index[sid]]) >= 3:
                raise ValueError(f"High-order sample {sid} leaked into comp_gen.val")
        if split_file is not None:
            sibling_std = split_file.parent / "standard.json"
            if sibling_std.exists():
                std_doc = json.loads(sibling_std.read_text(encoding="utf-8"))
                if std_doc.get("dataset_fingerprint") != corpus.dataset_fingerprint:
                    raise ValueError(
                        f"Sibling standard.json dataset_fingerprint ({std_doc.get('dataset_fingerprint')}) "
                        f"does not match corpus ({corpus.dataset_fingerprint})"
                    )
                if std_doc.get("split_fingerprint") != split_data.get("parent_split_fingerprint"):
                    raise ValueError(
                        f"comp_gen parent_split_fingerprint ({split_data.get('parent_split_fingerprint')}) "
                        f"does not match sibling standard.json ({std_doc.get('split_fingerprint')})"
                    )
                if std_doc.get("test_ids") != test_ids:
                    raise ValueError("comp_gen.test_ids does not match sibling standard.json test_ids")
    elif split_data.get("split_name") == "proxy_ls":
        held_out_fc = str(split_data.get("held_out_class", "L+S"))
        eval_ls_ids = split_data.get("eval_ls_ids", [])
        if not eval_ls_ids:
            raise ValueError("proxy_ls split is missing non-empty 'eval_ls_ids'")
        if test_ids:
            raise ValueError("proxy_ls development split must keep test_ids empty (never touches standard.test)")
        s_ev = set(eval_ls_ids)
        if len(s_ev) != len(eval_ls_ids):
            raise ValueError("Duplicate sample IDs detected inside proxy_ls.eval_ls_ids")
        if (s_tr & s_ev) or (s_va & s_ev):
            raise ValueError("proxy_ls.eval_ls_ids overlaps with train_ids or val_ids")
        for sid in train_ids + val_ids:
            idx = corpus.id_to_index[sid]
            if int(corpus.orders[idx]) >= 3:
                raise ValueError(f"High-order sample {sid} leaked into proxy_ls train/val")
            if corpus.fine_classes[idx] == held_out_fc:
                raise ValueError(f"Held-out class '{held_out_fc}' sample {sid} leaked into proxy_ls train/val")
        ev_hashes = set()
        for sid in eval_ls_ids:
            idx = corpus.id_to_index[sid]
            if corpus.fine_classes[idx] != held_out_fc:
                raise ValueError(f"Non-{held_out_fc} sample {sid} found inside proxy_ls.eval_ls_ids")
            ev_hashes.add(corpus.matrix_hashes[idx])
        if len(ev_hashes) != len(eval_ls_ids):
            raise ValueError("proxy_ls.eval_ls_ids contains duplicate wafer matrices (must be hash-deduplicated)")
        tr_hashes = {corpus.matrix_hashes[corpus.id_to_index[sid]] for sid in train_ids}
        va_hashes = {corpus.matrix_hashes[corpus.id_to_index[sid]] for sid in val_ids}
        if (ev_hashes & tr_hashes) or (ev_hashes & va_hashes):
            raise ValueError("Matrix hash overlap detected between proxy_ls.eval_ls_ids and train/val")
        if split_file is not None:
            sibling_cg = split_file.parent / "comp_gen.json"
            if sibling_cg.exists():
                cg_doc = json.loads(sibling_cg.read_text(encoding="utf-8"))
                if cg_doc.get("split_fingerprint") != split_data.get("parent_split_fingerprint"):
                    raise ValueError("proxy_ls parent_split_fingerprint does not match sibling comp_gen.json")
                cg_tr_set = set(cg_doc.get("train_ids", []))
                cg_va_set = set(cg_doc.get("val_ids", []))
                if not s_tr.issubset(cg_tr_set) or not s_ev.issubset(cg_tr_set):
                    raise ValueError("proxy_ls train_ids/eval_ls_ids must be strict subsets of comp_gen.train_ids")
                if not s_va.issubset(cg_va_set):
                    raise ValueError("proxy_ls val_ids must be a strict subset of comp_gen.val_ids")

    return {
        "dataset_fingerprint": corpus.dataset_fingerprint,
        "split_fingerprint": str(stored_split_fp),
    }


def verify_and_canonicalize_raw_labels(
    wafers: np.ndarray, raw_y: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    """Verify raw 8-dim label semantics and guard against historical C7(NF)/C9(R) swap.

    In MixedWM38 (Wang et al. 2020; Batool correction note in official repo):
    - C2..C9 correspond to [C, D, EL, ER, L, NF, S, R].
    - Single-defect Near-full (NF) has ~149 samples and mean failed-die density > 0.65.
    - Single-defect Random (R) has ~866 samples and moderate failed-die density (~0.30-0.60).
    """
    if raw_y.ndim != 2 or raw_y.shape[1] != NUM_CLASSES:
        raise ValueError(f"Expected raw_y shape (N, 8), got {raw_y.shape}")
    if not np.all(np.isin(raw_y, [0, 1])):
        raise ValueError("Raw label array contains non-binary values")

    y = raw_y.astype(np.float32, copy=True)
    orders = y.sum(axis=1).astype(int)

    # Spatial radial map for sanity auditing
    yy, xx = np.mgrid[0:52, 0:52]
    rr = np.sqrt((yy - 25.5) ** 2 + (xx - 25.5) ** 2)
    inner_mask = rr <= 10.0

    col_stats: list[dict[str, Any]] = []
    for col in range(NUM_CLASSES):
        single_idx = np.where((orders == 1) & (y[:, col] == 1))[0]
        if len(single_idx) > 0:
            sub = wafers[single_idx]
            valid_counts = np.maximum((sub != 0).sum(axis=(1, 2)), 1)
            fail_ratios = (sub == 2).sum(axis=(1, 2)) / valid_counts
            inner_valid = np.maximum(((sub != 0) & inner_mask).sum(axis=(1, 2)), 1)
            inner_fail = ((sub == 2) & inner_mask).sum(axis=(1, 2)) / inner_valid
            mean_fail = float(np.mean(fail_ratios))
            mean_inner_fail = float(np.mean(inner_fail))
        else:
            mean_fail = 0.0
            mean_inner_fail = 0.0
        col_stats.append(
            {
                "raw_col": col,
                "single_count": int(len(single_idx)),
                "total_positive": int((y[:, col] == 1).sum()),
                "mean_fail_ratio": round(mean_fail, 4),
                "mean_inner_fail_ratio": round(mean_inner_fail, 4),
            }
        )

    swapped_c7_c9 = False
    # Check columns 5 (expected NF) and 7 (expected R) when sufficient data exists
    if len(wafers) >= 1000 and col_stats[5]["single_count"] > 0 and col_stats[7]["single_count"] > 0:
        # If col 7 has >0.65 fail density and fewer samples than col 5, it is the unpatched swap
        if (
            col_stats[7]["mean_fail_ratio"] > 0.65
            and col_stats[5]["mean_fail_ratio"] < 0.60
            and col_stats[7]["single_count"] < col_stats[5]["single_count"]
        ):
            y[:, [5, 7]] = y[:, [7, 5]]
            swapped_c7_c9 = True

    audit = {
        "canonical_label_order": list(LABEL_ORDER),
        "swapped_c7_c9_applied": swapped_c7_c9,
        "raw_column_stats": col_stats,
    }
    return y, audit


@dataclass
class WaferCorpus:
    wafers: np.ndarray          # uint8 (N, 52, 52)
    y: np.ndarray               # float32 (N, 8)
    sample_ids: list[str]       # ['wm_00000', ...]
    fine_classes: list[str]     # length N
    orders: np.ndarray          # int32 (N,)
    matrix_hashes: list[str]    # length N
    dataset_fingerprint: str
    audit: dict[str, Any]
    id_to_index: dict[str, int]


def download_mixedwm38(dest_raw_npz: Path | None = None) -> Path:
    """Download official MixedWM38 Wafer_Map_Datasets.npz via gdown and normalize to raw.npz."""
    import gdown

    drive_root = get_drive_root(create=True)
    raw_download = drive_root / "data" / "Wafer_Map_Datasets.npz"
    raw_download.parent.mkdir(parents=True, exist_ok=True)
    if not raw_download.exists() or raw_download.stat().st_size < 100_000:
        url = f"https://drive.google.com/uc?id={OFFICIAL_GDRIVE_FILE_ID}"
        gdown.download(url, str(raw_download), quiet=False)

    target = dest_raw_npz or (drive_root / "data" / "raw.npz")
    import_and_save_canonical(raw_download, target)
    return target


def import_and_save_canonical(source_npz: Path, dest_npz: Path) -> WaferCorpus:
    """Import original Wafer_Map_Datasets.npz (or canonical raw.npz), validate all wafers, and save."""
    with np.load(source_npz, allow_pickle=False) as z:
        if "wafers" in z and "y" in z:
            raw_wafers = z["wafers"]
            raw_y = z["y"]
        elif "arr_0" in z and "arr_1" in z:
            raw_wafers = z["arr_0"]
            raw_y = z["arr_1"]
        else:
            raise ValueError(f"Unrecognized .npz keys in {source_npz}: {list(z.keys())}")

    if raw_wafers.ndim != 3 or raw_wafers.shape[1:] != WAFER_SHAPE:
        raise ValueError(f"Expected wafer array (N, 52, 52), got {raw_wafers.shape}")
    if np.any((raw_wafers < 0) | (raw_wafers > 3)):
        raise ValueError("Dataset contains illegal values outside {0, 1, 2, 3}")

    # Official MixedWM38 Wafer_Map_Datasets.npz contains 214 overflow failed-die pixels (value==3)
    # across 105 minority real wafers (97 Random, 8 Near-full). Normalize 3 -> 2 (failed die) on import
    # and record exact audit trail so normalized wafers strictly satisfy {0, 1, 2} & One-Hot sum==1.
    val3_mask = raw_wafers == 3
    clamped_val3_pixels = int(val3_mask.sum())
    clamped_val3_samples = int(val3_mask.any(axis=(1, 2)).sum())
    if clamped_val3_pixels > 0:
        raw_wafers = np.where(val3_mask, 2, raw_wafers)

    valid_counts = (raw_wafers != 0).sum(axis=(1, 2))
    if np.any(valid_counts == 0):
        empty_idx = np.where(valid_counts == 0)[0].tolist()[:10]
        raise ValueError(f"Dataset contains empty valid wafer regions at indices: {empty_idx}")

    wafers = raw_wafers.astype(np.uint8)
    y, audit = verify_and_canonicalize_raw_labels(wafers, raw_y)
    audit["raw_import_clamped_val3_pixels"] = clamped_val3_pixels
    audit["raw_import_clamped_val3_samples"] = clamped_val3_samples
    n = len(wafers)
    sample_ids = canonical_sample_ids(n)
    fine_classes = [label_to_fine_class(y[i]) for i in range(n)]
    orders = y.sum(axis=1).astype(np.int32)
    matrix_hashes = [hash_wafer(wafers[i]) for i in range(n)]

    dataset_fp = compute_dataset_fingerprint(wafers, y)

    dest_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = dest_npz.parent / f".tmp_{dest_npz.name}"
    np.savez_compressed(
        tmp_npz,
        wafers=wafers,
        y=y,
        sample_ids=np.array(sample_ids),
        fine_classes=np.array(fine_classes),
        matrix_hashes=np.array(matrix_hashes),
        dataset_fingerprint=np.array(dataset_fp),
        audit_json=np.array(json.dumps(audit, ensure_ascii=False)),
    )
    # np.savez_compressed appends .npz if not ending with .npz
    actual_tmp = tmp_npz if tmp_npz.exists() else Path(str(tmp_npz) + ".npz")
    atomic_copy(actual_tmp, dest_npz)
    actual_tmp.unlink(missing_ok=True)

    return WaferCorpus(
        wafers=wafers,
        y=y,
        sample_ids=sample_ids,
        fine_classes=fine_classes,
        orders=orders,
        matrix_hashes=matrix_hashes,
        dataset_fingerprint=dataset_fp,
        audit=audit,
        id_to_index={sid: i for i, sid in enumerate(sample_ids)},
    )


def load_data(path: str | Path = "data/raw.npz") -> WaferCorpus:
    """Load canonical `raw.npz` (or original `Wafer_Map_Datasets.npz` fallback)."""
    resolved = resolve_data_path(path)
    if not resolved.exists():
        alt = resolve_data_path("data/Wafer_Map_Datasets.npz")
        if alt.exists():
            return import_and_save_canonical(alt, resolved)
        raise FileNotFoundError(
            f"Dataset file not found at {resolved}. Run `python -m src.dataset --download` first."
        )

    with np.load(resolved, allow_pickle=False) as z:
        if "wafers" not in z or "sample_ids" not in z:
            # Normalize raw Wafer_Map_Datasets.npz in-place
            pass
        else:
            wafers = z["wafers"].astype(np.uint8)
            y = z["y"].astype(np.float32)
            n = len(wafers)
            if wafers.ndim != 3 or wafers.shape[1:] != WAFER_SHAPE:
                raise ValueError(f"Invalid wafers shape in {resolved}: {wafers.shape}")
            if y.ndim != 2 or y.shape != (n, NUM_CLASSES):
                raise ValueError(f"Invalid label shape in {resolved}: {y.shape}; expected ({n}, {NUM_CLASSES})")
            if np.any((wafers < 0) | (wafers > 2)):
                raise ValueError(f"Canonical dataset {resolved} contains illegal wafer values outside {{0, 1, 2}}")
            if not np.all((wafers != 0).any(axis=(1, 2))):
                raise ValueError(f"Canonical dataset {resolved} contains wafer(s) with empty valid region")
            if not np.all(np.isin(y, [0.0, 1.0])):
                raise ValueError(f"Canonical dataset {resolved} contains non-binary label values")

            sample_ids = [str(s) for s in z["sample_ids"].tolist()]
            fine_classes = [str(s) for s in z["fine_classes"].tolist()]
            matrix_hashes = [str(s) for s in z["matrix_hashes"].tolist()]
            dataset_fp = str(z["dataset_fingerprint"].item())

            recomputed_fp = compute_dataset_fingerprint(wafers, y)
            if recomputed_fp != dataset_fp:
                raise ValueError(
                    f"Corrupted or mismatched dataset_fingerprint in {resolved}: "
                    f"stored={dataset_fp}, recomputed={recomputed_fp}"
                )
            verify_corpus_sample_ids(sample_ids, n)

            expected_fcs = [label_to_fine_class(y[i]) for i in range(n)]
            if fine_classes != expected_fcs:
                raise ValueError(f"Corrupted or mismatched fine_classes in {resolved}")

            expected_hashes = [hash_wafer(wafers[i]) for i in range(n)]
            if matrix_hashes != expected_hashes:
                raise ValueError(f"Corrupted or mismatched matrix_hashes in {resolved}")

            audit = json.loads(str(z["audit_json"].item()))
            orders = y.sum(axis=1).astype(np.int32)
            return WaferCorpus(
                wafers=wafers,
                y=y,
                sample_ids=sample_ids,
                fine_classes=fine_classes,
                orders=orders,
                matrix_hashes=matrix_hashes,
                dataset_fingerprint=dataset_fp,
                audit=audit,
                id_to_index={sid: i for i, sid in enumerate(sample_ids)},
            )
    return import_and_save_canonical(resolved, resolved)


def _summarize_ids(corpus: WaferCorpus, ids: list[str]) -> dict[str, Any]:
    idxs = [corpus.id_to_index[sid] for sid in ids]
    if not idxs:
        return {"count": 0, "by_order": {}, "by_label": {}, "by_fine_class": {}}
    sub_y = corpus.y[idxs]
    sub_orders = corpus.orders[idxs]
    by_order = {str(o): int((sub_orders == o).sum()) for o in range(5)}
    by_label = {LABEL_ORDER[j]: int((sub_y[:, j] == 1).sum()) for j in range(NUM_CLASSES)}
    fc_counts: dict[str, int] = defaultdict(int)
    for i in idxs:
        fc_counts[corpus.fine_classes[i]] += 1
    return {
        "count": len(idxs),
        "by_order": by_order,
        "by_label": by_label,
        "by_fine_class": dict(sorted(fc_counts.items())),
    }


def make_splits(
    corpus: WaferCorpus,
    seed: int = 42,
    b_two_mix_ratio: float = 0.25,
    save_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create frozen Split A (`standard.json`) and Split B (`comp_gen.json`) per SPEC v2.2 §2.1-2.2."""
    rng = np.random.default_rng(seed)

    # 1. Group identical wafer matrices by SHA-256 hash so duplicates never cross train/val/test
    hash_groups: dict[str, list[int]] = defaultdict(list)
    for idx, h in enumerate(corpus.matrix_hashes):
        hash_groups[h].append(idx)

    isolated_conflict_ids: list[str] = []
    class_to_groups: dict[str, list[list[int]]] = defaultdict(list)

    for h in sorted(hash_groups.keys()):
        g_idxs = hash_groups[h]
        g_classes = {corpus.fine_classes[i] for i in g_idxs}
        if len(g_classes) > 1:
            # SPEC §2.1: isolate duplicate matrices with conflicting labels and record
            isolated_conflict_ids.extend(corpus.sample_ids[i] for i in g_idxs)
            continue
        fc = corpus.fine_classes[g_idxs[0]]
        class_to_groups[fc].append(g_idxs)

    train_idxs: list[int] = []
    val_idxs: list[int] = []
    test_idxs: list[int] = []

    for fc in sorted(class_to_groups.keys()):
        groups = list(class_to_groups[fc])
        perm = rng.permutation(len(groups))
        groups = [groups[i] for i in perm]

        total_n = sum(len(g) for g in groups)
        target_val = max(1, int(round(0.10 * total_n))) if total_n >= 3 else 0
        target_test = max(1, int(round(0.10 * total_n))) if total_n >= 2 else 0

        cur_test: list[int] = []
        cur_val: list[int] = []
        cur_train: list[int] = []

        for g in groups:
            if len(cur_test) < target_test and (total_n - len(cur_test) - len(g)) >= (1 + (1 if target_val > 0 else 0)):
                cur_test.extend(g)
            elif len(cur_val) < target_val and (total_n - len(cur_test) - len(cur_val) - len(g)) >= 1:
                cur_val.extend(g)
            else:
                cur_train.extend(g)

        train_idxs.extend(sorted(cur_train))
        val_idxs.extend(sorted(cur_val))
        test_idxs.extend(sorted(cur_test))

    train_ids = [corpus.sample_ids[i] for i in sorted(train_idxs)]
    val_ids = [corpus.sample_ids[i] for i in sorted(val_idxs)]
    test_ids = [corpus.sample_ids[i] for i in sorted(test_idxs)]

    std_fp = hashlib.sha256(
        json.dumps([corpus.dataset_fingerprint, seed, train_ids, val_ids, test_ids]).encode("utf-8")
    ).hexdigest()[:16]

    standard_split: dict[str, Any] = {
        "split_name": "standard",
        "version": "2.2",
        "dataset_fingerprint": corpus.dataset_fingerprint,
        "split_fingerprint": std_fp,
        "seed": seed,
        "total_samples": len(corpus.sample_ids),
        "unique_matrices": len(hash_groups),
        "duplicate_extra_samples": int(len(corpus.sample_ids) - len(hash_groups)),
        "isolated_conflict_ids": isolated_conflict_ids,
        "label_audit": corpus.audit,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "stats": {
            "train": _summarize_ids(corpus, train_ids),
            "val": _summarize_ids(corpus, val_ids),
            "test": _summarize_ids(corpus, test_ids),
        },
    }

    # 2. Derive Comp_gen (Split B) strictly from Standard (Split A)
    rng_b = np.random.default_rng(seed)
    b_train_idxs: list[int] = []
    b_excluded_train_idxs: list[int] = []

    two_mix_by_fc: dict[str, list[int]] = defaultdict(list)
    for sid in train_ids:
        idx = corpus.id_to_index[sid]
        order = int(corpus.orders[idx])
        if order in (0, 1):
            b_train_idxs.append(idx)
        elif order == 2:
            two_mix_by_fc[corpus.fine_classes[idx]].append(idx)
        else:
            b_excluded_train_idxs.append(idx)

    # Keep duplicate hashes together when sampling 25% of 2-mixed training samples
    for fc in sorted(two_mix_by_fc.keys()):
        fc_idxs = two_mix_by_fc[fc]
        fc_hash_groups: dict[str, list[int]] = defaultdict(list)
        for i in fc_idxs:
            fc_hash_groups[corpus.matrix_hashes[i]].append(i)
        g_list = [fc_hash_groups[h] for h in sorted(fc_hash_groups.keys())]
        perm = rng_b.permutation(len(g_list))
        g_list = [g_list[i] for i in perm]

        target_k = max(1, int(round(b_two_mix_ratio * len(fc_idxs)))) if b_two_mix_ratio > 0 else 0
        picked: list[int] = []
        skipped: list[int] = []
        for g in g_list:
            if len(picked) < target_k:
                picked.extend(g)
            else:
                skipped.extend(g)
        b_train_idxs.extend(picked)
        b_excluded_train_idxs.extend(skipped)

    b_val_idxs: list[int] = []
    b_excluded_val_idxs: list[int] = []
    for sid in val_ids:
        idx = corpus.id_to_index[sid]
        if int(corpus.orders[idx]) in (0, 1, 2):
            b_val_idxs.append(idx)
        else:
            b_excluded_val_idxs.append(idx)

    b_train_ids = [corpus.sample_ids[i] for i in sorted(b_train_idxs)]
    b_val_ids = [corpus.sample_ids[i] for i in sorted(b_val_idxs)]
    b_excluded_train_ids = [corpus.sample_ids[i] for i in sorted(b_excluded_train_idxs)]
    b_excluded_val_ids = [corpus.sample_ids[i] for i in sorted(b_excluded_val_idxs)]

    test_order2_ids = [sid for sid in test_ids if int(corpus.orders[corpus.id_to_index[sid]]) == 2]
    test_order3_ids = [sid for sid in test_ids if int(corpus.orders[corpus.id_to_index[sid]]) == 3]
    test_order4_ids = [sid for sid in test_ids if int(corpus.orders[corpus.id_to_index[sid]]) == 4]
    test_order34_ids = [sid for sid in test_ids if int(corpus.orders[corpus.id_to_index[sid]]) in (3, 4)]

    cg_fp = hashlib.sha256(
        json.dumps([std_fp, seed, b_two_mix_ratio, b_train_ids, b_val_ids, test_ids]).encode("utf-8")
    ).hexdigest()[:16]

    comp_gen_split: dict[str, Any] = {
        "split_name": "comp_gen",
        "version": "2.2",
        "dataset_fingerprint": corpus.dataset_fingerprint,
        "parent_split_fingerprint": std_fp,
        "split_fingerprint": cg_fp,
        "seed": seed,
        "b_two_mix_ratio": b_two_mix_ratio,
        "train_ids": b_train_ids,
        "val_ids": b_val_ids,
        "test_ids": list(test_ids),
        "excluded_train_ids": b_excluded_train_ids,
        "excluded_val_ids": b_excluded_val_ids,
        "test_subsets": {
            "order_2": test_order2_ids,
            "order_3": test_order3_ids,
            "order_4": test_order4_ids,
            "order_3_4": test_order34_ids,
        },
        "stats": {
            "train": _summarize_ids(corpus, b_train_ids),
            "val": _summarize_ids(corpus, b_val_ids),
            "test": _summarize_ids(corpus, test_ids),
            "excluded_train_count": len(b_excluded_train_ids),
            "excluded_val_count": len(b_excluded_val_ids),
        },
    }

    verify_splits(corpus, standard_split, comp_gen_split)

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(
            save_dir / "standard.json",
            json.dumps(standard_split, indent=2, ensure_ascii=False),
        )
        atomic_write_text(
            save_dir / "comp_gen.json",
            json.dumps(comp_gen_split, indent=2, ensure_ascii=False),
        )

    return standard_split, comp_gen_split


def verify_splits(
    corpus: WaferCorpus,
    standard_split: dict[str, Any],
    comp_gen_split: dict[str, Any],
) -> dict[str, Any]:
    """Run all D1 / UT-01 integrity & anti-leakage assertions on both splits."""
    s_tr = set(standard_split["train_ids"])
    s_va = set(standard_split["val_ids"])
    s_te = set(standard_split["test_ids"])

    if (s_tr & s_va) or (s_tr & s_te) or (s_va & s_te):
        raise AssertionError("Standard split has overlapping sample IDs across train/val/test")

    # Matrix hash disjointness across train/val/test
    h_tr = {corpus.matrix_hashes[corpus.id_to_index[sid]] for sid in s_tr}
    h_va = {corpus.matrix_hashes[corpus.id_to_index[sid]] for sid in s_va}
    h_te = {corpus.matrix_hashes[corpus.id_to_index[sid]] for sid in s_te}
    if (h_tr & h_va) or (h_tr & h_te) or (h_va & h_te):
        raise AssertionError("Duplicate wafer matrices leaked across train/val/test splits")

    # Identical test IDs & exact order
    if standard_split["test_ids"] != comp_gen_split["test_ids"]:
        raise AssertionError("standard.test_ids and comp_gen.test_ids must be strictly identical in order")

    b_tr = set(comp_gen_split["train_ids"])
    b_va = set(comp_gen_split["val_ids"])
    b_ex_tr = set(comp_gen_split["excluded_train_ids"])
    b_ex_va = set(comp_gen_split["excluded_val_ids"])

    if not b_tr.issubset(s_tr):
        raise AssertionError("comp_gen.train_ids is not a subset of standard.train_ids")
    if not b_va.issubset(s_va):
        raise AssertionError("comp_gen.val_ids is not a subset of standard.val_ids")
    if (b_tr & b_ex_tr) or (b_va & b_ex_va):
        raise AssertionError("comp_gen active and excluded sets overlap")

    # Zero order>=3 in B train/val
    for sid in comp_gen_split["train_ids"]:
        if int(corpus.orders[corpus.id_to_index[sid]]) >= 3:
            raise AssertionError(f"High-order sample {sid} leaked into comp_gen.train")
    for sid in comp_gen_split["val_ids"]:
        if int(corpus.orders[corpus.id_to_index[sid]]) >= 3:
            raise AssertionError(f"High-order sample {sid} leaked into comp_gen.val")

    return {"ok": True, "standard_counts": (len(s_tr), len(s_va), len(s_te)), "b_counts": (len(b_tr), len(b_va))}


class WaferDataset(Dataset):
    """PyTorch Dataset returning `(x: float32[3,52,52], y: float32[8], sample_id: str)`."""

    def __init__(
        self,
        wafers: np.ndarray,
        y: np.ndarray,
        sample_ids: list[str] | None = None,
    ) -> None:
        if len(wafers) != len(y):
            raise ValueError("wafers and y length mismatch")
        self.wafers = wafers.astype(np.uint8, copy=False)
        self.y = y.astype(np.float32, copy=False)
        self.sample_ids = sample_ids or [f"item_{i}" for i in range(len(wafers))]

    @classmethod
    def from_split(cls, corpus: WaferCorpus, split_ids: list[str]) -> "WaferDataset":
        idxs = [corpus.id_to_index[sid] for sid in split_ids]
        return cls(corpus.wafers[idxs], corpus.y[idxs], list(split_ids))

    def __len__(self) -> int:
        return len(self.wafers)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        x = torch.from_numpy(encode(self.wafers[index]))
        target = torch.from_numpy(self.y[index].copy())
        return x, target, self.sample_ids[index]


def main() -> None:
    parser = argparse.ArgumentParser(description="MixedWM38 data import, audit, and frozen split generator")
    parser.add_argument("--data", type=str, default="data/raw.npz", help="Relative or absolute path to raw.npz")
    parser.add_argument("--source", type=str, default=None, help="Optional raw Wafer_Map_Datasets.npz path to import")
    parser.add_argument("--download", action="store_true", help="Download official MixedWM38 dataset to Google Drive")
    parser.add_argument("--seed", type=int, default=42, help="Frozen split seed (default: 42)")
    parser.add_argument("--b-ratio", type=float, default=0.25, help="2-mixed retention ratio in comp_gen.train")
    args = parser.parse_args()

    if args.download:
        target = download_mixedwm38()
        corpus = load_data(target)
    elif args.source:
        dest = resolve_data_path(args.data)
        corpus = import_and_save_canonical(Path(args.source), dest)
    else:
        corpus = load_data(args.data)

    std_split, cg_split = make_splits(
        corpus, seed=args.seed, b_two_mix_ratio=args.b_ratio, save_dir=REPO_ROOT / "splits"
    )
    print(f"Dataset fingerprint: {corpus.dataset_fingerprint} | Total samples: {len(corpus.sample_ids)}")
    print(f"Unique wafer matrices: {std_split['unique_matrices']} | Isolated conflicts: {len(std_split['isolated_conflict_ids'])}")
    print(f"Label C7/C9 swap applied: {corpus.audit['swapped_c7_c9_applied']}")
    print(
        f"Standard split -> train: {len(std_split['train_ids'])}, "
        f"val: {len(std_split['val_ids'])}, test: {len(std_split['test_ids'])}"
    )
    print(
        f"Comp_gen split -> train: {len(cg_split['train_ids'])}, "
        f"val: {len(cg_split['val_ids'])}, test: {len(cg_split['test_ids'])} "
        f"(order 3+4 test: {len(cg_split['test_subsets']['order_3_4'])})"
    )


if __name__ == "__main__":
    main()
