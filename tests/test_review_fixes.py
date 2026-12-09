"""Regression tests covering all 6 pre-training review fixes."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from src import NUM_CLASSES
from src.augment import build_pairs, save_synthetic_artifacts
from src.dataset import (
    WaferCorpus,
    compute_dataset_fingerprint,
    compute_split_fingerprint,
    encode,
    hash_wafer,
    import_and_save_canonical,
    label_to_fine_class,
    load_data,
    make_splits,
    verify_split_integrity,
)
from src.evaluate import TestSplitSealedError, evaluate_checkpoint
from src.paths import REPO_ROOT
import src.paths as paths_mod
from src.predict import predict
import src.train as train_mod
from src.train import _mixup_batch, recover_best_snapshot, train
from ui.diagnosis import select_diagnosis_cases
from ui.registry import is_test_demo_unlocked


def _make_circular_wafer(fail_coords: list[tuple[int, int]] | None = None, radius: float = 24.0) -> np.ndarray:
    yy, xx = np.mgrid[0:52, 0:52]
    rr = np.sqrt((yy - 25.5) ** 2 + (xx - 25.5) ** 2)
    w = np.where(rr <= radius, 1, 0).astype(np.uint8)
    if fail_coords:
        for r, c in fail_coords:
            w[r, c] = 2
    return w


def _build_mini_project(tmp_path: Path) -> dict[str, Any]:
    """Create a self-contained miniature dataset, frozen splits, and paired B2/B3 synthetic pools."""
    wafers, ys = [], []
    combos = [
        [],
        [0], [1], [2], [3], [4], [5], [6], [7],
        [0, 6], [1, 4], [2, 6],
        [0, 2, 6],
        [0, 2, 4, 6],
    ]
    for c_idx, active in enumerate(combos):
        y_vec = np.zeros(NUM_CLASSES, dtype=np.float32)
        for a in active:
            y_vec[a] = 1.0
        for k in range(10):
            r0 = 14 + c_idx
            c0 = 14 + k * 2
            # Distinct 2-die cluster per (class, k) + 1 isolated noise pixel well inside valid circle
            noise_r = 32 + (c_idx % 5) * 2
            noise_c = 16 + k * 2
            coords = [(r0, c0), (r0, c0 + 1), (noise_r, noise_c)]
            wafers.append(_make_circular_wafer(coords))
            ys.append(y_vec.copy())

    raw_src = tmp_path / "src_raw.npz"
    np.savez_compressed(
        raw_src,
        wafers=np.stack(wafers, axis=0).astype(np.uint8),
        y=np.stack(ys, axis=0).astype(np.float32),
    )
    raw_npz = tmp_path / "data" / "raw.npz"
    corpus = import_and_save_canonical(raw_src, raw_npz)

    splits_dir = tmp_path / "splits"
    std_split, cg_split = make_splits(corpus, seed=42, b_two_mix_ratio=0.25, save_dir=splits_dir)

    syn_res = build_pairs(corpus, cg_split["train_ids"], ratio=0.25, max_area=1, seed=42)
    syn_dir = tmp_path / "synthetic"
    syn_paths = save_synthetic_artifacts(
        syn_res,
        out_dir=syn_dir,
        dataset_fingerprint=corpus.dataset_fingerprint,
        split_fingerprint=cg_split["split_fingerprint"],
        mirror_to_repo=False,
    )

    base_cfg = {
        "experiment_id": "B1",
        "priority": "P0",
        "arch": "resnet18",
        "loss": "weighted_bce",
        "split_path": str(splits_dir / "comp_gen.json"),
        "data_path": str(raw_npz),
        "seed": 42,
        "augmentation": "none",
        "synthetic_path": None,
        "pairs_path": None,
        "synthetic_ratio": 0.0,
        "batch_size": 16,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "max_steps": 1,
        "eval_interval": 1,
        "weight_cap": 15.0,
        "output_dir": "results",
    }

    return {
        "corpus": corpus,
        "raw_npz": raw_npz,
        "splits_dir": splits_dir,
        "std_split": std_split,
        "cg_split": cg_split,
        "syn_dir": syn_dir,
        "syn_paths": syn_paths,
        "base_cfg": base_cfg,
    }


# ==============================================================================
# Fix 1: Test-set sealing in Diagnosis UI & evaluate_checkpoint(--split test)
# ==============================================================================
def test_diagnosis_seals_test_split_until_frozen_with_test_artifacts(tmp_path: Path) -> None:
    cg = json.loads((REPO_ROOT / "splits" / "comp_gen.json").read_text(encoding="utf-8"))
    val_ids = cg["val_ids"][:12]
    test_ids = cg["test_ids"][:12]
    all_ids = val_ids + test_ids

    # Build lightweight in-memory corpus matching real split IDs
    wafers = np.stack([_make_circular_wafer([(25, 25)]) for _ in all_ids], axis=0)
    ys = np.zeros((len(all_ids), NUM_CLASSES), dtype=np.float32)
    for i in range(len(all_ids)):
        if i % 3 == 1:
            ys[i, 0] = 1.0
        elif i % 3 == 2:
            ys[i, 6] = 1.0
    corpus = WaferCorpus(
        wafers=wafers,
        y=ys,
        sample_ids=all_ids,
        fine_classes=[label_to_fine_class(ys[i]) for i in range(len(all_ids))],
        orders=ys.sum(axis=1).astype(np.int32),
        matrix_hashes=[hash_wafer(wafers[i]) for i in range(len(all_ids))],
        dataset_fingerprint=compute_dataset_fingerprint(wafers, ys),
        audit={},
        id_to_index={sid: i for i, sid in enumerate(all_ids)},
    )

    # Even if demo_cases.json exists with test IDs, unfrozen registry must stay strictly on val
    demo_file = tmp_path / "demo_cases.json"
    demo_file.write_text(
        json.dumps({"cases": [{"case_id": sid, "sample_id": sid, "title": sid} for sid in test_ids[:4]]}),
        encoding="utf-8",
    )

    unfrozen_reg = {"version": "2.2", "status": "unfrozen_d1", "models": {}}
    split_tag, cases = select_diagnosis_cases(unfrozen_reg, {}, corpus=corpus, demo_file=demo_file)
    assert split_tag == "val"
    assert cases
    assert all(c["sample_id"] in set(val_ids) for c in cases)
    assert all(c["sample_id"] not in set(test_ids) for c in cases)

    # Locked for test (not yet frozen) or frozen without completed test artifacts must still stay sealed
    run_dir = tmp_path / "results" / "B3" / "seed42" / "run_001"
    run_dir.mkdir(parents=True, exist_ok=True)
    avail = {"B3": {"run_dir": run_dir, "checkpoint": run_dir / "best.pth"}}

    locked_reg = {"version": "2.2", "status": "locked_for_test", "models": {"B3": {"runs": {"42": "B3/seed42/run_001"}}}}
    assert is_test_demo_unlocked(locked_reg, avail) is False
    split_tag_locked, cases_locked = select_diagnosis_cases(locked_reg, avail, corpus=corpus, demo_file=demo_file)
    assert split_tag_locked == "val"
    assert all(c["sample_id"] not in set(test_ids) for c in cases_locked)

    frozen_no_test_reg = {"version": "2.2", "status": "frozen", "models": {"B3": {"runs": {"42": "B3/seed42/run_001"}}}}
    assert is_test_demo_unlocked(frozen_no_test_reg, avail) is False

    # Once unified test evaluation completes and writes metrics_test.csv / predictions.csv under status=='frozen'
    (run_dir / "metrics_test.csv").write_text("experiment,split\nB3,test\n", encoding="utf-8")
    assert is_test_demo_unlocked(frozen_no_test_reg, avail) is True
    split_tag_frozen, cases_frozen = select_diagnosis_cases(
        frozen_no_test_reg, avail, corpus=corpus, demo_file=demo_file
    )
    assert split_tag_frozen == "test"
    assert cases_frozen
    assert all(c["sample_id"] in set(test_ids) for c in cases_frozen)


def test_evaluate_test_split_blocked_until_run_locked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj = _build_mini_project(tmp_path)
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(tmp_path))

    res = train(proj["base_cfg"], max_steps_override=1, eval_interval_override=1, run_id_override="run_lock_test", device_override="cpu")
    ckpt_path = res["checkpoint"]

    # Val evaluation works freely during development
    val_res = evaluate_checkpoint(ckpt_path, split_name="val", corpus=proj["corpus"], device="cpu")
    assert val_res["split"] == "val"

    # Unfrozen registry blocks --split test
    reg_file = tmp_path / "results" / "frozen_registry.json"
    reg_file.write_text(json.dumps({"version": "2.2", "status": "unfrozen_d1", "models": {}}), encoding="utf-8")
    with pytest.raises(TestSplitSealedError):
        evaluate_checkpoint(ckpt_path, split_name="test", corpus=proj["corpus"], device="cpu", registry_path=reg_file)

    # Locked registry pointing to a different run_id still blocks this checkpoint
    reg_file.write_text(
        json.dumps(
            {
                "version": "2.2",
                "status": "locked_for_test",
                "models": {"B1": {"demo_seed": 42, "runs": {"42": "B1/seed42/other_run"}}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(TestSplitSealedError):
        evaluate_checkpoint(ckpt_path, split_name="test", corpus=proj["corpus"], device="cpu", registry_path=reg_file)

    # Locking this exact run unlocks --split test
    reg_file.write_text(
        json.dumps(
            {
                "version": "2.2",
                "status": "locked_for_test",
                "models": {"B1": {"demo_seed": 42, "runs": {"42": "B1/seed42/run_lock_test"}}},
            }
        ),
        encoding="utf-8",
    )
    test_res = evaluate_checkpoint(
        ckpt_path, split_name="test", corpus=proj["corpus"], device="cpu", registry_path=reg_file
    )
    assert test_res["split"] == "test"
    assert (res["run_dir"] / "metrics_test.csv").exists()
    assert (res["run_dir"] / "predictions.csv").exists()


# ==============================================================================
# Fix 2: Data/split/pairs fingerprint checks in train() and evaluate_checkpoint()
# ==============================================================================
def test_train_and_eval_verify_fingerprints_and_synthetic_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _build_mini_project(tmp_path)
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(tmp_path))

    # 1. Valid B2 and B3 training succeed and persist verified fingerprints into checkpoint + metadata
    b2_cfg = {
        **proj["base_cfg"],
        "experiment_id": "B2",
        "augmentation": "union_direct",
        "synthetic_path": str(proj["syn_paths"]["b2_npz"]),
        "pairs_path": str(proj["syn_paths"]["pairs_jsonl"]),
        "synthetic_ratio": 0.25,
        "max_area": 1,
    }
    b3_cfg = {
        **proj["base_cfg"],
        "experiment_id": "B3",
        "augmentation": "union_denoised",
        "synthetic_path": str(proj["syn_paths"]["b3_npz"]),
        "pairs_path": str(proj["syn_paths"]["pairs_jsonl"]),
        "synthetic_ratio": 0.25,
        "max_area": 1,
    }
    res_b2 = train(b2_cfg, max_steps_override=1, eval_interval_override=1, run_id_override="run_b2", device_override="cpu")
    res_b3 = train(b3_cfg, max_steps_override=1, eval_interval_override=1, run_id_override="run_b3", device_override="cpu")

    ckpt_b2 = torch.load(res_b2["checkpoint"], map_location="cpu", weights_only=False)
    ckpt_b3 = torch.load(res_b3["checkpoint"], map_location="cpu", weights_only=False)
    assert ckpt_b2["dataset_fingerprint"] == proj["corpus"].dataset_fingerprint
    assert ckpt_b2["split_fingerprint"] == proj["cg_split"]["split_fingerprint"]
    assert ckpt_b2["pairs_fingerprint"] == ckpt_b3["pairs_fingerprint"]
    assert ckpt_b2["synthetic_fingerprint"] != ckpt_b3["synthetic_fingerprint"]

    # 2. Swapping B2.npz into B3 (union_denoised) config fails pre-training verification!
    swapped_b3_cfg = {**b3_cfg, "synthetic_path": str(proj["syn_paths"]["b2_npz"])}
    with pytest.raises(ValueError, match="variant|b3_fails|deleted_pixels|denoised"):
        train(swapped_b3_cfg, max_steps_override=1, eval_interval_override=1, run_id_override="run_swap", device_override="cpu")

    # 3. Reordering pair_ids in B2.npz relative to pairs.jsonl fails verification!
    bad_order_npz = tmp_path / "synthetic" / "B2_reordered.npz"
    with np.load(proj["syn_paths"]["b2_npz"], allow_pickle=False) as z:
        np.savez_compressed(
            bad_order_npz,
            wafers=z["wafers"][::-1],
            y=z["y"][::-1],
            pair_ids=z["pair_ids"][::-1],
        )
    with pytest.raises(ValueError, match="pair_id/order mismatch"):
        train(
            {**b2_cfg, "synthetic_path": str(bad_order_npz)},
            max_steps_override=1,
            eval_interval_override=1,
            run_id_override="run_reordered",
            device_override="cpu",
        )

    # 4. Modifying a label in B2.npz relative to pairs.jsonl fails verification!
    bad_label_npz = tmp_path / "synthetic" / "B2_bad_label.npz"
    with np.load(proj["syn_paths"]["b2_npz"], allow_pickle=False) as z:
        y_mod = z["y"].copy()
        y_mod[0] = 1.0 - y_mod[0]
        np.savez_compressed(bad_label_npz, wafers=z["wafers"], y=y_mod, pair_ids=z["pair_ids"])
    with pytest.raises(ValueError, match="labels"):
        train(
            {**b2_cfg, "synthetic_path": str(bad_label_npz)},
            max_steps_override=1,
            eval_interval_override=1,
            run_id_override="run_bad_lbl",
            device_override="cpu",
        )

    # 5. Replacing raw.npz with a different version (same sample_ids, different wafer pixel -> different fingerprint)
    #    must fail BOTH train() and evaluate_checkpoint()!
    alt_wafers = proj["corpus"].wafers.copy()
    alt_wafers[0, 25, 25] = 2 if alt_wafers[0, 25, 25] == 1 else 1
    alt_src = tmp_path / "alt_src.npz"
    np.savez_compressed(alt_src, wafers=alt_wafers, y=proj["corpus"].y)
    alt_raw = tmp_path / "data" / "raw_v2.npz"
    alt_corpus = import_and_save_canonical(alt_src, alt_raw)
    assert alt_corpus.dataset_fingerprint != proj["corpus"].dataset_fingerprint

    with pytest.raises(ValueError, match="Dataset version mismatch"):
        train(
            {**proj["base_cfg"], "data_path": str(alt_raw)},
            max_steps_override=1,
            eval_interval_override=1,
            run_id_override="run_v2",
            device_override="cpu",
        )

    with pytest.raises(ValueError, match="Dataset version mismatch|fingerprint"):
        evaluate_checkpoint(res_b2["checkpoint"], split_name="val", corpus=alt_corpus, device="cpu")

    # 6. Evaluating a checkpoint stripped of dataset_fingerprint / split_fingerprint must fail!
    legacy_ckpt = tmp_path / "legacy_best.pth"
    stripped = {k: v for k, v in ckpt_b2.items() if k not in ("dataset_fingerprint", "split_fingerprint")}
    torch.save(stripped, legacy_ckpt)
    with pytest.raises(ValueError, match="dataset_fingerprint"):
        evaluate_checkpoint(legacy_ckpt, split_name="val", corpus=proj["corpus"], device="cpu")


# ==============================================================================
# Fix 3: Mid-training disconnect still leaves complete metadata & val predictions
# ==============================================================================
def test_best_checkpoint_persists_metadata_and_val_predictions_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _build_mini_project(tmp_path)
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(tmp_path))

    # Simulate Colab disconnect right after step 1 saves the best checkpoint
    orig_step = torch.optim.AdamW.step
    call_count = {"n": 0}

    def _crash_on_second_step(self, *args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise KeyboardInterrupt("Simulated Colab disconnect at step 2")
        return orig_step(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", _crash_on_second_step)

    with pytest.raises(KeyboardInterrupt):
        train(
            proj["base_cfg"],
            max_steps_override=3,
            eval_interval_override=1,
            run_id_override="run_interrupted",
            device_override="cpu",
        )

    run_dir = tmp_path / "results" / "B1" / "seed42" / "run_interrupted"
    assert (run_dir / "best.pth").exists()
    assert (run_dir / "thresholds.json").exists()
    assert (run_dir / "train_log.csv").exists()
    assert (run_dir / "metadata.json").exists()
    assert (run_dir / "predictions_val.csv").exists()
    assert (run_dir / "metrics_val.csv").exists()
    assert (run_dir / "per_class_val.csv").exists()

    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "running"
    assert meta["best_step"] == 1
    assert meta["dataset_fingerprint"] == proj["corpus"].dataset_fingerprint
    assert meta["split_fingerprint"] == proj["cg_split"]["split_fingerprint"]
    assert meta["best_val_valid_ap_classes"] >= 1

    pred_df = pd.read_csv(run_dir / "predictions_val.csv")
    assert pred_df["sample_id"].tolist() == proj["cg_split"]["val_ids"]
    assert "logits" in pred_df.columns and "pred_raw" in pred_df.columns


# ==============================================================================
# Fix 4: Degenerate validation split blocks training & logs valid_ap_classes
# ==============================================================================
def test_degenerate_val_split_blocks_training_and_normal_run_logs_valid_classes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _build_mini_project(tmp_path)
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(tmp_path))

    # Craft a split whose val_ids are strictly all-zero Normal wafers (0 valid AP classes)
    corpus = proj["corpus"]
    normal_ids = [sid for sid, order in zip(corpus.sample_ids, corpus.orders) if int(order) == 0]
    non_normal_ids = [sid for sid, order in zip(corpus.sample_ids, corpus.orders) if int(order) > 0]
    degen_split = {
        "split_name": "standard",
        "version": "2.2",
        "dataset_fingerprint": corpus.dataset_fingerprint,
        "seed": 42,
        "train_ids": non_normal_ids[:-4],
        "val_ids": normal_ids,
        "test_ids": non_normal_ids[-4:],
    }
    degen_split["split_fingerprint"] = compute_split_fingerprint(degen_split)
    degen_path = tmp_path / "splits" / "degen_standard.json"
    degen_path.write_text(json.dumps(degen_split), encoding="utf-8")

    degen_cfg = {**proj["base_cfg"], "experiment_id": "A1", "split_path": str(degen_path)}
    with pytest.raises(ValueError, match="Split block"):
        train(degen_cfg, max_steps_override=1, eval_interval_override=1, run_id_override="run_degen", device_override="cpu")
    assert not (tmp_path / "results" / "A1" / "seed42" / "run_degen" / "best.pth").exists()

    # Normal run records val_valid_ap_classes in train_log.csv and metadata.json
    ok_res = train(
        proj["base_cfg"],
        max_steps_override=1,
        eval_interval_override=1,
        run_id_override="run_valid_cls",
        device_override="cpu",
    )
    with (ok_res["run_dir"] / "train_log.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows and "val_valid_ap_classes" in rows[0]
    assert int(rows[0]["val_valid_ap_classes"]) >= 1
    assert ok_res["metadata"]["best_val_valid_ap_classes"] == int(rows[0]["val_valid_ap_classes"])


# ==============================================================================
# Fix 5: PermissionError fallback on default Drive vs clear error on explicit env
# ==============================================================================
def test_paths_permission_error_fallback_vs_explicit_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocked_default = tmp_path / "blocked_default_drive"
    blocked_explicit = tmp_path / "blocked_explicit_drive"

    orig_exists = Path.exists

    def _fake_exists(self: Path) -> bool:
        s = str(self)
        if "blocked_default_drive" in s or "blocked_explicit_drive" in s:
            raise PermissionError(f"Simulated sandbox denial for {s}")
        return orig_exists(self)

    monkeypatch.setattr(Path, "exists", _fake_exists)
    monkeypatch.setattr(paths_mod, "DEFAULT_CANDIDATE_DRIVES", (blocked_default,))
    monkeypatch.delenv("WAFER_DRIVE_DIR", raising=False)
    monkeypatch.delenv("WAFER_CACHE_DIR", raising=False)

    # Default candidate raising PermissionError cleanly falls back to REPO_ROOT
    assert paths_mod.get_drive_root(create=False) == REPO_ROOT
    resolved = paths_mod.resolve_data_path("splits/standard.json")
    assert resolved == REPO_ROOT / "splits" / "standard.json"

    # Explicitly configured WAFER_DRIVE_DIR raising PermissionError reports path & cause
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(blocked_explicit))
    with pytest.raises(PermissionError) as exc_info:
        paths_mod.get_drive_root(create=False)
    msg = str(exc_info.value)
    assert "blocked_explicit_drive" in msg
    assert "Simulated sandbox denial" in msg


# ==============================================================================
# Fix 6: Mixup derives valid masks from current batch One-Hot Ch0 (not pre-shuffle)
# ==============================================================================
def test_mixup_rejects_mismatched_valid_masks_from_batch_ch0() -> None:
    w_large = _make_circular_wafer([(25, 25), (25, 26)], radius=24.0)
    w_small = _make_circular_wafer([(25, 25), (26, 26)], radius=18.0)
    assert not np.array_equal(w_large != 0, w_small != 0)

    x_diff = torch.from_numpy(np.stack([encode(w_large), encode(w_small)], axis=0))
    y_compat = torch.tensor(
        [
            [1, 0, 0, 0, 0, 0, 0, 0],  # C
            [0, 0, 0, 0, 0, 0, 1, 0],  # S (legal 2-mix with C if masks matched)
        ],
        dtype=torch.float32,
    )

    # Across many seeds (including swaps perm=[1,0]), mismatched masks must NEVER be mixed
    for seed in range(20):
        x_out, y_out = _mixup_batch(x_diff, y_compat, np.random.default_rng(seed))
        assert torch.equal(x_out, x_diff)
        assert torch.equal(y_out, y_compat)

    # When valid masks ARE identical and labels compatible, Mixup mixes while preserving Ch0
    w_same_b = _make_circular_wafer([(20, 20), (21, 21)], radius=24.0)
    x_same = torch.from_numpy(np.stack([encode(w_large), encode(w_same_b)], axis=0))
    mixed_seen = False
    for seed in range(20):
        x_out, y_out = _mixup_batch(x_same, y_compat, np.random.default_rng(seed))
        if not torch.equal(y_out, y_compat):
            mixed_seen = True
            assert torch.allclose(x_out[:, 0], x_same[:, 0])
            assert torch.allclose(x_out.sum(dim=1), torch.ones((2, 52, 52)))
            break
    assert mixed_seen is True


# ==============================================================================
# Re-audit Fix 1: Experiment group <-> split_name binding (B1 rejects standard)
# ==============================================================================
def test_experiment_group_split_binding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj = _build_mini_project(tmp_path)
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(tmp_path))

    # Same B1 config pointing to standard.json MUST fail before training (no run_dir created)
    b1_wrong = {**proj["base_cfg"], "experiment_id": "B1", "split_path": str(proj["splits_dir"] / "standard.json")}
    with pytest.raises(ValueError, match="bound to split_name='comp_gen'"):
        train(b1_wrong, max_steps_override=1, eval_interval_override=1, run_id_override="run_b1_bad", device_override="cpu")
    assert not (tmp_path / "results" / "B1" / "seed42" / "run_b1_bad").exists()

    # Same B1 config pointing to comp_gen.json runs cleanly
    b1_ok = {**b1_wrong, "split_path": str(proj["splits_dir"] / "comp_gen.json")}
    res_b1 = train(b1_ok, max_steps_override=1, eval_interval_override=1, run_id_override="run_b1_ok", device_override="cpu")
    assert res_b1["metadata"]["status"] == "completed"

    # Symmetrically, A1 pointing to comp_gen.json fails before training; standard.json runs cleanly
    a1_wrong = {**proj["base_cfg"], "experiment_id": "A1", "loss": "bce", "split_path": str(proj["splits_dir"] / "comp_gen.json")}
    with pytest.raises(ValueError, match="bound to split_name='standard'"):
        train(a1_wrong, max_steps_override=1, eval_interval_override=1, run_id_override="run_a1_bad", device_override="cpu")
    assert not (tmp_path / "results" / "A1" / "seed42" / "run_a1_bad").exists()

    a1_ok = {**a1_wrong, "split_path": str(proj["splits_dir"] / "standard.json")}
    res_a1 = train(a1_ok, max_steps_override=1, eval_interval_override=1, run_id_override="run_a1_ok", device_override="cpu")
    assert res_a1["metadata"]["status"] == "completed"


# ==============================================================================
# Re-audit Fix 2: Swapped/corrupted sample_ids in raw.npz rejected without changing fingerprint
# ==============================================================================
def test_swapped_train_test_sample_ids_rejected(tmp_path: Path) -> None:
    proj = _build_mini_project(tmp_path)
    raw_npz = proj["raw_npz"]
    cg_split = proj["cg_split"]

    tr_sid = cg_split["train_ids"][0]
    te_sid = cg_split["test_ids"][0]
    tr_idx = proj["corpus"].id_to_index[tr_sid]
    te_idx = proj["corpus"].id_to_index[te_sid]
    assert tr_idx != te_idx

    swapped_npz = tmp_path / "data" / "raw_swapped_ids.npz"
    with np.load(raw_npz, allow_pickle=False) as z:
        sids = z["sample_ids"].copy()
        sids[tr_idx], sids[te_idx] = sids[te_idx], sids[tr_idx]
        np.savez_compressed(
            swapped_npz,
            wafers=z["wafers"],
            y=z["y"],
            sample_ids=sids,
            fine_classes=z["fine_classes"],
            matrix_hashes=z["matrix_hashes"],
            dataset_fingerprint=z["dataset_fingerprint"],
            audit_json=z["audit_json"],
        )

    # load_data must immediately reject swapped sample_ids even though wafers/y/fingerprint are unchanged
    with pytest.raises(ValueError, match="Non-canonical or swapped sample_id"):
        load_data(swapped_npz)

    # Duplicate sample_ids also rejected
    dup_npz = tmp_path / "data" / "raw_dup_ids.npz"
    with np.load(raw_npz, allow_pickle=False) as z:
        sids_dup = z["sample_ids"].copy()
        sids_dup[te_idx] = sids_dup[tr_idx]
        np.savez_compressed(
            dup_npz,
            wafers=z["wafers"],
            y=z["y"],
            sample_ids=sids_dup,
            fine_classes=z["fine_classes"],
            matrix_hashes=z["matrix_hashes"],
            dataset_fingerprint=z["dataset_fingerprint"],
            audit_json=z["audit_json"],
        )
    with pytest.raises(ValueError, match="Duplicate entries"):
        load_data(dup_npz)

    # Even an in-memory mutated WaferCorpus is rejected by verify_split_integrity
    mut_sids = list(proj["corpus"].sample_ids)
    mut_sids[tr_idx], mut_sids[te_idx] = mut_sids[te_idx], mut_sids[tr_idx]
    mut_corpus = WaferCorpus(
        wafers=proj["corpus"].wafers,
        y=proj["corpus"].y,
        sample_ids=mut_sids,
        fine_classes=proj["corpus"].fine_classes,
        orders=proj["corpus"].orders,
        matrix_hashes=proj["corpus"].matrix_hashes,
        dataset_fingerprint=proj["corpus"].dataset_fingerprint,
        audit=proj["corpus"].audit,
        id_to_index={s: i for i, s in enumerate(mut_sids)},
    )
    with pytest.raises(ValueError, match="Non-canonical or swapped sample_id"):
        verify_split_integrity(mut_corpus, cg_split)


# ==============================================================================
# Re-audit Fix 3: Shared checkpoint-authoritative thresholds across evaluate & predict
# ==============================================================================
def test_unified_checkpoint_thresholds_and_sidecar_mismatch_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _build_mini_project(tmp_path)
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(tmp_path))

    res = train(
        proj["base_cfg"],
        max_steps_override=1,
        eval_interval_override=1,
        run_id_override="run_thr_sync",
        device_override="cpu",
    )
    run_dir = res["run_dir"]
    ckpt_path = res["checkpoint"]
    thr_json_path = run_dir / "thresholds.json"
    orig_thr_text = thr_json_path.read_text(encoding="utf-8")
    sample_wafer = proj["corpus"].wafers[0]

    # 1. Tamper ONLY thresholds.json to 0.98765 while preserving checkpoint & fingerprints
    tampered = json.loads(orig_thr_text)
    tampered["thresholds"] = [0.98765] * NUM_CLASSES
    thr_json_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")

    with pytest.raises(ValueError) as eval_exc:
        evaluate_checkpoint(ckpt_path, split_name="val", corpus=proj["corpus"], device="cpu", save_outputs=False)
    assert "run_thr_sync" in str(eval_exc.value)
    assert "0.987650" in str(eval_exc.value)

    with pytest.raises(ValueError) as pred_exc:
        predict(sample_wafer, ckpt_path, decode_mode="val_threshold", device="cpu")
    assert "run_thr_sync" in str(pred_exc.value)
    assert "0.987650" in str(pred_exc.value)

    # 2. Removing sidecar thresholds.json still uses checkpoint's frozen thresholds identically in both
    thr_json_path.unlink()
    ckpt_payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ev_no_json = evaluate_checkpoint(ckpt_path, split_name="val", corpus=proj["corpus"], device="cpu", save_outputs=False)
    pr_no_json = predict(sample_wafer, ckpt_path, decode_mode="val_threshold", device="cpu")
    np.testing.assert_allclose(ev_no_json["thresholds"], ckpt_payload["thresholds"], atol=1e-6)
    np.testing.assert_allclose(pr_no_json["thresholds"], ckpt_payload["thresholds"], atol=1e-6)

    # 3. Checkpoint lacking frozen thresholds must fail without refitting even on locked --split test
    thr_json_path.write_text(orig_thr_text, encoding="utf-8")
    no_thr_dir = tmp_path / "results" / "B1" / "seed42" / "run_no_thr"
    no_thr_dir.mkdir(parents=True, exist_ok=True)
    no_thr_ckpt = no_thr_dir / "best.pth"
    stripped_payload = {k: v for k, v in ckpt_payload.items() if k != "thresholds"}
    stripped_payload["run_id"] = "run_no_thr"
    torch.save(stripped_payload, no_thr_ckpt)

    reg_file = tmp_path / "results" / "frozen_registry.json"
    reg_file.write_text(
        json.dumps(
            {
                "version": "2.2",
                "status": "locked_for_test",
                "models": {"B1": {"demo_seed": 42, "runs": {"42": "B1/seed42/run_no_thr"}}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="lacks frozen validation thresholds"):
        evaluate_checkpoint(
            no_thr_ckpt, split_name="test", corpus=proj["corpus"], device="cpu", save_outputs=False, registry_path=reg_file
        )
    with pytest.raises(ValueError, match="lacks frozen validation thresholds"):
        predict(sample_wafer, no_thr_ckpt, decode_mode="val_threshold", device="cpu")


# ==============================================================================
# Re-audit Fix 4: Mid-save interruption atomicity (before & after latest_best.json commit)
# ==============================================================================
def test_mid_save_interruption_before_and_after_index_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _build_mini_project(tmp_path)
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(tmp_path))
    sample_wafer = proj["corpus"].wafers[0]

    # Force monotonically increasing Macro-AP on steps 1 and 2 so both steps trigger _save_best_checkpoint
    orig_macro_ap = train_mod.compute_macro_ap
    ap_calls = {"n": 0}

    def _increasing_ap(y_true, logits, require_valid=True):
        _, vc = orig_macro_ap(y_true, logits, require_valid=require_valid)
        ap_calls["n"] += 1
        return 0.50 + 0.10 * ap_calls["n"], vc

    # --- Case A: Disconnect mid-save at step 2 BEFORE latest_best.json commits ---
    orig_eval_logits = train_mod.evaluate_from_logits
    eval_calls = {"n": 0}

    def _crash_step2_before_commit(*args, **kwargs):
        eval_calls["n"] += 1
        if eval_calls["n"] == 2:
            raise KeyboardInterrupt("Simulated disconnect while staging step 2 snapshot")
        return orig_eval_logits(*args, **kwargs)

    monkeypatch.setattr(train_mod, "compute_macro_ap", _increasing_ap)
    monkeypatch.setattr(train_mod, "evaluate_from_logits", _crash_step2_before_commit)

    with pytest.raises(KeyboardInterrupt):
        train(
            proj["base_cfg"],
            max_steps_override=2,
            eval_interval_override=1,
            run_id_override="run_crash_before_commit",
            device_override="cpu",
        )

    run_dir_a = tmp_path / "results" / "B1" / "seed42" / "run_crash_before_commit"
    idx_a = json.loads((run_dir_a / "latest_best.json").read_text(encoding="utf-8"))
    assert idx_a["best_step"] == 1
    assert idx_a["snapshot_rel"] == "snapshots/step_000001"
    ckpt_a = torch.load(run_dir_a / "best.pth", map_location="cpu", weights_only=False)
    meta_a = json.loads((run_dir_a / "metadata.json").read_text(encoding="utf-8"))
    assert ckpt_a["best_step"] == 1 and meta_a["best_step"] == 1
    # Top-level artifacts remain 100% consistent step 1
    evaluate_checkpoint(run_dir_a / "best.pth", split_name="val", corpus=proj["corpus"], device="cpu", save_outputs=False)
    predict(sample_wafer, run_dir_a / "best.pth", decode_mode="val_threshold", device="cpu")

    # --- Case B: Disconnect mid-promotion at step 2 AFTER latest_best.json commits ---
    monkeypatch.setattr(train_mod, "evaluate_from_logits", orig_eval_logits)
    ap_calls["n"] = 0
    promote_calls = {"n": 0}

    def _crash_halfway_promoting_step2(rdir: Path, sdir: Path, files):
        promote_calls["n"] += 1
        if promote_calls["n"] == 2:
            # Promote ONLY best.pth (step 2), leaving thresholds.json & metadata.json at step 1!
            paths_mod.atomic_copy(sdir / "best.pth", rdir / "best.pth")
            raise KeyboardInterrupt("Simulated disconnect halfway through top-level promotion")
        train_mod.atomic_copy(sdir / "best.pth", rdir / "best.pth")
        for fn in files:
            if fn != "best.pth":
                paths_mod.atomic_copy(sdir / fn, rdir / fn)

    monkeypatch.setattr(train_mod, "_promote_snapshot_to_run_dir", _crash_halfway_promoting_step2)

    with pytest.raises(KeyboardInterrupt):
        train(
            proj["base_cfg"],
            max_steps_override=2,
            eval_interval_override=1,
            run_id_override="run_crash_during_promote",
            device_override="cpu",
        )

    run_dir_b = tmp_path / "results" / "B1" / "seed42" / "run_crash_during_promote"
    # Before recovery, mixed-step top-level best.pth (step 2) vs thresholds.json (step 1) is caught!
    with pytest.raises(ValueError, match="best_step mismatch|Threshold mismatch"):
        evaluate_checkpoint(run_dir_b / "best.pth", split_name="val", corpus=proj["corpus"], device="cpu", save_outputs=False)
    with pytest.raises(ValueError, match="best_step mismatch|Threshold mismatch"):
        predict(sample_wafer, run_dir_b / "best.pth", decode_mode="val_threshold", device="cpu")

    # Restore real promoter and recover atomically from latest_best.json -> step 2!
    monkeypatch.undo()
    recovered = recover_best_snapshot(run_dir_b)
    assert recovered["best_step"] == 2
    assert recovered["snapshot_rel"] == "snapshots/step_000002"
    ckpt_b = torch.load(run_dir_b / "best.pth", map_location="cpu", weights_only=False)
    thr_b = json.loads((run_dir_b / "thresholds.json").read_text(encoding="utf-8"))
    meta_b = json.loads((run_dir_b / "metadata.json").read_text(encoding="utf-8"))
    assert ckpt_b["best_step"] == thr_b["best_step"] == meta_b["best_step"] == 2
    evaluate_checkpoint(run_dir_b / "best.pth", split_name="val", corpus=proj["corpus"], device="cpu", save_outputs=False)
    predict(sample_wafer, run_dir_b / "best.pth", decode_mode="val_threshold", device="cpu")

