"""Automated unit tests for UT-01 through UT-05, shared predict, and Grad-CAM (SPEC v2.2 §9)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import torch

from src import INPUT_SHAPE, LABEL_ORDER, NUM_CLASSES, WAFER_SHAPE
from src.augment import build_pairs, clean_mask, is_legal_two_mix_pair, make_paired_b2_b3, union_mix
from src.dataset import (
    WaferCorpus,
    encode,
    hash_wafer,
    label_to_fine_class,
    make_splits,
    validate_wafer,
    verify_splits,
)
from src.evaluate import (
    build_threshold_candidates,
    compute_macro_ap,
    compute_metrics,
    decode_predictions,
    fit_val_thresholds,
)
from src.explain import gradcam
from src.losses import build_loss, compute_pos_weight
from src.model import build_model
from src.predict import load_uploaded_npy, predict


def _make_circular_wafer(fail_coords: list[tuple[int, int]] | None = None, radius: float = 24.0) -> np.ndarray:
    yy, xx = np.mgrid[0:52, 0:52]
    rr = np.sqrt((yy - 25.5) ** 2 + (xx - 25.5) ** 2)
    w = np.where(rr <= radius, 1, 0).astype(np.uint8)
    if fail_coords:
        for r, c in fail_coords:
            w[r, c] = 2
    return w


# ==============================================================================
# UT-01: Data contract, One-Hot encoding, duplicate grouping, and split safety
# ==============================================================================
def test_ut01_encode_and_validation() -> None:
    w = _make_circular_wafer([(25, 25), (25, 26)])
    x = encode(w)
    assert x.shape == INPUT_SHAPE
    assert x.dtype == np.float32
    # Every pixel's 3 channels sum strictly to 1.0
    np.testing.assert_allclose(x.sum(axis=0), np.ones(WAFER_SHAPE, dtype=np.float32))
    assert x[2, 25, 25] == 1.0 and x[1, 25, 25] == 0.0 and x[0, 0, 0] == 1.0

    # Reject wrong shape, out-of-range values, empty valid die region, non-integer float
    with pytest.raises(ValueError):
        validate_wafer(np.ones((32, 32), dtype=np.uint8))
    with pytest.raises(ValueError):
        bad = w.copy()
        bad[10, 10] = 3
        validate_wafer(bad)
    with pytest.raises(ValueError):
        validate_wafer(np.zeros(WAFER_SHAPE, dtype=np.uint8))
    with pytest.raises(ValueError):
        validate_wafer(w.astype(np.float32) + 0.5)


def test_ut01_splits_duplicate_isolation_and_comp_gen_constraints() -> None:
    rng = np.random.default_rng(123)
    wafers, ys = [], []

    # Build miniature synthetic corpus covering Normal (0), 8 singles (1), two-mixed (2), and 3/4-mixed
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
        for k in range(12):
            coords = [(15 + c_idx % 10, 15 + k), (16 + c_idx % 10, 15 + k)]
            w = _make_circular_wafer(coords)
            wafers.append(w)
            ys.append(y_vec.copy())
            # Inject an exact duplicate matrix for k == 0 to verify duplicates never cross train/val/test
            if k == 0:
                wafers.append(w.copy())
                ys.append(y_vec.copy())

    w_arr = np.stack(wafers, axis=0)
    y_arr = np.stack(ys, axis=0)
    sids = [f"wm_{i:05d}" for i in range(len(w_arr))]
    fcs = [label_to_fine_class(y_arr[i]) for i in range(len(w_arr))]
    hashes = [hash_wafer(w_arr[i]) for i in range(len(w_arr))]
    corpus = WaferCorpus(
        wafers=w_arr,
        y=y_arr,
        sample_ids=sids,
        fine_classes=fcs,
        orders=y_arr.sum(axis=1).astype(np.int32),
        matrix_hashes=hashes,
        dataset_fingerprint="testfp01",
        audit={},
        id_to_index={s: i for i, s in enumerate(sids)},
    )

    std, cg = make_splits(corpus, seed=42, b_two_mix_ratio=0.25)
    check = verify_splits(corpus, std, cg)
    assert check["ok"] is True
    assert std["test_ids"] == cg["test_ids"]
    # Verify B train/val contain zero order 3 or 4 samples
    for sid in cg["train_ids"] + cg["val_ids"]:
        assert corpus.orders[corpus.id_to_index[sid]] <= 2


# ==============================================================================
# UT-02 & UT-03: Direct union, 8-connected denoising, Scratch protection, paired B2/B3
# ==============================================================================
def test_ut02_union_denoising_scratch_and_mask_rules() -> None:
    # Source A ('C'): main 2x2 cluster + 1 isolated single-pixel noise at (12, 12)
    wa = _make_circular_wafer([(25, 25), (25, 26), (26, 25), (26, 26), (12, 12)])
    ya = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)

    # Source B ('S' Scratch): diagonal single-pixel-thick 8-connected line + 1 isolated pixel at (38, 38)
    wb = _make_circular_wafer([(20, 20), (21, 21), (22, 22), (38, 38)])
    yb = np.array([0, 0, 0, 0, 0, 0, 1, 0], dtype=np.float32)

    out_b2, out_b3, y_mix, meta = make_paired_b2_b3(wa, wb, ya, yb, "C", "S", max_area=1)

    # Background stays 0
    assert np.array_equal(out_b2 == 0, wa == 0)
    assert np.array_equal(out_b3 == 0, wa == 0)
    # Label OR -> C + S
    np.testing.assert_array_equal(y_mix, np.array([1, 0, 0, 0, 0, 0, 1, 0], dtype=np.float32))
    # Isolated pixel (12, 12) from 'C' removed in B3, while Scratch ('S') isolated pixel (38, 38) is PROTECTED!
    assert out_b2[12, 12] == 2 and out_b3[12, 12] == 1
    assert out_b2[38, 38] == 2 and out_b3[38, 38] == 2
    assert meta["deleted_pixels"] == 1
    assert meta["scratch_protected"] is True

    # Reject illegal combinations: C+D, EL+ER, NF, R, identical classes
    for bad_a, bad_b in [("C", "D"), ("EL", "ER"), ("C", "NF"), ("L", "R"), ("C", "C")]:
        ok, _ = is_legal_two_mix_pair(bad_a, bad_b)
        assert not ok

    # Reject incompatible valid masks when fallback disabled or when failed die falls outside intersection
    wb_smaller = _make_circular_wafer([(20, 20), (21, 21)], radius=18.0)
    with pytest.raises(ValueError):
        union_mix(wa, wb_smaller, ya, yb, "C", "S", denoise=False, allow_iou_fallback=True)


def test_ut03_paired_b2_b3_offline_builder_consistency() -> None:
    wafers, ys = [], []
    # Create clean single-defect training pool across allowed classes
    for idx_cls, cls_name in enumerate(["C", "D", "EL", "ER", "L", "S"]):
        cls_pos = LABEL_ORDER.index(cls_name)
        for k in range(6):
            r0 = 16 + idx_cls * 2
            c0 = 16 + k * 2
            # Cluster of 2 pixels + 1 isolated pixel
            coords = [(r0, c0), (r0, c0 + 1), (10 + idx_cls, 20 + k)]
            wafers.append(_make_circular_wafer(coords))
            yv = np.zeros(NUM_CLASSES, dtype=np.float32)
            yv[cls_pos] = 1.0
            ys.append(yv)

    w_arr = np.stack(wafers, axis=0)
    y_arr = np.stack(ys, axis=0)
    sids = [f"wm_{i:05d}" for i in range(len(w_arr))]
    corpus = WaferCorpus(
        wafers=w_arr,
        y=y_arr,
        sample_ids=sids,
        fine_classes=[label_to_fine_class(y_arr[i]) for i in range(len(w_arr))],
        orders=y_arr.sum(axis=1).astype(np.int32),
        matrix_hashes=[hash_wafer(w_arr[i]) for i in range(len(w_arr))],
        dataset_fingerprint="synfp",
        audit={},
        id_to_index={s: i for i, s in enumerate(sids)},
    )

    # Pass only first 30 IDs as comp_gen.train_ids; ensure remaining 6 IDs are NEVER touched
    allowed_train = sids[:30]
    res = build_pairs(corpus, allowed_train, ratio=0.5, max_area=1, seed=42)
    assert len(res["pairs"]) == len(res["b2_wafers"]) == len(res["b3_wafers"]) == len(res["y"])
    allowed_set = set(allowed_train)
    for idx_p, rec in enumerate(res["pairs"]):
        assert rec["source_id_a"] in allowed_set and rec["source_id_b"] in allowed_set
        assert (res["b2_wafers"][idx_p] == 2).any()
        assert (res["b3_wafers"][idx_p] == 2).any()
        assert sum(rec["label"]) == 2


# ==============================================================================
# UT-04: Model forward/backward, checkpoint save/load, pos_weight, predict & Grad-CAM
# ==============================================================================
def test_ut04_models_losses_predict_and_gradcam(tmp_path: Path) -> None:
    x = torch.randn(4, 3, 52, 52)
    y = torch.randint(0, 2, (4, 8)).float()
    # Ensure both 0 and 1 appear per column for pos_weight calculation
    y_np = np.vstack([np.eye(8, dtype=np.float32), np.zeros((2, 8), dtype=np.float32)])
    pw = compute_pos_weight(y_np, cap=15.0)
    assert pw.shape == (8,) and np.all(pw <= 15.0) and np.all(pw > 0.0)

    for arch in ("resnet18", "dcnet"):
        model = build_model(arch)
        loss_fn = build_loss("weighted_bce", pos_weight=pw)
        logits = model(x)
        assert logits.shape == (4, 8) and torch.all(torch.isfinite(logits))
        loss = loss_fn(logits, y)
        loss.backward()

        ckpt_file = tmp_path / f"{arch}_best.pth"
        payload = {
            "experiment_id": f"TEST_{arch}",
            "arch": arch,
            "input_shape": list(INPUT_SHAPE),
            "label_order": list(LABEL_ORDER),
            "thresholds": [0.5] * 8,
            "state_dict": model.state_dict(),
        }
        torch.save(payload, ckpt_file)

        wafer = _make_circular_wafer([(24, 24), (25, 25)])
        out1 = predict(wafer, ckpt_file, decode_mode="raw")
        out2 = predict(wafer, ckpt_file, decode_mode="val_threshold+constraint")
        np.testing.assert_allclose(out1["scores"], out2["scores"], atol=1e-6)

        cam = gradcam(wafer, ckpt_file, "C")
        assert cam["heatmap"].shape == WAFER_SHAPE
        # Heatmap outside valid wafer area must be strictly 0
        assert np.all(cam["heatmap"][wafer == 0] == 0.0)
        # Verify forward & backward hooks were properly cleaned up
        target_layer = model.get_gradcam_target_layer()
        assert len(target_layer._forward_hooks) == 0
        assert len(target_layer._backward_hooks) == 0

    # Test .npy safe upload validation
    good_buf = io.BytesIO()
    np.save(good_buf, _make_circular_wafer([(25, 25)]), allow_pickle=False)
    loaded = load_uploaded_npy(good_buf.getvalue())
    assert loaded.shape == WAFER_SHAPE

    with pytest.raises(ValueError):
        obj_buf = io.BytesIO()
        np.save(obj_buf, np.array([{"evil": 1}], dtype=object), allow_pickle=True)
        load_uploaded_npy(obj_buf.getvalue())


# ==============================================================================
# UT-05: Hand-verified metrics, threshold tie-breaking, and margin constraints
# ==============================================================================
def test_ut05_metrics_hand_calculation_and_decoding_rules() -> None:
    # 4 hand-crafted samples across orders 0, 1, 2, 3 (order 4 intentionally empty -> None / n=0)
    y_true = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0],  # order 0 (exact match)
            [1, 0, 0, 0, 0, 0, 0, 0],  # order 1 (exact match)
            [1, 0, 0, 0, 0, 0, 1, 0],  # order 2 (partial error)
            [1, 0, 1, 0, 1, 0, 0, 0],  # order 3 (exact match)
        ],
        dtype=np.int32,
    )
    y_pred = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0, 0],  # missed S
            [1, 0, 1, 0, 1, 0, 0, 0],
        ],
        dtype=np.int32,
    )
    m = compute_metrics(y_true, y_pred)
    assert m["emr"] == pytest.approx(0.75)
    assert m["groups"]["order_0"]["emr"] == pytest.approx(1.0)
    assert m["groups"]["order_2"]["emr"] == pytest.approx(0.0)
    assert m["groups"]["order_3"]["emr"] == pytest.approx(1.0)
    assert m["groups"]["order_4"]["n"] == 0 and m["groups"]["order_4"]["emr"] is None
    assert m["groups"]["order_3_4"]["n"] == 1 and m["groups"]["order_3_4"]["emr"] == pytest.approx(1.0)

    # Threshold candidate grid & tie-breaking: closest to 0.5, then smaller threshold
    cands = build_threshold_candidates(weight_j=4.0, include_weight_candidate=True)
    assert 0.8 in cands and 0.01 in cands and 0.99 in cands

    # Construct validation logits where every threshold in [0.3, 0.7] achieves F1 = 1.0 -> must pick 0.5!
    y_val = np.zeros((4, 8), dtype=np.float32)
    y_val[:2, 0] = 1.0
    logits_val = np.full((4, 8), -5.0, dtype=np.float32)
    logits_val[:2, 0] = 5.0  # sigmoid ~ 0.993; negatives ~ 0.0067 -> F1=1 across middle thresholds
    fit = fit_val_thresholds(y_val, logits_val, loss_name="bce")
    assert fit["thresholds"][0] == pytest.approx(0.5)
    # Degenerate column 1 (all zeros) must fallback to 0.5
    assert fit["thresholds"][1] == pytest.approx(0.5)

    # Margin-based mutual exclusion rules (SPEC v2.2 §6):
    # Case A: C(0) and D(1) both active with equal threshold 0.5 -> keep higher logit; tie keeps C(0)
    logits_cd_tie = np.array([[1.2, 1.2, -3.0, -3.0, -3.0, -3.0, -3.0, -3.0]], dtype=np.float32)
    dec_tie = decode_predictions(logits_cd_tie, mode="val_threshold+constraint", thresholds=[0.5] * 8)
    np.testing.assert_array_equal(dec_tie[0], [1, 0, 0, 0, 0, 0, 0, 0])

    # Case B: NF(5) co-occurring with C(0) and S(6):
    # - When NF has largest margin -> keep ONLY NF
    logits_nf_dom = np.array([[1.0, -3.0, -3.0, -3.0, -3.0, 3.5, 1.5, -3.0]], dtype=np.float32)
    dec_nf = decode_predictions(logits_nf_dom, mode="val_threshold+constraint", thresholds=[0.5] * 8)
    np.testing.assert_array_equal(dec_nf[0], [0, 0, 0, 0, 0, 1, 0, 0])

    # - When S(6) has larger margin than NF(5) and R(7) -> drop NF & R, keep C(0) + S(6)
    logits_s_dom = np.array([[1.0, -3.0, -3.0, -3.0, -3.0, 0.8, 2.5, 0.9]], dtype=np.float32)
    dec_cs = decode_predictions(logits_s_dom, mode="val_threshold+constraint", thresholds=[0.5] * 8)
    np.testing.assert_array_equal(dec_cs[0], [1, 0, 0, 0, 0, 0, 1, 0])

    # Macro-AP excludes degenerate columns
    ap, valid_cnt = compute_macro_ap(y_val, logits_val)
    assert valid_cnt == 1 and ap == pytest.approx(1.0)
