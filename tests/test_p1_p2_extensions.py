"""Unit & smoke tests for P1/P2 extension experiments (A3, A4, A5, B4, B5), offline B4/B5 manifests, and CutMix."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.augment import (
    build_proxy_ls_split_and_manifest,
    build_real_resample_manifest,
    build_soft_mix_manifest,
    reconstruct_proxy_ls_wafer,
    reconstruct_soft_mix_sample,
    save_proxy_ls_artifacts,
    save_real_resample_artifacts,
    save_soft_mix_artifacts,
    verify_proxy_ls_manifest,
    verify_real_resample_manifest,
    verify_soft_mix_manifest,
)
from src.dataset import encode, expected_split_name_for_experiment
from src.evaluate import evaluate_checkpoint
from src.paths import REPO_ROOT
from src.predict import predict
from src.train import _cutmix_batch, train
from tests.test_review_fixes import _build_mini_project, _make_circular_wafer


def test_cutmix_valid_mask_constraints_and_area_ratio_labels() -> None:
    w_large = _make_circular_wafer([(25, 25), (25, 26)], radius=24.0)
    w_small = _make_circular_wafer([(25, 25), (26, 26)], radius=18.0)
    x_diff = torch.from_numpy(np.stack([encode(w_large), encode(w_small)], axis=0))
    y_legal = torch.tensor(
        [
            [1, 0, 0, 0, 0, 0, 0, 0],  # C
            [0, 0, 0, 0, 0, 0, 1, 0],  # S
        ],
        dtype=torch.float32,
    )

    # Mismatched valid masks must NEVER be mixed
    for seed in range(20):
        x_out, y_out = _cutmix_batch(x_diff, y_legal, np.random.default_rng(seed), alpha=1.0)
        assert torch.equal(x_out, x_diff)
        assert torch.equal(y_out, y_legal)

    # Illegal pairs with identical masks (C+D, EL+ER, NF+C, R+C, 3-order union) must NEVER be mixed
    w_same_b = _make_circular_wafer([(20, 20), (21, 21), (22, 22)], radius=24.0)
    x_same = torch.from_numpy(np.stack([encode(w_large), encode(w_same_b)], axis=0))
    illegal_y_pairs = [
        torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.float32),  # C+D
        torch.tensor([[0, 0, 1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0, 0]], dtype=torch.float32),  # EL+ER
        torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1, 0, 0]], dtype=torch.float32),  # C+NF
        torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1]], dtype=torch.float32),  # C+R
        torch.tensor([[1, 0, 1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0, 0]], dtype=torch.float32),  # order 3 union
    ]
    for y_bad in illegal_y_pairs:
        for seed in range(15):
            x_out, y_out = _cutmix_batch(x_same, y_bad, np.random.default_rng(seed), alpha=1.0)
            assert torch.equal(x_out, x_same)
            assert torch.equal(y_out, y_bad)

    # Legal identical-mask pair mixes strictly inside valid area, preserves One-Hot, and mixes by valid-die ratio
    valid_mask = x_same[0, 0] < 0.5
    valid_area = int(valid_mask.sum().item())
    mixed_seen = False
    for seed in range(30):
        x_out, y_out = _cutmix_batch(x_same, y_legal, np.random.default_rng(seed), alpha=1.0)
        if not torch.equal(y_out, y_legal):
            mixed_seen = True
            assert torch.equal(x_out[:, 0], x_same[:, 0])
            assert torch.allclose(x_out.sum(dim=1), torch.ones((2, 52, 52)))
            assert torch.all((x_out == 0.0) | (x_out == 1.0))
            for idx in range(2):
                assert int((y_out[idx] > 0).sum().item()) <= 2
                assert float(y_out[idx].sum().item()) == pytest.approx(1.0, abs=1e-5)
                lam_c = float(y_out[0, 0].item())
                assert 0.0 <= lam_c <= 1.0
                assert round(lam_c * valid_area) == pytest.approx(lam_c * valid_area, abs=1e-4)
            break
    assert mixed_seen is True


def test_offline_b4_b5_manifests_verification_and_matched_pool_draws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _build_mini_project(tmp_path)
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(tmp_path))
    corpus = proj["corpus"]
    cg_split = proj["cg_split"]

    # Build offline Mixup (B4) and CutMix (B5) manifests targeting exact 0.25 * len(comp_gen.train)
    b4_res = build_soft_mix_manifest(corpus, cg_split["train_ids"], mode="mixup", ratio=0.25, alpha=0.4, seed=42)
    b5_res = build_soft_mix_manifest(corpus, cg_split["train_ids"], mode="cutmix", ratio=0.25, alpha=1.0, seed=42)
    assert b4_res["qa_summary"]["actual_count"] == b4_res["qa_summary"]["target_count"]
    assert b5_res["qa_summary"]["actual_count"] == b5_res["qa_summary"]["target_count"]
    assert b4_res["qa_summary"]["shortfall"] == 0 and b5_res["qa_summary"]["shortfall"] == 0

    b4_paths = save_soft_mix_artifacts(b4_res, mode="mixup", out_dir=proj["syn_dir"], mirror_to_repo=False)
    b5_paths = save_soft_mix_artifacts(b5_res, mode="cutmix", out_dir=proj["syn_dir"], mirror_to_repo=False)

    # Verify reconstruction invariants for both manifests
    v4 = verify_soft_mix_manifest(corpus, cg_split, b4_paths["pairs_jsonl"], augmentation="mixup", expected_alpha=0.4)
    v5 = verify_soft_mix_manifest(corpus, cg_split, b5_paths["pairs_jsonl"], augmentation="cutmix", expected_alpha=1.0)
    assert v4["num_pairs"] == v5["num_pairs"] == int(round(0.25 * len(cg_split["train_ids"])))

    for rec in (v4["pairs"][0], v5["pairs"][0]):
        ia = corpus.id_to_index[rec["source_id_a"]]
        ib = corpus.id_to_index[rec["source_id_b"]]
        x_rec, y_rec = reconstruct_soft_mix_sample(
            corpus.wafers[ia], corpus.wafers[ib], corpus.y[ia], corpus.y[ib], rec
        )
        assert x_rec.shape == (3, 52, 52)
        np.testing.assert_allclose(x_rec.sum(axis=0), np.ones((52, 52), dtype=np.float32), atol=1e-5)
        np.testing.assert_allclose(y_rec, np.asarray(rec["label"], dtype=np.float32), atol=1e-5)

    # Swapping B4 manifest into B5 (cutmix) must fail verification!
    with pytest.raises(ValueError, match="mode"):
        verify_soft_mix_manifest(corpus, cg_split, b4_paths["pairs_jsonl"], augmentation="cutmix")

    # Tampering a CutMix lam_eff must fail verification!
    bad_b5 = tmp_path / "bad_b5.jsonl"
    tampered_rows = list(b5_res["pairs"])
    tampered_rows[0] = {**tampered_rows[0], "lam_eff": 0.123456}
    bad_b5.write_text("\n".join(json.dumps(r) for r in tampered_rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="lam_eff"):
        verify_soft_mix_manifest(corpus, cg_split, bad_b5, augmentation="cutmix")

    # Compare B2, B4, and B5 training draw statistics when pool size matches:
    # all three share identical pool_size (raw + target_aug), seed=42, and draw IDENTICAL augmented counts!
    b2_cfg = {
        **proj["base_cfg"],
        "experiment_id": "B2",
        "augmentation": "union_direct",
        "synthetic_path": str(proj["syn_paths"]["b2_npz"]),
        "pairs_path": str(proj["syn_paths"]["pairs_jsonl"]),
        "synthetic_ratio": 0.25,
        "max_area": 1,
    }
    b4_cfg = {
        **proj["base_cfg"],
        "experiment_id": "B4",
        "priority": "P1",
        "augmentation": "mixup",
        "mixup_alpha": 0.4,
        "pairs_path": str(b4_paths["pairs_jsonl"]),
        "synthetic_ratio": 0.25,
    }
    b5_cfg = {
        **proj["base_cfg"],
        "experiment_id": "B5",
        "priority": "P2",
        "augmentation": "cutmix",
        "cutmix_alpha": 1.0,
        "pairs_path": str(b5_paths["pairs_jsonl"]),
        "synthetic_ratio": 0.25,
    }

    res_b2 = train(b2_cfg, max_steps_override=3, eval_interval_override=3, run_id_override="align_b2", device_override="cpu")
    res_b4 = train(b4_cfg, max_steps_override=3, eval_interval_override=3, run_id_override="align_b4", device_override="cpu")
    res_b5 = train(b5_cfg, max_steps_override=3, eval_interval_override=3, run_id_override="align_b5", device_override="cpu")

    m2, m4, m5 = res_b2["metadata"], res_b4["metadata"], res_b5["metadata"]
    assert m4["augmentation_mode"] == "offline_manifest_pool"
    assert m5["augmentation_mode"] == "offline_manifest_pool"
    assert m4["target_augmented_samples"] == m4["generated_augmented_samples"]
    assert m5["target_augmented_samples"] == m5["generated_augmented_samples"]
    assert m4["total_pool_samples"] == m5["total_pool_samples"]
    assert m4["augmented_samples_drawn_total"] == m5["augmented_samples_drawn_total"]
    assert m4["raw_samples_drawn_total"] == m5["raw_samples_drawn_total"]
    assert m4["augmented_samples_drawn_total"] > 0
    if m2["generated_augmented_samples"] == m4["generated_augmented_samples"]:
        assert m2["augmented_samples_drawn_total"] == m4["augmented_samples_drawn_total"]

    # evaluate_checkpoint verifies pairs_fingerprint cleanly for B4 and B5 too
    ev4 = evaluate_checkpoint(res_b4["checkpoint"], split_name="val", corpus=corpus, device="cpu", save_outputs=False)
    ev5 = evaluate_checkpoint(res_b5["checkpoint"], split_name="val", corpus=corpus, device="cpu", save_outputs=False)
    assert 0.0 <= ev4["macro_ap"] <= 1.0 and 0.0 <= ev5["macro_ap"] <= 1.0


def test_p1_p2_configs_and_queue_contract() -> None:
    q_path = REPO_ROOT / "run_queue_p1_p2.json"
    q_doc = json.loads(q_path.read_text(encoding="utf-8"))
    entries = q_doc["queue"]
    assert [e["experiment_id"] for e in entries] == ["A3", "A4", "B4", "A5", "B5"]

    for entry in entries:
        cfg_path = REPO_ROOT / entry["config"]
        assert cfg_path.exists(), f"Missing config: {cfg_path}"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        exp_id = cfg["experiment_id"]
        assert exp_id == entry["experiment_id"]

        req_split = expected_split_name_for_experiment(exp_id, augmentation=cfg["augmentation"])
        if req_split == "standard":
            assert cfg["split_path"] == "splits/standard.json"
            assert cfg["max_steps"] == 7140 and cfg["eval_interval"] == 238
        else:
            assert cfg["split_path"] == "splits/comp_gen.json"
            assert cfg["max_steps"] == 2130 and cfg["eval_interval"] == 71
            assert cfg["synthetic_ratio"] == 0.25
            assert (REPO_ROOT / cfg["pairs_path"]).exists()


def test_p1_p2_all_five_strategies_smoke_train_eval_predict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _build_mini_project(tmp_path)
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(tmp_path))
    sample_wafer = proj["corpus"].wafers[0]

    b4_res = build_soft_mix_manifest(proj["corpus"], proj["cg_split"]["train_ids"], mode="mixup", ratio=0.25, alpha=0.4, seed=42)
    b5_res = build_soft_mix_manifest(proj["corpus"], proj["cg_split"]["train_ids"], mode="cutmix", ratio=0.25, alpha=1.0, seed=42)
    b4_paths = save_soft_mix_artifacts(b4_res, mode="mixup", out_dir=proj["syn_dir"], mirror_to_repo=False)
    b5_paths = save_soft_mix_artifacts(b5_res, mode="cutmix", out_dir=proj["syn_dir"], mirror_to_repo=False)

    for exp_id in ("A3", "A4", "A5", "B4", "B5"):
        cfg = json.loads((REPO_ROOT / "configs" / f"{exp_id}.json").read_text(encoding="utf-8"))
        cfg["data_path"] = str(proj["raw_npz"])
        split_fname = Path(cfg["split_path"]).name
        cfg["split_path"] = str(proj["splits_dir"] / split_fname)
        if exp_id == "B4":
            cfg["pairs_path"] = str(b4_paths["pairs_jsonl"])
        elif exp_id == "B5":
            cfg["pairs_path"] = str(b5_paths["pairs_jsonl"])
        cfg["batch_size"] = 16

        res = train(
            cfg,
            max_steps_override=1,
            eval_interval_override=1,
            run_id_override=f"smoke_{exp_id}",
            device_override="cpu",
        )
        assert res["metadata"]["status"] == "completed"
        assert res["metadata"]["experiment_id"] == exp_id
        assert res["checkpoint"].exists()

        ev = evaluate_checkpoint(
            res["checkpoint"], split_name="val", corpus=proj["corpus"], device="cpu", save_outputs=False
        )
        assert ev["experiment_id"] == exp_id
        assert 0.0 <= ev["macro_ap"] <= 1.0

        pred = predict(sample_wafer, res["checkpoint"], decode_mode="val_threshold+constraint", device="cpu")
        assert len(pred["scores"]) == 8


def test_b2_real_resample_manifest_verification_and_matched_pool_draws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _build_mini_project(tmp_path)
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(tmp_path))
    corpus = proj["corpus"]
    cg_split = proj["cg_split"]

    # Build a miniature B2 pair list whose fine_classes exist in mini comp_gen.train order-2
    real_o2_ids = [sid for sid in cg_split["train_ids"] if int(corpus.orders[corpus.id_to_index[sid]]) == 2]
    assert len(real_o2_ids) >= 2
    mini_b2_pairs = []
    for i in range(6):
        ref_sid = real_o2_ids[i % len(real_o2_ids)]
        ridx = corpus.id_to_index[ref_sid]
        mini_b2_pairs.append(
            {
                "pair_id": f"syn_{i:05d}",
                "fine_class": corpus.fine_classes[ridx],
                "label": [int(v) for v in corpus.y[ridx].tolist()],
            }
        )

    rr_res = build_real_resample_manifest(corpus, cg_split["train_ids"], b2_pairs=mini_b2_pairs, seed=42)
    assert rr_res["qa_summary"]["actual_count"] == len(mini_b2_pairs)
    rr_paths = save_real_resample_artifacts(rr_res, out_dir=proj["syn_dir"], mirror_to_repo=False)

    checked = verify_real_resample_manifest(corpus, cg_split, rr_paths["pairs_jsonl"])
    assert checked["num_pairs"] == len(mini_b2_pairs)

    # Reject non-training source IDs (e.g. val or excluded_train)
    bad_rr = tmp_path / "bad_rr.jsonl"
    tampered = list(rr_res["pairs"])
    tampered[0] = {**tampered[0], "source_id": cg_split["val_ids"][0]}
    bad_rr.write_text("\n".join(json.dumps(r) for r in tampered) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-training"):
        verify_real_resample_manifest(corpus, cg_split, bad_rr)

    # Smoke train + evaluate B2_real_resample and verify exact draw logging
    rr_cfg = json.loads((REPO_ROOT / "configs" / "B2_real_resample.json").read_text(encoding="utf-8"))
    rr_cfg["data_path"] = str(proj["raw_npz"])
    rr_cfg["split_path"] = str(proj["splits_dir"] / "comp_gen.json")
    rr_cfg["pairs_path"] = str(rr_paths["pairs_jsonl"])
    rr_cfg["batch_size"] = 16

    res_rr = train(
        rr_cfg,
        max_steps_override=2,
        eval_interval_override=2,
        run_id_override="smoke_b2_rr",
        device_override="cpu",
    )
    meta = res_rr["metadata"]
    assert meta["status"] == "completed"
    assert meta["augmentation_mode"] == "offline_real_resample_pool"
    assert meta["generated_augmented_samples"] == len(mini_b2_pairs)
    assert meta["total_pool_samples"] == len(cg_split["train_ids"]) + len(mini_b2_pairs)
    assert meta["raw_samples_drawn_total"] + meta["augmented_samples_drawn_total"] == 32

    ev = evaluate_checkpoint(res_rr["checkpoint"], split_name="val", corpus=corpus, device="cpu", save_outputs=False)
    assert ev["experiment_id"] == "B2_real_resample"
    assert 0.0 <= ev["macro_ap"] <= 1.0


def test_proxy_ls_four_arms_exact_net_added_and_smoke_train(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _build_mini_project(tmp_path)
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(tmp_path))
    corpus = proj["corpus"]
    cg_split = proj["cg_split"]

    # Inject miniature L+S wafers into comp_gen.train to exercise proxy_ls derivation cleanly
    extra_wafers = []
    extra_y = []
    for k in range(4):
        w = _make_circular_wafer([(18, 18 + k), (18, 19 + k), (28, 16 + k), (29, 17 + k), (30, 18 + k)])
        extra_wafers.append(w)
        yv = np.zeros(8, dtype=np.float32)
        yv[4] = 1.0  # L
        yv[6] = 1.0  # S
        extra_y.append(yv)

    from src.dataset import import_and_save_canonical, make_splits

    all_w = np.concatenate([corpus.wafers, np.stack(extra_wafers, axis=0)], axis=0)
    all_y = np.concatenate([corpus.y, np.stack(extra_y, axis=0)], axis=0)
    src_npz = tmp_path / "src_proxy.npz"
    np.savez_compressed(src_npz, wafers=all_w, y=all_y)
    p_raw = tmp_path / "data" / "raw_proxy.npz"
    p_corpus = import_and_save_canonical(src_npz, p_raw)
    p_splits = tmp_path / "splits_proxy"
    _, p_cg = make_splits(p_corpus, seed=42, b_two_mix_ratio=0.5, save_dir=p_splits)

    built = build_proxy_ls_split_and_manifest(p_corpus, p_cg, target_pairs=4, seed=42)
    paths = save_proxy_ls_artifacts(built, split_out_dir=p_splits, syn_out_dir=tmp_path / "syn_proxy", mirror_to_repo=False)

    verified = verify_proxy_ls_manifest(p_corpus, built["split"], paths["pairs_jsonl"])
    assert verified["num_pairs"] >= 1

    # Verify exact pixel-count equality between proxy_local_or and proxy_random_or on every reconstructed pair
    for rec in verified["pairs"]:
        wa = p_corpus.wafers[p_corpus.id_to_index[rec["source_id_a"]]]
        wb = p_corpus.wafers[p_corpus.id_to_index[rec["source_id_b"]]]
        w_loc = reconstruct_proxy_ls_wafer(wa, wb, rec, "proxy_local_or")
        w_rnd = reconstruct_proxy_ls_wafer(wa, wb, rec, "proxy_random_or")
        w_full = reconstruct_proxy_ls_wafer(wa, wb, rec, "proxy_full_or")
        assert int((w_loc == 2).sum()) == int((w_rnd == 2).sum())
        assert int((w_full == 2).sum()) >= int((w_loc == 2).sum())

    # Smoke train all 4 proxy arms and verify identical augmented draw count across the 3 augmented arms
    metas = {}
    for exp_id in ("P_LS_none", "P_LS_full_or", "P_LS_local_or", "P_LS_rand_or"):
        cfg = json.loads((REPO_ROOT / "configs" / f"{exp_id}.json").read_text(encoding="utf-8"))
        cfg["data_path"] = str(p_raw)
        cfg["split_path"] = str(paths["split_json"])
        if cfg["pairs_path"] is not None:
            cfg["pairs_path"] = str(paths["pairs_jsonl"])
        cfg["batch_size"] = 16
        res = train(
            cfg,
            max_steps_override=2,
            eval_interval_override=2,
            run_id_override=f"smoke_{exp_id}",
            device_override="cpu",
        )
        metas[exp_id] = res["metadata"]
        assert res["metadata"]["status"] == "completed"

    assert metas["P_LS_none"]["augmented_samples_drawn_total"] == 0
    assert (
        metas["P_LS_full_or"]["augmented_samples_drawn_total"]
        == metas["P_LS_local_or"]["augmented_samples_drawn_total"]
        == metas["P_LS_rand_or"]["augmented_samples_drawn_total"]
    )


def test_proxy_ls_seed43_queue_and_isolated_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import sys

    from scripts.eval_proxy_ls import evaluate_proxy_ls, mcnemar_exact_pvalue

    # 1. Verify seed=43 replication queue contract
    q43_path = REPO_ROOT / "run_queue_proxy_ls_seed43.json"
    assert q43_path.exists()
    q43_doc = json.loads(q43_path.read_text(encoding="utf-8"))
    entries = q43_doc["queue"]
    assert [e["experiment_id"] for e in entries] == ["P_LS_none", "P_LS_local_or"]
    for entry in entries:
        assert int(entry["seed"]) == 43
        cfg_p = REPO_ROOT / entry["config"]
        assert cfg_p.exists()
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        assert cfg["split_path"] == "splits/proxy_ls.json"
        assert int(cfg["max_steps"]) == 2070

    # 2. Verify CLI refuses to run without explicit --seed
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "eval_proxy_ls.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "--seed" in proc.stderr

    # 3. Exact McNemar p-value sanity check (21 vs 0 -> 2 / 2^21)
    assert mcnemar_exact_pvalue(21, 0) == pytest.approx(2.0 / (2 ** 21), rel=1e-9)
    assert mcnemar_exact_pvalue(0, 0) == 1.0

    # 4. End-to-end seed=42 vs seed=43 isolation & wrong-seed tamper guard on mini dataset
    proj = _build_mini_project(tmp_path)
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(tmp_path))
    corpus = proj["corpus"]

    extra_wafers, extra_y = [], []
    for k in range(4):
        w = _make_circular_wafer([(18, 18 + k), (18, 19 + k), (28, 16 + k), (29, 17 + k), (30, 18 + k)])
        extra_wafers.append(w)
        yv = np.zeros(8, dtype=np.float32)
        yv[4] = 1.0
        yv[6] = 1.0
        extra_y.append(yv)

    from src.dataset import import_and_save_canonical, make_splits

    src_npz = tmp_path / "src_proxy_s43.npz"
    np.savez_compressed(
        src_npz,
        wafers=np.concatenate([corpus.wafers, np.stack(extra_wafers, axis=0)], axis=0),
        y=np.concatenate([corpus.y, np.stack(extra_y, axis=0)], axis=0),
    )
    p_raw = tmp_path / "data" / "raw_proxy_s43.npz"
    p_corpus = import_and_save_canonical(src_npz, p_raw)
    p_splits = tmp_path / "splits_proxy_s43"
    _, p_cg = make_splits(p_corpus, seed=42, b_two_mix_ratio=0.5, save_dir=p_splits)
    built = build_proxy_ls_split_and_manifest(p_corpus, p_cg, target_pairs=4, seed=42)
    paths = save_proxy_ls_artifacts(
        built, split_out_dir=p_splits, syn_out_dir=tmp_path / "syn_proxy_s43", mirror_to_repo=False
    )

    run_dirs: dict[tuple[int, str], Path] = {}
    for seed in (42, 43):
        for exp_id in ("P_LS_none", "P_LS_local_or"):
            cfg = json.loads((REPO_ROOT / "configs" / f"{exp_id}.json").read_text(encoding="utf-8"))
            cfg["seed"] = seed
            cfg["data_path"] = str(p_raw)
            cfg["split_path"] = str(paths["split_json"])
            if cfg["pairs_path"] is not None:
                cfg["pairs_path"] = str(paths["pairs_jsonl"])
            cfg["batch_size"] = 16
            res = train(
                cfg,
                max_steps_override=2,
                eval_interval_override=2,
                run_id_override=f"smoke_{exp_id}_s{seed}",
                device_override="cpu",
            )
            run_dirs[(seed, exp_id)] = Path(res["checkpoint"]).parent

    out_42 = tmp_path / "eval_out" / "seed42"
    out_43 = tmp_path / "eval_out" / "seed43"
    ev42 = evaluate_proxy_ls(
        seed=42,
        arms=["P_LS_none", "P_LS_local_or"],
        out_dir=out_42,
        mirror_drive=False,
        device="cpu",
        data_path=p_raw,
        split_path=paths["split_json"],
        baseline_seed=None,
    )
    ev43 = evaluate_proxy_ls(
        seed=43,
        arms=["P_LS_none", "P_LS_local_or"],
        out_dir=out_43,
        mirror_drive=False,
        device="cpu",
        data_path=p_raw,
        split_path=paths["split_json"],
        baseline_seed=None,
    )

    assert ev42["summary_csv"].exists() and ev43["summary_csv"].exists()
    assert ev42["summary_csv"] != ev43["summary_csv"]
    assert set(ev43["summary"]["seed"].tolist()) == {43}
    assert set(ev43["summary"]["experiment"].tolist()) == {"P_LS_none", "P_LS_local_or"}
    assert set(ev43["summary"]["run_id"].tolist()) == {"smoke_P_LS_none_s43", "smoke_P_LS_local_or_s43"}
    assert len(ev43["paired"]) == 3  # 3 decode modes x 1 pair (P_LS_local_or vs P_LS_none)
    assert set(ev43["paired"]["arm_a"].tolist()) == {"P_LS_local_or"}
    assert set(ev43["paired"]["arm_b"].tolist()) == {"P_LS_none"}

    # A filtered recheck must preserve the historical comparison, including its header.
    saved = ev43["paired_csv"].read_bytes()
    single = evaluate_proxy_ls(
        seed=43, arms=["P_LS_none"], out_dir=tmp_path / "single",
        device="cpu", data_path=p_raw, split_path=paths["split_json"], baseline_seed=None,
    )
    with single["paired_csv"].open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert {"arm_a", "arm_b"}.issubset(reader.fieldnames) and not list(reader)
    assert ev43["paired_csv"].read_bytes() == saved and not (tmp_path / "results/rechecks").exists()

    # Tampering seed in seed43/metadata.json must raise ValueError instead of silently evaluating wrong seed
    meta43_path = run_dirs[(43, "P_LS_local_or")] / "metadata.json"
    tampered_meta = json.loads(meta43_path.read_text(encoding="utf-8"))
    tampered_meta["seed"] = 42
    meta43_path.write_text(json.dumps(tampered_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Seed mismatch"):
        evaluate_proxy_ls(
            seed=43,
            arms=["P_LS_none", "P_LS_local_or"],
            out_dir=out_43,
            mirror_drive=False,
            device="cpu",
            data_path=p_raw,
            split_path=paths["split_json"],
            baseline_seed=None,
        )
