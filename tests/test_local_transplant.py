"""Unit tests for Stage 1 5-donor local foreground extractors and diversified 13-combo / S5 manifests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.augment import (
    LOCAL_TRANSPLANT_ROLE_MAP,
    LOCAL_TRANSPLANT_SCRATCH_COMBOS,
    build_local_transplant_manifests,
    compute_pairs_fingerprint,
    extract_center_candidate,
    extract_donut_candidate,
    extract_donor_foreground,
    extract_edge_loc_candidate,
    extract_edge_ring_candidate,
    extract_scratch_candidate,
    load_pairs_manifest,
    local_transplant_mix,
    reconstruct_local_transplant_wafer,
    save_local_transplant_artifacts,
    verify_local_transplant_manifest,
)
from src.dataset import expected_split_name_for_experiment
from src.evaluate import evaluate_checkpoint
from src.paths import REPO_ROOT
from src.train import train
from tests.test_review_fixes import _build_mini_project


def _make_wafer_with_pattern(mask_fn, radius: float = 24.5, noise_seed: int = 0) -> np.ndarray:
    yy, xx = np.mgrid[0:52, 0:52]
    rr = np.sqrt((yy - 25.5) ** 2 + (xx - 25.5) ** 2)
    valid = rr <= radius
    w = np.where(valid, 1, 0).astype(np.uint8)
    rng = np.random.default_rng(noise_seed)
    noise = (rng.random((52, 52)) < 0.12) & valid
    pattern = mask_fn(yy, xx, rr, valid) & valid
    w[noise | pattern] = 2
    return w


def test_role_map_covers_13_combos_with_five_donors_and_l_always_host() -> None:
    assert len(LOCAL_TRANSPLANT_ROLE_MAP) == 13
    donors = {d for _, d in LOCAL_TRANSPLANT_ROLE_MAP.values()}
    assert donors == {"S", "C", "D", "EL", "ER"}
    # L must never be a donor
    assert "L" not in donors
    # All 5 scratch combos must use S as donor
    for fc in LOCAL_TRANSPLANT_SCRATCH_COMBOS:
        _, donor = LOCAL_TRANSPLANT_ROLE_MAP[fc]
        assert donor == "S"


def test_five_donor_extractors_preserve_target_structures_and_subset_invariant() -> None:
    # 1. Center disk
    w_c = _make_wafer_with_pattern(lambda y, x, r, v: r <= 5.5, noise_seed=1)
    m_c, info_c = extract_center_candidate(w_c)
    assert m_c.any() and not info_c["used_fallback"]
    assert np.all(m_c <= (w_c == 2))
    assert int(m_c.sum()) >= 60

    # 2. Broken two-arc Donut (deliberate 4-pixel horizontal gap splitting top and bottom arcs)
    w_d = _make_wafer_with_pattern(
        lambda y, x, r, v: (r >= 6.5) & (r <= 11.0) & (np.abs(y - 25.5) >= 2.2),
        noise_seed=2,
    )
    m_d, info_d = extract_donut_candidate(w_d)
    assert m_d.any() and not info_d["used_fallback"]
    assert np.all(m_d <= (w_d == 2))
    # Both top arc (y < 23) and bottom arc (y > 28) MUST be preserved!
    assert int(m_d[:23, :].sum()) >= 35
    assert int(m_d[29:, :].sum()) >= 35

    # 3. Localized Edge-Loc on right rim (theta in [-45 deg, +45 deg]) -> left rim must remain clean
    w_el = _make_wafer_with_pattern(
        lambda y, x, r, v: (r >= 22.0) & (x >= 40) & (np.abs(y - 25.5) <= 14.0),
        noise_seed=3,
    )
    m_el, info_el = extract_edge_loc_candidate(w_el)
    assert m_el.any() and not info_el["used_fallback"]
    assert np.all(m_el <= (w_el == 2))
    assert int(m_el[:, 38:].sum()) >= 25
    assert int(m_el[:, :15].sum()) == 0

    # 4. Full 360-deg Edge-Ring with two 1-px breaks -> all 12 angular sectors preserved
    w_er = _make_wafer_with_pattern(
        lambda y, x, r, v: (r >= 22.5) & ~((y == 25) & (x > 45)) & ~((y == 25) & (x < 6)),
        noise_seed=4,
    )
    m_er, info_er = extract_edge_ring_candidate(w_er)
    assert m_er.any() and not info_er["used_fallback"]
    assert np.all(m_er <= (w_er == 2))
    assert info_er["ang_cov12"] == 12

    # 5. Scratch dispatcher delegates identically to frozen extract_scratch_candidate
    w_s = _make_wafer_with_pattern(
        lambda y, x, r, v: (np.abs(y - x) <= 0.8) & (x >= 12) & (x <= 38),
        noise_seed=5,
    )
    m_s1, info_s1 = extract_scratch_candidate(w_s)
    m_s2, info_s2 = extract_donor_foreground(w_s, "S")
    assert np.array_equal(m_s1, m_s2)
    assert info_s1["extracted_pixels"] == info_s2["extracted_pixels"]


def test_local_transplant_mix_pixel_accounting_and_host_preservation() -> None:
    w_host = _make_wafer_with_pattern(lambda y, x, r, v: (y >= 30) & (y <= 36) & (x >= 20) & (x <= 28), noise_seed=10)
    w_donor = _make_wafer_with_pattern(lambda y, x, r, v: r <= 5.0, noise_seed=11)
    y_host = np.array([0, 0, 0, 0, 1, 0, 0, 0], dtype=np.float32)  # L
    y_donor = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)  # C

    out_loc, out_full, y_mix, fg, meta = local_transplant_mix(w_host, w_donor, y_host, y_donor, "L", "C")
    assert np.array_equal(out_loc != 0, w_host != 0)
    assert np.all((w_host == 2) <= (out_loc == 2))
    assert np.all((out_loc == 2) <= (out_full == 2))
    assert meta["local_fails"] == meta["host_fails"] + meta["net_added_pixels"]
    assert meta["extracted_pixels"] == meta["overlap_pixels"] + meta["net_added_pixels"]
    assert int(fg.sum()) == meta["extracted_pixels"]
    assert y_mix.tolist() == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]


def test_build_save_verify_local_transplant_manifests_and_s5_verbatim_slice(tmp_path: Path) -> None:
    proj = _build_mini_project(tmp_path)
    corpus = proj["corpus"]
    cg_split = proj["cg_split"]

    res = build_local_transplant_manifests(corpus, cg_split["train_ids"], ratio=0.25, seed=42)
    assert res["qa_all13"]["actual_count"] == res["qa_all13"]["target_count"]
    assert res["qa_s5"]["actual_count"] == res["qa_s5"]["target_count"]

    # S5 must be an exact verbatim slice of all13
    expected_s5 = [r for r in res["pairs_all13"] if r["donor_class"] == "S"]
    assert res["pairs_s5"] == expected_s5

    saved = save_local_transplant_artifacts(
        res,
        out_dir=proj["syn_dir"],
        dataset_fingerprint=corpus.dataset_fingerprint,
        split_fingerprint=cg_split["split_fingerprint"],
        mirror_to_repo=False,
    )

    v13 = verify_local_transplant_manifest(corpus, cg_split, saved["local_transplant_all13_pairs"])
    vs5 = verify_local_transplant_manifest(
        corpus, cg_split, saved["local_transplant_s5_pairs"], expected_subset="s5"
    )
    assert v13["num_pairs"] == len(res["pairs_all13"])
    assert vs5["num_pairs"] == len(res["pairs_s5"])

    # Deterministic reconstruction matches both local_transplant and full_or
    r0 = v13["pairs"][0]
    wa = corpus.wafers[corpus.id_to_index[r0["host_id"]]]
    wb = corpus.wafers[corpus.id_to_index[r0["donor_id"]]]
    w_loc = reconstruct_local_transplant_wafer(wa, wb, r0, variant="local_transplant")
    w_full = reconstruct_local_transplant_wafer(wa, wb, r0, variant="full_or")
    assert np.array_equal(w_loc, v13["wafers"][0])
    assert int((w_full == 2).sum()) == int(r0["full_or_fails"])

    # Tampering local_wafer_hash must raise ValueError
    tampered = tmp_path / "tampered.jsonl"
    bad_rows = [dict(r) for r in res["pairs_s5"]]
    bad_rows[0]["local_wafer_hash"] = "0" * 64
    tampered.write_text("\n".join(json.dumps(r) for r in bad_rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_local_transplant_manifest(corpus, cg_split, tampered, expected_subset="s5")


def test_stage2_train_smoke_split_binding_and_fingerprint_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _build_mini_project(tmp_path)
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(tmp_path))
    corpus = proj["corpus"]
    cg_split = proj["cg_split"]

    # Split binding checks
    assert expected_split_name_for_experiment("B6_local_s5", "local_transplant_s5") == "comp_gen"
    assert expected_split_name_for_experiment("B6_local_all13", "local_transplant_all13") == "comp_gen"
    assert expected_split_name_for_experiment("B6_full_or_all13", "full_or_all13") == "comp_gen"
    with pytest.raises(ValueError, match="Conflicting"):
        expected_split_name_for_experiment("A1", "local_transplant_all13")
    with pytest.raises(ValueError, match="Conflicting"):
        expected_split_name_for_experiment("A1", "full_or_all13")

    res = build_local_transplant_manifests(corpus, cg_split["train_ids"], ratio=0.25, seed=42)
    saved = save_local_transplant_artifacts(
        res,
        out_dir=proj["syn_dir"],
        dataset_fingerprint=corpus.dataset_fingerprint,
        split_fingerprint=cg_split["split_fingerprint"],
        mirror_to_repo=False,
    )

    # Verify pixel-exact shared S5 reconstruction across both verifiers
    v13 = verify_local_transplant_manifest(corpus, cg_split, saved["local_transplant_all13_pairs"])
    vs5 = verify_local_transplant_manifest(
        corpus, cg_split, saved["local_transplant_s5_pairs"], expected_subset="s5"
    )
    all13_by_id = {pid: w for pid, w in zip(v13["pair_ids"], v13["wafers"])}
    for pid, w_s5 in zip(vs5["pair_ids"], vs5["wafers"]):
        assert np.array_equal(w_s5, all13_by_id[pid])

    # Mismatched expected_pairs_fingerprint must block training upfront
    bad_cfg = {
        **proj["base_cfg"],
        "experiment_id": "B6_local_s5",
        "augmentation": "local_transplant_s5",
        "pairs_path": str(saved["local_transplant_s5_pairs"]),
        "expected_pairs_fingerprint": "0000000000000000",
        "target_augmented_samples": vs5["num_pairs"],
        "max_steps": 2,
        "eval_interval": 1,
    }
    with pytest.raises(ValueError, match="pairs_fingerprint mismatch"):
        train(bad_cfg, device_override="cpu")

    # Smoke train & val-evaluate B6_local_s5, B6_local_all13, and same-pair B6_full_or_all13
    v13_full = verify_local_transplant_manifest(
        corpus, cg_split, saved["local_transplant_all13_pairs"], variant="full_or"
    )
    assert v13_full["pairs_fingerprint"] == v13["pairs_fingerprint"]
    assert v13_full["num_pairs"] == v13["num_pairs"]
    assert np.all((v13["wafers"] == 2) <= (v13_full["wafers"] == 2))

    for exp_id, aug, p_path, v_check in (
        ("B6_local_s5", "local_transplant_s5", saved["local_transplant_s5_pairs"], vs5),
        ("B6_local_all13", "local_transplant_all13", saved["local_transplant_all13_pairs"], v13),
        ("B6_full_or_all13", "full_or_all13", saved["local_transplant_all13_pairs"], v13_full),
    ):
        cfg = {
            **proj["base_cfg"],
            "experiment_id": exp_id,
            "priority": "post_d6_local_transplant",
            "augmentation": aug,
            "synthetic_path": None,
            "pairs_path": str(p_path),
            "expected_pairs_fingerprint": v_check["pairs_fingerprint"],
            "target_augmented_samples": v_check["num_pairs"],
            "batch_size": 16,
            "max_steps": 3,
            "eval_interval": 3,
        }
        out = train(cfg, device_override="cpu")
        meta = out["metadata"]
        assert meta["pairs_fingerprint"] == v_check["pairs_fingerprint"]
        assert meta["generated_augmented_samples"] == v_check["num_pairs"]
        assert meta["target_augmented_samples"] == v_check["num_pairs"]
        assert meta["augmented_shortfall"] == 0
        assert meta["raw_samples_drawn_total"] + meta["augmented_samples_drawn_total"] == 48
        ev = evaluate_checkpoint(out["checkpoint"], split_name="val", corpus=corpus, device="cpu")
        assert ev["experiment_id"] == exp_id


def test_frozen_repo_b6_configs_queue_and_manifests_align() -> None:
    cfg_s5 = json.loads((REPO_ROOT / "configs" / "B6_local_s5.json").read_text(encoding="utf-8"))
    cfg_13 = json.loads((REPO_ROOT / "configs" / "B6_local_all13.json").read_text(encoding="utf-8"))
    cfg_b2 = json.loads((REPO_ROOT / "configs" / "B2.json").read_text(encoding="utf-8"))
    queue_doc = json.loads((REPO_ROOT / "run_queue_local_transplant.json").read_text(encoding="utf-8"))

    # Match B-group hyperparams strictly
    for key in ("arch", "loss", "split_path", "seed", "batch_size", "lr", "weight_decay", "max_steps", "eval_interval", "weight_cap"):
        assert cfg_s5[key] == cfg_b2[key]
        assert cfg_13[key] == cfg_b2[key]

    # Frozen Stage 1 manifest fingerprints & verbatim S5 subset alignment
    p_13 = load_pairs_manifest(cfg_13["pairs_path"])
    p_s5 = load_pairs_manifest(cfg_s5["pairs_path"])
    assert len(p_13) == cfg_13["target_augmented_samples"] == 2253
    assert len(p_s5) == cfg_s5["target_augmented_samples"] == 866
    assert compute_pairs_fingerprint(p_13) == cfg_13["expected_pairs_fingerprint"] == "1dcd0ed3cd25a1f6"
    assert compute_pairs_fingerprint(p_s5) == cfg_s5["expected_pairs_fingerprint"] == "c304434225138c73"
    assert p_s5 == [r for r in p_13 if r["donor_class"] == "S"]

    # Queue locks both candidates at seed=42
    q_ids = [(e["experiment_id"], e["seed"], e["config"]) for e in queue_doc["queue"]]
    assert q_ids == [
        ("B6_local_s5", 42, "configs/B6_local_s5.json"),
        ("B6_local_all13", 42, "configs/B6_local_all13.json"),
    ]

    # Same-pair Full OR attribution control matches B6_local_all13 & B2 hyperparams and frozen all-13 manifest
    cfg_fo = json.loads((REPO_ROOT / "configs" / "B6_full_or_all13.json").read_text(encoding="utf-8"))
    q_fo = json.loads((REPO_ROOT / "run_queue_full_or_all13.json").read_text(encoding="utf-8"))
    for key in ("arch", "loss", "split_path", "seed", "batch_size", "lr", "weight_decay", "max_steps", "eval_interval", "weight_cap", "pairs_path", "expected_pairs_fingerprint", "target_augmented_samples", "synthetic_ratio"):
        assert cfg_fo[key] == cfg_13[key]
    assert cfg_fo["augmentation"] == "full_or_all13"
    assert [(e["experiment_id"], e["seed"], e["config"]) for e in q_fo["queue"]] == [
        ("B6_full_or_all13", 42, "configs/B6_full_or_all13.json")
    ]
