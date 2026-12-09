"""D1 Gate verification against the real frozen `splits/` and `synthetic/pairs.jsonl`."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.augment import (
    verify_proxy_ls_manifest,
    verify_real_resample_manifest,
    verify_soft_mix_manifest,
    verify_synthetic_pool,
)
from src.dataset import load_data, verify_split_integrity, verify_splits
from src.paths import REPO_ROOT, resolve_data_path


def test_real_frozen_splits_and_paired_manifest() -> None:
    raw_file = resolve_data_path("data/raw.npz")
    if not raw_file.exists():
        pytest.skip("Real dataset raw.npz not present in current test environment")

    corpus = load_data(raw_file)
    assert len(corpus.sample_ids) == 38015
    assert corpus.wafers.shape == (38015, 52, 52)
    assert np.all(np.isin(corpus.wafers, [0, 1, 2]))

    std_file = REPO_ROOT / "splits" / "standard.json"
    cg_file = REPO_ROOT / "splits" / "comp_gen.json"
    std = json.loads(std_file.read_text(encoding="utf-8"))
    cg = json.loads(cg_file.read_text(encoding="utf-8"))

    verify_split_integrity(corpus, std, split_file=std_file)
    verify_split_integrity(corpus, cg, split_file=cg_file)

    res = verify_splits(corpus, std, cg)
    assert res["ok"] is True
    assert len(std["train_ids"]) == 30411
    assert len(std["val_ids"]) == 3802
    assert len(std["test_ids"]) == 3802
    assert len(cg["train_ids"]) == 9011
    assert len(cg["val_ids"]) == 2102
    assert std["test_ids"] == cg["test_ids"]

    pairs_file = REPO_ROOT / "synthetic" / "pairs.jsonl"
    if pairs_file.exists():
        b_train_set = set(cg["train_ids"])
        rows = [json.loads(line) for line in pairs_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) == 2253
        for r in rows:
            assert r["source_id_a"] in b_train_set
            assert r["source_id_b"] in b_train_set
            assert sum(r["label"]) == 2

        b2_npz = resolve_data_path("synthetic/B2.npz")
        b3_npz = resolve_data_path("synthetic/B3.npz")
        if b2_npz.exists() and b3_npz.exists():
            with np.load(b2_npz, allow_pickle=False) as z2:
                info_b2 = verify_synthetic_pool(
                    corpus=corpus,
                    split_data=cg,
                    syn_wafers=z2["wafers"].astype(np.uint8),
                    syn_y=z2["y"].astype(np.float32),
                    syn_ids=[str(s) for s in z2["pair_ids"].tolist()],
                    pairs_path=pairs_file,
                    augmentation="union_direct",
                    expected_max_area=1,
                )
            with np.load(b3_npz, allow_pickle=False) as z3:
                info_b3 = verify_synthetic_pool(
                    corpus=corpus,
                    split_data=cg,
                    syn_wafers=z3["wafers"].astype(np.uint8),
                    syn_y=z3["y"].astype(np.float32),
                    syn_ids=[str(s) for s in z3["pair_ids"].tolist()],
                    pairs_path=pairs_file,
                    augmentation="union_denoised",
                    expected_max_area=1,
                )
            assert info_b2["pairs_fingerprint"] == info_b3["pairs_fingerprint"]
            assert info_b2["num_pairs"] == info_b3["num_pairs"] == 2253
            assert info_b2["synthetic_fingerprint"] != info_b3["synthetic_fingerprint"]

    # Verify offline B4 (Mixup) and B5 (CutMix) manifests match B2/B3 target count (2,253)
    b4_manifest = REPO_ROOT / "synthetic" / "b4_mixup_pairs.jsonl"
    b5_manifest = REPO_ROOT / "synthetic" / "b5_cutmix_pairs.jsonl"
    if b4_manifest.exists():
        info_b4 = verify_soft_mix_manifest(
            corpus=corpus,
            split_data=cg,
            pairs_path=b4_manifest,
            augmentation="mixup",
            expected_alpha=0.4,
        )
        assert info_b4["num_pairs"] == 2253
    if b5_manifest.exists():
        info_b5 = verify_soft_mix_manifest(
            corpus=corpus,
            split_data=cg,
            pairs_path=b5_manifest,
            augmentation="cutmix",
            expected_alpha=1.0,
        )
        assert info_b5["num_pairs"] == 2253

    # Verify slot-aligned real 2-mixed resampling diagnostic manifest (B2_real_resample)
    rr_manifest = REPO_ROOT / "synthetic" / "b2_real_resample_pairs.jsonl"
    if rr_manifest.exists():
        info_rr = verify_real_resample_manifest(corpus=corpus, split_data=cg, pairs_path=rr_manifest)
        assert info_rr["num_pairs"] == 2253
        if pairs_file.exists():
            b2_fcs = [json.loads(line)["fine_class"] for line in pairs_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            rr_fcs = [r["fine_class"] for r in info_rr["pairs"]]
            assert rr_fcs == b2_fcs

    # Verify held-out L+S developmental proxy split & 200-pair exact-net-matched manifest
    proxy_split_file = REPO_ROOT / "splits" / "proxy_ls.json"
    proxy_pairs_file = REPO_ROOT / "synthetic" / "proxy_ls_pairs.jsonl"
    if proxy_split_file.exists() and proxy_pairs_file.exists():
        p_split = json.loads(proxy_split_file.read_text(encoding="utf-8"))
        verify_split_integrity(corpus, p_split, split_file=proxy_split_file)
        assert len(p_split["train_ids"]) == 8811
        assert len(p_split["eval_ls_ids"]) == 200
        assert len(p_split["eval_single_l_ids"]) == 100
        p_info = verify_proxy_ls_manifest(corpus=corpus, split_data=p_split, pairs_path=proxy_pairs_file)
        assert p_info["num_pairs"] == 200
        assert len({r["source_id_a"] for r in p_info["pairs"]}) == 200
        assert len({r["source_id_b"] for r in p_info["pairs"]}) == 200
