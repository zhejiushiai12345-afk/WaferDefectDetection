"""D1 Gate verification against the real frozen `splits/` and `synthetic/pairs.jsonl`."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.dataset import load_data, verify_splits
from src.paths import REPO_ROOT, resolve_data_path


def test_real_frozen_splits_and_paired_manifest() -> None:
    raw_file = resolve_data_path("data/raw.npz")
    if not raw_file.exists():
        pytest.skip("Real dataset raw.npz not present in current test environment")

    corpus = load_data(raw_file)
    assert len(corpus.sample_ids) == 38015
    assert corpus.wafers.shape == (38015, 52, 52)
    assert np.all(np.isin(corpus.wafers, [0, 1, 2]))

    std = json.loads((REPO_ROOT / "splits" / "standard.json").read_text(encoding="utf-8"))
    cg = json.loads((REPO_ROOT / "splits" / "comp_gen.json").read_text(encoding="utf-8"))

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
