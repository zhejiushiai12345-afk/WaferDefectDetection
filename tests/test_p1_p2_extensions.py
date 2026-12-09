"""Unit & smoke tests for P1/P2 extension experiments (A3, A4, A5, B4, B5) and CutMix."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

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

    # Illegal pairs with identical masks (C+D, NF+C, 3-order union) must NEVER be mixed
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
            # Background channel strictly unchanged and One-Hot sum == 1 everywhere
            assert torch.equal(x_out[:, 0], x_same[:, 0])
            assert torch.allclose(x_out.sum(dim=1), torch.ones((2, 52, 52)))
            assert torch.all((x_out == 0.0) | (x_out == 1.0))
            # Soft label support <= 2 and sums to 1.0 for two single-defect sources
            for idx in range(2):
                assert int((y_out[idx] > 0).sum().item()) <= 2
                assert float(y_out[idx].sum().item()) == pytest.approx(1.0, abs=1e-5)
                # Verify effective lambda matches valid-die area ratio granularity
                lam_c = float(y_out[0, 0].item())
                assert 0.0 <= lam_c <= 1.0
                assert round(lam_c * valid_area) == pytest.approx(lam_c * valid_area, abs=1e-4)
            break
    assert mixed_seen is True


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


def test_p1_p2_all_five_strategies_smoke_train_eval_predict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _build_mini_project(tmp_path)
    monkeypatch.setenv("WAFER_DRIVE_DIR", str(tmp_path))
    sample_wafer = proj["corpus"].wafers[0]

    for exp_id in ("A3", "A4", "A5", "B4", "B5"):
        cfg = json.loads((REPO_ROOT / "configs" / f"{exp_id}.json").read_text(encoding="utf-8"))
        cfg["data_path"] = str(proj["raw_npz"])
        split_fname = Path(cfg["split_path"]).name
        cfg["split_path"] = str(proj["splits_dir"] / split_fname)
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
